# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROW STEPS OF THE META-ESTIMATORS on a GPU column (model_selection/msel_entry_table.mojo layout V5): the kernels of
MH_PLACE_I32, MH_ROWS_WHERE_I32, MH_SELF_ROUND, MH_F64_COLUMN, MH_PLACE_W64, MH_PAIR_ROWS, MH_ROWS_EQUAL and
MH_CLASS_COUNTS_I32, and layout V6's MH_TAKE_LENT (on the session's queue). The host column is
model_selection/msel_rows_host.mojo, whose words `self_order_key` and `self_row_taken` judge a row here too: integer
compares, the same picks on every column.

Every kernel is one pass over the rows. Counts add with Int32 atomics (exact in any order, below 2^31 rows); a row's words
are written by the one thread that reads it. The largest probabilities of a round are found without a sort: the cut is
the key, then the row, before which `k_best` rows stand, each found a byte at a time (eight and at most four counting
launches).
No state.
"""
from std.atomic import Atomic
from max.gpu import block_dim, grid_dim
from core.launch_words import launch_tid as _tid
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import answer_words, device_view, lent_words
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_fill_i32, fold_x_store_into  # lane w1143: a self-training's columns in slots
from core.fold_x_wide import fold_x_wide_fill
from core.session_context import sequence_ctx
from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.stable_radix_sort import (
    key_bits_for, stable_radix_counts_len, stable_radix_bsum_len, stable_radix_sort_pairs_u32,
)
from model_selection.msel_device import _take_words_kernel  # the fold store's take: one kernel
from model_selection.msel_rows_host import (
    SELF_KEY_LAST, SELF_SIGN, MSEL_ROWS_CODE_WORDS, self_order_key, self_key_word, self_row_taken,
    msel_rows_check, msel_place_check, msel_self_round_check, msel_f64_column_check,
    msel_pair_index, msel_pair_starts, msel_pair_rows_check, msel_words_equal, msel_rows_equal_check,
    MSEL_ROWS_DIMS_WORDS, msel_class_counts_check,
)

comptime _I32 = MutPointer[Int32, MutAnyOrigin]
comptime _U32 = MutPointer[UInt32, MutAnyOrigin]
comptime _I64 = MutPointer[Int64, MutAnyOrigin]
comptime _U64 = MutPointer[UInt64, MutAnyOrigin]

comptime ROWS_TPB = 256
comptime ROWS_MAX_BLOCKS = 65535
#: How many bounds one thread folds.
comptime ROWS_FOLD = 256


@always_inline
def _stride() -> Int:
    return Int(grid_dim.x) * Int(block_dim.x)


def _grid(count: Int) -> Int:
    return max(1, min(ROWS_MAX_BLOCKS, (count + ROWS_TPB - 1) // ROWS_TPB))


def _word(ctx: DeviceContext, mut d_word: DeviceBuffer[DType.int32], slot: Int) raises -> Int:
    """Synchronizes and returns word `slot` of a two-word buffer."""
    var h = ctx.enqueue_create_host_buffer[DType.int32](2)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=d_word)
    ctx.synchronize()
    var v = Int(h.unsafe_ptr()[unsafe_offset=slot])
    _ = h^
    return v


# ------------------------------------------------------------ MH_PLACE_I32


def _place_kernel(table: _I32, n_table: Int64, codes: _I32, n: Int64, tables: Int64, dst: _I32, status: _I32):
    """One thread per row and table."""
    var e = _tid()
    var step = _stride()
    var rows = Int(n)
    while e < rows * Int(tables):
        var j = e // rows
        var at = Int(codes.unsafe_load(e - j * rows)) + 1
        if at < 0 or at >= Int(n_table):
            status.unsafe_store(0, Int32(1))
        else:
            dst.unsafe_store(e, table.unsafe_load(j * Int(n_table) + at))
        e += step


def device_place_i32(ctx: DeviceContext, table: Int, n_table: Int, codes: Int, n: Int, tables: Int, dst: Int) raises:
    """`msel_place_host_run` on the device: the codes and every table go up once, one launch places the rows by all the
    tables, the places come down once."""
    msel_place_check(n, table, codes, dst, n_table, tables)
    if n == 0:
        return
    var d_table = ctx.enqueue_create_buffer[DType.int32](n_table * tables)
    var d_codes = ctx.enqueue_create_buffer[DType.int32](n)
    var d_dst = ctx.enqueue_create_buffer[DType.int32](n * tables)
    var d_status = ctx.enqueue_create_buffer[DType.int32](2)
    enqueue_fill(ctx, d_status, Int32(0))
    ctx.enqueue_copy(dst_buf=d_table, src_ptr=_I32(unsafe_from_address=table))
    ctx.enqueue_copy(dst_buf=d_codes, src_ptr=_I32(unsafe_from_address=codes))
    ctx.enqueue_function[_place_kernel](
        d_table.unsafe_ptr(), Int64(n_table), d_codes.unsafe_ptr(), Int64(n), Int64(tables), d_dst.unsafe_ptr(),
        d_status.unsafe_ptr(), grid_dim=_grid(n * tables), block_dim=ROWS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=_I32(unsafe_from_address=dst), src_buf=d_dst)
    var bad = _word(ctx, d_status, 0)  # (the one wait: the places come down with their status)
    _ = d_table^
    _ = d_codes^
    _ = d_dst^
    _ = d_status^
    if bad != 0:
        raise Error(String(MSEL_ROWS_CODE_WORDS))


# ------------------------------------------------------------ MH_ROWS_WHERE_I32


def _flag_kernel(codes: _I32, n: Int64, want: Int32, flag: _I32, scan: _I32, total: _I32):
    var i = _tid()
    var step = _stride()
    var count = Int32(0)
    while i < Int(n):
        var f = Int32(1) if codes.unsafe_load(i) == want else Int32(0)
        flag.unsafe_store(i, f)
        scan.unsafe_store(i, f)
        count += f
        i += step
    if count != Int32(0):
        _ = Atomic[Int32].fetch_add(total, count)


def _emit_kernel(flag: _I32, scan: _I32, n: Int64, hit: _I32, rest: _I32):
    """Row i to hit[scan[i]] when flagged, else to rest[i - scan[i]]: both ascending."""
    var i = _tid()
    var step = _stride()
    while i < Int(n):
        var s = Int(scan.unsafe_load(i))
        if flag.unsafe_load(i) != Int32(0):
            hit.unsafe_store(s, Int32(i))
        else:
            rest.unsafe_store(i - s, Int32(i))
        i += step


def device_rows_where_i32(ctx: DeviceContext, codes: Int, n: Int, want: Int, hit: Int, rest: Int) raises -> Int:
    """`msel_rows_where_host_run` on the device (flag and count, exclusive scan, scatter)."""
    msel_rows_check(n, codes, codes, codes)
    if n == 0:
        return 0
    var d_codes = ctx.enqueue_create_buffer[DType.int32](n)
    var d_flag = ctx.enqueue_create_buffer[DType.int32](n)
    var d_scan = ctx.enqueue_create_buffer[DType.int32](n)
    var d_total = ctx.enqueue_create_buffer[DType.int32](2)
    enqueue_fill(ctx, d_total, Int32(0))
    fold_x_fill_i32(ctx, d_codes, codes, n)  # host codes, or a slot's (lane w1143: a self-training's labels)
    ctx.enqueue_function[_flag_kernel](
        d_codes.unsafe_ptr(), Int64(n), Int32(want), d_flag.unsafe_ptr(), d_scan.unsafe_ptr(), d_total.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=ROWS_TPB,
    )
    var total = _word(ctx, d_total, 0)
    if hit != 0 or rest != 0:
        var d_sums = ctx.enqueue_create_buffer[DType.int32](frs_scan_blocks(n))
        var d_hit = ctx.enqueue_create_buffer[DType.int32](max(total, 1))
        var d_rest = ctx.enqueue_create_buffer[DType.int32](max(n - total, 1))
        frs_exclusive_scan(ctx, d_scan, n, d_sums)
        ctx.enqueue_function[_emit_kernel](
            d_flag.unsafe_ptr(), d_scan.unsafe_ptr(), Int64(n), d_hit.unsafe_ptr(), d_rest.unsafe_ptr(),
            grid_dim=_grid(n), block_dim=ROWS_TPB,
        )
        if hit != 0 and total > 0:
            ctx.enqueue_copy(dst_ptr=_I32(unsafe_from_address=hit), src_buf=d_hit)
        if rest != 0 and n > total:
            ctx.enqueue_copy(dst_ptr=_I32(unsafe_from_address=rest), src_buf=d_rest)
        ctx.synchronize()
        _ = d_sums^
        _ = d_hit^
        _ = d_rest^
    _ = d_codes^
    _ = d_flag^
    _ = d_scan^
    _ = d_total^
    return total


# ------------------------------------------------------------ MH_SELF_ROUND


def _top_kernel(proba: _U64, m: Int64, k: Int64, best: _I32, keys: _U64):
    """Each row's first most probable class and that probability's key."""
    var r = _tid()
    var step = _stride()
    var kk = Int(k)
    while r < Int(m):
        var b = 0
        var key = self_order_key(proba.unsafe_load(r * kk))
        for c in range(1, kk):
            var other = self_order_key(proba.unsafe_load(r * kk + c))
            if other < key:
                key = other
                b = c
        best.unsafe_store(r, Int32(b))
        keys.unsafe_store(r, key)
        r += step


def _digit_kernel(keys: _U64, m: Int64, by_row: Int32, cut: UInt64, prefix: UInt64, shift: UInt64, counts: _I32):
    """counts[d] += the words whose higher bits are `prefix` and whose eight bits from `shift` on are d: the rows' keys, or
    with `by_row` the numbers of the rows whose key is `cut`."""
    var r = _tid()
    var step = _stride()
    while r < Int(m):
        var word = keys.unsafe_load(r)
        var asked = True
        if by_row != Int32(0):
            asked = word == cut
            word = UInt64(r)
        var top = word >> shift
        if asked and (top >> UInt64(8)) == prefix:
            _ = Atomic[Int32].fetch_add(counts.unsafe_offset(Int(top & UInt64(255))), Int32(1))
        r += step


def _mark_kernel(keys: _U64, best: _I32, rows: _I32, m: Int64, place: _I32, cut: UInt64, upto: Int64, turn: Int32,
                 n: Int64, marks: _I32, iters: _I32, total: _I32):
    var r = _tid()
    var step = _stride()
    var count = Int32(0)
    while r < Int(m):
        var row = Int(rows.unsafe_load(r))
        if row >= 0 and row < Int(n) and self_row_taken(keys.unsafe_load(r), r, cut, Int(upto)):
            marks.unsafe_store(row, place.unsafe_load(Int(best.unsafe_load(r))))
            iters.unsafe_store(row, turn)
            count += Int32(1)
        r += step
    if count != Int32(0):
        _ = Atomic[Int32].fetch_add(total, count)


def _ranked(ctx: DeviceContext, mut d_keys: DeviceBuffer[DType.uint64], mut d_counts: DeviceBuffer[DType.int32], m: Int,
            by_row: Bool, cut: UInt64, digits: Int, mut rank: Int) raises -> UInt64:
    """The word of rank `rank` (from 1; there are as many) among the `m` rows' keys, or with `by_row` among the numbers of
    the rows whose key is `cut`, of `digits` bytes, found a byte at a time from the highest: one launch and 256 counts
    down each. `rank` becomes its rank among the words equal to it."""
    var h = ctx.enqueue_create_host_buffer[DType.int32](256)
    var prefix = UInt64(0)
    for p in range(digits - 1, -1, -1):  # driver-loop: over the bytes of a word (at most eight)
        enqueue_fill(ctx, d_counts, Int32(0))
        ctx.enqueue_function[_digit_kernel](
            d_keys.unsafe_ptr(), Int64(m), Int32(1) if by_row else Int32(0), cut, prefix, UInt64(8 * p),
            d_counts.unsafe_ptr(), grid_dim=_grid(m), block_dim=ROWS_TPB,
        )
        ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=d_counts)
        ctx.synchronize()
        var digit = 0
        while digit < 255 and rank > Int(h.unsafe_ptr()[unsafe_offset=digit]):  # small-loop(the values of a byte)
            rank -= Int(h.unsafe_ptr()[unsafe_offset=digit])
            digit += 1
        prefix = (prefix << UInt64(8)) | UInt64(digit)
    _ = h^
    return prefix


def device_self_round(ctx: DeviceContext, proba: Int, rows: Int, place: Int, marks: Int, iters: Int, m: Int, k: Int,
                      n: Int, best_only: Bool, threshold: UInt64, k_best: Int, turn: Int) raises -> Int:
    """`msel_self_round_host_run` on the device: the probabilities, the rows' numbers and the two n-word columns go up,
    the columns come down with the rows taken written. The probabilities (float32 words widened, or float64 ones) and the
    two columns may lie in slots, named by their words (lane w1143; core/fold_x_device.mojo): they are read, and the columns
    written, there."""
    msel_self_round_check(m, k, n, proba, rows, place, marks, iters)
    if m == 0:
        return 0
    var d_proba = ctx.enqueue_create_buffer[DType.uint64](m * k)
    var d_best = ctx.enqueue_create_buffer[DType.int32](m)
    var d_keys = ctx.enqueue_create_buffer[DType.uint64](m)
    var d_total = ctx.enqueue_create_buffer[DType.int32](2)
    var held = List[DeviceBuffer[DType.float32]]()  # (what a widening launch reads, to the first wait)
    if proba < 0:
        held.append(fold_x_wide_fill(ctx, d_proba, proba, m * k))
    else:
        ctx.enqueue_copy(dst_buf=d_proba, src_ptr=_U64(unsafe_from_address=proba))
    ctx.enqueue_function[_top_kernel](
        d_proba.unsafe_ptr(), Int64(m), Int64(k), d_best.unsafe_ptr(), d_keys.unsafe_ptr(),
        grid_dim=_grid(m), block_dim=ROWS_TPB,
    )
    var cut = self_order_key(threshold)
    var upto = 0
    if best_only and k_best >= m:
        cut = SELF_KEY_LAST
        upto = m
    elif best_only:
        var d_counts = ctx.enqueue_create_buffer[DType.int32](256)
        var rank = max(k_best, 1)
        cut = _ranked(ctx, d_keys, d_counts, m, False, UInt64(0), 8, rank)
        upto = Int(_ranked(ctx, d_keys, d_counts, m, True, cut, max((key_bits_for(m - 1) + 7) // 8, 1), rank)) + 1
        _ = d_counts^
    var d_rows = ctx.enqueue_create_buffer[DType.int32](m)
    var d_place = ctx.enqueue_create_buffer[DType.int32](k)
    var d_marks = ctx.enqueue_create_buffer[DType.int32](n)
    var d_iters = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_copy(dst_buf=d_rows, src_ptr=_I32(unsafe_from_address=rows))
    ctx.enqueue_copy(dst_buf=d_place, src_ptr=_I32(unsafe_from_address=place))
    fold_x_fill_i32(ctx, d_marks, marks, n)
    fold_x_fill_i32(ctx, d_iters, iters, n)
    enqueue_fill(ctx, d_total, Int32(0))
    ctx.enqueue_function[_mark_kernel](
        d_keys.unsafe_ptr(), d_best.unsafe_ptr(), d_rows.unsafe_ptr(), Int64(m), d_place.unsafe_ptr(), cut, Int64(upto),
        Int32(turn), Int64(n), d_marks.unsafe_ptr(), d_iters.unsafe_ptr(), d_total.unsafe_ptr(),
        grid_dim=_grid(m), block_dim=ROWS_TPB,
    )
    if marks > 0:  # (host columns come down with the count, in the round's one wait)
        ctx.enqueue_copy(dst_ptr=_I32(unsafe_from_address=marks), src_buf=d_marks)
        ctx.enqueue_copy(dst_ptr=_I32(unsafe_from_address=iters), src_buf=d_iters)
    var taken = _word(ctx, d_total, 0)
    _ = len(held)
    if taken > 0 and marks < 0:
        fold_x_store_into(ctx, marks, d_marks, n)
        fold_x_store_into(ctx, iters, d_iters, n)
    _ = d_proba^
    _ = d_best^
    _ = d_keys^
    _ = d_total^
    _ = d_rows^
    _ = d_place^
    _ = d_marks^
    _ = d_iters^
    return taken


# ------------------------------------------------------------ MH_F64_COLUMN


def _column_kernel(src: _U64, n: Int64, width: Int64, col: Int64, flip: UInt64, dst: _U64, keys: _U64):
    """The column's words, and each one's order key."""
    var i = _tid()
    var step = _stride()
    while i < Int(n):
        var word = src.unsafe_load(i * Int(width) + Int(col)) ^ flip
        dst.unsafe_store(i, word)
        keys.unsafe_store(i, self_order_key(word))
        i += step


def _bounds_kernel(low: _U64, high: _U64, n: Int64, new_low: _U64, new_high: _U64):
    """Thread j's two bounds of the words j * ROWS_FOLD .. of `low` and `high` (the key of a NaN bounds nothing)."""
    var j = _tid()
    var step = _stride()
    while j * ROWS_FOLD < Int(n):
        var least = UInt64(0)
        var most = SELF_KEY_LAST
        for i in range(j * ROWS_FOLD, min((j + 1) * ROWS_FOLD, Int(n))):
            var a = low.unsafe_load(i)
            var b = high.unsafe_load(i)
            if a != SELF_KEY_LAST and a > least:
                least = a
            if b < most:
                most = b
        new_low.unsafe_store(j, least)
        new_high.unsafe_store(j, most)
        j += step


def device_f64_column(ctx: DeviceContext, src: Int, dst: Int, bounds: Int, n: Int, width: Int, col: Int,
                      negated: Bool) raises:
    """`msel_f64_column_host_run` on the device. The bounds are folded ROWS_FOLD at a time until one pair is left: a few
    launches, two words down."""
    msel_f64_column_check(n, width, col, src, dst)
    if n == 0:
        return
    var d_src = ctx.enqueue_create_buffer[DType.uint64](n * width)
    var d_dst = ctx.enqueue_create_buffer[DType.uint64](n)
    var d_low = ctx.enqueue_create_buffer[DType.uint64](n)
    ctx.enqueue_copy(dst_buf=d_src, src_ptr=_U64(unsafe_from_address=src))
    ctx.enqueue_function[_column_kernel](
        d_src.unsafe_ptr(), Int64(n), Int64(width), Int64(col), SELF_SIGN if negated else UInt64(0), d_dst.unsafe_ptr(),
        d_low.unsafe_ptr(), grid_dim=_grid(n), block_dim=ROWS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=_U64(unsafe_from_address=dst), src_buf=d_dst)
    if bounds != 0:
        var d_high = ctx.enqueue_create_buffer[DType.uint64](n)
        ctx.enqueue_copy(dst_buf=d_high, src_buf=d_low)
        var left = n
        var levels = List[DeviceBuffer[DType.uint64]]()
        while True:  # driver-loop: over the levels of the fold (at most four)
            var next = (left + ROWS_FOLD - 1) // ROWS_FOLD
            var d_new_low = ctx.enqueue_create_buffer[DType.uint64](next)
            var d_new_high = ctx.enqueue_create_buffer[DType.uint64](next)
            ctx.enqueue_function[_bounds_kernel](
                d_low.unsafe_ptr(), d_high.unsafe_ptr(), Int64(left), d_new_low.unsafe_ptr(), d_new_high.unsafe_ptr(),
                grid_dim=_grid(next), block_dim=ROWS_TPB,
            )
            swap(d_low, d_new_low)
            swap(d_high, d_new_high)
            levels.append(d_new_low^)  # (the level read: kept to the one wait below)
            levels.append(d_new_high^)
            left = next
            if left == 1:
                break
        var h = ctx.enqueue_create_host_buffer[DType.uint64](2)
        ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=d_low)
        ctx.enqueue_copy(dst_ptr=h.unsafe_ptr().unsafe_offset(1), src_buf=d_high)
        ctx.synchronize()
        var into = _U64(unsafe_from_address=bounds)
        into.unsafe_store(0, self_key_word(h.unsafe_ptr()[unsafe_offset=0]))
        into.unsafe_store(1, self_key_word(h.unsafe_ptr()[unsafe_offset=1]))
        _ = h^
        _ = d_high^
        _ = levels^
    else:
        ctx.synchronize()
    _ = d_src^
    _ = d_dst^
    _ = d_low^


# ------------------------------------------------------------ MH_PLACE_W64


def _place_w64_kernel(table: _U64, n_table: Int64, codes: _I32, n: Int64, dst: _U64, status: _I32):
    var i = _tid()
    var step = _stride()
    while i < Int(n):
        var at = Int(codes.unsafe_load(i)) + 1
        if at < 0 or at >= Int(n_table):
            status.unsafe_store(0, Int32(1))
        else:
            dst.unsafe_store(i, table.unsafe_load(at))
        i += step


def device_place_w64(ctx: DeviceContext, table: Int, n_table: Int, codes: Int, n: Int, dst: Int) raises:
    """`msel_place_w64_host_run` on the device: `device_place_i32` over 64-bit words, moved as integers."""
    msel_rows_check(n, table, codes, dst)
    if n == 0:
        return
    var d_table = ctx.enqueue_create_buffer[DType.uint64](max(n_table, 1))
    var d_codes = ctx.enqueue_create_buffer[DType.int32](n)
    var d_dst = ctx.enqueue_create_buffer[DType.uint64](n)
    var d_status = ctx.enqueue_create_buffer[DType.int32](2)
    enqueue_fill(ctx, d_status, Int32(0))
    ctx.enqueue_copy(dst_buf=d_table, src_ptr=_U64(unsafe_from_address=table))
    ctx.enqueue_copy(dst_buf=d_codes, src_ptr=_I32(unsafe_from_address=codes))
    ctx.enqueue_function[_place_w64_kernel](
        d_table.unsafe_ptr(), Int64(n_table), d_codes.unsafe_ptr(), Int64(n), d_dst.unsafe_ptr(), d_status.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=ROWS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=_U64(unsafe_from_address=dst), src_buf=d_dst)
    var bad = _word(ctx, d_status, 0)  # (the one wait, as `device_place_i32`'s)
    _ = d_table^
    _ = d_codes^
    _ = d_dst^
    _ = d_status^
    if bad != 0:
        raise Error(String(MSEL_ROWS_CODE_WORDS))


# ------------------------------------------------------------ MH_PAIR_ROWS


def _class_count_kernel(codes: _U32, n: Int64, k: Int64, counts: _I32, held: _U32):
    """counts[c] += the rows of class c; counts[k] += the rows of none (a negative code is a large word); held[i] = i, the
    row numbers the sort carries."""
    var i = _tid()
    var step = _stride()
    while i < Int(n):
        var c = Int(codes.unsafe_load(i))
        if c >= Int(k):
            c = Int(k)
        _ = Atomic[Int32].fetch_add(counts.unsafe_offset(c), Int32(1))
        held.unsafe_store(i, UInt32(i))
        i += step


def _pair_kernel(classes: _U32, held: _U32, first: _I32, starts: _I64, n: Int64, k: Int64, rows: _I32, upper: _I32,
                 marked: Int32):
    """One thread per listed row and other class: the row's place among the pair's is its place in its own class's list
    and the count of the other's rows before it, found by halving. `held`: the rows by class, ascending in each;
    `classes`: each one's class."""
    var t = _tid()
    var step = _stride()
    var others = Int(k) - 1
    while t < Int(n) * others:
        var e = t // others
        var other = t - e * others
        var row = held.unsafe_load(e)
        var c = Int(classes.unsafe_load(e))
        if other >= c:
            other += 1
        var low = Int(first.unsafe_load(other))
        var high = Int(first.unsafe_load(other + 1))
        var begin = low
        while low < high:
            var middle = (low + high) // 2
            if held.unsafe_load(middle) < row:
                low = middle + 1
            else:
                high = middle
        var p = msel_pair_index(min(c, other), max(c, other), Int(k))
        var to = Int(starts.unsafe_load(p)) + (e - Int(first.unsafe_load(c))) + (low - begin)
        rows.unsafe_store(to, Int32(Int(row)))
        if marked != Int32(0):
            upper.unsafe_store(to, Int32(1) if c > other else Int32(0))
        t += step


def device_pair_rows(ctx: DeviceContext, codes: Int, rows: Int, starts: Int, upper: Int, n: Int, k: Int) raises:
    """`msel_pair_rows_host_run` on the device: the codes go up once, the classes are counted in one launch, the rows
    ordered by class in one stable sort of the codes (core/stable_radix_sort.mojo: ten launches up to 65536 classes),
    every pair merged in one launch, and the lists come down once: as many launches for three classes as for a hundred."""
    msel_pair_rows_check(codes, rows, starts, n, k)
    var first = List[Int](length=k + 1, fill=0)
    if n == 0:
        msel_pair_starts(first, k, starts)
        return
    var pairs = k * (k - 1) // 2
    var total = n * (k - 1)
    var d_codes = ctx.enqueue_create_buffer[DType.uint32](n)
    var d_held = ctx.enqueue_create_buffer[DType.uint32](n)
    var d_counts = ctx.enqueue_create_buffer[DType.int32](k + 1)
    enqueue_fill(ctx, d_counts, Int32(0))
    ctx.enqueue_copy(dst_buf=d_codes, src_ptr=_U32(unsafe_from_address=codes))
    ctx.enqueue_function[_class_count_kernel](
        d_codes.unsafe_ptr(), Int64(n), Int64(k), d_counts.unsafe_ptr(), d_held.unsafe_ptr(), grid_dim=_grid(n),
        block_dim=ROWS_TPB,
    )
    var h_counts = ctx.enqueue_create_host_buffer[DType.int32](k + 1)
    ctx.enqueue_copy(dst_ptr=h_counts.unsafe_ptr(), src_buf=d_counts)
    ctx.synchronize()
    if h_counts.unsafe_ptr()[unsafe_offset=k] != Int32(0):
        raise Error(String(MSEL_ROWS_CODE_WORDS))
    for c in range(k):  # small-loop(the classes)
        first[c + 1] = first[c] + Int(h_counts.unsafe_ptr()[unsafe_offset=c])
    msel_pair_starts(first, k, starts)
    var h_first = ctx.enqueue_create_host_buffer[DType.int32](k + 1)
    for c in range(k + 1):  # small-loop(the classes)
        h_first.unsafe_ptr()[unsafe_offset=c] = Int32(first[c])
    var d_first = ctx.enqueue_create_buffer[DType.int32](k + 1)
    var d_starts = ctx.enqueue_create_buffer[DType.int64](pairs + 1)
    ctx.enqueue_copy(dst_buf=d_first, src_ptr=h_first.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_starts, src_ptr=_I64(unsafe_from_address=starts))
    # the rows by class, ascending in each: the codes sorted, their row numbers carried
    var d_codes_b = ctx.enqueue_create_buffer[DType.uint32](n)
    var d_held_b = ctx.enqueue_create_buffer[DType.uint32](n)
    var d_tiles = ctx.enqueue_create_buffer[DType.int32](stable_radix_counts_len(n))
    var d_sums = ctx.enqueue_create_buffer[DType.int32](stable_radix_bsum_len(n))
    stable_radix_sort_pairs_u32(ctx, n, key_bits_for(k - 1), d_codes, d_held, d_codes_b, d_held_b, d_tiles, d_sums)
    var d_rows = ctx.enqueue_create_buffer[DType.int32](total)
    var d_upper = ctx.enqueue_create_buffer[DType.int32](total if upper != 0 else 1)
    ctx.enqueue_function[_pair_kernel](
        d_codes.unsafe_ptr(), d_held.unsafe_ptr(), d_first.unsafe_ptr(), d_starts.unsafe_ptr(), Int64(n), Int64(k),
        d_rows.unsafe_ptr(), d_upper.unsafe_ptr(), Int32(1 if upper != 0 else 0), grid_dim=_grid(total), block_dim=ROWS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=_I32(unsafe_from_address=rows), src_buf=d_rows)
    if upper != 0:
        ctx.enqueue_copy(dst_ptr=_I32(unsafe_from_address=upper), src_buf=d_upper)
    ctx.synchronize()
    _ = h_counts^
    _ = h_first^
    _ = d_codes^
    _ = d_counts^
    _ = d_first^
    _ = d_starts^
    _ = d_codes_b^
    _ = d_held_b^
    _ = d_tiles^
    _ = d_sums^
    _ = d_held^
    _ = d_rows^
    _ = d_upper^


# ------------------------------------------------------------ MH_ROWS_EQUAL


def _rows_equal_kernel(a: _I32, b: _I32, index: _I32, n: Int64, t: Int64, n_b: Int64, indexed: Int32, numbers: Int32,
                       dst: _I32, total: _I32):
    """total[0] += the rows alike, total[1] = 1 for a row number outside `b`."""
    var i = _tid()
    var step = _stride()
    var count = Int32(0)
    while i < Int(n):
        var row = i
        if indexed != Int32(0):
            row = Int(index.unsafe_load(i))
        var alike = row >= 0 and row < Int(n_b)
        if not alike:
            total.unsafe_store(1, Int32(1))
        else:
            for o in range(Int(t)):
                if not msel_words_equal(a.unsafe_load(i * Int(t) + o), b.unsafe_load(row * Int(t) + o), numbers != Int32(0)):
                    alike = False
                    break
        dst.unsafe_store(i, Int32(1) if alike else Int32(0))
        count += Int32(1) if alike else Int32(0)
        i += step
    if count != Int32(0):
        _ = Atomic[Int32].fetch_add(total, count)


def device_rows_equal(ctx: DeviceContext, a: Int, b: Int, index: Int, dst: Int, n: Int, t: Int, n_b: Int,
                      numbers: Bool) raises -> Int:
    """`msel_rows_equal_host_run` on the device: both blocks go up once, the count (and the marks when asked) down."""
    msel_rows_equal_check(a, b, index, n, t, n_b)
    if n == 0:
        return 0
    var d_a = ctx.enqueue_create_buffer[DType.int32](n * t)
    var d_b = ctx.enqueue_create_buffer[DType.int32](max(n_b * t, 1))
    var d_index = ctx.enqueue_create_buffer[DType.int32](n if index != 0 else 1)
    var d_dst = ctx.enqueue_create_buffer[DType.int32](n)
    var d_total = ctx.enqueue_create_buffer[DType.int32](2)
    enqueue_fill(ctx, d_total, Int32(0))
    ctx.enqueue_copy(dst_buf=d_a, src_ptr=_I32(unsafe_from_address=a))
    if n_b > 0:
        ctx.enqueue_copy(dst_buf=d_b, src_ptr=_I32(unsafe_from_address=b))
    if index != 0:
        ctx.enqueue_copy(dst_buf=d_index, src_ptr=_I32(unsafe_from_address=index))
    ctx.enqueue_function[_rows_equal_kernel](
        d_a.unsafe_ptr(), d_b.unsafe_ptr(), d_index.unsafe_ptr(), Int64(n), Int64(t), Int64(n_b),
        Int32(1 if index != 0 else 0), Int32(1 if numbers else 0), d_dst.unsafe_ptr(), d_total.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=ROWS_TPB,
    )
    var h = ctx.enqueue_create_host_buffer[DType.int32](2)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=d_total)
    if dst != 0:
        ctx.enqueue_copy(dst_ptr=_I32(unsafe_from_address=dst), src_buf=d_dst)
    ctx.synchronize()
    var count = Int(h.unsafe_ptr()[unsafe_offset=0])
    var bad = h.unsafe_ptr()[unsafe_offset=1] != Int32(0)
    _ = h^
    _ = d_a^
    _ = d_b^
    _ = d_index^
    _ = d_dst^
    _ = d_total^
    if bad:
        raise Error(String(MSEL_ROWS_DIMS_WORDS))
    return count


# ------------------------------------------------------------ MH_CLASS_COUNTS_I32


def _class_counts_kernel(codes: _I32, index: _I32, n_codes: Int64, n: Int64, k: Int64, indexed: Int32, counts: _I32):
    """counts[c] += the rows of class c, counts[k] of none, counts[k + 1] the row numbers outside `codes`."""
    var i = _tid()
    var step = _stride()
    while i < Int(n):
        var row = i
        if indexed != Int32(0):
            row = Int(index.unsafe_load(i))
        var c = Int(k) + 1
        if row >= 0 and row < Int(n_codes):
            c = Int(codes.unsafe_load(row))
            if c < 0 or c >= Int(k):
                c = Int(k)
        _ = Atomic[Int32].fetch_add(counts.unsafe_offset(c), Int32(1))
        i += step


def device_class_counts(ctx: DeviceContext, codes: Int, index: Int, counts: Int, n_codes: Int, n: Int,
                        k: Int) raises -> Int:
    """`msel_class_counts_host_run` on the device: the codes (and the row numbers) go up once, one launch, the counts
    down."""
    msel_class_counts_check(codes, counts, n_codes, n, k, index)
    var into = _I32(unsafe_from_address=counts)
    if n == 0:
        for c in range(k):  # small-loop(the classes)
            into.unsafe_store(c, Int32(0))
        return 0
    var d_codes = ctx.enqueue_create_buffer[DType.int32](max(n_codes, 1))
    var d_index = ctx.enqueue_create_buffer[DType.int32](n if index != 0 else 1)
    var d_counts = ctx.enqueue_create_buffer[DType.int32](k + 2)
    enqueue_fill(ctx, d_counts, Int32(0))
    if n_codes > 0:
        ctx.enqueue_copy(dst_buf=d_codes, src_ptr=_I32(unsafe_from_address=codes))
    if index != 0:
        ctx.enqueue_copy(dst_buf=d_index, src_ptr=_I32(unsafe_from_address=index))
    ctx.enqueue_function[_class_counts_kernel](
        d_codes.unsafe_ptr(), d_index.unsafe_ptr(), Int64(n_codes), Int64(n), Int64(k),
        Int32(1 if index != 0 else 0), d_counts.unsafe_ptr(), grid_dim=_grid(n), block_dim=ROWS_TPB,
    )
    var h = ctx.enqueue_create_host_buffer[DType.int32](k + 2)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=d_counts)
    ctx.synchronize()
    var none = Int(h.unsafe_ptr()[unsafe_offset=k])
    var bad = h.unsafe_ptr()[unsafe_offset=k + 1] != Int32(0)
    if not bad:
        for c in range(k):  # small-loop(the classes)
            into.unsafe_store(c, h.unsafe_ptr()[unsafe_offset=c])
    _ = h^
    _ = d_codes^
    _ = d_index^
    _ = d_counts^
    if bad:
        raise Error(String(MSEL_ROWS_DIMS_WORDS))
    return none


# ------------------------------------------------------------ MH_TAKE_LENT


def device_take_lent(src: Int, index: Int, dst: Int, n: Int, words: Int, m: Int, stays: Bool) raises:
    """Rows index[0 .. m) of the `n` rows of `words` 4-byte words lent at device `src`, on the session's queue (where a
    lent array was written: core/device_lent.mojo), copied as they are into the answer at `dst`, device memory that stays,
    or the host's: the row numbers up, one launch, one wait. A row number outside the array is refused."""
    if src == 0 or index == 0 or dst == 0 or n < 1 or words < 1 or m < 1:
        raise Error(String(MSEL_ROWS_DIMS_WORDS))
    var ctx = sequence_ctx()
    var d_src = device_view[DType.uint32](ctx, src, n * words)
    var d_index = lent_words[DType.int64](ctx, index, m, False)
    var d_dst = answer_words[DType.uint32](ctx, dst, m * words, stays)
    var d_status = ctx.enqueue_create_buffer[DType.int32](2)
    enqueue_fill(ctx, d_status, Int32(0))
    ctx.enqueue_function[_take_words_kernel](
        d_src.unsafe_ptr(), Int64(n), Int64(words), d_index.unsafe_ptr(), Int64(m), d_dst.unsafe_ptr(),
        d_status.unsafe_ptr(), grid_dim=_grid(m * words), block_dim=ROWS_TPB,
    )
    if not stays:
        ctx.enqueue_copy(dst_ptr=_U32(unsafe_from_address=dst), src_buf=d_dst)
    var bad = _word(ctx, d_status, 0) != 0  # (the queue's one wait)
    _ = d_src^  # views and buffers, read by the launch above
    _ = d_index^
    _ = d_dst^
    _ = d_status^
    if bad:
        raise Error(String(MSEL_ROWS_DIMS_WORDS))
