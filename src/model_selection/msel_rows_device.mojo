# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROW STEPS OF THE META-ESTIMATORS on a GPU column (model_selection/msel_entry_table.mojo layout V5): the kernels of
MH_PLACE_I32, MH_ROWS_WHERE_I32, MH_SELF_ROUND and MH_F64_COLUMN. The host column is model_selection/msel_rows_host.mojo,
whose words `self_order_key` and `self_row_taken` judge a row here too: integer compares, the same picks on every column.

Every kernel is one pass over the rows. Counts add with Int32 atomics (exact in any order, below 2^31 rows); a row's words
are written by the one thread that reads it. The largest probabilities of a round are found without a sort: the cut is
the key, then the row, before which `k_best` rows stand, each found by halving (at most 64 and 32 counting launches).
No state.
"""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_zero import enqueue_fill
from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from model_selection.msel_rows_host import (
    SELF_KEY_LAST, SELF_SIGN, MSEL_ROWS_CODE_WORDS, self_order_key, self_key_word, self_row_taken,
    msel_rows_check, msel_self_round_check, msel_f64_column_check,
)

comptime _I32 = MutPointer[Int32, MutAnyOrigin]
comptime _U64 = MutPointer[UInt64, MutAnyOrigin]

comptime ROWS_TPB = 256
comptime ROWS_MAX_BLOCKS = 65535
#: How many bounds one thread folds.
comptime ROWS_FOLD = 256


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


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
    var v = Int(h.unsafe_ptr()[slot])
    _ = h^
    return v


# ------------------------------------------------------------ MH_PLACE_I32


def _place_kernel(table: _I32, n_table: Int64, codes: _I32, n: Int64, dst: _I32, status: _I32):
    var i = _tid()
    var step = _stride()
    while i < Int(n):
        var at = Int(codes.unsafe_load(i)) + 1
        if at < 0 or at >= Int(n_table):
            status.unsafe_store(0, Int32(1))
        else:
            dst.unsafe_store(i, table.unsafe_load(at))
        i += step


def device_place_i32(ctx: DeviceContext, table: Int, n_table: Int, codes: Int, n: Int, dst: Int) raises:
    """`msel_place_host_run` on the device: the codes and the table go up once, the places come down once."""
    msel_rows_check(n, table, codes, dst)
    if n == 0:
        return
    var d_table = ctx.enqueue_create_buffer[DType.int32](max(n_table, 1))
    var d_codes = ctx.enqueue_create_buffer[DType.int32](n)
    var d_dst = ctx.enqueue_create_buffer[DType.int32](n)
    var d_status = ctx.enqueue_create_buffer[DType.int32](2)
    enqueue_fill(ctx, d_status, Int32(0))
    ctx.enqueue_copy(dst_buf=d_table, src_ptr=_I32(unsafe_from_address=table))
    ctx.enqueue_copy(dst_buf=d_codes, src_ptr=_I32(unsafe_from_address=codes))
    ctx.enqueue_function[_place_kernel](
        d_table.unsafe_ptr(), Int64(n_table), d_codes.unsafe_ptr(), Int64(n), d_dst.unsafe_ptr(), d_status.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=ROWS_TPB,
    )
    var bad = _word(ctx, d_status, 0)
    if bad == 0:
        ctx.enqueue_copy(dst_ptr=_I32(unsafe_from_address=dst), src_buf=d_dst)
        ctx.synchronize()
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
    ctx.enqueue_copy(dst_buf=d_codes, src_ptr=_I32(unsafe_from_address=codes))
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


def _before_kernel(keys: _U64, m: Int64, cut: UInt64, upto: Int64, total: _I32):
    """total[0] += the rows before the cut."""
    var r = _tid()
    var step = _stride()
    var count = Int32(0)
    while r < Int(m):
        if self_row_taken(keys.unsafe_load(r), r, cut, Int(upto)):
            count += Int32(1)
        r += step
    if count != Int32(0):
        _ = Atomic[Int32].fetch_add(total, count)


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


def _before(ctx: DeviceContext, mut d_keys: DeviceBuffer[DType.uint64], mut d_total: DeviceBuffer[DType.int32], m: Int,
            cut: UInt64, upto: Int) raises -> Int:
    """How many of the `m` rows stand before the cut: one launch and one word down."""
    enqueue_fill(ctx, d_total, Int32(0))
    ctx.enqueue_function[_before_kernel](
        d_keys.unsafe_ptr(), Int64(m), cut, Int64(upto), d_total.unsafe_ptr(), grid_dim=_grid(m), block_dim=ROWS_TPB,
    )
    return _word(ctx, d_total, 0)


def device_self_round(ctx: DeviceContext, proba: Int, rows: Int, place: Int, marks: Int, iters: Int, m: Int, k: Int,
                      n: Int, best_only: Bool, threshold: UInt64, k_best: Int, turn: Int) raises -> Int:
    """`msel_self_round_host_run` on the device: the probabilities, the rows' numbers and the two n-word columns go up,
    the columns come down with the rows taken written."""
    msel_self_round_check(m, k, n, proba, rows, place, marks, iters)
    if m == 0:
        return 0
    var d_proba = ctx.enqueue_create_buffer[DType.uint64](m * k)
    var d_best = ctx.enqueue_create_buffer[DType.int32](m)
    var d_keys = ctx.enqueue_create_buffer[DType.uint64](m)
    var d_total = ctx.enqueue_create_buffer[DType.int32](2)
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
        var wanted = max(k_best, 1)
        var low = UInt64(0)
        var high = SELF_KEY_LAST
        while low < high:  # driver-loop: over the bits of a key (at most 64 halvings, one count each)
            var middle = low + (high - low) // 2
            if _before(ctx, d_keys, d_total, m, middle, m) >= wanted:
                high = middle
            else:
                low = middle + 1
        cut = low
        var first = 1
        var last = m
        while first < last:  # driver-loop: over the bits of a row number (at most 32 halvings, one count each)
            var middle = (first + last) // 2
            if _before(ctx, d_keys, d_total, m, cut, middle) >= wanted:
                last = middle
            else:
                first = middle + 1
        upto = first
    var d_rows = ctx.enqueue_create_buffer[DType.int32](m)
    var d_place = ctx.enqueue_create_buffer[DType.int32](k)
    var d_marks = ctx.enqueue_create_buffer[DType.int32](n)
    var d_iters = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_copy(dst_buf=d_rows, src_ptr=_I32(unsafe_from_address=rows))
    ctx.enqueue_copy(dst_buf=d_place, src_ptr=_I32(unsafe_from_address=place))
    ctx.enqueue_copy(dst_buf=d_marks, src_ptr=_I32(unsafe_from_address=marks))
    ctx.enqueue_copy(dst_buf=d_iters, src_ptr=_I32(unsafe_from_address=iters))
    enqueue_fill(ctx, d_total, Int32(0))
    ctx.enqueue_function[_mark_kernel](
        d_keys.unsafe_ptr(), d_best.unsafe_ptr(), d_rows.unsafe_ptr(), Int64(m), d_place.unsafe_ptr(), cut, Int64(upto),
        Int32(turn), Int64(n), d_marks.unsafe_ptr(), d_iters.unsafe_ptr(), d_total.unsafe_ptr(),
        grid_dim=_grid(m), block_dim=ROWS_TPB,
    )
    var taken = _word(ctx, d_total, 0)
    if taken > 0:
        ctx.enqueue_copy(dst_ptr=_I32(unsafe_from_address=marks), src_buf=d_marks)
        ctx.enqueue_copy(dst_ptr=_I32(unsafe_from_address=iters), src_buf=d_iters)
        ctx.synchronize()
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


def _column_kernel(src: _U64, n: Int64, width: Int64, col: Int64, flip: UInt64, dst_width: Int64, dst_col: Int64,
                   dst: _U64, keys: _U64):
    """The column's words at their places, and each one's order key."""
    var i = _tid()
    var step = _stride()
    while i < Int(n):
        var word = src.unsafe_load(i * Int(width) + Int(col)) ^ flip
        dst.unsafe_store(i * Int(dst_width) + Int(dst_col), word)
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


def device_f64_column(ctx: DeviceContext, src: Int, dst: Int, bounds: Int, n: Int, width: Int, col: Int, dst_width: Int,
                      dst_col: Int, negated: Bool) raises:
    """`msel_f64_column_host_run` on the device. `dst` goes up too when it holds other columns. The bounds are folded
    ROWS_FOLD at a time until one pair is left: a few launches, two words down."""
    msel_f64_column_check(n, width, col, dst_width, dst_col, src, dst)
    if n == 0:
        return
    var d_src = ctx.enqueue_create_buffer[DType.uint64](n * width)
    var d_dst = ctx.enqueue_create_buffer[DType.uint64](n * dst_width)
    var d_low = ctx.enqueue_create_buffer[DType.uint64](n)
    ctx.enqueue_copy(dst_buf=d_src, src_ptr=_U64(unsafe_from_address=src))
    if dst_width > 1:
        ctx.enqueue_copy(dst_buf=d_dst, src_ptr=_U64(unsafe_from_address=dst))
    ctx.enqueue_function[_column_kernel](
        d_src.unsafe_ptr(), Int64(n), Int64(width), Int64(col), SELF_SIGN if negated else UInt64(0), Int64(dst_width),
        Int64(dst_col), d_dst.unsafe_ptr(), d_low.unsafe_ptr(), grid_dim=_grid(n), block_dim=ROWS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=_U64(unsafe_from_address=dst), src_buf=d_dst)
    if bounds != 0:
        var d_high = ctx.enqueue_create_buffer[DType.uint64](n)
        ctx.enqueue_copy(dst_buf=d_high, src_buf=d_low)
        var left = n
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
            ctx.synchronize()  # (the level read is freed here, after its launch)
            _ = d_new_low^
            _ = d_new_high^
            left = next
            if left == 1:
                break
        var h = ctx.enqueue_create_host_buffer[DType.uint64](2)
        ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=d_low)
        ctx.enqueue_copy(dst_ptr=h.unsafe_ptr() + 1, src_buf=d_high)
        ctx.synchronize()
        var into = _U64(unsafe_from_address=bounds)
        into.unsafe_store(0, self_key_word(h.unsafe_ptr()[0]))
        into.unsafe_store(1, self_key_word(h.unsafe_ptr()[1]))
        _ = h^
        _ = d_high^
    ctx.synchronize()
    _ = d_src^
    _ = d_dst^
    _ = d_low^
