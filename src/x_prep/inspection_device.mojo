# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KERNELS OF permutation_importance AND partial_dependence (lane w830, 2026-12-24): the store operations
XP_DEV_SHUFFLES, XP_DEV_REPLACED, XP_DEV_SORTED, XP_DEV_READ_PART, XP_DEV_AVERAGES and XP_DEV_TREE_WALK
(core/transport_abi.mojo), run on the hand-off store's context (x_prep/store_slot.mojo) for
model_selection/inspection_run.mojo.

ONE BODY EACH, shared with the host column (a column's sorted and distinct values are integer work on ordering keys:
the host column sorts the same values with the same zero and the same missing value):
  the shuffled row numbers   randstreams/stream.mojo `rs_permutation_chain`, one thread an element
  the copies of X            core/replaced_blocks.mojo `replaced_word`, one thread a word
  the averages               core/row_averages.mojo `average_part` / `average_whole`, one thread a run, then a cell
  the trees' walk            core/tree_walk_average.mojo `walk_tree` / `walk_total`, one thread a (point, tree), then a
                             cell; the threads' stacks are device memory sized by the deepest tree

X and its copies stay on the device, and an estimator's answer that its member leaves there: only the column numbers, the
replacement words, any other answer and the averages cross the bus. Every function waits before it returns.
"""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_fold import _boundary_kernel
from core.device_lent import device_view
from core.xp_dev_inspection import AVERAGES_F32_THERE, AVERAGES_F64_THERE
from core.device_scan import SCAN_TPB
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len, frs_exclusive_scan, frs_scan_blocks
from core.segmented_sort import float_to_sortable, sortable_to_float
from core.replaced_blocks import ReplacedI32P, ReplacedU32P, replaced_word
from core.row_averages import AverageD64P, AverageF32P, average_part, average_runs, average_whole
from core.tree_walk_average import WalkD64P, WalkF32P, WalkI32P, WalkU8P, walk_total, walk_tree
from randstreams.stream import rs_permutation_chain, rs_permutation_half
from x_prep.pass_grid import PASS_TPB as _TPB, pass_grid as _grid
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE

#: the bytes of one launch's stacks and per-tree words (a memory rule: 64 MB)
comptime _WALK_BYTES = 1 << 26


from core.launch_words import launch_tid as _first


@always_inline
def _step() -> Int:
    return Int(grid_dim.x) * Int(block_dim.x)


# ---------------------------------------------------------------- the shuffled row numbers


def _shuffles_kernel(dst: ReplacedI32P, m: Int64, repeats: Int64, h: Int32, seed: Int64, stream: Int64):
    var total = Int(m) * Int(repeats)
    var t = _first()
    while t < total:
        var r = t // Int(m)
        var j = t - r * Int(m)
        dst.unsafe_store(t, Int32(Int(rs_permutation_chain(seed.cast[DType.uint64](), stream.cast[DType.uint64](),
                                                           m.cast[DType.uint64](), Int(h), r, UInt64(j)))))
        t += _step()


def shuffles_device(slot: Int, m: Int, repeats: Int, seed: Int, stream: Int) raises:
    """Slot `slot`, repeats x m int32 words: repeat r's row numbers, each repeat shuffling the one before it."""
    if m < 1 or repeats < 1 or m > 2147483647:
        raise Error("ValueError: permutation_importance: the rows of X are 1 to 2**31 - 1")
    var ctx = x_prep_ctx()
    var held = X_PREP_STORE.get_or_create_ptr()[]._held(slot, m * repeats)
    ctx.enqueue_function[_shuffles_kernel](
        held.unsafe_ptr().unsafe_bitcast[Int32](), Int64(m), Int64(repeats), Int32(rs_permutation_half(UInt64(m))),
        Int64(seed), Int64(stream), grid_dim=_grid(m * repeats), block_dim=_TPB)
    ctx.synchronize()
    _ = held^  # the launch above wrote it


# ---------------------------------------------------------------- the copies of X


def _taken_kernel(src: ReplacedU32P, table: ReplacedI32P, asked: ReplacedU32P, count: Int64, m: Int64, d: Int64, k: Int64,
                  dst: ReplacedU32P):
    """`replaced_word` by X's own rows; `asked`: the count x k columns, then as many words."""
    var t = _first()
    while t < Int(count) * Int(m) * Int(d):
        dst.unsafe_store(t, replaced_word[True](src, table, asked.unsafe_bitcast[Int32](), asked.unsafe_offset(Int(count) * Int(k)), Int(m),
                                                Int(d), Int(k), t))
        t += _step()


def _set_kernel(src: ReplacedU32P, asked: ReplacedU32P, count: Int64, m: Int64, d: Int64, k: Int64, dst: ReplacedU32P):
    """`replaced_word` by values; `asked` as `_taken_kernel`'s (the table of rows is not read)."""
    var t = _first()
    while t < Int(count) * Int(m) * Int(d):
        dst.unsafe_store(t, replaced_word[False](src, asked.unsafe_bitcast[Int32](), asked.unsafe_bitcast[Int32](),
                                                 asked.unsafe_offset(Int(count) * Int(k)), Int(m), Int(d), Int(k), t))
        t += _step()


def replaced_device(cols: Int, words: Int, src: Int, m: Int, d: Int, dst: Int, k: Int, count: Int, table: Int) raises:
    """`count` blocks of slot `src` (m x d) with their `k` columns replaced (count x k int32 columns and 32-bit words at
    the host addresses `cols` / `words`) into slot `dst`; `table` the slot of the shuffled row numbers the words name a
    repeat of, -1: the words are the values."""
    var total = count * m * d
    if total < 1 or k < 1 or cols == 0 or words == 0 or src == dst:
        raise Error("x_prep: the copies of X need rows, columns and two slots")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var x = store[]._held(src, m * d)
    var to = store[]._held(dst, total)
    var asked = ctx.enqueue_create_buffer[DType.uint32](2 * count * k)
    ctx.enqueue_copy(dst_buf=asked.create_sub_buffer[DType.uint32](0, count * k),
                     src_ptr=ReplacedU32P(unsafe_from_address=cols))
    ctx.enqueue_copy(dst_buf=asked.create_sub_buffer[DType.uint32](count * k, count * k),
                     src_ptr=ReplacedU32P(unsafe_from_address=words))
    # each branch waits: the estimator reads the copies on another context (core/fold_x_device.mojo)
    if table >= 0:
        var rows = store[]._held(table, m)
        ctx.enqueue_function[_taken_kernel](
            x.unsafe_ptr().unsafe_bitcast[UInt32](), rows.unsafe_ptr().unsafe_bitcast[Int32](), asked.unsafe_ptr(), Int64(count),
            Int64(m), Int64(d), Int64(k), to.unsafe_ptr().unsafe_bitcast[UInt32](), grid_dim=_grid(total), block_dim=_TPB)
        ctx.synchronize()
        _ = rows^
    else:
        ctx.enqueue_function[_set_kernel](
            x.unsafe_ptr().unsafe_bitcast[UInt32](), asked.unsafe_ptr(), Int64(count), Int64(m), Int64(d), Int64(k),
            to.unsafe_ptr().unsafe_bitcast[UInt32](), grid_dim=_grid(total), block_dim=_TPB)
        ctx.synchronize()
    _ = x^  # the launch above read and wrote these
    _ = to^
    _ = asked^


# ---------------------------------------------------------------- one column in ascending order


#: the one word of a missing value, and its ordering key (core/segmented_sort.mojo `float_to_sortable`): after every number's
comptime _MISSING = UInt32(0x7FC00000)
comptime _MISSING_KEY = UInt32(0xFFC00000)


def _column_keys_kernel(x: ReplacedU32P, n: Int32, d: Int64, col: Int64, keys: ReplacedU32P, vals: ReplacedU32P):
    """The ordering key of X's column `col` (core/segmented_sort.mojo `float_to_sortable`: a NaN after every number),
    both zeros one key, every missing value one key."""
    var i = _first()
    while i < Int(n):
        var bits = x.unsafe_load(i * Int(d) + Int(col))
        if bits == UInt32(0x80000000):
            bits = UInt32(0)
        if (bits & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
            bits = _MISSING
        keys.unsafe_store(i, float_to_sortable(bits))
        vals.unsafe_store(i, UInt32(i))
        i += _step()


def _column_values_kernel(keys: ReplacedU32P, flag: ReplacedI32P, place: ReplacedI32P, n: Int32, dst: ReplacedU32P,
                          info: ReplacedI32P):
    """The sorted values at dst[0, n), the distinct ones (flag 1, at their place) from dst[n]; info[0] how many are
    distinct, by the last thread; info[1] how many are numbers: where the missing values begin, by the thread there, or n."""
    var i = _first()
    while i < Int(n):
        var key = keys.unsafe_load(i)
        var value = sortable_to_float(key)
        dst.unsafe_store(i, value)
        if flag.unsafe_load(i) != Int32(0):
            dst.unsafe_store(Int(n) + Int(place.unsafe_load(i)), value)
            if key == _MISSING_KEY:
                info.unsafe_store(1, Int32(i))
        if i == Int(n) - 1:
            info.unsafe_store(0, place.unsafe_load(i) + flag.unsafe_load(i))
            if key != _MISSING_KEY:
                info.unsafe_store(1, n)
        i += _step()


def sorted_column_device(src: Int, n: Int, d: Int, col: Int, info: Int) raises -> Int:
    """A new slot of 2 n float32 words from column `col` of slot `src` (n x d): its values ascending, missing ones last,
    then its distinct values ascending (a missing value counted once); info[0] how many are distinct, info[1] how many
    are numbers. The sort, the boundary marks and the scan are core/device_fold.mojo `device_sorted_unique_i32`'s. One
    wait: the two counts are made on the device too."""
    if n < 1 or n > 2147483647 or col < 0 or col >= d or info == 0:
        raise Error("x_prep: a sorted column needs rows and a column of X")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var x = store[]._held(src, n * d)
    var keys = ctx.enqueue_create_buffer[DType.uint32](n)
    var vals = ctx.enqueue_create_buffer[DType.uint32](n)
    var spare_keys = ctx.enqueue_create_buffer[DType.uint32](n)
    var spare_vals = ctx.enqueue_create_buffer[DType.uint32](n)
    var counts = ctx.enqueue_create_buffer[DType.int32](frs_counts_len(n))
    var flag = ctx.enqueue_create_buffer[DType.int32](n)
    var scan = ctx.enqueue_create_buffer[DType.int32](n)
    var sums = ctx.enqueue_create_buffer[DType.int32](frs_scan_blocks(n))
    var found = ctx.enqueue_create_buffer[DType.int32](2)
    ctx.enqueue_function[_column_keys_kernel](
        x.unsafe_ptr().unsafe_bitcast[UInt32](), Int32(n), Int64(d), Int64(col), keys.unsafe_ptr(), vals.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=_TPB)
    fast_radix_sort_pairs_u32(ctx, n, keys, vals, spare_keys, spare_vals, counts)
    ctx.enqueue_function[_boundary_kernel](
        keys.unsafe_ptr(), Int32(n), flag.unsafe_ptr(), scan.unsafe_ptr(),
        grid_dim=((n + SCAN_TPB - 1) // SCAN_TPB, 1, 1), block_dim=(SCAN_TPB, 1, 1))
    frs_exclusive_scan(ctx, scan, n, sums)
    var made = store[].create(ctx, 2 * n)
    var to = store[]._held(made, 2 * n)
    ctx.enqueue_function[_column_values_kernel](
        keys.unsafe_ptr(), flag.unsafe_ptr(), scan.unsafe_ptr(), Int32(n), to.unsafe_ptr().unsafe_bitcast[UInt32](),
        found.unsafe_ptr(), grid_dim=_grid(n), block_dim=_TPB)
    ctx.enqueue_copy(dst_ptr=ReplacedI32P(unsafe_from_address=info), src_buf=found)
    ctx.synchronize()
    _ = x^  # the launches above read and wrote these
    _ = keys^
    _ = vals^
    _ = spare_keys^
    _ = spare_vals^
    _ = counts^
    _ = flag^
    _ = scan^
    _ = sums^
    _ = found^
    _ = to^
    return made


def read_part_device(slot: Int, first: Int, words: Int, other: Int, dst: Int) raises:
    """Words [first, first + words) of slot `slot` into host memory and, with `other` >= 0, words [other, other + words)
    behind them: one wait."""
    if first < 0 or words < 1 or dst == 0:
        raise Error("x_prep: invalid read range")
    var ctx = x_prep_ctx()
    var held = X_PREP_STORE.get_or_create_ptr()[]._held(slot, max(first, other) + words)
    ctx.enqueue_copy(dst_ptr=AverageF32P(unsafe_from_address=dst),
                     src_buf=held.create_sub_buffer[DType.float32](first, words))
    if other >= 0:
        ctx.enqueue_copy(dst_ptr=AverageF32P(unsafe_from_address=dst + 4 * words),
                         src_buf=held.create_sub_buffer[DType.float32](other, words))
    ctx.synchronize()
    _ = held^


# ---------------------------------------------------------------- the averages


def _part_kernel[WEIGHTED: Bool, V: DType](values: MutPointer[Scalar[V], MutAnyOrigin], weights: AverageF32P, n: Int64, cols: Int64,
                                           take: Int64, outs: Int64, runs: Int64, units: Int64, dst: AverageD64P):
    var u = _first()
    while u < Int(units):
        average_part[WEIGHTED, V](values, weights, Int(n), Int(cols), Int(take), Int(outs), Int(runs), dst, u)
        u += _step()


def _parts_launch[V: DType](ctx: DeviceContext, mut values: DeviceBuffer[V], mut weights: DeviceBuffer[DType.float32], weighted: Bool, n: Int,
                            cols: Int, take: Int, outs: Int, runs: Int, units: Int, mut parts: DeviceBuffer[DType.uint64]) raises:
    """The first pass over an answer of V; the caller holds the buffers to its wait."""
    if weighted:
        ctx.enqueue_function[_part_kernel[True, V]](
            values.unsafe_ptr(), weights.unsafe_ptr(), Int64(n), Int64(cols), Int64(take), Int64(outs), Int64(runs), Int64(units),
            parts.unsafe_ptr(), grid_dim=_grid(units), block_dim=_TPB)
    else:
        ctx.enqueue_function[_part_kernel[False, V]](
            values.unsafe_ptr(), weights.unsafe_ptr(), Int64(n), Int64(cols), Int64(take), Int64(outs), Int64(runs), Int64(units),
            parts.unsafe_ptr(), grid_dim=_grid(units), block_dim=_TPB)


def _whole_kernel(parts: AverageD64P, runs: Int64, cells: Int64, dst: AverageD64P):
    var cell = _first()
    while cell < Int(cells):
        average_whole(parts, Int(runs), Int(cells), dst, cell)
        cell += _step()


def averages_device(values: Int, weights: Int, dst: Int, n: Int, cols: Int, take: Int, outs: Int, count: Int, form: Int) raises:
    """core/row_averages.mojo `row_averages_host` on the device: the weights and the averages at host addresses; `values`, an
    estimator's answer, at a device address where its member left it there, else the host words it wrote (`form`:
    core/xp_dev_inspection.mojo AVERAGES_*)."""
    if n < 1 or cols < 1 or outs < 1 or count < 1 or take < 0 or take + outs > cols or values == 0 or dst == 0:
        raise Error("x_prep: an average needs rows and the columns it reads")
    var ctx = x_prep_ctx()
    var runs = average_runs(n)
    var cells = count * outs
    var held = List[DeviceBuffer[DType.uint64]]()  # the float64 answer, to the wait
    var w = ctx.enqueue_create_buffer[DType.float32](n if weights != 0 else 1)
    if weights != 0:
        ctx.enqueue_copy(dst_buf=w, src_ptr=AverageF32P(unsafe_from_address=weights))
    var parts = ctx.enqueue_create_buffer[DType.uint64](2 * cells * runs)
    var whole = ctx.enqueue_create_buffer[DType.uint64](cells + 1)
    if form == AVERAGES_F32_THERE:
        var v = device_view[DType.float32](ctx, values, count * n * cols)  # (the caller's words, which it keeps past this call)
        _parts_launch(ctx, v, w, weights != 0, n, cols, take, outs, runs, cells * runs, parts)
        _ = v^
    else:
        if form == AVERAGES_F64_THERE:
            held.append(device_view[DType.uint64](ctx, values, count * n * cols))
        else:
            held.append(ctx.enqueue_create_buffer[DType.uint64](count * n * cols))
            ctx.enqueue_copy(dst_buf=held[0], src_ptr=AverageD64P(unsafe_from_address=values))
        _parts_launch(ctx, held[0], w, weights != 0, n, cols, take, outs, runs, cells * runs, parts)
    ctx.enqueue_function[_whole_kernel](parts.unsafe_ptr(), Int64(runs), Int64(cells), whole.unsafe_ptr(),
                                        grid_dim=_grid(cells), block_dim=_TPB)
    ctx.enqueue_copy(dst_ptr=AverageD64P(unsafe_from_address=dst), src_buf=whole)
    ctx.synchronize()
    _ = len(held)  # the launches above read and wrote these
    _ = w^
    _ = parts^
    _ = whole^


# ---------------------------------------------------------------- the trees' walk


def _walk_kernel(offsets: WalkI32P, column: WalkI32P, threshold: WalkF32P, left: WalkI32P, share: WalkD64P,
                 mean: WalkD64P, below: WalkU8P, features: WalkI32P, grid: WalkF32P, trees: Int64, width: Int64,
                 nf: Int64, nodes: WalkI32P, parts: WalkD64P, cap: Int64, units: Int64, dst: WalkD64P):
    var u = _first()
    while u < Int(units):
        walk_tree(offsets, column, threshold, left, share, mean, below, features, grid, Int(trees), Int(width), Int(nf),
                  nodes, parts, Int(cap), u, dst, u)
        u += _step()


def _total_kernel(parts: WalkD64P, trees: Int64, width: Int64, divisor: UInt64, cells: Int64, dst: WalkD64P):
    var cell = _first()
    while cell < Int(cells):
        walk_total(parts, Int(trees), Int(width), divisor, dst, cell)
        cell += _step()


def tree_walk_device(a: List[Int], trees: Int, nodes: Int, width: Int, nf: Int, points: Int, cap: Int,
                     divisor: UInt64) raises:
    """core/tree_walk_average.mojo `tree_walk_host` on the device; a[9] the host address of the points x width words.
    The grid points go in batches whose stacks and per-tree words fit _WALK_BYTES."""
    if trees < 1 or nodes < 1 or width < 1 or nf < 1 or points < 1 or cap < 2:
        raise Error("x_prep: the trees' walk needs trees, features and grid points")
    var ctx = x_prep_ctx()
    var offsets = ctx.enqueue_create_buffer[DType.int32](trees + 1)
    ctx.enqueue_copy(dst_buf=offsets, src_ptr=WalkI32P(unsafe_from_address=a[0]))
    var column = ctx.enqueue_create_buffer[DType.int32](nodes)
    ctx.enqueue_copy(dst_buf=column, src_ptr=WalkI32P(unsafe_from_address=a[1]))
    var threshold = ctx.enqueue_create_buffer[DType.float32](nodes)
    ctx.enqueue_copy(dst_buf=threshold, src_ptr=WalkF32P(unsafe_from_address=a[2]))
    var left = ctx.enqueue_create_buffer[DType.int32](nodes)
    ctx.enqueue_copy(dst_buf=left, src_ptr=WalkI32P(unsafe_from_address=a[3]))
    var share = ctx.enqueue_create_buffer[DType.uint64](nodes)
    ctx.enqueue_copy(dst_buf=share, src_ptr=WalkD64P(unsafe_from_address=a[4]))
    var mean = ctx.enqueue_create_buffer[DType.uint64](nodes * width)
    ctx.enqueue_copy(dst_buf=mean, src_ptr=WalkD64P(unsafe_from_address=a[5]))
    var below = ctx.enqueue_create_buffer[DType.uint8](nodes)
    ctx.enqueue_copy(dst_buf=below, src_ptr=WalkU8P(unsafe_from_address=a[6]))
    var features = ctx.enqueue_create_buffer[DType.int32](nf)
    ctx.enqueue_copy(dst_buf=features, src_ptr=WalkI32P(unsafe_from_address=a[7]))
    var per = max(1, min(points, _WALK_BYTES // max(trees * (cap * 12 + width * 8), 1)))
    var units = per * trees
    var held = ctx.enqueue_create_buffer[DType.int32](units * cap)
    var parts = ctx.enqueue_create_buffer[DType.uint64](units * cap)
    var sums = ctx.enqueue_create_buffer[DType.uint64](units * width)
    var whole = ctx.enqueue_create_buffer[DType.uint64](per * width)
    var grid = ctx.enqueue_create_buffer[DType.float32](per * nf)
    var first = 0
    while first < points:  # driver-loop: over the batches of grid points
        var count = min(per, points - first)
        ctx.enqueue_copy(dst_buf=grid.create_sub_buffer[DType.float32](0, count * nf),
                         src_ptr=WalkF32P(unsafe_from_address=a[8] + first * nf * 4))
        ctx.enqueue_function[_walk_kernel](
            offsets.unsafe_ptr(), column.unsafe_ptr(), threshold.unsafe_ptr(), left.unsafe_ptr(), share.unsafe_ptr(),
            mean.unsafe_ptr(), below.unsafe_ptr(), features.unsafe_ptr(), grid.unsafe_ptr(), Int64(trees),
            Int64(width), Int64(nf), held.unsafe_ptr(), parts.unsafe_ptr(), Int64(cap), Int64(count * trees),
            sums.unsafe_ptr(), grid_dim=_grid(count * trees), block_dim=_TPB)
        ctx.enqueue_function[_total_kernel](
            sums.unsafe_ptr(), Int64(trees), Int64(width), divisor, Int64(count * width), whole.unsafe_ptr(),
            grid_dim=_grid(count * width), block_dim=_TPB)
        ctx.enqueue_copy(dst_ptr=WalkD64P(unsafe_from_address=a[9] + first * width * 8),
                         src_buf=whole.create_sub_buffer[DType.uint64](0, count * width))
        first += count
    ctx.synchronize()
    _ = offsets^  # the launches above read and wrote these
    _ = column^
    _ = threshold^
    _ = left^
    _ = share^
    _ = mean^
    _ = below^
    _ = features^
    _ = held^
    _ = parts^
    _ = sums^
    _ = whole^
    _ = grid^
