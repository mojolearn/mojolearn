# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENTRIES OF A COO MATRIX PUT IN ORDER, rows and then columns ascending, those of one place added in the order they are stored in.

ON A DEVICE two stable sorts (core/fast_radix_sort.mojo), by column and then by row, leave equal places in stored order; a scan numbers the
places that differ from the one before; then a thread a place adds its values. One word comes home: how many places there are. ON THE HOST
the structure is core/sparse_places.mojo's, which has the same two sorts and reads no value. Both make a place's number by `place_sum`, so the
words are the same. (`place_sum` is spectral/sparse_operand.mojo `sparse_summed_entry`'s fold of four lines, written here because its module
brings the eigenvalue solvers' own into this library.)

CARE: once a COO matrix; every launch has a thread an entry or a row. No state. Unsafe memory operations: none but the launches' pointers."""
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len, frs_exclusive_scan, frs_scan_blocks
from core.host_column import host_items
from core.launch_words import launch_tid
from core.pinned_scalar import pk_a
from core.sparse_admit import SparseDesc, _values_f32
from core.sparse_places import SparsePlaces
from max.gpu.host import DeviceBuffer, DeviceContext
from pkpd.bodies import FPtr, IPtr

comptime _TPB = 256

comptime COO_BY_COLUMN = 0  # the keys of the first sort: entry t's column; its number
comptime COO_BY_ROW = 1     # of the second: the row of the entry that is t-th by column
comptime COO_HEAD = 2       # 1 where sorted entry t is the first of its place, 0 after the last entry
comptime COO_PLACE = 3      # where each place begins among the sorted, and its column
comptime COO_LINE = 4       # the offsets of the rows


@always_inline
def place_sum(values: FPtr, places: IPtr, starts: IPtr, e: Int) -> Float32:
    """The number of place e: the values at places[starts[e]] .. places[starts[e + 1] - 1], added in that order."""
    var at = Int(starts[unsafe_offset=e])
    var sum = values[unsafe_offset=Int(places[unsafe_offset=at])]
    for t in range(at + 1, Int(starts[unsafe_offset=e + 1])):
        sum = pk_a(sum, values[unsafe_offset=Int(places[unsafe_offset=t])])
    return sum


def coo_kernel[STEP: Int](rows: IPtr, cols: IPtr, key: IPtr, place: IPtr, head: IPtr, to: IPtr, across: IPtr, entries: Int64, count: Int64):
    """Item t of a step (COO_*)."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var n = Int(entries)
    comptime if STEP == COO_BY_COLUMN:
        key[unsafe_offset=t] = cols[unsafe_offset=t]
        place[unsafe_offset=t] = Int32(t)
    elif STEP == COO_BY_ROW:
        key[unsafe_offset=t] = rows[unsafe_offset=Int(place[unsafe_offset=t])]
    elif STEP == COO_HEAD:
        var first = Int32(0)
        if t == 0:
            first = Int32(1)
        elif t < n:
            var own = Int(place[unsafe_offset=t])
            var before = Int(place[unsafe_offset=t - 1])
            if rows[unsafe_offset=own] != rows[unsafe_offset=before] or cols[unsafe_offset=own] != cols[unsafe_offset=before]:
                first = Int32(1)
        head[unsafe_offset=t] = first
    elif STEP == COO_PLACE:
        var e = Int(head[unsafe_offset=t])
        if t == n:
            to[unsafe_offset=e] = Int32(n)
        elif Int(head[unsafe_offset=t + 1]) != e:
            to[unsafe_offset=e] = Int32(t)
            across[unsafe_offset=e] = cols[unsafe_offset=Int(place[unsafe_offset=t])]
    else:
        var low = 0
        var high = n
        while low < high:  # the first sorted entry of row t or of a later one
            var middle = (low + high) // 2
            if Int(key[unsafe_offset=middle]) < t:
                low = middle + 1
            else:
                high = middle
        to[unsafe_offset=t] = head[unsafe_offset=low]


def coo_sum_kernel(values: FPtr, places: IPtr, starts: IPtr, dst: FPtr, count: Int64):
    var e = launch_tid()
    if e < Int(count):
        dst[unsafe_offset=e] = place_sum(values, places, starts, e)


@always_inline
def _blocks(count: Int) -> Int:
    return (count + _TPB - 1) // _TPB


def coo_ordered(ctx: DeviceContext, rows: Int, n: Int, row_at: Int, col_at: Int, val_at: Int, mut offsets: DeviceBuffer[DType.int32],
                mut columns: DeviceBuffer[DType.int32], mut values: DeviceBuffer[DType.float32]) raises -> Int:
    """The CSR of the `n` >= 1 entries whose rows, columns (each inside the shape) and values lie at device addresses. How many places there
    are. Waits."""
    var key = ctx.enqueue_create_buffer[DType.int32](n)
    var place = ctx.enqueue_create_buffer[DType.int32](n)
    var spare_key = ctx.enqueue_create_buffer[DType.uint32](n)
    var spare_place = ctx.enqueue_create_buffer[DType.uint32](n)
    var tally = ctx.enqueue_create_buffer[DType.int32](frs_counts_len(n))
    var head = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var sums = ctx.enqueue_create_buffer[DType.int32](frs_scan_blocks(n + 1))
    var starts = ctx.enqueue_create_buffer[DType.int32](n + 1)
    offsets = ctx.enqueue_create_buffer[DType.int32](rows + 1)
    columns = ctx.enqueue_create_buffer[DType.int32](n)
    var r = IPtr(unsafe_from_address=row_at)
    var c = IPtr(unsafe_from_address=col_at)
    var k = IPtr(unsafe_from_address=Int(key.unsafe_ptr()))
    var p = IPtr(unsafe_from_address=Int(place.unsafe_ptr()))
    var h = IPtr(unsafe_from_address=Int(head.unsafe_ptr()))
    var s = IPtr(unsafe_from_address=Int(starts.unsafe_ptr()))
    var o = IPtr(unsafe_from_address=Int(offsets.unsafe_ptr()))
    var x = IPtr(unsafe_from_address=Int(columns.unsafe_ptr()))
    var key_words = key.create_sub_buffer[DType.uint32](0, n)  # (a row or a column is never negative)
    var place_words = place.create_sub_buffer[DType.uint32](0, n)
    ctx.enqueue_function[coo_kernel[COO_BY_COLUMN]](r, c, k, p, h, s, x, Int64(n), Int64(n), grid_dim=_blocks(n), block_dim=_TPB)
    fast_radix_sort_pairs_u32(ctx, n, key_words, place_words, spare_key, spare_place, tally)
    ctx.enqueue_function[coo_kernel[COO_BY_ROW]](r, c, k, p, h, s, x, Int64(n), Int64(n), grid_dim=_blocks(n), block_dim=_TPB)
    fast_radix_sort_pairs_u32(ctx, n, key_words, place_words, spare_key, spare_place, tally)
    ctx.enqueue_function[coo_kernel[COO_HEAD]](r, c, k, p, h, s, x, Int64(n), Int64(n + 1), grid_dim=_blocks(n + 1), block_dim=_TPB)
    frs_exclusive_scan(ctx, head, n + 1, sums)
    ctx.enqueue_function[coo_kernel[COO_PLACE]](r, c, k, p, h, s, x, Int64(n), Int64(n + 1), grid_dim=_blocks(n + 1), block_dim=_TPB)
    ctx.enqueue_function[coo_kernel[COO_LINE]](r, c, k, p, h, o, x, Int64(n), Int64(rows + 1), grid_dim=_blocks(rows + 1), block_dim=_TPB)
    var total = List[Int32](length=1, fill=Int32(0))
    var last = head.create_sub_buffer[DType.int32](n, 1)
    ctx.enqueue_copy(dst_ptr=total.unsafe_ptr(), src_buf=last)
    ctx.synchronize()
    _ = last^  # a view, read by the copy the wait ended
    var count = Int(total[0])
    values = ctx.enqueue_create_buffer[DType.float32](count)
    ctx.enqueue_function[coo_sum_kernel](FPtr(unsafe_from_address=val_at), p, s, FPtr(unsafe_from_address=Int(values.unsafe_ptr())), Int64(count),
                                         grid_dim=_blocks(count), block_dim=_TPB)
    ctx.synchronize()
    _ = key_words^  # read by the launches the wait ended
    _ = place_words^
    _ = spare_key^
    _ = spare_place^
    _ = tally^
    _ = sums^
    _ = key^
    _ = place^
    _ = head^
    _ = starts^
    return count


def coo_on_host(d: SparseDesc, who: String, mut offsets: List[Int32], mut columns: List[Int32], mut numbers: List[Float32]) raises -> Int:
    """`coo_ordered` of a host matrix; its refusals. `columns` and `numbers` hold a word or more."""
    var ordered = SparsePlaces(d, who)
    var held = List[Float32]()
    var at = _values_f32(d, held)
    var count = ordered.entries
    numbers = List[Float32](length=max(count, 1), fill=Float32(0))
    var v = FPtr(unsafe_from_address=at)
    var p = IPtr(unsafe_from_address=Int(ordered.places.unsafe_ptr()))
    var s = IPtr(unsafe_from_address=Int(ordered.starts.unsafe_ptr()))
    var to = FPtr(unsafe_from_address=Int(numbers.unsafe_ptr()))

    def one(e: Int) {imm v, imm p, imm s, imm to}:
        to[unsafe_offset=e] = place_sum(v, p, s, e)

    if count > 0:
        host_items(one, count, 2 * d.nnz)
    _ = len(held)  # read through their addresses above
    _ = len(ordered.places)
    _ = len(ordered.starts)
    _ = len(numbers)
    swap(offsets, ordered.offsets)
    swap(columns, ordered.columns)
    return count
