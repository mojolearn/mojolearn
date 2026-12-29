# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ROWS OF A CSR MATRIX THAT LIES IN THREE HAND-OFF SLOTS, TAKEN ON THE DEVICE (audit w1095a): a search's fold sides over a
sparse X (core/member_csr_x.mojo `CsrSlots.take`). The matrix crosses the bus once a search and a side sends its row numbers
alone; the host form of the same gather is core/member_csr_x.mojo `CsrRows.take`, whose words these are. Three launches (each
drawn row's count, a whole-device prefix sum, the entries copied: a thread a drawn row) and two waits a call. Words are
moved, never computed. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

from core.device_fold import device_exclusive_scan_total, scan_total_blocks
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE

comptime _TPB = 256
comptime _MAX_BLOCKS = 65535
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]


def csr_rows_count_kernel(starts: _I32P, numbers: _I32P, count: Int64, sizes: _I32P):
    """One thread a drawn row: how many entries it stores."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(count):
        var r = Int(numbers[unsafe_offset=i])
        sizes[unsafe_offset=i] = starts[unsafe_offset=r + 1] - starts[unsafe_offset=r]
        i += Int(grid_dim.x) * Int(block_dim.x)


def csr_rows_copy_kernel(starts: _I32P, columns: _U32P, values: _U32P, numbers: _I32P, places: _I32P, count: Int64,
                         new_columns: _U32P, new_values: _U32P):
    """One thread a drawn row: its entries, in stored order, from its new start on."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(count):
        var begin = Int(starts[unsafe_offset=Int(numbers[unsafe_offset=i])])
        var at = Int(places[unsafe_offset=i])
        for e in range(Int(places[unsafe_offset=i + 1]) - at):
            new_columns[unsafe_offset=at + e] = columns[unsafe_offset=begin + e]
            new_values[unsafe_offset=at + e] = values[unsafe_offset=begin + e]
        i += Int(grid_dim.x) * Int(block_dim.x)


def _grid(units: Int) -> Int:
    return max(1, min((units + _TPB - 1) // _TPB, _MAX_BLOCKS))


def csr_rows_device(starts: Int, columns: Int, values: Int, n: Int, count: Int, numbers_at: Int, made_at: Int) raises -> Int:
    """The rows whose int32 numbers (each in [0, n), the caller's folds) are at the host address `numbers_at`, of the matrix
    of n rows in the slots `starts`, `columns` and `values`: three fresh slots, whose ids go into the three int64 words at
    `made_at`, and the number of their entries. The caller frees them."""
    if n < 1 or count < 1 or count > 2147483646 or numbers_at == 0 or made_at == 0:
        raise Error("x_prep: rows of a sparse matrix need at least one row and at most 2^31 - 2")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var from_starts = store[]._held(starts, n + 1)
    var from_columns = store[]._held(columns, 1)
    var from_values = store[]._held(values, 1)
    var numbers = ctx.enqueue_create_buffer[DType.int32](count)
    ctx.enqueue_copy(dst_buf=numbers, src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=numbers_at))
    var places = ctx.enqueue_create_buffer[DType.int32](count + 1)
    var sums = ctx.enqueue_create_buffer[DType.int32](scan_total_blocks(count))
    ctx.enqueue_function[csr_rows_count_kernel](
        from_starts.unsafe_ptr().unsafe_bitcast[Int32](), numbers.unsafe_ptr(), Int64(count), places.unsafe_ptr(),
        grid_dim=_grid(count), block_dim=_TPB)
    device_exclusive_scan_total(ctx, places, count, sums)
    var total = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=total.unsafe_ptr(), src_buf=places.create_sub_buffer[DType.int32](count, 1))
    ctx.synchronize()
    _ = sums^
    var entries = Int(total.unsafe_ptr()[unsafe_offset=0])
    _ = total^
    if entries < 0:
        raise Error("ValueError: the drawn rows of a sparse X store more than 2^31 - 1 entries (int32 offsets)")
    var made = List[Int]()
    try:
        made.append(store[].create(ctx, count + 1))
        made.append(store[].create(ctx, max(entries, 1)))
        made.append(store[].create(ctx, max(entries, 1)))
        store[].copy_from(ctx, made[0], places.create_sub_buffer[DType.float32](0, count + 1), count + 1)
        var into_columns = store[]._held(made[1], 1)
        var into_values = store[]._held(made[2], 1)
        if entries > 0:
            ctx.enqueue_function[csr_rows_copy_kernel](
                from_starts.unsafe_ptr().unsafe_bitcast[Int32](), from_columns.unsafe_ptr().unsafe_bitcast[UInt32](),
                from_values.unsafe_ptr().unsafe_bitcast[UInt32](), numbers.unsafe_ptr(), places.unsafe_ptr(), Int64(count),
                into_columns.unsafe_ptr().unsafe_bitcast[UInt32](), into_values.unsafe_ptr().unsafe_bitcast[UInt32](),
                grid_dim=_grid(count), block_dim=_TPB)
        ctx.synchronize()
        _ = into_columns^
        _ = into_values^
    except error:
        for k in range(len(made)):  # small-loop(the slots made)
            store[].free(ctx, made[k])
        raise error^
    _ = places^  # every buffer stays referenced past the launch that reads it
    _ = numbers^
    _ = from_starts^
    _ = from_columns^
    _ = from_values^
    var ids = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=made_at)
    for k in range(3):  # small-loop(the three slots' ids)
        ids[unsafe_offset=k] = Int64(made[k])
    return entries
