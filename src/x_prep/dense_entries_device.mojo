# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENTRIES OF A HAND-OFF SLOT'S DENSE ROWS, found on the device (lane w999, 2026-12-28): the CSR answer of a
composition whose steps wrote their rows there (core/member_host_door.mojo `_dense_as_csr`). The rule of an entry is
x_prep/blocked.mojo `dense_csr_row`, the body of the encoders' own programs, so a composition's entries are its last
step's. Two calls: the row starts with their total, then, into arrays of that size, the columns and the values. Only the
answer crosses. One launch a call with a thread a row, a whole-device prefix sum of the counts, one wait a call. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

from core.device_fold import device_exclusive_scan_total, scan_total_blocks
from x_prep.blocked import CSR_MINUS_ZERO, dense_csr_row
from x_prep.common import FP
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE

comptime _TPB = 256
comptime _MAX_BLOCKS = 65535
comptime _HostInts = MutPointer[Int32, MutUntrackedOrigin]
comptime _HostFloats = MutPointer[Float32, MutUntrackedOrigin]


def dense_entries_count_kernel(rows: FP, n: Int64, d: Int64, counts: FP):
    """One thread a row: the row's entries counted (`dense_csr_row`)."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while r < Int(n):
        var slot = counts.unsafe_offset(r)
        dense_csr_row[False](rows.unsafe_offset(r * Int(d)), Int(d), CSR_MINUS_ZERO, slot, slot, slot)
        r += Int(grid_dim.x) * Int(block_dim.x)


def dense_entries_fill_kernel(rows: FP, n: Int64, d: Int64, starts: FP, columns: FP, values: FP):
    """One thread a row: the row's entries written from its start on (`dense_csr_row`)."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while r < Int(n):
        dense_csr_row[True](rows.unsafe_offset(r * Int(d)), Int(d), CSR_MINUS_ZERO, starts.unsafe_offset(r), columns, values)
        r += Int(grid_dim.x) * Int(block_dim.x)


def _grid(n: Int) -> Int:
    return max(1, min((n + _TPB - 1) // _TPB, _MAX_BLOCKS))


def dense_entries_device(slot: Int, n: Int, d: Int, starts_at: Int, columns_at: Int, values_at: Int) raises -> Int:
    """The entries of slot `slot`'s n x d float32 rows. With `columns_at` 0 the n + 1 int32 row starts are written to the host
    words at `starts_at`; else those starts are read there and the int32 columns and float32 values written to the host
    arrays the caller sized by them. The number of entries."""
    if n < 1 or d < 1 or n * d > 2147483647 or starts_at == 0:
        raise Error("x_prep: a slot's entries need rows, columns and at most 2^31 - 1 words")
    var ctx = x_prep_ctx()
    var rows = X_PREP_STORE.get_or_create_ptr()[]._held(slot, n * d)
    var starts = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var host_starts = _HostInts(unsafe_from_address=starts_at)
    if columns_at == 0:
        var sums = ctx.enqueue_create_buffer[DType.int32](scan_total_blocks(n))
        ctx.enqueue_function[dense_entries_count_kernel](
            rows.unsafe_ptr(), Int64(n), Int64(d), starts.unsafe_ptr().unsafe_bitcast[Float32](),
            grid_dim=_grid(n), block_dim=_TPB)
        device_exclusive_scan_total(ctx, starts, n, sums)
        ctx.enqueue_copy(dst_ptr=host_starts, src_buf=starts)
        ctx.synchronize()
        _ = sums^
    else:
        var count = Int(host_starts[unsafe_offset=n])
        if count > 0:
            var columns = ctx.enqueue_create_buffer[DType.int32](count)
            var values = ctx.enqueue_create_buffer[DType.float32](count)
            ctx.enqueue_copy(dst_buf=starts, src_ptr=host_starts)
            ctx.enqueue_function[dense_entries_fill_kernel](
                rows.unsafe_ptr(), Int64(n), Int64(d), starts.unsafe_ptr().unsafe_bitcast[Float32](),
                columns.unsafe_ptr().unsafe_bitcast[Float32](), values.unsafe_ptr(), grid_dim=_grid(n), block_dim=_TPB)
            ctx.enqueue_copy(dst_ptr=_HostInts(unsafe_from_address=columns_at), src_buf=columns)
            ctx.enqueue_copy(dst_ptr=_HostFloats(unsafe_from_address=values_at), src_buf=values)
            ctx.synchronize()
            _ = columns^
            _ = values^
    _ = starts^
    _ = rows^
    return Int(host_starts[unsafe_offset=n])
