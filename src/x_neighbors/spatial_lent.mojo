# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE SPATIAL STATISTICS MAKE OF ARRAYS LENT ON THE DEVICE before and after their run (x_neighbors/graph_fn_entry.mojo
`_nhood`, `_spatial_autocorr`): the CSR of a dense cell graph, by the csgraph family's one body (x_neighbors/csgraph_run.mojo
`_dev_dense_csr`), as hand-off slots the run reads; and Squidpy's `np.nan_to_num(zscore, nan=0.0)` over an answer that stays.
Compiled by both columns' entries; the CPU column is lent nothing. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer
from core.device_lent import LentAnswers, LentSlots, device_view
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from x_neighbors.csgraph_run import CsgGraph, _dev_ctx, _dev_dense_csr
from x_prep.pass_grid import PASS_TPB as _TPB, pass_grid as _grid

comptime _U32P = MutPointer[UInt32, MutAnyOrigin]


def _handed[D: DType](mut rooms: LentAnswers, mut slots: LentSlots, words: DeviceBuffer[D], count: Int) raises -> Int:
    """The first `count` >= 1 4-byte words of `words`, a drained buffer of another context, in a room of the call's own: its
    hand-off word. Waits."""
    var at = rooms.room(count)
    var own = sequence_ctx()
    var to = device_view[D](own, at, count)
    var src = words.create_sub_buffer[D](0, count)
    own.enqueue_copy(dst_buf=to, src_buf=src)
    own.synchronize()
    _ = to^  # both read by the copy above
    _ = src^
    return slots.word(at, count, True)


def dense_graph_there(mut rooms: LentAnswers, mut slots: LentSlots, word: Int, n: Int, mut indptr: Int, mut indices: Int,
                      mut data: Int) raises -> Int:
    """The CSR of the n x n float32 graph in slot `word`, made on the device, as three hand-off words; answers its entry
    count."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = _dev_ctx()
        var starts = ctx.enqueue_create_buffer[DType.int32](1)
        var columns = ctx.enqueue_create_buffer[DType.int32](1)
        var weights = ctx.enqueue_create_buffer[DType.float32](1)
        var nnz = _dev_dense_csr(ctx, CsgGraph(n, 0, 0, 0, 0, word), starts, columns, weights)  # (waits)
        indptr = _handed[DType.int32](rooms, slots, starts, n + 1)
        indices = _handed[DType.int32](rooms, slots, columns, max(nnz, 1))
        data = _handed[DType.float32](rooms, slots, weights, max(nnz, 1))
        return nnz


def nan_zero_kernel(words: _U32P, count: Int64):
    """One number a thread: a NaN becomes 0."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while t < Int(count):
        if (words[unsafe_offset=t] & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
            words[unsafe_offset=t] = UInt32(0)
        t += Int(grid_dim.x) * Int(block_dim.x)  # (past the largest grid a thread takes the number a whole launch further on)


def nan_zero_there(address: Int, count: Int) raises:
    """`nan_zero_kernel` over `count` float32 at device `address`. Enqueued: the publishing pass after it waits."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = sequence_ctx()
        var words = device_view[DType.uint32](ctx, address, count)
        ctx.enqueue_function[nan_zero_kernel](words.unsafe_ptr(), Int64(count), grid_dim=_grid(count), block_dim=_TPB)
        _ = words^
