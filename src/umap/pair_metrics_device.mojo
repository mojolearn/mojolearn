# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""umap/pair_metrics.mojo's search on a device: a thread a query row, a kernel a metric. The fitted rows go by in blocks, a
launch a block, so that no launch is longer than `_BLOCK_CELLS` coordinates a thread; the k places of a query lie on the
device between them."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from umap.pair_metrics import (
    UM_FIRST, UM_IDX, UM_LAST, UM_NO_DISTANCE, UM_NO_ROW, um_check_values, um_row_search, um_values_count,
)
from neighbors.impl.distance.detail.distance_cells import DPtr

comptime _TPB = 256
comptime _BLOCK_CELLS = 1 << 22


def umap_pair_search_kernel[METRIC: Int](
    q: DPtr, x: DPtr, values: DPtr, dist: DPtr, idx: UM_IDX, nq_in: Int32, first: Int32, last: Int32, d_in: Int32,
    k_in: Int32,
):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(nq_in):
        um_row_search[METRIC](q, i, x, Int(first), Int(last), Int(d_in), Int(k_in), values, dist, idx)


def umap_pair_knn_device(
    ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], n: Int, mut q: DeviceBuffer[DType.float32], nq: Int, d: Int,
    k: Int, metric: Int, values_at: Int, distances_at: Int, ids_at: Int,
) raises:
    """The k nearest of the n rows `x` for each of the nq rows `q` (another buffer value: a fit passes a second view of its
    rows) into the host's nq x k float32 distances and uint32 row numbers at the two addresses. `values_at`: the metric's own
    numbers, host float32 (0: it reads none). Waits."""
    um_check_values(metric, d, values_at)
    if nq * k >= 2147483647 or n >= 2147483647:
        raise Error("UMAP k-NN: sizes are past the Int32 launch arguments")
    var held = um_values_count(metric, d)
    var dv = ctx.enqueue_create_buffer[DType.float32](max(held, 1))
    if held > 0:
        ctx.enqueue_copy(dst_buf=dv, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=values_at))
    var dist = ctx.enqueue_create_buffer[DType.float32](nq * k)
    var idx = ctx.enqueue_create_buffer[DType.uint32](nq * k)
    ctx.enqueue_memset(dist, UM_NO_DISTANCE)
    ctx.enqueue_memset(idx, UM_NO_ROW)
    var rows = max(_BLOCK_CELLS // max(max(d, held), 1), 1)
    var first = 0
    while first < n:  # driver-loop: over blocks of the fitted rows
        var last = min(first + rows, n)
        comptime for METRIC in range(UM_FIRST, UM_LAST + 1):
            if metric == METRIC:
                ctx.enqueue_function[umap_pair_search_kernel[METRIC]](
                    q.unsafe_ptr(), x.unsafe_ptr(), dv.unsafe_ptr(), dist.unsafe_ptr(), idx.unsafe_ptr(),
                    Int32(nq), Int32(first), Int32(last), Int32(d), Int32(k),
                    grid_dim=ceildiv(nq, _TPB), block_dim=_TPB,
                )
        first = last
    ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=distances_at), src_buf=dist)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=ids_at), src_buf=idx)
    ctx.synchronize()
    _ = dv^
    _ = dist^
    _ = idx^
