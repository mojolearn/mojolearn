# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FAST: no search answers its empty place. The searches that select while they compute (fused_l2_knn.mojo on NVIDIA,
fast_mma_knn.mojo and fast_topk_knn.mojo on Apple) admit a row by a compare that a distance past float32's range, or one that
is a NaN, does not pass, so a query with fewer than k rows in range kept the queue's empty place, the row number 0xFFFFFFFF.
Such rows are all equally far, after every distance in range: the places left go to the lowest row numbers the answer does not
hold yet, in order, at the distance +inf. The order of nan_last_fast.mojo's selectors, where every distance is present."""
from std.math import inf
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

comptime _TPB = 256
comptime _NO_ROW = UInt32(0xFFFFFFFF)


def rows_filled_kernel(
    dist: MutPointer[Float32, MutAnyOrigin], ids: MutPointer[UInt32, MutAnyOrigin], n_queries: Int32, k_in: Int32,
):
    """One thread a query. The empty places are the last ones of its row, so a full row is one load."""
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if q >= Int(n_queries):
        return
    var k = Int(k_in)
    var base = q * k
    if ids.unsafe_load(base + k - 1) != _NO_ROW:
        return
    var real = k - 1
    while real > 0 and ids.unsafe_load(base + real - 1) == _NO_ROW:
        real -= 1
    var row = UInt32(0)
    for p in range(real, k):
        var held = True
        while held:
            held = False
            for t in range(real):
                if ids.unsafe_load(base + t) == row:
                    held = True
            if held:
                row += 1
        ids.unsafe_store(base + p, row)
        dist.unsafe_store(base + p, inf[DType.float32]())
        row += 1


def rows_filled(
    ctx: DeviceContext, mut dist: DeviceBuffer[DType.float32], mut ids: DeviceBuffer[DType.uint32], n_queries: Int, k: Int,
) raises:
    """The launch, after the search's own on `ctx`; k is at most the fitted rows (the search refuses more), so a row is
    always left to take. No wait."""
    ctx.enqueue_function[rows_filled_kernel](
        dist.unsafe_ptr(), ids.unsafe_ptr(), Int32(n_queries), Int32(k),
        grid_dim=(n_queries + _TPB - 1) // _TPB, block_dim=_TPB,
    )
