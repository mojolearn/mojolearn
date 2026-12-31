# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""umap/distinct_rows.mojo on a device: a thread a row, a launch a block of the rows it is held against."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.math import ceildiv
from umap.distinct_rows import DR_FP, DR_IP, dr_row_first

comptime _TPB = 256
comptime _BLOCK_CELLS = 1 << 22


def umap_distinct_start_kernel(dst: DR_IP, n_in: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        dst.unsafe_store(i, Int32(i))


def umap_distinct_kernel(x: DR_FP, dst: DR_IP, n_in: Int32, d_in: Int32, first: Int32, last: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        dr_row_first(x, i, Int(d_in), Int(first), Int(last), dst)


def umap_distinct_device(ctx: DeviceContext, x_at: Int, n: Int, d: Int, dst_at: Int) raises:
    """The first equal row of each of the n host rows at `x_at` into the n int32 words at `dst_at`. Waits."""
    var x = ctx.enqueue_create_buffer[DType.float32](n * d)
    ctx.enqueue_copy(dst_buf=x, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x_at))
    var dst = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[umap_distinct_start_kernel](
        dst.unsafe_ptr(), Int32(n), grid_dim=ceildiv(n, _TPB), block_dim=_TPB,
    )
    var rows = max(_BLOCK_CELLS // d, 1)
    var first = 0
    while first < n - 1:  # driver-loop: over blocks of the rows
        var last = min(first + rows, n - 1)
        ctx.enqueue_function[umap_distinct_kernel](
            x.unsafe_ptr(), dst.unsafe_ptr(), Int32(n), Int32(d), Int32(first), Int32(last),
            grid_dim=ceildiv(n, _TPB), block_dim=_TPB,
        )
        first = last
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst_at), src_buf=dst)
    ctx.synchronize()
    _ = x^
    _ = dst^
