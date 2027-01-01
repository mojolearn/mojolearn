# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""umap/distinct_rows.mojo on a device: a thread a row for the hashes, a stable radix sort, a thread a row for the answers."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.math import ceildiv
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len
from umap.distinct_rows import DR_FP, DR_IP, DR_UP, dr_row_first, dr_row_key

comptime _TPB = 256


def umap_distinct_key_kernel(x: DR_FP, keys: DR_UP, order: DR_UP, n_in: Int32, d_in: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        keys.unsafe_store(i, dr_row_key(x, i, Int(d_in)))
        order.unsafe_store(i, UInt32(i))


def umap_distinct_kernel(x: DR_FP, keys: DR_UP, order: DR_UP, dst: DR_IP, n_in: Int32, d_in: Int32):
    var at = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if at < Int(n_in):
        dr_row_first(x, Int(d_in), keys, order, at, dst)


def umap_distinct_device(ctx: DeviceContext, x_at: Int, n: Int, d: Int, dst_at: Int) raises:
    """The first equal row of each of the n host rows at `x_at` into the n int32 words at `dst_at`. Waits."""
    var x = ctx.enqueue_create_buffer[DType.float32](n * d)
    ctx.enqueue_copy(dst_buf=x, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x_at))
    var keys = ctx.enqueue_create_buffer[DType.uint32](n)
    var order = ctx.enqueue_create_buffer[DType.uint32](n)
    var other_keys = ctx.enqueue_create_buffer[DType.uint32](n)
    var other_order = ctx.enqueue_create_buffer[DType.uint32](n)
    var digits = ctx.enqueue_create_buffer[DType.int32](max(frs_counts_len(n), 1))
    var dst = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[umap_distinct_key_kernel](
        x.unsafe_ptr(), keys.unsafe_ptr(), order.unsafe_ptr(), Int32(n), Int32(d), grid_dim=ceildiv(n, _TPB), block_dim=_TPB,
    )
    fast_radix_sort_pairs_u32(ctx, n, keys, order, other_keys, other_order, digits)
    ctx.enqueue_function[umap_distinct_kernel](
        x.unsafe_ptr(), keys.unsafe_ptr(), order.unsafe_ptr(), dst.unsafe_ptr(), Int32(n), Int32(d),
        grid_dim=ceildiv(n, _TPB), block_dim=_TPB,
    )
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst_at), src_buf=dst)
    ctx.synchronize()
    _ = x^
    _ = keys^
    _ = order^
    _ = other_keys^
    _ = other_order^
    _ = digits^
    _ = dst^
