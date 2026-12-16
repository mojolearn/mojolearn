# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The FAST Jacobi optimizer over a CSR graph: the fast-only bodies cut from
`umap/sparse_optimizer.mojo` (`_fused_epoch`, `optimize_sparse_layout_fast`),
unchanged. `optimize_sparse_layout` imports them inside its fast branch.
"""

from std.math import isfinite
from max.gpu.host import DeviceBuffer, DeviceContext
from umap.optimizer_identical_device import umap_sparse_graph_to_device
from umap.optimizer_fast import (
    FAST_OPT_TPB,
    UMAP_FUSED_EPOCH,
    umap_jacobi_epoch_fused_kernel,
    umap_jacobi_epoch_kernel,
)
from umap.sparse_graph import SparseFuzzySimplicialGraph


def _fused_epoch[C: Int](
    ctx: DeviceContext,
    mut first: DeviceBuffer[DType.float32],
    mut second: DeviceBuffer[DType.float32],
    mut d_offsets: DeviceBuffer[DType.uint32],
    mut d_tails: DeviceBuffer[DType.uint32],
    mut d_weights: DeviceBuffer[DType.float32],
    epoch: Int,
    n_samples: Int,
    n_epochs: Int,
    learning_rate: Float32,
    negative_rate: Int,
    repulsion: Float32,
    a: Float32,
    b: Float32,
    max_weight: Float32,
    seed: UInt64,
) raises:
    """One FAST epoch through `umap_jacobi_epoch_fused_kernel`, ping-ponging
    `first` and `second` exactly as the per-component loop does."""
    var grid = (n_samples + FAST_OPT_TPB - 1) // FAST_OPT_TPB
    if epoch % 2 == 0:
        ctx.enqueue_function[umap_jacobi_epoch_fused_kernel[C]](
            first.unsafe_ptr(), d_offsets.unsafe_ptr(), d_tails.unsafe_ptr(),
            d_weights.unsafe_ptr(), second.unsafe_ptr(), Int32(n_samples),
            Int32(epoch), Int32(n_epochs), learning_rate, Int32(negative_rate),
            repulsion, a, b, max_weight, seed,
            grid_dim=(grid, 1, 1), block_dim=(FAST_OPT_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[umap_jacobi_epoch_fused_kernel[C]](
            second.unsafe_ptr(), d_offsets.unsafe_ptr(), d_tails.unsafe_ptr(),
            d_weights.unsafe_ptr(), first.unsafe_ptr(), Int32(n_samples),
            Int32(epoch), Int32(n_epochs), learning_rate, Int32(negative_rate),
            repulsion, a, b, max_weight, seed,
            grid_dim=(grid, 1, 1), block_dim=(FAST_OPT_TPB, 1, 1),
        )


def optimize_sparse_layout_fast(
    ctx: DeviceContext,
    initial: List[Float32],
    graph: SparseFuzzySimplicialGraph,
    n_samples: Int,
    n_components: Int,
    n_epochs: Int,
    learning_rate: Float32,
    negative_rate: Int,
    repulsion: Float32,
    a: Float32,
    b: Float32,
    seed: UInt64,
) raises -> List[Float32]:
    """One owner per CSR row; epoch snapshots remove all write conflicts."""
    if n_samples < 2 or (n_components < 1 or n_components > 32):
        raise Error("UMAP FAST optimizer supports 1 to 32 dimensions")
    if len(initial) != n_samples * n_components or graph.n_samples != n_samples:
        raise Error("UMAP FAST optimizer input shape mismatch")
    if n_samples > 2147483647 or n_epochs > 2147483647 or negative_rate > 2147483647:
        raise Error("UMAP FAST optimizer scalar exceeds kernel Int32 range")
    if len(graph.values) > 4294967295:
        raise Error("UMAP FAST optimizer edge count exceeds CSR UInt32 range")
    if not isfinite(learning_rate) or not isfinite(repulsion) or (
        not isfinite(a) or not isfinite(b)
    ):
        raise Error("UMAP FAST optimizer scalar parameters must be finite")
    if n_epochs < 1 or not (learning_rate > Float32(0.0)) or (
        negative_rate < 0 or repulsion < Float32(0.0)
    ):
        raise Error("UMAP FAST optimizer parameters are invalid")
    if not (a > Float32(0.0)) or not (b > Float32(0.0)):
        raise Error("UMAP FAST optimizer curve parameters are invalid")
    # The graph's validation, the kept-edge compaction (positive CSR
    # positions equal the dense reference's edge ordinals), the symmetry
    # refusal and the init check run on the device, in the host walk's
    # refusal order (`umap_sparse_graph_to_device`, lane cpu3-neighbors).
    var g = umap_sparse_graph_to_device(
        ctx, initial, graph.offsets, graph.indices, graph.values, n_samples, True
    )
    var max_weight = g.max_weight
    # shared handles (DeviceBuffer copies retain the same allocation, no data
    # copy): Mojo 1.0 refuses moving a field out of g, and the mut calls
    # need distinct locals, not refs into one value; g lives to the end.
    var g_first = g.first.copy()
    var g_offsets = g.offsets.copy()
    var g_tails = g.tails.copy()
    var g_weights = g.weights.copy()
    var second = ctx.enqueue_create_buffer[DType.float32](len(initial))
    # the fused kernel is 2D/3D; other dimensions take the per-component
    # kernel, which reads the dimension at run time
    var fused = UMAP_FUSED_EPOCH and (n_components == 2 or n_components == 3)
    comptime if UMAP_FUSED_EPOCH:
        for epoch in range(n_epochs if fused else 0):
            if n_components == 2:
                _fused_epoch[2](
                    ctx, g_first, second, g_offsets, g_tails, g_weights,
                    epoch, n_samples, n_epochs, learning_rate, negative_rate,
                    repulsion, a, b, max_weight, seed,
                )
            else:
                _fused_epoch[3](
                    ctx, g_first, second, g_offsets, g_tails, g_weights,
                    epoch, n_samples, n_epochs, learning_rate, negative_rate,
                    repulsion, a, b, max_weight, seed,
                )
    for epoch in range(n_epochs if not fused else 0):
        if epoch % 2 == 0:
            ctx.enqueue_function[umap_jacobi_epoch_kernel](
                g_first.unsafe_ptr(), g_offsets.unsafe_ptr(),
                g_tails.unsafe_ptr(), g_weights.unsafe_ptr(),
                second.unsafe_ptr(),
                Int32(n_samples), Int32(n_components), Int32(epoch),
                Int32(n_epochs), learning_rate, Int32(negative_rate),
                repulsion, a, b, max_weight, seed,
                grid_dim=((n_samples + FAST_OPT_TPB - 1) // FAST_OPT_TPB, 1, 1),
                block_dim=(FAST_OPT_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[umap_jacobi_epoch_kernel](
                second.unsafe_ptr(), g_offsets.unsafe_ptr(),
                g_tails.unsafe_ptr(), g_weights.unsafe_ptr(),
                g_first.unsafe_ptr(),
                Int32(n_samples), Int32(n_components), Int32(epoch),
                Int32(n_epochs), learning_rate, Int32(negative_rate),
                repulsion, a, b, max_weight, seed,
                grid_dim=((n_samples + FAST_OPT_TPB - 1) // FAST_OPT_TPB, 1, 1),
                block_dim=(FAST_OPT_TPB, 1, 1),
            )
    var out = List[Float32](length=len(initial), fill=Float32(0.0))
    if n_epochs % 2 == 0:
        ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=g_first)
    else:
        ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=second)
    ctx.synchronize()
    _ = second^
    _ = g_first^
    _ = g_offsets^
    _ = g_tails^
    _ = g_weights^
    _ = g^
    return out^
