# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Sparse conflict-free Jacobi GPU optimizer for UMAP's NUMERIC_FAST lane."""

from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu import block_dim, block_idx, thread_idx
from std.math import isfinite
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.classical_fast_nvamd import CF_UMAP_FUSED_EPOCH
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from umap.optimizer_identical_device import umap_dense_graph_to_device


# TOMBSTONE: MOJOLEARN_AFCL_G10 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at ceeb99c2a0.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_G10.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_AFCL_G10: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
comptime FAST_OPT_TPB = 128


# `_mix` (the counter mixer the two epoch kernels call) lives in umap/optimizer_mix.mojo, a leaf every build may read:
# the fixture-RNG gate imports it at module level, which it could not do from this fast-only module.
from umap.optimizer_mix import _mix


def _clip(value: Float32) -> Float32:
    if value > Float32(4.0):
        return Float32(4.0)
    if value < Float32(-4.0):
        return Float32(-4.0)
    return value


def umap_jacobi_epoch_kernel(
    source: MutPointer[Float32, MutAnyOrigin],
    row_offsets: MutPointer[UInt32, MutAnyOrigin],
    tails: MutPointer[UInt32, MutAnyOrigin],
    edge_weights: MutPointer[Float32, MutAnyOrigin],
    destination: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    components_in: Int32,
    epoch_in: Int32,
    epochs_in: Int32,
    learning_rate: Float32,
    negative_rate_in: Int32,
    repulsion: Float32,
    a: Float32,
    b: Float32,
    max_weight: Float32,
    seed: UInt64,
):
    var head = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(n_in)
    if head >= n:
        return
    var components = Int(components_in)
    var epoch = Int(epoch_in)
    var alpha = learning_rate * Float32(epochs_in - epoch_in) / Float32(
        epochs_in
    )
    for c in range(components):
        var update_sum = Float32(0.0)
        var head_value = source.unsafe_load(head * components + c)
        var edge_begin = Int(row_offsets.unsafe_load(head))
        var edge_end = Int(row_offsets.unsafe_load(head + 1))
        for edge_ordinal in range(edge_begin, edge_end):
            var tail = Int(tails.unsafe_load(edge_ordinal))
            var weight = edge_weights.unsafe_load(edge_ordinal)
            var scaled = weight / max_weight
            if Int(Float32(epoch + 1) * scaled) <= Int(Float32(epoch) * scaled):
                continue
            var dist = Float32(0.0)
            for axis in range(components):
                var delta = source.unsafe_load(head * components + axis) - (
                    source.unsafe_load(tail * components + axis)
                )
                dist += delta * delta
            if dist > Float32(0.0):
                var dist_pow = dist ** b
                var coeff = -Float32(2.0) * a * b * (dist_pow / dist) / (
                    a * dist_pow + Float32(1.0)
                )
                update_sum += _clip(coeff * (
                    head_value - source.unsafe_load(tail * components + c)
                ))
            for negative in range(Int(negative_rate_in)):
                var counter = (
                    seed
                    ^ (UInt64(epoch) * UInt64(0xD1B54A32D192ED03))
                    ^ (UInt64(edge_ordinal) * UInt64(0x94D049BB133111EB))
                    ^ UInt64(negative)
                )
                var other = Int(_mix(counter) % UInt64(n))
                if other == head:
                    continue
                var neg_dist = Float32(0.0)
                for axis in range(components):
                    var delta = source.unsafe_load(head * components + axis) - (
                        source.unsafe_load(other * components + axis)
                    )
                    neg_dist += delta * delta
                if neg_dist > Float32(0.0):
                    var neg_pow = neg_dist ** b
                    var coeff = Float32(2.0) * repulsion * b / (
                        (Float32(0.001) + neg_dist)
                        * (a * neg_pow + Float32(1.0))
                    )
                    update_sum += _clip(coeff * (
                        head_value - source.unsafe_load(other * components + c)
                    ))
        destination.unsafe_store(
            head * components + c, head_value + alpha * update_sum
        )


def optimize_layout_fast(
    ctx: DeviceContext,
    initial: List[Float32],
    weights: List[Float32],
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
    if n_samples < 2 or (n_components != 2 and n_components != 3):
        raise Error("UMAP FAST optimizer supports 2D/3D layouts")
    if len(initial) != n_samples * n_components or len(weights) != (
        n_samples * n_samples
    ):
        raise Error("UMAP FAST optimizer input shape mismatch")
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
    # Stable CSR: the dense graph scanned in (head, tail) order makes the
    # CSR position exactly the serial reference's positive-edge ordinal. The
    # validation, the symmetry refusal, the compaction and the init check
    # run on the device in the host walk's refusal order
    # (`umap_dense_graph_to_device`, lane cpu3-neighbors).
    var g = umap_dense_graph_to_device(ctx, initial, weights, n_samples, True)
    var max_weight = g.max_weight
    # shared handles (DeviceBuffer copies retain the same allocation, no data
    # copy): Mojo 1.0 refuses moving a field out of g, and the mut calls
    # need distinct locals, not refs into one value; g lives to the end.
    var g_first = g.first.copy()
    var g_offsets = g.offsets.copy()
    var g_tails = g.tails.copy()
    var g_weights = g.weights.copy()
    var second = ctx.enqueue_create_buffer[DType.float32](len(initial))
    # lane w491 (2026-12-18): the dense optimizer takes the fused epoch wherever the CSR optimizer does
    # (`optimize_sparse_layout_fast`), so the dense and the CSR FAST routes run the same kernel over the same
    # CSR and give the same layout. Before, the dense route kept the per-component kernel: the same terms in the
    # same order, but compiled separately with free FMA contraction, so its words moved by an ulp and four epochs
    # carried that apart (umap_device_checks, `.layout` / `controls-fast-neg`, NVIDIA and AMD fast gate 0.9.1).
    # Also one pass over a row's edges for every component instead of one per component. Bits change (fast only).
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


#: FAST on Apple: one pass over a row's edges for all output components
#: (the per-component kernel above walks the edges, their pow and their
#: negative samples once PER component). Every component's sum takes the
#: same terms in the same order, so the layout is the same bytes.
# TOMBSTONE: MOJOLEARN_UMAP_FUSED_EPOCH_OFF (old path, no A/B recorded beside the Apple fast default) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at 507a0aa5ac.
# Restore: git apply experiments/removed/MOJOLEARN_UMAP_FUSED_EPOCH_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-classical (2026-12-02): `or CF_UMAP_FUSED_EPOCH` opens it on the NVIDIA and AMD fast set by default
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime UMAP_FUSED_EPOCH = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_UMAP_FUSED_EPOCH


def umap_jacobi_epoch_fused_kernel[C: Int](
    source: MutPointer[Float32, MutAnyOrigin],
    row_offsets: MutPointer[UInt32, MutAnyOrigin],
    tails: MutPointer[UInt32, MutAnyOrigin],
    edge_weights: MutPointer[Float32, MutAnyOrigin],
    destination: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    epoch_in: Int32,
    epochs_in: Int32,
    learning_rate: Float32,
    negative_rate_in: Int32,
    repulsion: Float32,
    a: Float32,
    b: Float32,
    max_weight: Float32,
    seed: UInt64,
):
    """`umap_jacobi_epoch_kernel` with the component loop innermost."""
    var head = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(n_in)
    if head >= n:
        return
    var epoch = Int(epoch_in)
    var alpha = learning_rate * Float32(epochs_in - epoch_in) / Float32(
        epochs_in
    )
    var hv = SIMD[DType.float32, 4](0)
    comptime for c in range(C):
        hv[c] = source.unsafe_load(head * C + c)
    var update_sum = SIMD[DType.float32, 4](0)
    var edge_begin = Int(row_offsets.unsafe_load(head))
    var edge_end = Int(row_offsets.unsafe_load(head + 1))
    for edge_ordinal in range(edge_begin, edge_end):
        var tail = Int(tails.unsafe_load(edge_ordinal))
        var weight = edge_weights.unsafe_load(edge_ordinal)
        var scaled = weight / max_weight
        if Int(Float32(epoch + 1) * scaled) <= Int(Float32(epoch) * scaled):
            continue
        var tv = SIMD[DType.float32, 4](0)
        comptime for c in range(C):
            tv[c] = source.unsafe_load(tail * C + c)
        var dist = Float32(0.0)
        comptime for axis in range(C):
            var delta = hv[axis] - tv[axis]
            dist += delta * delta
        if dist > Float32(0.0):
            var dist_pow = dist ** b
            var coeff = -Float32(2.0) * a * b * (dist_pow / dist) / (
                a * dist_pow + Float32(1.0)
            )
            comptime for c in range(C):
                update_sum[c] += _clip(coeff * (hv[c] - tv[c]))
        for negative in range(Int(negative_rate_in)):
            var counter = (
                seed
                ^ (UInt64(epoch) * UInt64(0xD1B54A32D192ED03))
                ^ (UInt64(edge_ordinal) * UInt64(0x94D049BB133111EB))
                ^ UInt64(negative)
            )
            var other = Int(_mix(counter) % UInt64(n))
            if other == head:
                continue
            var ov = SIMD[DType.float32, 4](0)
            comptime for c in range(C):
                ov[c] = source.unsafe_load(other * C + c)
            var neg_dist = Float32(0.0)
            comptime for axis in range(C):
                var delta = hv[axis] - ov[axis]
                neg_dist += delta * delta
            if neg_dist > Float32(0.0):
                var neg_pow = neg_dist ** b
                var coeff = Float32(2.0) * repulsion * b / (
                    (Float32(0.001) + neg_dist)
                    * (a * neg_pow + Float32(1.0))
                )
                comptime for c in range(C):
                    update_sum[c] += _clip(coeff * (hv[c] - ov[c]))
    comptime for c in range(C):
        destination.unsafe_store(head * C + c, hv[c] + alpha * update_sum[c])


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
