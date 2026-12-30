# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CSR adapters preserving the existing serial and FAST Jacobi trajectories.

Serial update expressions are restated from optimizer.mojo; FAST calls
its existing kernel. The only representation changes are CSR validation,
row iteration, and positive-edge compaction. No n*n storage is created.
"""
from core.splitmix64 import splitmix64
from checks.numerics import identical_pow64

from std.math import isfinite
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from umap.optimizer import _finite, _clip
from umap.optimizer_identical_device import (
    optimize_sparse_layout_identical_device,
)
from umap.sparse_graph import SparseFuzzySimplicialGraph
# validate_sparse_weights: the one body shared with the CPU column (lane dedup-core, 2026-12-10); imported here so
# its importers (umap/checks/sparse_estimator_check.mojo) are unchanged.
from umap.sparse_graph_cells import validate_sparse_weights


def optimize_sparse_layout_identical_reference(
    initial_embedding: List[Float32],
    graph: SparseFuzzySimplicialGraph,
    n_samples: Int,
    n_components: Int,
    n_epochs: Int,
    initial_learning_rate: Float32 = Float32(1.0),
    negative_sample_rate: Int = 5,
    repulsion_strength: Float32 = Float32(1.0),
    a: Float32 = Float32(1.57694346),
    b: Float32 = Float32(0.89506088),
    seed: UInt64 = UInt64(0),
) raises -> List[Float32]:
    """Optimize in a fully specified serial order.

    Positive edges are the nonzero dense entries in row-major order. Edge
    `(head, tail)` is eligible at epoch `e` when
    `floor((e+1)*weight/max_weight) > floor(e*weight/max_weight)`. Every
    eligible edge draws exactly `negative_sample_rate` vertices from a
    SplitMix64 counter keyed by `(seed, epoch, edge ordinal, negative slot)`.
    Attractive updates move both endpoints; repulsive updates move only the
    head, matching UMAP's `move_other=True` layout semantics. Each coordinate
    update rounds through Float32 in program order. This is IDENTICAL's
    conflict-free reference. FAST uses the separately gated Jacobi launcher.
    """
    if n_samples < 2 or (n_components < 1 or n_components > 32):
        raise Error("UMAP optimizer supports at least two samples in 1 to 32 dimensions")
    if len(initial_embedding) != n_samples * n_components or graph.n_samples != n_samples:
        raise Error("UMAP optimizer input shape mismatch")
    if not isfinite(initial_learning_rate) or not isfinite(repulsion_strength) or (
        not isfinite(a) or not isfinite(b)
    ):
        raise Error("UMAP optimizer scalar parameters must be finite")
    if n_epochs < 1 or not (initial_learning_rate > Float32(0.0)):
        raise Error("UMAP optimizer needs positive epochs and learning rate")
    if negative_sample_rate < 0 or repulsion_strength < Float32(0.0):
        raise Error("UMAP optimizer negative sampling parameters are invalid")
    if not (a > Float32(0.0)) or not (b > Float32(0.0)):
        raise Error("UMAP optimizer curve parameters must be positive")
    var max_weight = validate_sparse_weights(graph)
    if not (max_weight > Float32(0.0)):
        raise Error("UMAP optimizer graph has no positive edges")
    var embedding = initial_embedding.copy()
    for i in range(len(embedding)):
        if not _finite(embedding[i]):
            raise Error("UMAP optimizer initialization is not finite")
    for epoch in range(n_epochs):
        var alpha = initial_learning_rate * Float32(
            Float64(n_epochs - epoch) / Float64(n_epochs)
        )
        var edge_ordinal = 0
        for head in range(n_samples):
            for edge in range(graph.offsets[head], graph.offsets[head + 1]):
                var tail = Int(graph.indices[edge])
                var weight = graph.values[edge]
                if head == tail or not (weight > Float32(0.0)):
                    continue
                var scaled = Float64(weight) / Float64(max_weight)
                var before = Int(Float64(epoch) * scaled)
                var after = Int(Float64(epoch + 1) * scaled)
                if after <= before:
                    edge_ordinal += 1
                    continue
                var dist_squared = Float32(0.0)
                for c in range(n_components):
                    var delta = embedding[head * n_components + c] - (
                        embedding[tail * n_components + c]
                    )
                    dist_squared += delta * delta
                if dist_squared > Float32(0.0):
                    var dist_pow = Float32(identical_pow64(Float64(dist_squared), Float64(b)))
                    var coeff = -Float32(2.0) * a * b * (
                        dist_pow / dist_squared
                    ) / (a * dist_pow + Float32(1.0))
                    for c in range(n_components):
                        var delta = embedding[head * n_components + c] - (
                            embedding[tail * n_components + c]
                        )
                        var update = alpha * _clip(coeff * delta)
                        embedding[head * n_components + c] += update
                        embedding[tail * n_components + c] -= update
                for negative in range(negative_sample_rate):
                    var counter = (
                        seed
                        ^ (UInt64(epoch) * UInt64(0xD1B54A32D192ED03))
                        ^ (UInt64(edge_ordinal) * UInt64(0x94D049BB133111EB))
                        ^ UInt64(negative)
                    )
                    var other = Int(splitmix64(counter) % UInt64(n_samples))
                    if other == head:
                        continue
                    var neg_dist = Float32(0.0)
                    for c in range(n_components):
                        var delta = embedding[head * n_components + c] - (
                            embedding[other * n_components + c]
                        )
                        neg_dist += delta * delta
                    if neg_dist > Float32(0.0):
                        var neg_pow = Float32(identical_pow64(Float64(neg_dist), Float64(b)))
                        var coeff = Float32(2.0) * repulsion_strength * b / (
                            (Float32(0.001) + neg_dist)
                            * (a * neg_pow + Float32(1.0))
                        )
                        for c in range(n_components):
                            var delta = embedding[head * n_components + c] - (
                                embedding[other * n_components + c]
                            )
                            embedding[head * n_components + c] += (
                                alpha * _clip(coeff * delta)
                            )
                edge_ordinal += 1
    return embedding^


@always_inline
def umap_layout_scalar_checks(
    initial_words: Int,
    graph_samples: Int,
    n_samples: Int,
    n_components: Int,
    n_epochs: Int,
    initial_learning_rate: Float32,
    negative_sample_rate: Int,
    repulsion_strength: Float32,
    a: Float32,
    b: Float32,
) raises:
    """The device layout's scalar refusals, the serial loop's messages in its order
    (`optimize_sparse_layout_identical_on_device`'s own statements, moved here unchanged and inlined into it: lane
    w1008; the density-augmented layout, umap/densmap_fit.mojo, refuses by the same call). `initial_words`: the
    start's length; `graph_samples`: the graph's vertex count."""
    if n_samples < 2 or (n_components < 1 or n_components > 32):
        raise Error("UMAP optimizer supports at least two samples in 1 to 32 dimensions")
    if initial_words != n_samples * n_components or graph_samples != n_samples:
        raise Error("UMAP optimizer input shape mismatch")
    if not isfinite(initial_learning_rate) or not isfinite(repulsion_strength) or (
        not isfinite(a) or not isfinite(b)
    ):
        raise Error("UMAP optimizer scalar parameters must be finite")
    if n_epochs < 1 or not (initial_learning_rate > Float32(0.0)):
        raise Error("UMAP optimizer needs positive epochs and learning rate")
    if negative_sample_rate < 0 or repulsion_strength < Float32(0.0):
        raise Error("UMAP optimizer negative sampling parameters are invalid")
    if not (a > Float32(0.0)) or not (b > Float32(0.0)):
        raise Error("UMAP optimizer curve parameters must be positive")


def optimize_sparse_layout_identical_on_device(
    ctx: DeviceContext,
    initial_embedding: List[Float32],
    graph: SparseFuzzySimplicialGraph,
    n_samples: Int,
    n_components: Int,
    n_epochs: Int,
    initial_learning_rate: Float32,
    negative_sample_rate: Int,
    repulsion_strength: Float32,
    a: Float32,
    b: Float32,
    seed: UInt64,
    there: Int = 0,
) raises -> List[Float32]:
    """The IDENTICAL device optimizer behind the serial loop's refusals (same messages, same order), kernel-matrix row
    `umap_device_optimizer_for`. `there`: umap/optimizer_identical_device.mojo `umap_embedding_home`."""
    umap_layout_scalar_checks(len(initial_embedding), graph.n_samples, n_samples, n_components, n_epochs,
                              initial_learning_rate, negative_sample_rate, repulsion_strength, a, b)
    # The graph's validation, the positive-edge check and the init check run
    # on the device, in this order (`umap_sparse_graph_to_device`).
    return optimize_sparse_layout_identical_device(
        ctx, initial_embedding, graph.offsets, graph.indices, graph.values,
        n_samples, n_components, n_epochs, initial_learning_rate,
        negative_sample_rate, repulsion_strength, a, b, seed, there,
    )


# `_fused_epoch` and `optimize_sparse_layout_fast` (the FAST Jacobi optimizer over the CSR graph) live in
# umap/sparse_optimizer_fast.mojo, a fast-only module: `optimize_sparse_layout` imports it inside its fast branch.


def optimize_sparse_layout(
    ctx: DeviceContext,
    initial_embedding: List[Float32],
    graph: SparseFuzzySimplicialGraph,
    n_samples: Int,
    n_components: Int,
    n_epochs: Int,
    initial_learning_rate: Float32 = Float32(1.0),
    negative_sample_rate: Int = 5,
    repulsion_strength: Float32 = Float32(1.0),
    a: Float32 = Float32(1.57694346),
    b: Float32 = Float32(0.89506088),
    seed: UInt64 = UInt64(0),
    there: Int = 0,
) raises -> List[Float32]:
    # (`there`, lane w1144: below 0 the hand-off slot the embedding is left in, UMAPParams.answer_there)
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        # FAST runs the device Jacobi optimizer at every size (no serial host
        # layout below a row threshold; cpu-gpu-cleanup c-cluster).
        from umap.sparse_optimizer_fast import optimize_sparse_layout_fast
        return optimize_sparse_layout_fast(
            ctx, initial_embedding, graph, n_samples, n_components, n_epochs,
            initial_learning_rate, negative_sample_rate, repulsion_strength,
            a, b, seed, there,
        )
    else:
        return optimize_sparse_layout_identical_on_device(
            ctx, initial_embedding, graph, n_samples, n_components,
            n_epochs, initial_learning_rate, negative_sample_rate,
            repulsion_strength, a, b, seed, there,
        )
