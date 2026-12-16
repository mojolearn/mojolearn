# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Main-thread-only bounded control gate; direct FAST launch uses eight rows."""
from max.gpu.host import DeviceContext
from umap.checks.sparse_estimator_check import bits, fit_case
from umap.graph import fuzzy_simplicial_graph
from umap.host.sparse_graph_host import sparse_fuzzy_simplicial_graph
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from umap.optimizer import optimize_layout
from umap.params import UMAPParams
from umap.sparse_graph import SparseFuzzySimplicialGraph
from umap.sparse_optimizer import optimize_sparse_layout


def _fast_pair(
    ctx: DeviceContext, initial: List[Float32], dense_weights: List[Float32],
    sparse: SparseFuzzySimplicialGraph, learning_rate: Float32, negatives: Int, repulsion: Float32,
) raises:
    """The dense and the CSR optimizer on the eight rows under the controls, compared bit for bit.

    A fast build launches the two FAST optimizers directly (they live in fast-only modules, which an identical
    build never reads). An identical build compares the pair its dispatch runs, the identical device optimizers,
    with the same controls, and prints that the direct FAST launch is not in it: the FAST optimizers are checked
    only by a fast build of this program."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from umap.optimizer_fast import optimize_layout_fast
        from umap.sparse_optimizer_fast import optimize_sparse_layout_fast
        var expected = optimize_layout_fast(
            ctx, initial, dense_weights, 8, 2, 4, learning_rate,
            negatives, repulsion, Float32(1.5), Float32(0.9), UInt64(19),
        )
        var actual = optimize_sparse_layout_fast(
            ctx, initial, sparse, 8, 2, 4, learning_rate,
            negatives, repulsion, Float32(1.5), Float32(0.9), UInt64(19),
        )
        bits(expected, actual, "controls-fast-neg" + String(negatives))
    else:
        var dispatched_dense = optimize_layout(
            ctx, initial, dense_weights, 8, 2, 4,
            initial_learning_rate=learning_rate, negative_sample_rate=negatives,
            repulsion_strength=repulsion, a=Float32(1.5), b=Float32(0.9), seed=UInt64(19),
        )
        var dispatched_sparse = optimize_sparse_layout(
            ctx, initial, sparse, 8, 2, 4,
            initial_learning_rate=learning_rate, negative_sample_rate=negatives,
            repulsion_strength=repulsion, a=Float32(1.5), b=Float32(0.9), seed=UInt64(19),
        )
        bits(dispatched_dense, dispatched_sparse, "controls-identical-neg" + String(negatives))
        print("UMAP_FAST_DIRECT_NOT_IN_THIS_BUILD", "controls-fast-neg" + String(negatives))


def run_checks() raises:  # lane w47-orphans: was main(); its TestSuite entry is checks/native_tests/umap_device_checks.mojo
    with DeviceContext() as ctx:
        var x: List[Float32] = [0, 1, 2.2, 4, 6.5, 10, 14.5, 20]
        for negatives in range(0, 4, 3):
            var params = UMAPParams(
                n_neighbors=3, n_components=2, n_epochs=4, random_seed=UInt64(19),
                learning_rate=Float32(0.5), repulsion_strength=Float32(2),
                negative_sample_rate=negatives,
            )
            fit_case(ctx, x, 8, 1, params, "controls-neg" + String(negatives))
            var indices = List[UInt32]()
            var distances = List[Float32]()
            var initial = List[Float32]()
            for row in range(8):
                indices.append(UInt32(row))
                indices.append(UInt32((row + 1) % 8))
                indices.append(UInt32((row + 7) % 8))
                distances.append(Float32(0))
                distances.append(Float32(1))
                distances.append(Float32(2))
                initial.append(Float32(row) / Float32(8))
                initial.append(Float32((row * 3) % 7) / Float32(8))
            var dense = fuzzy_simplicial_graph(indices, distances, 8, 3, Float32(0.5))
            var sparse = sparse_fuzzy_simplicial_graph(indices, distances, 8, 3, Float32(0.5))
            # A fast build calls FAST directly, avoiding the public small-sample fallback; an identical build
            # compares the identical device pair (`_fast_pair`).
            _fast_pair(ctx, initial, dense.weights, sparse, params.learning_rate, negatives, params.repulsion_strength)
    print("UMAP optimizer controls PASS")
