# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Single linkage: connectivities -> sorted MST -> dendrogram -> labels.

Reference: `build_dist_linkage` (`:139-205`) and `single_linkage` (`:227-269`),
`cuvs/cpp/src/cluster/detail/single_linkage.cuh` (cuVS `94c2819`).
`build_mr_linkage` (`:50-118`, the mutual-reachability linkage HDBSCAN
uses) is NOT implemented here and is listed in `hierarchy/NOT_IMPLEMENTED.tsv`.
Steps run in the reference's order.

`single_linkage_output` (`cuvs/cluster/agglomerative.hpp`) is the struct of
out-pointers plus `m`, `n_clusters`, `n_leaves`, `n_connected_components`;
this implementation carries the same fields over two caller-owned device buffers.

THE KNOBS THE REFERENCE DOES NOT HAVE. `tile_tpb`, `mst_tpb`, `extract_tpb` are
block sizes (their launches take them from device properties or template
defaults) and `sabotage` selects a check arm; all four default to the
production values and exist so `linkage_check.mojo` can prove the output
bytes do not depend on the first three and DO depend on the pins the
fourth breaks.
"""

from max.gpu.host import DeviceBuffer, DeviceContext

from hierarchy.checks.edge_order import LINK_SAB_NONE
from hierarchy.impl.cluster.detail.agglomerative import (
    EXTRACT_TPB,
    extract_flattened_clusters,
)
from hierarchy.impl.cluster.detail.dendrogram_device import (
    IDN_DENDRO_UNION,
    build_dendrogram_device,
)
from hdbscan.impl.cluster.detail.dendrogram_union import build_dendrogram_union
from hierarchy.impl.cluster.detail.connectivities import (
    DISTANCE_L2_EXPANDED,
    DISTANCE_L2_SQRT_EXPANDED,
    LINKAGE_PAIRWISE,
    get_distance_graph,
)
from hierarchy.impl.cluster.detail.mst import build_sorted_mst
# fast_boruvka.mojo is fast-only: `fast_euclidean_mst` is imported inside `comptime if SL_FAST_BORUVKA` below
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_FAST,
    NUMERIC_IDENTICAL,
)
from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU

# TOMBSTONE: MOJOLEARN_SL_FAST_BORUVKA_OFF (old path: the dense m * m graph on FAST Apple; no A/B recorded) deleted 2026-11-15 by lane/expdel2-11-cluster; code recoverable at da90a32538.
# Restore: git apply experiments/removed/MOJOLEARN_SL_FAST_BORUVKA_OFF.patch; record in docs/TOMBSTONES.md.
comptime SL_FAST_BORUVKA = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
"""FAST on Apple: the PAIRWISE Euclidean MST from Boruvka rounds with the
distances computed on the fly (`fast_boruvka.mojo`) instead of the dense
`m * m` graph, which the M4 cannot allocate from ~38k rows up."""

# TOMBSTONE: MOJOLEARN_IDN_SL_SPARSE_MST (candidate arm: single linkage from HDBSCAN's matrix-free Boruvka, with its IDN_SL_SPARSE_MIN_ROWS knob; no A/B recorded) deleted 2026-11-15 by lane/expdel2-11-cluster; code recoverable at a6f5a0c416.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SL_SPARSE_MST.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (its term here) deleted 2026-11-15 by lane/expdel2-11-cluster; code recoverable at a6f5a0c416.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-11-cluster.patch.

comptime SL_FAST_BORUVKA_MIN_ROWS = 4096 if is_defined[
    "MOJOLEARN_LEGACY_NARROW_SL_BORUVKA"
]() else 1
"""Rows the FAST Boruvka route needs (it takes m > this). Was 4096, just
below the board's 5,000-row tiny shape ("dense as fast at 5,000 rows");
removed as benchmark-tuned on 2026-10-04, replacement UNMEASURED: every
m >= 2 takes the matrix-free route (its buffers are all m-sized; no tile
needs a minimum m). `-D MOJOLEARN_LEGACY_NARROW_SL_BORUVKA` restores 4096.
The `n <= 64` guard at the call sites is the kernel's: the query point is a
register list `InlineArray[Float32, PPT * DMAX]` with DMAX tiers 8..64
(`fast_boruvka.mojo`), so it stays."""
from neighbors.checks.pinned_distance_tile import PINNED_TILE_TPB


@fieldwise_init
struct SingleLinkageOutput(Copyable, Movable):
    """`single_linkage_output<value_idx>` minus the two out-pointers, which
    are the `children` / `labels` buffers the caller passed in."""

    var m: Int
    var n_clusters: Int
    var n_leaves: Int
    var n_connected_components: Int
    var n_boruvka_rounds: Int
    """NOT THEIRS. The Boruvka round count, an integer stage for the card."""


def build_dist_mst(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    c: Int,
    metric: Int,
    dist_type: Int,
    mut mst_rows: DeviceBuffer[DType.int32],
    mut mst_cols: DeviceBuffer[DType.int32],
    mut mst_weights: DeviceBuffer[DType.float32],
    tile_tpb: Int = PINNED_TILE_TPB,
    mst_tpb: Int = 256,
    sabotage: Int32 = LINK_SAB_NONE,
) raises -> Int:
    """`build_dist_linkage`'s first two stages (`single_linkage.cuh:153-191`; lane w702a: their own function, for
    `linkage_fit_host`, whose dendrogram is x_cluster/single_order.mojo's): the m - 1 edges of the minimum spanning
    tree of the rows' distances, sorted by weight. Returns the Boruvka round count."""
    comptime if SL_FAST_BORUVKA:
        from hierarchy.impl.cluster.detail.fast_boruvka import fast_euclidean_mst
        if (
            dist_type == LINKAGE_PAIRWISE
            and sabotage == LINK_SAB_NONE
            and (
                metric == DISTANCE_L2_SQRT_EXPANDED
                or metric == DISTANCE_L2_EXPANDED
            )
            and n <= 64
            and m > SL_FAST_BORUVKA_MIN_ROWS
        ):
            # `core_ptr` is read only on the mutual-reachability arm; a
            # Pointer cannot be null, so it gets `x`'s address.
            var r = fast_euclidean_mst(
                ctx, x, m, n, metric == DISTANCE_L2_SQRT_EXPANDED,
                mst_rows, mst_cols, mst_weights,
                False, x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            )
            return r
    # `:153-168` 1. Construct distance graph. PAIRWISE needs indptr m+1,
    # indices/data m*m (their `resize`s inside the impl, `:199-200`).
    var nnz = m * m
    var indptr = ctx.enqueue_create_buffer[DType.int32](m + 1)
    # the column of cell e is e % m: the DENSE solver computes it, so the
    # m * m index array is neither written nor read (lane/cluster-apple)
    var indices = ctx.enqueue_create_buffer[DType.int32](1)
    var pw_dists = ctx.enqueue_create_buffer[DType.float32](nnz)
    var norms = ctx.enqueue_create_buffer[DType.float32](m)
    get_distance_graph(
        ctx, x, m, n, metric, dist_type, c, indptr, indices, pw_dists, norms,
        tile_tpb, sabotage, fill_indices=False,
    )

    # `:170-191` 2. Construct MST, sorted by weights
    var color = ctx.enqueue_create_buffer[DType.int32](m)
    var n_edges = m - 1
    var rounds = build_sorted_mst[DENSE=True](
        ctx, indptr, indices, pw_dists, m, n,
        mst_rows, mst_cols, mst_weights, color, nnz,
        max_iter=10, mst_tpb=mst_tpb, sabotage=sabotage,
    )
    # `:192` pw_dists.release()
    _ = pw_dists^
    _ = indices^
    _ = indptr^
    _ = norms^
    _ = color^

    return rounds


def single_linkage_clusters_admit(n_clusters: Int, m: Int) raises:
    """`single_linkage.cuh`'s two refusals of n_clusters."""
    if n_clusters > m:
        raise Error(
            "hierarchy.single_linkage: n_clusters must be less than or equal"
            " to the number of data points (n_clusters=" + String(n_clusters)
            + ", n_rows=" + String(m) + ")"
        )
    if n_clusters < 1:
        raise Error(
            "hierarchy.single_linkage: n_clusters=" + String(n_clusters)
            + " < 1 refused by name (their extract_flattened_clusters would"
            " index children at a negative offset)"
        )


def build_dist_linkage(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    c: Int,
    metric: Int,
    dist_type: Int,
    mut mst_rows: DeviceBuffer[DType.int32],
    mut mst_cols: DeviceBuffer[DType.int32],
    mut mst_weights: DeviceBuffer[DType.float32],
    mut out_dendrogram: DeviceBuffer[DType.int32],
    mut out_distances: DeviceBuffer[DType.float32],
    mut out_sizes: DeviceBuffer[DType.int32],
    tile_tpb: Int = PINNED_TILE_TPB,
    mst_tpb: Int = 256,
    sabotage: Int32 = LINK_SAB_NONE,
) raises -> Int:
    """`single_linkage.cuh:139-205`. Returns the Boruvka round count."""
    var rounds = build_dist_mst(
        ctx, x, m, n, c, metric, dist_type, mst_rows, mst_cols, mst_weights, tile_tpb, mst_tpb, sabotage,
    )
    var n_edges = m - 1
    # `:194-204` Perform hierarchical labeling
    # fam2-cluster, IDN_DENDRO_UNION: the same three outputs from one
    # lock-free union launch per level, no flag readback.
    comptime if IDN_DENDRO_UNION:
        build_dendrogram_union(
            ctx, mst_rows, mst_cols, mst_weights, n_edges,
            out_dendrogram, out_distances, out_sizes, drain=True,
        )
    else:
        build_dendrogram_device(
            ctx, mst_rows, mst_cols, mst_weights, n_edges,
            out_dendrogram, out_distances, out_sizes,
        )
    return rounds


def single_linkage(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    metric: Int,
    mut children: DeviceBuffer[DType.int32],
    mut labels: DeviceBuffer[DType.int32],
    c: Int,
    n_clusters: Int,
    dist_type: Int = LINKAGE_PAIRWISE,
    tile_tpb: Int = PINNED_TILE_TPB,
    mst_tpb: Int = 256,
    extract_tpb: Int = EXTRACT_TPB,
    sabotage: Int32 = LINK_SAB_NONE,
) raises -> SingleLinkageOutput:
    """`single_linkage.cuh:227-269`. `children` holds `(m - 1) * 2`,
    `labels` holds `m`."""
    single_linkage_clusters_admit(n_clusters, m)
    var n_edges = m - 1
    var mst_rows = ctx.enqueue_create_buffer[DType.int32](n_edges if n_edges > 0 else 1)
    var mst_cols = ctx.enqueue_create_buffer[DType.int32](n_edges if n_edges > 0 else 1)
    var mst_weights = ctx.enqueue_create_buffer[DType.float32](n_edges if n_edges > 0 else 1)
    var out_delta = ctx.enqueue_create_buffer[DType.float32](n_edges if n_edges > 0 else 1)
    var out_sizes = ctx.enqueue_create_buffer[DType.int32](n_edges if n_edges > 0 else 1)

    var rounds = build_dist_linkage(
        ctx, x, m, n, c, metric, dist_type,
        mst_rows, mst_cols, mst_weights, children, out_delta, out_sizes,
        tile_tpb, mst_tpb, sabotage,
    )

    # `:263`
    extract_flattened_clusters(ctx, labels, children, n_clusters, m, extract_tpb)

    _ = mst_rows^
    _ = mst_cols^
    _ = mst_weights^
    _ = out_delta^
    _ = out_sizes^
    # `:265-268`
    return SingleLinkageOutput(m, n_clusters, m, 1, rounds)
