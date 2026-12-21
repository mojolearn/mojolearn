# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The connectivities graph single linkage hands its MST.

Reference: the `Linkage::PAIRWISE` specialization (`:110-204`) and
`get_distance_graph` (`:222-239`), `cuvs/cpp/src/cluster/detail/connectivities.cuh`
(cuVS `94c2819`). The `Linkage::KNN_GRAPH` specialization (`:60-108`) is NOT
implemented in this rung and is REFUSED BY NAME below; `hierarchy/NOT_IMPLEMENTED.tsv`.

THE DISTANCE STEP, AND WHICH ARM. `pairwise_distances` (`:133-176`) calls
`cuvs::cluster::kmeans::detail::pairwise_distance_kmeans` (`kmeans_common.
cuh:292-322`), which for `L2Expanded`/`L2SqrtExpanded` is
`cuvs::distance::distance<...>`: the expanded identity `||x||^2 + ||y||^2 -
2 x.y` over precomputed row norms. This tree's spelling of that identity is
the one `neighbors/impl/detail/knn_brute_force.mojo:160-202`
already uses for the same reference call:

    FAST       `core/row_norms.row_norm_kernel` -> `core/gemm.gemm_nt` (MAX
               matmul) -> `core/expand_distances.expand_distances_kernel`
    IDENTICAL  `core/row_norms.row_norm_kernel` (pinned fold) ->
               `neighbors/checks/pinned_distance_tile.pinned_distance_
               tile_kernel` (DEVIATION 505: one thread per cell, feature
               axis ascending through `identical_mul_add`/`ftz`, sqrt
               through `identical_sqrt`)

so the weight bytes this lane feeds the MST are pinned by the SAME kernels
the k-NN lane's are, and their pins are gated there. `X` is both operands,
so `z` is exactly symmetric under IDENTICAL: `x_i.x_j` accumulates the same
products in the same order from either side, and `||x_i||^2 + ||x_j||^2`
commutes exactly.

THE SELF-LOOP. `:162-175` sets the diagonal to `numeric_limits<value_t>::
max()` after the distance call, with a `thrust::transform` over the zipped
counting iterator; `self_loop_max_kernel` below is that transform.

THE `nnz` TYPE. The reference has `value_idx nnz = m * m` (`:145`), an `int` that
overflows silently at `m >= 46341`. Refused by name at `pairwise_distances`
rather than inherited.

THE NaN GUARD (DEVIATION 623, `hierarchy/checks/nan_guard.mojo`). After
the self-loop transform the matrix is scanned once and any NaN cell raises
by name. The reference has no such line; this implementation needs it because a computed NaN's
payload is the vendor's (IDENTITY_PATHS row 39) and `linkage_main.mojo`
records these bytes. The clamp inside both distance arms is `if dist <=
0.0: dist = 0.0`, which maps `-0.0` AND every negative cancellation
residue to `+0.0` on every vendor (an IEEE compare, not a hardware
`max`), so no `-0.0` leaves this function either; the MST's `-0.0` gate
therefore plants at `build_sorted_mst` (`linkage_check.mojo`).
"""

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.expand_distances import expand_distances_kernel
from gemm.gemm import fast_gram_output_rows, gemm_nt
from core.row_norms import NORM_TPB, row_norm_kernel
from hierarchy.checks.edge_order import (
    LINK_SAB_NONE,
    LINK_SAB_ROTATE_CONTRACTION,
    LINK_SAB_SKIP_NAN_GUARD,
    LINK_SAB_STD_SQRT,
)
from hierarchy.checks.nan_guard import refuse_nan_distances
from hierarchy.checks.sabotage_tile import sabotage_distance_tile_kernel
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_plan import DevicePlan
from hierarchy.impl.cluster.detail.multi_gpu import hierarchy_device_count, hierarchy_device_plan, pairwise_rows
from neighbors.checks.pinned_distance_tile import (
    PINNED_TILE_TPB,
    pinned_distance_tile_kernel,
    pinned_distance_tile_direct_kernel,
)


comptime LINKAGE_PAIRWISE = 0
comptime LINKAGE_KNN_GRAPH = 1
"""`cuvs/cluster/agglomerative.hpp:40-55` `enum Linkage`."""

comptime DISTANCE_L2_EXPANDED = 0
comptime DISTANCE_L2_SQRT_EXPANDED = 1
comptime DISTANCE_COSINE_EXPANDED = 2
comptime DISTANCE_L1 = 3
"""`cuml/common/distance_type.hpp:14-17`, the values cuML's Python layer
passes (`agglomerative.pyx:36-43`: euclidean/l2 -> L2SqrtExpanded, l1 ->
L1, cosine -> CosineExpanded)."""

comptime PAIRWISE_MAX_ROWS = 46340
"""`m * m` fits their `int nnz` (`connectivities.cuh:145`) only up to here."""

comptime FLOAT32_MAX = Float32(3.4028234663852886e38)

comptime CONN_TPB = 256


def fill_indices2(
    indices: MutPointer[Int32, MutAnyOrigin], m_in: Int32, nnz_in: Int32
):
    """`connectivities.cuh:110-117`. `indices[tid] = tid % m`, in 32-bit
    unsigned arithmetic (`nnz <= PAIRWISE_MAX_ROWS^2 < 2^31`; a 64-bit
    remainder per cell is a long emulated sequence on every GPU)."""
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid >= Int(nnz_in):
        return
    indices.unsafe_store(tid, Int32(UInt32(tid) % UInt32(m_in)))


def indptr_sequence_kernel(
    indptr: MutPointer[Int32, MutAnyOrigin], m_in: Int32
):
    """`thrust::sequence(indptr, indptr + m, 0, m)` (`:150`) and
    `indptr[m] = nnz` (`:152`), one launch."""
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var m = Int(m_in)
    if tid <= m:
        indptr.unsafe_store(tid, Int32(tid * m))


def self_loop_max_kernel(
    data: MutPointer[Float32, MutAnyOrigin], m_in: Int32, nnz_in: Int32
):
    """`connectivities.cuh:162-175`: self-loops get max distance. Theirs
    runs one thread per cell and tests `idx % m == idx / m`; the cells
    written are exactly the diagonal, so this runs one thread per ROW `i`
    and writes cell `i * m + i` (lane/cluster-apple: the per-cell 64-bit
    division over m * m threads was a measurable stage on Apple).
    `nnz_in` is kept for the signature and bounds the store."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var m = Int(m_in)
    if i >= m:
        return
    var idx = i * m + i
    if idx < Int(nnz_in):
        data.unsafe_store(idx, FLOAT32_MAX)


def pairwise_distances(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    metric: Int,
    mut indptr: DeviceBuffer[DType.int32],
    mut indices: DeviceBuffer[DType.int32],
    mut data: DeviceBuffer[DType.float32],
    mut norms: DeviceBuffer[DType.float32],
    tile_tpb: Int = PINNED_TILE_TPB,
    sabotage: Int32 = LINK_SAB_NONE,
    fill_indices: Bool = True,
    nan_guard: Bool = True,
) raises:
    """Reads the device plan once and runs the planned overload below."""
    pairwise_distances(
        hierarchy_device_plan(),
        ctx,
        x,
        m,
        n,
        metric,
        indptr,
        indices,
        data,
        norms,
        tile_tpb,
        sabotage,
        fill_indices,
        nan_guard,
    )


def pairwise_distances(
    dplan: DevicePlan,
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    metric: Int,
    mut indptr: DeviceBuffer[DType.int32],
    mut indices: DeviceBuffer[DType.int32],
    mut data: DeviceBuffer[DType.float32],
    mut norms: DeviceBuffer[DType.float32],
    tile_tpb: Int = PINNED_TILE_TPB,
    sabotage: Int32 = LINK_SAB_NONE,
    fill_indices: Bool = True,
    nan_guard: Bool = True,
) raises:
    """`connectivities.cuh:133-176`. `norms` is the caller's `m`-long
    scratch for the row norms (theirs lives inside `cuvs::distance`);
    `tile_tpb` is the IDENTICAL tile's block size, a scheduling knob the
    check varies to show the bytes do not move. `fill_indices=False`
    (lane/cluster-apple) leaves `indices` untouched, for a caller whose
    solver computes every column as `e % m` (`build_sorted_mst[DENSE=True]`);
    `indices` may then be a one-cell placeholder."""
    if m < 2:
        raise Error(
            "hierarchy.pairwise_distances: n_rows=" + String(m)
            + " < 2; single linkage needs at least two points"
        )
    if m > PAIRWISE_MAX_ROWS:
        raise Error(
            "AgglomerativeClustering: n_rows=" + String(m)
            + " > " + String(PAIRWISE_MAX_ROWS)
            + "; the dense n x n connectivity matrix overflows its 32-bit"
            " index past that. Fit at most " + String(PAIRWISE_MAX_ROWS) + " rows"
        )
    if metric != DISTANCE_L2_SQRT_EXPANDED and metric != DISTANCE_L2_EXPANDED:
        raise Error(
            "AgglomerativeClustering: metric=" + String(metric)
            + " is refused; only the Euclidean distance (1, 'euclidean' or"
            " 'l2') and its square (0) are implemented"
        )
    var devices = hierarchy_device_count(dplan, m, sabotage)
    var nnz = m * m

    # `:147-148`
    if fill_indices:
        ctx.enqueue_function[fill_indices2](
            indices.unsafe_ptr(),
            Int32(m),
            Int32(nnz),
            grid_dim=((nnz + CONN_TPB - 1) // CONN_TPB, 1, 1),
            block_dim=(CONN_TPB, 1, 1),
        )
    # `:150-152`
    ctx.enqueue_function[indptr_sequence_kernel](
        indptr.unsafe_ptr(),
        Int32(m),
        grid_dim=((m + 1 + CONN_TPB - 1) // CONN_TPB, 1, 1),
        block_dim=(CONN_TPB, 1, 1),
    )

    # `:157-160` pairwise_distance_kmeans(X, X, data, metric): the expanded
    # identity over precomputed row norms. ONE BODY'S EXCEPTION (AGENTS.md "One
    # body per operation"; lane w530-t3): this is ||x||^2 + ||y||^2 - 2 x.y, a
    # different formula from the by-difference rows of
    # neighbors/impl/distance/detail/distance_cells.mojo (the body of
    # spatial.distance.cdist / metrics.pairwise_distances), kept because the
    # direct (x - y)^2 tile lost its A/B (MOJOLEARN_GRAPH_DIRECT_DISTANCE, below: grid ge123e6f9, HDBSCAN istella
    # NV 1.76x / AMD 1.70x and taxi 1.14x / 1.16x slower; docs/apple-fast/EXPERIMENTS.md, docs/TOMBSTONES.md);
    # its epilogue is distance_ops.mojo `l2_exp_epilog`, shared with the k-NN
    # tile, and hierarchy/checks/ compares the tile with its float64 reference.
    ctx.enqueue_function[row_norm_kernel](
        norms.unsafe_ptr(),
        x.unsafe_ptr(),
        Int32(n),
        Int32(0),
        grid_dim=(m, 1, 1),
        block_dim=(NORM_TPB, 1, 1),
    )
    var is_sqrt = Int32(1 if metric == DISTANCE_L2_SQRT_EXPANDED else 0)
    var cells = nnz
    # `X` is both operands and `norms` both norm vectors; Mojo refuses one
    # buffer passed twice to a launch, so the second operand is a VIEW of
    # the same memory (what `make_device_matrix_view(X, m, n)` twice is).
    var x_view = x.create_sub_buffer[DType.float32](0, m * n)
    var norms_view = norms.create_sub_buffer[DType.float32](0, m)
    if sabotage == LINK_SAB_ROTATE_CONTRACTION or sabotage == LINK_SAB_STD_SQRT:
        # THE CHECK'S TILE ARMS ONLY: `hierarchy/checks/sabotage_tile.mojo`.
        # The other arms (tie-break, sort, NaN guard) leave the distance
        # step on its production path in both modes.
        ctx.enqueue_function[sabotage_distance_tile_kernel](
            data.unsafe_ptr(),
            x.unsafe_ptr(),
            x_view.unsafe_ptr(),
            norms.unsafe_ptr(),
            norms_view.unsafe_ptr(),
            Int32(m),
            Int32(m),
            Int32(n),
            is_sqrt,
            sabotage,
            grid_dim=((cells + tile_tpb - 1) // tile_tpb, 1, 1),
            block_dim=(tile_tpb, 1, 1),
        )
    else:
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            if devices > 1:
                pairwise_rows(ctx, x, norms, data, m, n, is_sqrt, tile_tpb, devices, dplan)
            else:
                # Tried 2026-10-08 (MOJOLEARN_GRAPH_DIRECT_DISTANCE, run ge123e6f9): (x-y)^2 distances for HDBSCAN's mutual-reachability
                # MST and the linkage tile; NV/AMD hdbscan istella 1.76x/1.70x, taxi 1.14x/1.16x SLOWER -> deleted. Recoverable at
                # main 42d1e42c6; row in docs/apple-fast/EXPERIMENTS.md.
                ctx.enqueue_function[pinned_distance_tile_direct_kernel[False]](
                    data.unsafe_ptr(),
                    x.unsafe_ptr(),
                    x_view.unsafe_ptr(),
                    norms.unsafe_ptr(),
                    norms_view.unsafe_ptr(),
                    Int32(m),
                    Int32(m),
                    Int32(n),
                    is_sqrt,
                    grid_dim=((cells + tile_tpb - 1) // tile_tpb, 1, 1),
                    block_dim=(tile_tpb, 1, 1),
                )
        else:
            # fast-kernels (2026-12-07): several devices in `fast` shard the
            # product `x . x^T` by whole output-row blocks, each owner running
            # the same one-device `gemm_nt` (core/gemm.mojo
            # `fast_gram_output_rows`); the expansion below runs on the root
            # over the gathered rows as on one device. `devices` was read once
            # above; one Int compare per call, outside every kernel loop.
            if not (devices > 1 and fast_gram_output_rows(dplan, ctx, data, x, m, n)):
                gemm_nt(ctx, data, x, x_view, m, m, n)
            ctx.enqueue_function[expand_distances_kernel](
                data.unsafe_ptr(),
                norms.unsafe_ptr(),
                norms_view.unsafe_ptr(),
                Int32(m),
                Int32(m),
                is_sqrt,
                grid_dim=((cells + CONN_TPB - 1) // CONN_TPB, 1, 1),
                block_dim=(CONN_TPB, 1, 1),
            )

    # `:162-175` self-loops get max distance (one thread per row)
    ctx.enqueue_function[self_loop_max_kernel](
        data.unsafe_ptr(),
        Int32(m),
        Int32(nnz),
        grid_dim=((m + CONN_TPB - 1) // CONN_TPB, 1, 1),
        block_dim=(CONN_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = x_view^
    _ = norms_view^
    # NOT THEIRS. DEVIATION 623 (IDENTITY_PATHS row 39): a NaN distance is
    # refused by name here, before any stage is recorded or any gate reads
    # the matrix. `LINK_SAB_SKIP_NAN_GUARD` is the check's arm that lets the
    # NaN through to show what the guard prevents.
    # `nan_guard=False` (fam2-cluster, hdbscan's IDN_HDB_MR_FUSED_GUARD): the
    # caller counts the NaN cells itself, in a pass it already makes over
    # the matrix, and raises this refusal with the same count and words.
    if sabotage != LINK_SAB_SKIP_NAN_GUARD and nan_guard:
        refuse_nan_distances(ctx, data, nnz, "hierarchy.pairwise_distances")


def get_distance_graph(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    metric: Int,
    dist_type: Int,
    c: Int,
    mut indptr: DeviceBuffer[DType.int32],
    mut indices: DeviceBuffer[DType.int32],
    mut data: DeviceBuffer[DType.float32],
    mut norms: DeviceBuffer[DType.float32],
    tile_tpb: Int = PINNED_TILE_TPB,
    sabotage: Int32 = LINK_SAB_NONE,
    fill_indices: Bool = True,
) raises:
    """`connectivities.cuh:222-239`. `indptr` must hold `m + 1`, `indices`
    and `data` `m * m` (the PAIRWISE `resize`s at `:199-200`, done by the
    caller here because Mojo buffers do not resize)."""
    if dist_type == LINKAGE_KNN_GRAPH:
        raise Error(
            "hierarchy.get_distance_graph: Linkage::KNN_GRAPH (connectivity="
            "'knn', c=" + String(c) + ") refused: the knn-graph connectivity and the"
            " cross-component connection it needs are not implemented;"
            " use connectivity='pairwise'"
        )
    if dist_type != LINKAGE_PAIRWISE:
        raise Error(
            "hierarchy.get_distance_graph: unknown Linkage " + String(dist_type)
        )
    pairwise_distances(
        ctx, x, m, n, metric, indptr, indices, data, norms, tile_tpb, sabotage,
        fill_indices,
    )
