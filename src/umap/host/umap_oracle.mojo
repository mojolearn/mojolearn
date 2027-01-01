# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""The IDENTICAL UMAP fit and transform on the HOST, with no device (lane
lane/cpu-training-umap-b, 2026-09-14).

WHAT THIS IS. `bindings/_mojolearn_metrics.mojo::umap_fit_transform_binding`
runs `umap/estimator.mojo::fit_transform` ->
`umap/sparse_estimator.mojo::sparse_fit_transform`, and
`umap_transform_binding` runs `umap/transform.mojo::transform`. Both reach a
DeviceContext: the exact k-NN (`neighbors/estimator.mojo::knn_search`), the
spectral initialization (`spectral/impl/spectral_embedding.mojo::
transform_connectivity`, the device Laplacian and Lanczos) and, under
IDENTICAL, the layout optimizer (kernel-matrix row
`umap_device_optimizer_for`, `umap/optimizer_identical_device.mojo`). This
file is a SECOND spelling of that path in the device's order, so the metrics
CPU host binding can serve `UMAP` on a CPU-only install.

THE HOST LOOP IS NOT THE CONTRACT. `umap/sparse_optimizer.mojo::
optimize_sparse_layout_identical_reference` is a Gauss-Seidel sweep; the device fold is
Jacobi over an epoch snapshot and produces DIFFERENT bits
(`checks/kernel_matrix.mojo::umap_device_optimizer_for`). The IDENTICAL
contract on every GPU column is the device fold, so `host_umap_vertex` below
restates `umap_identical_epoch_kernel` vertex by vertex: the snapshot is a
separate buffer, vertex `v` reads only the snapshot and writes only
`destination[v]`, so a serial loop over `v` in any order is the same
function as one thread per vertex.

THE STAGES, EACH WITH THE DEVICE CODE IT MIRRORS

    shape, finiteness   sparse_estimator.mojo:31-40 (params.validate, the
                        shape and finiteness refusals)
    k-NN self-join      knn_search at its defaults (L2, sqrt, the IDENTICAL
                        tiled arm) -> core/knn_host_predict.mojo::
                        host_knn_search at KNN_HOST_METRIC_FROM_IS_SQRT,
                        return_sqrt True (the knn lanes' restatement)
    self first          umap/graph.mojo::canonicalize_self_neighbors
                        (host code, imported; no device)
    fuzzy graph         umap/host/sparse_graph_host.mojo::sparse_fuzzy_simplicial_graph
                        (host code, imported; no device)
    spectral init       sparse_estimator.mojo:67-88 (the positive row-major
                        COO) -> umap/spectral_init.mojo:72-125
                        (MLSpectralEmbeddingParams(n_components + 1,
                        norm_laplacian, drop_first, seed), cuVS's default
                        tolerance 1e-5, then the sign and scale post-pass)
                        -> spectral/host/spectral_oracle.mojo::
                        oracle_embedding (the spectral lanes' restatement of
                        transform_graph)
    curve               umap/curve.mojo::fit_umap_curve (host code, imported)
    optimizer checks    sparse_optimizer.mojo:175-214 (the scalar refusals,
                        validate_sparse_weights, finiteness), then
                        optimizer_identical_device.mojo:387-424 (positive
                        non-self compaction, the symmetry refusal, the
                        flushed scaled weight)
    epoch loop          optimizer_identical_device.mojo:269-363 (neg2ab and
                        rep2b once, the flushed initial upload, alpha per
                        epoch in Float64, the two buffers swapped by parity)
    one vertex          optimizer_identical_device.mojo:116-237
                        (umap_identical_epoch_kernel; the snapshot fold by
                        default, DEVIATION 2668's live row behind the same
                        kernel-matrix row)
    negatives           core/philox.mojo:19-51 (philox4x32_10), counter
                        (e lo, e hi, epoch, slot // 4), key (seed lo, seed hi)
    transform           umap/transform.mojo (the host k-NN above for
                        knn_search_resident; the per-row statements of the
                        device prepare and epoch kernels are
                        umap/transform_rows.mojo, which this column calls
                        itself: tr_row_memberships, tr_row_initialize,
                        tr_row_refine_prep, tr_row_refine_epoch; the epoch
                        count and the curve as in transform())

THE FAULT ARMS are patches: every negative draw of a fit keyed one epoch late
(x_decomp/checks/sabotage/e2e_p2b_options.patch) and an epoch of the
transform's refinement lost (umap/sabotage/w944_transform_epochs.patch).
"""

from std.math import isfinite
from std.memory import bitcast

from checks.kernel_matrix import TARGET_COLUMN, umap_device_optimizer_live_row_for
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_IDENTICAL,
    ftz,
    identical_div,
    identical_exp64,
    identical_log2_64,
    identical_mul,
    identical_mul_add,
    identical_pow,
    identical_pow64,
)
from neighbors.knn_host_words import KNN_HOST_METRIC_FROM_IS_SQRT
from neighbors.seam_knn import seam_host_knn_search  # the nbr stack's whole host search (seam 500), once per search
from spectral.impl.sparse.coo import CooGraph
from umap.curve import fit_umap_curve
from umap.disconnection import (
    UMAP_NAN, UMAP_NO_CUT, umap_cut_weights, umap_fitted_rows, umap_mark_isolated, umap_row_alone,
)
from umap.graph import canonicalize_self_neighbors
from umap.host.pair_metrics_host import host_umap_pair_knn
from umap.pair_metrics import UM_GIVEN, um_served, um_take_given
from umap.params import (
    UMAPParams, UMAP_NEIGHBORS_IVF, UMAP_SPECTRAL_COMPONENTS, UMAP_SPECTRAL_SVD, umap_ivf_plan_seed, umap_layout_epochs,
)
from umap.graph_out import (
    UmapFitOut, umap_graph_capacity, umap_publish_graph, umap_publish_curve, umap_publish_init_notice, umap_strip_row,
    umap_self_first_row,
)
from umap.graph_out import UmapKnnOut, umap_publish_knn  # lane w530-t16: the graph's own intermediates on request
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr
from x_ann.seam_graph import seam_ivf_graph_host  # one whole graph build through the nbr stack's entry
from x_ann.host.ann_host_cells import ann_span, ann_task_count, ann_tasks
from x_ann.knn_graph_plan import knn_graph_plan, KG_METHOD_IVF
from umap.sparse_graph_cells import SparseFuzzySimplicialGraph, _ug_finite as _finite, validate_sparse_weights
from umap.host.sparse_graph_host import (
    host_categorical_intersection,
    host_general_intersection,
    sparse_fuzzy_simplicial_graph,
)
# lane untangle3: the spectral start's solve is the cluster family's (spectral/host/umap_spectral_components_host.mojo),
# reached once per fit's start through its seam
from spectral.seam_umap_spectral import seam_umap_spectral_whole_host_at, seam_umap_spectral_report_host_at
from umap.host.spectral_post_pass_host import host_spectral_post_pass
from umap.host.output_metric_host import _words_f, _words_k, _words_u, host_om_layout, host_om_refine
from umap.output_metric_words import OM_EUCLIDEAN
from umap.spectral_components_math import SpectralInitReport
from umap.host.recursive_host import HostRecLevel, host_rec_coarsen, host_rec_expand
from umap.recursive_cells import REC_FLOOR, REC_SUMS
from umap.host.text_target_host import host_text_intersection
from umap.target_places import UMAP_TARGET_STRING, umap_target_placed, umap_target_places
from umap.transform_rows import (
    TR_FLAGS,
    TR_OK,
    tr_alpha,
    tr_neg2ab,
    tr_raise,
    tr_rep2b,
    tr_row_initialize,
    tr_row_memberships,
    tr_row_refine_epoch,
    tr_row_refine_prep,
    tr_target,
)


#: `UMAP_LIVE_ROW`, `optimizer_identical_device.mojo:96-99`, the same row.
comptime UMAP_HOST_LIVE_ROW = umap_device_optimizer_live_row_for[
    TARGET_COLUMN, GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
]()
# TOMBSTONE: MOJOLEARN_UMAP_LIVE_BOTH_ARM (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at 6eba6fdae9.
# Restore: git apply experiments/removed/MOJOLEARN_UMAP_LIVE_BOTH_ARM.patch; record in docs/TOMBSTONES.md.

# ---------------------------------------------------------------------------
# Small helpers, restated (their files import device modules)
# ---------------------------------------------------------------------------

# The clip (umap/layout_cells.mojo) and the Philox4x32-10 draw (core/philox4x32.mojo) are leaves with no device import,
# read by both columns; imported under the names this file's vertices call.
from core.philox4x32 import philox4x32_10 as host_philox4x32_10
from umap.layout_cells import umap_clip as _clip


# ---------------------------------------------------------------------------
# The fit's graph and initialization
# ---------------------------------------------------------------------------


def host_umap_ivf_self_knn(
    x_rowmajor: List[Float32], n: Int, d: Int, params: UMAPParams,
    mut distances: List[Float32], mut indices: List[UInt32],
) raises -> Bool:
    """umap/ivf_neighbors.mojo `umap_ivf_self_knn_device` on the host: the
    same plan, `ivf_graph_host` (the device graph's words), then each row's
    self first and the `identical_sqrt` roots after it (rows split across
    the host's cores). False (nothing written) when the plan is exact or a
    probe pool is short."""
    var kk = params.n_neighbors - 1
    var plan = knn_graph_plan(n, d, kk, KG_METHOD_IVF, params.ivf_lists, params.ivf_probes,
                              umap_ivf_plan_seed(params))
    if plan.method != KG_METHOD_IVF:
        return False
    var total = n * kk
    var nn_d = List[Float32](length=max(total, 1), fill=Float32(0.0))
    var nn_i = List[Int32](length=max(total, 1), fill=Int32(0))
    var xp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(x_rowmajor.unsafe_ptr()))
    var sdp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(nn_d.unsafe_ptr()))
    var sip = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(nn_i.unsafe_ptr()))
    if not seam_ivf_graph_host(xp, n, d, kk, plan.n_lists, plan.n_probes, plan.seed_off, sdp, sip):
        _ = len(x_rowmajor)
        _ = len(nn_d)
        _ = len(nn_i)
        return False
    var ddp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(distances.unsafe_ptr()))
    var dip = MutPointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(indices.unsafe_ptr()))
    var k = kk + 1
    var tasks = ann_task_count(n, k)

    def row_task(t: Int) {imm}:
        var span = ann_span(t, tasks, n)
        for r in range(span[0], span[1]):  # this task's rows (the device kernel's thread; the one body)
            umap_self_first_row(sdp, sip, ddp, dip, r, kk)

    ann_tasks(row_task, tasks)
    _ = len(x_rowmajor)  # every pointer above reads these lists through the tasks
    _ = len(nn_d)
    _ = len(nn_i)
    _ = len(distances)
    _ = len(indices)
    return True


def host_umap_self_knn(
    x_rowmajor: List[Float32], n_samples: Int, n_features: Int, params: UMAPParams,
    mut distances: List[Float32], mut indices: List[UInt32],
) raises:
    """The fit's validated self-first n x n_neighbors k-NN into the caller's
    lists (`sparse_fuzzy_graph_knn_device`'s buffers on return): the IVF
    graph when asked and planned (`host_umap_ivf_self_knn`), else the host
    k-NN restatement; the self-first adapter after either (a no-op on the IVF
    form, as the device's canonicalize pass is). `params.validate` is the
    CALLER'S (both callers run it first, before they size these lists: one
    validation per graph, as before this function was split out)."""
    if n_features < 1 or len(x_rowmajor) != n_samples * n_features:
        raise Error("UMAP input does not match its declared shape")
    for i in range(len(x_rowmajor)):
        if not isfinite(x_rowmajor[i]):
            raise Error("UMAP input coordinates must be finite")
    if not (params.neighbors == UMAP_NEIGHBORS_IVF and host_umap_ivf_self_knn(
        x_rowmajor, n_samples, n_features, params, distances, indices
    )):
        _host_search_metric(
            x_rowmajor, n_samples, x_rowmajor, n_samples, n_features, params.n_neighbors, params, distances, indices)
    canonicalize_self_neighbors(indices, distances, n_samples, params.n_neighbors)


def _host_search_metric(
    x: List[Float32], n: Int, q: List[Float32], nq: Int, d: Int, k: Int, params: UMAPParams,
    mut distances: List[Float32], mut indices: List[UInt32],
) raises:
    """The k nearest of the n rows `x` for each row of `q`, under the metric of `params`: the host k-NN search, or for a
    metric it does not measure umap/pair_metrics.mojo's."""
    if um_served(params.metric):
        host_umap_pair_knn(x, n, q, nq, d, k, params.metric, params.metric_values, distances, indices)
    elif params.metric == UM_GIVEN:  # (precomputed_knn: the caller's own k-NN, no search)
        um_take_given(params.metric_values, nq * k, Int(distances.unsafe_ptr()), Int(indices.unsafe_ptr()))
        _ = len(distances) + len(indices)
    else:
        seam_host_knn_search(
            x, n, q, nq, d, k,
            KNN_HOST_METRIC_FROM_IS_SQRT if params.metric == -1 else params.metric, True, distances, indices,
            params.metric_arg,
        )


def host_umap_fuzzy_graph(
    x_rowmajor: List[Float32], n_samples: Int, n_features: Int, params: UMAPParams
) raises -> SparseFuzzySimplicialGraph:
    """`sparse_fuzzy_graph_from_data`, `sparse_estimator.mojo:24-64`, with
    the device k-NN replaced by its host restatement."""
    params.validate(n_samples)  # before the n x n_neighbors lists are sized
    var distances = List[Float32](length=n_samples * params.n_neighbors, fill=Float32(0.0))
    var indices = List[UInt32](length=n_samples * params.n_neighbors, fill=UInt32(0))
    host_umap_self_knn(x_rowmajor, n_samples, n_features, params, distances, indices)
    return sparse_fuzzy_simplicial_graph(
        indices^, distances^, n_samples, params.n_neighbors, params.set_op_mix_ratio,
        params.local_connectivity, params.disconnection,
    )


def host_umap_neighbors_graph(
    x_rowmajor: List[Float32], n_samples: Int, n_features: Int, params: UMAPParams,
    dist_indptr: Int, dist_indices: Int, dist_data: Int, conn: UmapFitOut,
) raises -> Int:
    """umap/sparse_estimator.mojo `umap_neighbors_graph_device` on the host:
    the same k-NN and graph (`host_umap_self_knn`, the CPU builder), the
    fuzzy set into `conn`, the k-NN with self dropped into the distances CSR
    (rows split across the host's cores). Returns the connectivities' edge
    count."""
    params.validate(n_samples)  # before the n x n_neighbors lists are sized
    var n = n_samples
    var k = params.n_neighbors
    var distances = List[Float32](length=n * k, fill=Float32(0.0))
    var indices = List[UInt32](length=n * k, fill=UInt32(0))
    host_umap_self_knn(x_rowmajor, n, n_features, params, distances, indices)
    var edges = 0
    if conn.indptr != 0:  # (sweep w1163: a call that asks the distances alone builds no fuzzy set)
        # the builder borrows the lists: they are passed as they are (lane zero-cost-existing-1)
        var graph = sparse_fuzzy_simplicial_graph(
            indices, distances, n, k, params.set_op_mix_ratio, params.local_connectivity,
        )
        umap_publish_graph(graph, umap_graph_capacity(n, k, 0, k), conn)
        edges = len(graph.indices)
    var sdp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(distances.unsafe_ptr()))
    var sip = MutPointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(indices.unsafe_ptr()))
    var op = MutPointer[Int64, MutAnyOrigin](unsafe_from_address=dist_indptr)
    var oi = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=dist_indices)
    var od = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=dist_data)
    var tasks = ann_task_count(n + 1, k)

    def strip_task(t: Int) {imm}:
        var span = ann_span(t, tasks, n + 1)
        for r in range(span[0], span[1]):  # this task's rows (the device strip kernel's thread; umap_strip_row, the one body)
            umap_strip_row(sdp, sip, op, oi, od, r, n, k)

    ann_tasks(strip_task, tasks)
    _ = len(distances)  # the pointers above read these lists through the tasks
    _ = len(indices)
    return edges


# host_validate_sparse_weights: deleted by lane dedup-core (2026-12-10); the one body is
# umap/sparse_graph_cells.mojo `validate_sparse_weights` (this copy was byte-identical).


def host_umap_spectral_initialize(
    graph: SparseFuzzySimplicialGraph, n_components: Int, seed: UInt64, truncated_svd: Bool = False
) raises -> List[Float32]:
    """THE DEFAULT START (UMAP_SPECTRAL_WHOLE), or with `truncated_svd` UMAP_SPECTRAL_SVD's, on the host:
    `sparse_spectral_initialize`, `sparse_estimator.mojo`, then
    `spectral_initialize_device_coo`, `spectral_init.mojo`, over the host
    `transform_graph` (`oracle_embedding` at cuVS's default tolerance).
    The 0f0842675b statements in their order (lane umap-optin-1, 2026-11-28:
    restored; the graph's refusals and COO are `_host_spectral_coo`, shared
    with the opt-in form): one eigen solve of the whole graph, no
    connected-component labelling."""
    var coo = _host_spectral_coo(graph, n_components)
    var n_samples = graph.n_samples
    # lane untangle3 (untangle2-map-AUDIT I): the whole graph's solve (`oracle_embedding`, the embedding's copy and its
    # shape check: these statements, moved unchanged to spectral/host/umap_spectral_components_host.mojo
    # `host_spectral_initialize_whole`) once per fit's start through the cluster family's seam, the graph and the
    # embedding by address
    var embedding = List[Float32]()
    seam_umap_spectral_whole_host_at(Int(Pointer(to=coo)), Int(Pointer(to=embedding)), n_samples,
                                     n_components, seed, truncated_svd)
    _ = coo.n  # the solve read the graph through its address
    # The device post-pass's host column: umap/host/spectral_post_pass_host.mojo.
    host_spectral_post_pass(embedding, n_samples, n_components, seed)
    return embedding^


def host_umap_spectral_initialize_report(
    graph: SparseFuzzySimplicialGraph, n_components: Int, seed: UInt64
) raises -> SpectralInitReport:
    """THE OPT-IN START (UMAP_SPECTRAL_COMPONENTS, `init="multi_component"`)
    on the host: `sparse_spectral_initialize_report`, `sparse_estimator.mojo`:
    the graph's refusals and positive COO (`_host_spectral_coo`), then the
    device route's host column (`host_spectral_initialize_report`: the
    connected components first, then umap-learn's multi-component layout,
    bounded solves and the stated fallback; one component is the host
    `transform_graph`, `oracle_embedding` at cuVS's default tolerance, with
    its errors). Nothing is printed from native code: the fit publishes the
    fallback count for its caller's UserWarning (umap/graph_out.mojo)."""
    var coo = _host_spectral_coo(graph, n_components)
    # lane untangle3: the components report's solve (spectral/host/umap_spectral_components_host.mojo, moved there
    # unchanged) once per fit's start through the cluster family's seam, the graph and the report by address
    var report = SpectralInitReport(List[Float32](), 0, 0, 0, 0, 0, String())
    seam_umap_spectral_report_host_at(Int(Pointer(to=coo)), Int(Pointer(to=report)), n_components, seed)
    _ = coo.n  # the solve read the graph through its address
    return report^


def _host_spectral_coo(graph: SparseFuzzySimplicialGraph, n_components: Int) raises -> CooGraph:
    """The spectral start's refusals and positive row-major COO, the one
    body of the default and the opt-in start (the 0f0842675b statements of
    `host_umap_spectral_initialize` up to its solve, in their order)."""
    _ = validate_sparse_weights(graph)
    var rows = List[Int32]()
    var cols = List[Int32]()
    var vals = List[Float32]()
    for row in range(graph.n_samples):
        for edge in range(graph.offsets[row], graph.offsets[row + 1]):
            var value = graph.values[edge]
            if value > Float32(0.0):
                rows.append(Int32(row))
                cols.append(Int32(graph.indices[edge]))
                vals.append(value)
    if len(vals) == 0:
        raise Error("UMAP spectral graph has no edges")
    var n_samples = graph.n_samples
    var coo = CooGraph(n_samples, rows^, cols^, vals^)
    if n_components < 1 or n_components > 32:
        raise Error("UMAP spectral initialization supports 1 to 32 output dimensions")
    if n_samples < 2 * n_components + 4:
        raise Error("UMAP spectral initialization has too few samples")
    if coo.n != n_samples:
        raise Error("UMAP spectral COO shape disagrees with n_samples")
    # transform_graph's value refusals, spectral_embedding.mojo:328-339.
    for i in range(coo.nnz()):
        var v = coo.vals[i]
        if not isfinite(v):
            raise Error(
                "spectral: connectivity_graph has a non-finite value at entry "
                + String(i) + " -- refused by name"
            )
        if v < Float32(0.0):
            raise Error(
                "spectral: connectivity_graph has a negative value at entry "
                + String(i) + " -- refused by name (sqrt of a negative degree is NaN in theirs)"
            )
    return coo^


# ---------------------------------------------------------------------------
# The device optimizer on the host
# ---------------------------------------------------------------------------


def _csr_weight_at(
    offsets: List[Int], indices: List[UInt32], values: List[Float32], row: Int, col: Int
) -> Float32:
    """`_csr_weight_at`, `optimizer_identical_device.mojo:370-384`."""
    var lo = offsets[row]
    var hi = offsets[row + 1]
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        if Int(indices[mid]) < col:
            lo = mid + 1
        else:
            hi = mid
    if lo < offsets[row + 1] and Int(indices[lo]) == col:
        return values[lo]
    return Float32(0.0)


def host_umap_vertex[C: Int](
    source: List[Float32],
    row_offsets: List[UInt32],
    tails: List[UInt32],
    scaled: List[Float32],
    mut destination: List[Float32],
    v: Int,
    n: Int,
    epoch: Int,
    alpha: Float32,
    rate: Int,
    neg2ab: Float32,
    rep2b: Float32,
    a: Float32,
    b: Float32,
    seed: UInt64,
):
    """`umap_identical_epoch_kernel[C]` at thread `v`,
    `optimizer_identical_device.mojo:116-237`, in the same statement order."""
    var epoch_f = Float32(epoch)
    var next_f = Float32(epoch + 1)
    var draw_epoch = epoch
    var epoch_u = UInt32(draw_epoch)
    var n_u = UInt32(n)
    var key = SIMD[DType.uint32, 2](UInt32(seed & 0xFFFFFFFF), UInt32((seed >> 32) & 0xFFFFFFFF))
    var x = SIMD[DType.float32, 4](0.0)
    var acc = SIMD[DType.float32, 4](0.0)
    comptime for c in range(C):
        x[c] = source[v * C + c]
    var begin = Int(row_offsets[v])
    var end = Int(row_offsets[v + 1])
    for e in range(begin, end):
        var s = scaled[e]
        if Int(next_f * s) <= Int(epoch_f * s):
            continue
        var u = Int(tails[e])
        var delta = SIMD[DType.float32, 4](0.0)
        var d2 = Float32(0.0)
        comptime for c in range(C):
            delta[c] = ftz(x[c] - source[u * C + c])
            d2 = ftz(identical_mul_add(delta[c], delta[c], d2))
        if d2 > Float32(0.0):
            var dp = identical_pow(d2, b)
            var coeff = identical_div(
                identical_mul(neg2ab, identical_div(dp, d2)),
                ftz(identical_mul_add(a, dp, Float32(1.0))),
            )
            comptime for c in range(C):
                var g = ftz(identical_mul(alpha, _clip(ftz(identical_mul(coeff, delta[c])))))
                comptime if UMAP_HOST_LIVE_ROW:
                    x[c] = ftz(x[c] + g)
                    acc[c] = ftz(acc[c] + g)
                else:
                    acc[c] = ftz(acc[c] + g)
                    acc[c] = ftz(acc[c] + g)
        var draw = SIMD[DType.uint32, 4](0)
        for j in range(rate):
            var lane = j & 3
            if lane == 0:
                draw = host_philox4x32_10(
                    SIMD[DType.uint32, 4](
                        UInt32(e & 0xFFFFFFFF),
                        UInt32((e >> 32) & 0xFFFFFFFF),
                        epoch_u,
                        UInt32(j >> 2),
                    ),
                    key,
                )
            var other = Int(draw[lane] % n_u)
            if other == v:
                continue
            var nd = SIMD[DType.float32, 4](0.0)
            var n2 = Float32(0.0)
            comptime for c in range(C):
                nd[c] = ftz(x[c] - source[other * C + c])
                n2 = ftz(identical_mul_add(nd[c], nd[c], n2))
            if n2 > Float32(0.0):
                var np_ = identical_pow(n2, b)
                var coeff = identical_div(
                    rep2b,
                    identical_mul(
                        ftz(Float32(0.001) + n2),
                        ftz(identical_mul_add(a, np_, Float32(1.0))),
                    ),
                )
                comptime for c in range(C):
                    comptime if UMAP_HOST_LIVE_ROW:
                        x[c] = ftz(x[c] + ftz(identical_mul(alpha, _clip(ftz(identical_mul(coeff, nd[c]))))))
                    else:
                        acc[c] = ftz(acc[c] + ftz(identical_mul(alpha, _clip(ftz(identical_mul(coeff, nd[c]))))))
    comptime for c in range(C):
        destination[v * C + c] = ftz(x[c] + acc[c])


def host_umap_vertex_rt(
    source: List[Float32],
    row_offsets: List[UInt32],
    tails: List[UInt32],
    scaled: List[Float32],
    mut destination: List[Float32],
    v: Int,
    n: Int,
    epoch: Int,
    alpha: Float32,
    rate: Int,
    neg2ab: Float32,
    rep2b: Float32,
    a: Float32,
    b: Float32,
    seed: UInt64,
    C: Int,
):
    """`umap_identical_epoch_kernel_rt` at thread `v` (DEVIATION 5322): the
    comptime vertex with the dimension read at run time, the rows in local
    arrays of UMAP_RT_WIDTH."""
    var epoch_f = Float32(epoch)
    var next_f = Float32(epoch + 1)
    var draw_epoch = epoch
    var epoch_u = UInt32(draw_epoch)
    var n_u = UInt32(n)
    var key = SIMD[DType.uint32, 2](UInt32(seed & 0xFFFFFFFF), UInt32((seed >> 32) & 0xFFFFFFFF))
    var x = Array[Float32, 32](fill=Float32(0.0))
    var acc = Array[Float32, 32](fill=Float32(0.0))
    for c in range(C):
        x[c] = source[v * C + c]
    var begin = Int(row_offsets[v])
    var end = Int(row_offsets[v + 1])
    for e in range(begin, end):
        var s = scaled[e]
        if Int(next_f * s) <= Int(epoch_f * s):
            continue
        var u = Int(tails[e])
        var delta = Array[Float32, 32](fill=Float32(0.0))
        var d2 = Float32(0.0)
        for c in range(C):
            delta[c] = ftz(x[c] - source[u * C + c])
            d2 = ftz(identical_mul_add(delta[c], delta[c], d2))
        if d2 > Float32(0.0):
            var dp = identical_pow(d2, b)
            var coeff = identical_div(
                identical_mul(neg2ab, identical_div(dp, d2)),
                ftz(identical_mul_add(a, dp, Float32(1.0))),
            )
            for c in range(C):
                var g = ftz(identical_mul(alpha, _clip(ftz(identical_mul(coeff, delta[c])))))
                comptime if UMAP_HOST_LIVE_ROW:
                    x[c] = ftz(x[c] + g)
                    acc[c] = ftz(acc[c] + g)
                else:
                    acc[c] = ftz(acc[c] + g)
                    acc[c] = ftz(acc[c] + g)
        var draw = SIMD[DType.uint32, 4](0)
        for j in range(rate):
            var lane = j & 3
            if lane == 0:
                draw = host_philox4x32_10(
                    SIMD[DType.uint32, 4](
                        UInt32(e & 0xFFFFFFFF),
                        UInt32((e >> 32) & 0xFFFFFFFF),
                        epoch_u,
                        UInt32(j >> 2),
                    ),
                    key,
                )
            var other = Int(draw[lane] % n_u)
            if other == v:
                continue
            var nd = Array[Float32, 32](fill=Float32(0.0))
            var n2 = Float32(0.0)
            for c in range(C):
                nd[c] = ftz(x[c] - source[other * C + c])
                n2 = ftz(identical_mul_add(nd[c], nd[c], n2))
            if n2 > Float32(0.0):
                var np_ = identical_pow(n2, b)
                var coeff = identical_div(
                    rep2b,
                    identical_mul(
                        ftz(Float32(0.001) + n2),
                        ftz(identical_mul_add(a, np_, Float32(1.0))),
                    ),
                )
                for c in range(C):
                    comptime if UMAP_HOST_LIVE_ROW:
                        x[c] = ftz(x[c] + ftz(identical_mul(alpha, _clip(ftz(identical_mul(coeff, nd[c]))))))
                    else:
                        acc[c] = ftz(acc[c] + ftz(identical_mul(alpha, _clip(ftz(identical_mul(coeff, nd[c]))))))
    for c in range(C):
        destination[v * C + c] = ftz(x[c] + acc[c])


def host_optimize_csr_layout(
    initial: List[Float32],
    row_offsets: List[UInt32],
    tails: List[UInt32],
    scaled: List[Float32],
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
    """`optimize_csr_layout_identical_device`,
    `optimizer_identical_device.mojo:269-363`: the refusals, the flushed
    upload, one host loop over every vertex per epoch into the other buffer."""
    if n_samples < 2 or (n_components < 1 or n_components > 32):
        raise Error("UMAP device optimizer supports 1 to 32 dimensions")
    if len(initial) != n_samples * n_components or len(row_offsets) != n_samples + 1:
        raise Error("UMAP device optimizer input shape mismatch")
    if len(tails) != len(scaled) or len(tails) == 0:
        raise Error("UMAP device optimizer graph has no non-self edges")
    if n_samples > 2147483647 or n_epochs > 2147483647 or negative_rate > 2147483647:
        raise Error("UMAP device optimizer scalar exceeds kernel Int32 range")
    if len(tails) > 4294967295:
        raise Error("UMAP device optimizer edge count exceeds CSR UInt32 range")
    if n_epochs < 1 or not (learning_rate > Float32(0.0)) or negative_rate < 0:
        raise Error("UMAP device optimizer parameters are invalid")
    var neg2ab = -Float32(2.0) * a * b
    var rep2b = Float32(2.0) * repulsion * b
    var first = List[Float32]()
    for i in range(len(initial)):
        first.append(ftz(initial[i]))
    var second = List[Float32](length=len(initial), fill=Float32(0.0))
    for epoch in range(n_epochs):
        var alpha = learning_rate * Float32(Float64(n_epochs - epoch) / Float64(n_epochs))
        if epoch % 2 == 0:
            host_umap_epoch(first, row_offsets, tails, scaled, second, n_samples, n_components, epoch, alpha,
                            negative_rate, neg2ab, rep2b, a, b, seed)
        else:
            host_umap_epoch(second, row_offsets, tails, scaled, first, n_samples, n_components, epoch, alpha,
                            negative_rate, neg2ab, rep2b, a, b, seed)
    if n_epochs % 2 == 0:
        return first^
    return second^


@always_inline
def host_umap_epoch(
    source: List[Float32],
    row_offsets: List[UInt32],
    tails: List[UInt32],
    scaled: List[Float32],
    mut destination: List[Float32],
    n_samples: Int,
    n_components: Int,
    epoch: Int,
    alpha: Float32,
    negative_rate: Int,
    neg2ab: Float32,
    rep2b: Float32,
    a: Float32,
    b: Float32,
    seed: UInt64,
):
    """ONE EPOCH of the layout on the host: every vertex of the snapshot `source` into `destination`, the 2-D or 3-D
    vertex, else the vertex of a width read at run time (`host_optimize_csr_layout`'s own statements, moved here and
    inlined into it, the parity test once an epoch where it stood once a vertex: lane w1008). The second caller is
    the density-augmented layout (umap/host/densmap_host.mojo), whose epochs before the density term are these.
    The vertices are split across the host's cores in contiguous tasks (one loop on the calling thread before): a
    vertex reads the snapshot and writes its own row, so the split moves no word. The width is tested once a task."""
    var tasks = ann_task_count(n_samples, (len(tails) // n_samples + 1) * (n_components + 8) * (negative_rate + 2))

    def moves(t: Int) {imm source, imm row_offsets, imm tails, imm scaled, mut destination, imm n_samples, imm n_components,
                       imm epoch, imm alpha, imm negative_rate, imm neg2ab, imm rep2b, imm a, imm b, imm seed, imm tasks}:
        var span = ann_span(t, tasks, n_samples)
        if n_components == 2:
            for v in range(span[0], span[1]):  # this task's vertices
                host_umap_vertex[2](
                    source, row_offsets, tails, scaled, destination, v, n_samples,
                    epoch, alpha, negative_rate, neg2ab, rep2b, a, b, seed,
                )
        elif n_components == 3:
            for v in range(span[0], span[1]):  # this task's vertices
                host_umap_vertex[3](
                    source, row_offsets, tails, scaled, destination, v, n_samples,
                    epoch, alpha, negative_rate, neg2ab, rep2b, a, b, seed,
                )
        else:
            for v in range(span[0], span[1]):  # this task's vertices
                host_umap_vertex_rt(
                    source, row_offsets, tails, scaled, destination, v, n_samples,
                    epoch, alpha, negative_rate, neg2ab, rep2b, a, b, seed, n_components,
                )

    host_parallelize(moves, tasks)


def host_optimize_sparse_layout(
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
) raises -> List[Float32]:
    """`optimize_sparse_layout_identical_on_device`,
    `sparse_optimizer.mojo:175-214` (the refusals in its order), then
    `optimize_sparse_layout_identical_device`,
    `optimizer_identical_device.mojo:387-424` (the compaction)."""
    var row_offsets = List[UInt32]()
    var tails = List[UInt32]()
    var scaled = List[Float32]()
    host_umap_layout_graph(initial_embedding, graph, n_samples, n_components, n_epochs, initial_learning_rate,
                           negative_sample_rate, repulsion_strength, a, b, row_offsets, tails, scaled)
    return host_optimize_csr_layout(
        initial_embedding, row_offsets, tails, scaled, n_samples, n_components,
        n_epochs, initial_learning_rate, negative_sample_rate, repulsion_strength,
        a, b, seed,
    )


@always_inline
def host_umap_layout_graph(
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
    mut row_offsets: List[UInt32],
    mut tails: List[UInt32],
    mut scaled: List[Float32],
) raises:
    """THE LAYOUT'S REFUSALS AND ITS GRAPH on the host: the scalar refusals in the device's order and words, the
    graph's validation, the start's finite test, then the kept edges (positive, off the diagonal, symmetric) in row
    major order with each weight over the greatest, flushed, appended to the three empty lists
    (`host_optimize_sparse_layout`'s own statements, moved here and inlined into it: lane w1008; the
    density-augmented layout, umap/host/densmap_host.mojo, starts from the same call)."""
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
    for i in range(len(initial_embedding)):
        if not _finite(initial_embedding[i]):
            raise Error("UMAP optimizer initialization is not finite")
    row_offsets.append(UInt32(0))
    for head in range(n_samples):
        for edge in range(graph.offsets[head], graph.offsets[head + 1]):
            var tail = Int(graph.indices[edge])
            var weight = graph.values[edge]
            if head == tail or not (weight > Float32(0.0)):
                continue
            if weight != _csr_weight_at(graph.offsets, graph.indices, graph.values, tail, head):
                raise Error("UMAP device optimizer requires symmetric weights")
            tails.append(UInt32(tail))
            scaled.append(ftz(Float32(Float64(weight) / Float64(max_weight))))
        row_offsets.append(UInt32(len(tails)))


def host_supervise_graph(
    graph: SparseFuzzySimplicialGraph, target: List[Float32], n_samples: Int,
    target_kind: Int, target_dims: Int, target_n_neighbors: Int, target_weight: Float32, seed: UInt64,
    target_metric: Int, target_arg: Float32,
) raises -> SparseFuzzySimplicialGraph:
    """`supervise_graph`, `sparse_estimator.mojo`, with the target's k-NN on
    the host (the set operations are the host column's `host_*` in
    `umap/host/sparse_graph_host.mojo`, over the per-cell statements the
    device kernels share)."""
    if target_kind == 1 or umap_target_placed(target_metric):
        var far = Float64(1.0e12)
        if target_weight < Float32(1.0):
            far = Float64(2.5) * (Float64(1.0) / (Float64(1.0) - Float64(target_weight)))
        if target_kind == 1:
            return host_categorical_intersection(graph, target, far)
        if target_metric == UMAP_TARGET_STRING:
            return host_text_intersection(graph, target, far)
        return host_categorical_intersection[True](graph, umap_target_places(target, target_dims, target_metric), far)
    var tp = UMAPParams(n_neighbors=target_n_neighbors, n_components=2, random_seed=seed, metric=target_metric,
                        metric_arg=target_arg)
    var tgraph = host_umap_fuzzy_graph(target, n_samples, target_dims, tp)
    return host_general_intersection(graph, tgraph, target_weight)


def _host_fitted_graph(
    var graph: SparseFuzzySimplicialGraph, n_samples: Int, params: UMAPParams, target: List[Float32],
    target_kind: Int, target_dims: Int, target_n_neighbors: Int, target_weight: Float32, fit_out: UmapFitOut,
) raises -> SparseFuzzySimplicialGraph:
    """`_fitted_graph`, `sparse_estimator.mojo`, on the host: the one body
    of the fit and of `host_umap_fit_graph`. A fit that asks no graph runs
    the release's statements plus the one `indptr` test (lane
    zero-cost-existing-1)."""
    if target_kind != 0:
        var tk = target_n_neighbors if target_n_neighbors > 0 else params.n_neighbors
        graph = host_supervise_graph(
            graph, target, n_samples, target_kind, target_dims, tk, target_weight, params.random_seed,
            params.target_metric, params.target_arg,
        )
    if fit_out.indptr != 0:
        var tkp = target_n_neighbors if target_n_neighbors > 0 else params.n_neighbors
        umap_publish_graph(graph, umap_graph_capacity(n_samples, params.n_neighbors, target_kind, tkp), fit_out)
    if params.isolated_at != 0:  # a cut fit (umap/disconnection.mojo): its rows without an edge, for the entry
        umap_mark_isolated(graph.offsets, params.isolated_at)
    return graph^


def host_umap_fit_graph(
    x_rowmajor: List[Float32], n_samples: Int, n_features: Int, params: UMAPParams, target: List[Float32],
    target_kind: Int, target_dims: Int, target_n_neighbors: Int, target_weight: Float32, dst: UmapFitOut,
    knn: UmapKnnOut,
) raises -> Int:
    """`umap_fit_graph`, `sparse_estimator.mojo`, on the host (UMAP_OP_FIT_GRAPH,
    `UMAP.graph_` read after a fit): the fit's graph body and supervised
    intersection, no start and no layout. Returns the edge count. The
    parameters are validated once, by `host_umap_fuzzy_graph`, and the shape
    once, by `host_umap_self_knn` (the same refusals; lane
    zero-cost-existing-1: they ran twice). `knn` (lane w530-t16; none: not
    asked, the statements above unchanged): the same k-NN and graph build kept
    in this call's lists and published with the graph's rhos and sigmas
    (`umap_publish_knn`) before the supervised intersection."""
    if knn.asked():
        params.validate(n_samples)  # before the n x n_neighbors lists are sized (`host_umap_fuzzy_graph`'s order)
        var kd = List[Float32](length=n_samples * params.n_neighbors, fill=Float32(0.0))
        var ki = List[UInt32](length=n_samples * params.n_neighbors, fill=UInt32(0))
        host_umap_self_knn(x_rowmajor, n_samples, n_features, params, kd, ki)
        var kgraph = sparse_fuzzy_simplicial_graph(
            ki, kd, n_samples, params.n_neighbors, params.set_op_mix_ratio, params.local_connectivity,
            params.disconnection,
        )
        if params.cuts():
            for q in range(len(kd)):  # native data loop (`ug_mark_cut_kernel`'s cells, for a reader of the k-NN)
                if not (kd[q] < params.disconnection):
                    ki[q] = UInt32(0xFFFFFFFF)
                    kd[q] = UMAP_NO_CUT
        umap_publish_knn(Int(ki.unsafe_ptr()), Int(kd.unsafe_ptr()), kgraph, knn)
        _ = len(ki)  # the k-NN lists outlive the copies above
        _ = len(kd)
        kgraph = _host_fitted_graph(kgraph^, n_samples, params, target, target_kind, target_dims, target_n_neighbors,
                                    target_weight, dst)
        return len(kgraph.indices)
    var graph = host_umap_fuzzy_graph(x_rowmajor, n_samples, n_features, params)
    graph = _host_fitted_graph(graph^, n_samples, params, target, target_kind, target_dims, target_n_neighbors,
                               target_weight, dst)
    return len(graph.indices)


def host_umap_fit_transform(
    x_rowmajor: List[Float32], n_samples: Int, n_features: Int, params: UMAPParams,
    initial_given: List[Float32] = List[Float32](),
    target: List[Float32] = List[Float32](),
    target_kind: Int = 0,
    target_dims: Int = 1,
    target_n_neighbors: Int = 0,
    target_weight: Float32 = Float32(0.5),
    out_indptr: Int = 0,
    out_indices: Int = 0,
    out_data: Int = 0,
    out_ab: Int = 0,
) raises -> List[Float32]:
    """`sparse_fit_transform`, `sparse_estimator.mojo`, on the host.
    `out_*`: the fitted graph's CSR and the curve's (a, b), as the device's
    `_sparse_fit_layout` publishes them (umap/graph_out.mojo)."""
    host_umap_fit_checks(len(x_rowmajor), n_samples, n_features, params, len(initial_given))
    var given = len(initial_given) > 0
    var fit_out = UmapFitOut(out_indptr, out_indices, out_data, out_ab)
    var graph = host_umap_fuzzy_graph(x_rowmajor, n_samples, n_features, params)
    return host_umap_fit_layout(graph^, n_samples, params, given, initial_given, target, target_kind, target_dims,
                                target_n_neighbors, target_weight, fit_out)


@always_inline
def host_umap_fit_checks(x_words: Int, n_samples: Int, n_features: Int, params: UMAPParams,
                         initial_words: Int) raises:
    """`host_umap_fit_transform`'s refusals before its graph, in its order and words (its own statements, moved here
    unchanged and inlined into it: lane w1008; the density-augmented fit makes the same call). `x_words`,
    `initial_words`: the lengths of X and of the given start (0: none)."""
    params.validate(n_samples)
    if n_features < 1 or x_words != n_samples * n_features:
        raise Error("UMAP input does not match its declared shape")
    if params.n_components < 1 or params.n_components > 32:
        raise Error("UMAP fit_transform supports 1 to 32 output dimensions")
    var given = initial_words > 0
    if given and initial_words != n_samples * params.n_components:
        raise Error("UMAP initial embedding does not match n_samples x n_components")
    if not given and n_samples < 2 * params.n_components + 4:
        raise Error("UMAP fit_transform has too few samples for spectral init")


def _host_layout_from(
    initial: List[Float32], graph: SparseFuzzySimplicialGraph, params: UMAPParams, a: Float32, b: Float32
) raises -> List[Float32]:
    """The fit's optimizer over a graph from `initial` (the device's `_layout_from`)."""
    var n = graph.n_samples
    var epochs = umap_layout_epochs(params.n_epochs, n, False)
    if params.output.code != OM_EUCLIDEAN:
        # a non-euclidean output metric (umap/host/output_metric_host.mojo), the device's branch
        var row_offsets = List[UInt32]()
        var tails = List[UInt32]()
        var scaled = List[Float32]()
        host_umap_layout_graph(initial, graph, n, params.n_components, epochs, params.learning_rate,
                               params.negative_sample_rate, params.repulsion_strength, a, b, row_offsets,
                               tails, scaled)
        return host_om_layout(
            initial, row_offsets, tails, scaled, n, params.n_components, epochs, params.learning_rate,
            params.negative_sample_rate, params.repulsion_strength, a, b, params.random_seed, params.output,
        )
    return host_optimize_sparse_layout(
        initial, graph, n, params.n_components, epochs,
        params.learning_rate, params.negative_sample_rate, params.repulsion_strength,
        a, b, params.random_seed,
    )


def _host_recursive_start(graph: SparseFuzzySimplicialGraph, params: UMAPParams) raises -> List[Float32]:
    """`init="recursive"` on the host (umap/sparse_estimator.mojo `_recursive_start`; umap/recursive_cells.mojo)."""
    var least = 2 * params.n_components + 4  # (the spectral start's own fewest rows)
    var levels = List[HostRecLevel]()
    while len(levels) == 0 or levels[len(levels) - 1].graph.n_samples > REC_FLOOR:  # the levels, each of fewer rows
        var k = len(levels)
        if k == 0:
            levels.append(host_rec_coarsen(graph.offsets, graph.indices, graph.values, graph.n_samples, 0,
                                           params.recursive, params.random_seed, least, params.n_neighbors))
        else:
            ref last = levels[k - 1]
            var weights = last.sums.copy() if (params.recursive & REC_SUMS) != 0 else last.graph.values.copy()
            var made = host_rec_coarsen(last.graph.offsets, last.graph.indices, weights, last.graph.n_samples, k,
                                        params.recursive, params.random_seed, least, params.n_neighbors)
            levels.append(made^)
        if levels[k].graph.n_samples == 0:
            _ = levels.pop()
            break
    if len(levels) == 0:
        return host_umap_spectral_initialize(graph, params.n_components, params.random_seed)
    var ab = params.curve()
    var start = host_umap_spectral_initialize(levels[len(levels) - 1].graph, params.n_components, params.random_seed)
    for k in range(len(levels) - 1, -1, -1):  # the levels
        var laid = _host_layout_from(start, levels[k].graph, params, ab[0], ab[1])
        var below = levels[k - 1].graph.n_samples if k > 0 else graph.n_samples
        start = host_rec_expand(laid, levels[k].part, below, params.n_components, params.random_seed)
    return start^


@always_inline
def host_umap_fit_initial(
    graph: SparseFuzzySimplicialGraph, params: UMAPParams, given: Bool, initial_given: List[Float32],
    fit_out: UmapFitOut,
) raises -> List[Float32]:
    """THE LAYOUT'S START of a fit over its finished graph (the device's `_sparse_fit_initial`): the given array, the
    opt-in start by connected component with its notice words, or the default whole-graph spectral start.
    `host_umap_fit_layout`'s own statements, moved here unchanged and inlined into it (lane w1008); the
    density-augmented fit (umap/host/densmap_host.mojo) starts from the same call."""
    if given:
        return initial_given.copy()
    if params.spectral_components == UMAP_SPECTRAL_COMPONENTS:
        # THE OPT-IN START (`init="multi_component"`), the device's branch
        # for the same option word (umap/sparse_estimator.mojo `_sparse_fit_initial`)
        var start = host_umap_spectral_initialize_report(graph.copy(), params.n_components, params.random_seed)
        umap_publish_init_notice(start.n_fallback, start.n_graph_components, fit_out)
        var initial = List[Float32]()
        swap(initial, start.embedding)  # an owned field leaves by swap (AGENTS.md part 6)
        return initial^
    if params.recursive != 0:
        return _host_recursive_start(graph, params)
    # THE DEFAULT START: the released whole-graph route (the 0f0842675b call)
    return host_umap_spectral_initialize(graph.copy(), params.n_components, params.random_seed,
                                         params.spectral_components == UMAP_SPECTRAL_SVD)


@always_inline
def host_umap_fit_layout(
    var graph: SparseFuzzySimplicialGraph, n_samples: Int, params: UMAPParams, given: Bool,
    initial_given: List[Float32], target: List[Float32], target_kind: Int, target_dims: Int,
    target_n_neighbors: Int, target_weight: Float32, fit_out: UmapFitOut,
) raises -> List[Float32]:
    """Everything of `host_umap_fit_transform` after the data's graph (the
    device's `_sparse_fit_layout`): the supervised intersection, the start,
    the optimizer. Its statements moved here verbatim (lane sc-umap-graph-1,
    2026-11-28) so the supplied-graph entries (umap/host/supplied_graph_host.mojo)
    run the same body; inlined into the fit, which executes what it did.
    `given`: `len(initial_given) > 0`, the caller's test."""
    graph = _host_fitted_graph(graph^, n_samples, params, target, target_kind, target_dims, target_n_neighbors,
                               target_weight, fit_out)
    var initial = host_umap_fit_initial(graph, params, given, initial_given, fit_out)
    var ab = params.curve()
    umap_publish_curve(ab[0], ab[1], fit_out)
    return _host_layout_from(initial, graph, params, ab[0], ab[1])


# ---------------------------------------------------------------------------
# The transform (umap/transform.mojo, restated)
# ---------------------------------------------------------------------------


def _raise_least(codes: List[Int]) raises:
    """The transform's refusal: the lowest code over the tasks' lowest, the device's flag order; TR_FLAGS none."""
    var worst = TR_FLAGS
    for c in range(len(codes)):  # small-loop(one word a task)
        worst = min(worst, codes[c])
    if worst < TR_FLAGS:
        tr_raise(worst)


def host_transform_memberships(distances: List[Float32], rows: Int, k: Int) raises -> List[Float32]:
    """The transform's memberships, `umap/transform_rows.mojo::tr_row_memberships`
    per row (the statements the device prepare kernel runs). The lowest
    refusal code over the rows raises, the device's flag order."""
    if rows < 1 or k < 2 or len(distances) != rows * k:
        raise Error("UMAP transform neighbor shape mismatch")
    var weights = List[Float32](length=rows * k, fill=Float32(0.0))
    var dp = _words_f(distances)
    var wp = _words_f(weights)
    var target = tr_target(k)
    # whole rows a core (lane w944: one loop on the calling thread): a row reads its own k distances and writes its own k
    # words. A row's search is 64 bisection steps (`tr_row_memberships` keeps the count fixed), each k software float64
    # exponentials with a division and an addition: about 1024 scalar operations a neighbour and step (lane w944a: it
    # was priced 2048 a neighbour, a thirtieth, which held a call of some hundred rows to a few threads)
    var tasks = ann_task_count(rows, 65536 * k)
    var codes = List[Int](length=tasks, fill=TR_FLAGS)
    var cp = codes.unsafe_ptr()

    def members(c: Int) {imm dp, imm wp, imm cp, imm rows, imm k, imm target, imm tasks}:
        var span = ann_span(c, tasks, rows)
        var worst = TR_FLAGS
        for row in range(span[0], span[1]):
            var status = tr_row_memberships(dp, wp, row, k, target)
            if status != TR_OK and status < worst:
                worst = status
        cp.unsafe_store(c, worst)

    ann_tasks(members, tasks)
    _raise_least(codes)
    _ = len(distances)  # read through its address above
    return weights^


def host_initialize_transform(
    indices: List[UInt32], weights: List[Float32], training: List[Float32],
    rows: Int, n_train: Int, k: Int, components: Int,
) raises -> List[Float32]:
    """The starting coordinates, `transform_rows.mojo::tr_row_initialize` per
    row (the device prepare kernel's statements)."""
    if rows < 1 or n_train < 2 or k < 2 or k > n_train or components < 1 or components > 32:
        raise Error("UMAP transform initialization dimensions are unsupported")
    if len(indices) != rows * k or len(weights) != rows * k or len(training) != n_train * components:
        raise Error("UMAP transform initialization shape mismatch")
    if not host_all_finite_f32(host_list_ptr(training), len(training)):
        raise Error("UMAP transform training embedding must be finite")
    var result = List[Float32](length=rows * components, fill=Float32(0.0))
    var ip = _words_u(indices)
    var wp = _words_f(weights)
    var ep = _words_f(training)
    var op = _words_f(result)
    var tasks = ann_task_count(rows, 8 * k * (components + 4))
    var codes = List[Int](length=tasks, fill=TR_FLAGS)
    var cp = codes.unsafe_ptr()

    def starts(c: Int) {imm ip, imm wp, imm ep, imm op, imm cp, imm rows, imm k, imm n_train, imm components, imm tasks}:
        var span = ann_span(c, tasks, rows)
        var worst = TR_FLAGS
        for row in range(span[0], span[1]):
            var status = tr_row_initialize(ip, wp, ep, op, row, k, n_train, components)
            if status != TR_OK and status < worst:
                worst = status
        cp.unsafe_store(c, worst)

    ann_tasks(starts, tasks)
    _raise_least(codes)
    _ = len(indices)  # read through their addresses above
    _ = len(weights)
    _ = len(training)
    return result^


def host_refine_transform(
    initial: List[Float32], training: List[Float32], indices: List[UInt32],
    weights: List[Float32], rows: Int, n_train: Int, k: Int, components: Int,
    epochs: Int, a: Float32, b: Float32, seed: UInt64,
    learning_rate: Float32 = Float32(1),
    repulsion_strength: Float32 = Float32(1),
    negative_sample_rate: Int = 5,
) raises -> List[Float32]:
    """The refinement, `transform_rows.mojo::tr_row_refine_prep` and
    `tr_row_refine_epoch` per row (the device kernels' statements), the rows
    across the cores and a row's epochs inside its task: a row reads and
    writes its own coordinates and reads the training rows, which never
    move, so the order of the epochs over the rows moves no word (the device
    launches every row an epoch at a time)."""
    if epochs < 1 or not isfinite(a) or not isfinite(b) or a <= Float32(0) or b <= Float32(0):
        raise Error("UMAP transform refinement requires positive finite parameters")
    if not isfinite(learning_rate) or learning_rate <= Float32(0) or (
        not isfinite(repulsion_strength) or repulsion_strength < Float32(0)
    ) or negative_sample_rate < 0 or negative_sample_rate > 2147483647:
        raise Error("UMAP transform optimizer controls are invalid")
    if len(initial) != rows * components:
        raise Error("UMAP transform refinement initialization shape mismatch")
    _ = host_initialize_transform(indices, weights, training, rows, n_train, k, components)
    var result = initial.copy()
    if not host_all_finite_f32(host_list_ptr(result), len(result)):
        raise Error("UMAP transform refinement initialization must be finite")
    var scaled = List[UInt64](length=rows * k, fill=UInt64(0))
    var keys = List[UInt64](length=rows, fill=UInt64(0))
    var ip = _words_u(indices)
    var wp = _words_f(weights)
    var ep = _words_f(training)
    var rp = _words_f(result)
    var sp = _words_k(scaled)
    var kp = _words_k(keys)
    var b_word = bitcast[DType.uint64](Float64(b))
    var neg2ab = tr_neg2ab(a, b)
    var rep2b = tr_rep2b(repulsion_strength, b)
    var alphas = List[Float32](capacity=epochs)
    for epoch in range(epochs):  # small-loop(one word an epoch, read by every row)
        alphas.append(tr_alpha(epoch, epochs, learning_rate))
    # an epoch tests k edges (two software float64 products and their integer parts: some 160 operations) and moves
    # along those that are due, each with its negatives: a distance and a software float64 power, some 2800 operations a
    # move. An edge is due its membership's share of the epochs, taken as a quarter (lane w944a: priced 16 and 32)
    var tasks = ann_task_count(rows, epochs * k * (160 + 700 * (min(negative_sample_rate, 64) + 1)))
    var codes = List[Int](length=tasks, fill=TR_FLAGS)
    var cp = codes.unsafe_ptr()

    def refine(c: Int) {imm ip, imm wp, imm ep, imm rp, imm sp, imm kp, imm cp, imm alphas, imm rows, imm k,
                        imm components, imm n_train, imm epochs, imm a, imm b_word, imm neg2ab, imm rep2b, imm seed,
                        imm negative_sample_rate, imm tasks}:
        var span = ann_span(c, tasks, rows)
        var worst = TR_FLAGS
        for row in range(span[0], span[1]):
            var ready = tr_row_refine_prep(ip, wp, sp, kp, row, k)
            if ready != TR_OK:
                worst = min(worst, ready)
                continue
            for epoch in range(epochs):
                var draw_epoch = epoch
                var status = tr_row_refine_epoch(
                    rp, ep, ip, sp, kp[unsafe_offset=row], row, k, components, n_train,
                    epoch, draw_epoch, alphas[epoch], a, b_word, neg2ab, rep2b, seed,
                    negative_sample_rate,
                )
                if status != TR_OK and status < worst:
                    worst = status
        cp.unsafe_store(c, worst)

    ann_tasks(refine, tasks)
    _raise_least(codes)
    _ = len(scaled)  # these five are read through their addresses above
    _ = len(keys)
    _ = len(indices)
    _ = len(weights)
    _ = len(training)
    if not host_all_finite_f32(host_list_ptr(result), len(result)):
        raise Error("UMAP transform returned non-finite coordinates")
    return result^


def host_umap_transform(
    training_data: List[Float32], training_embedding: List[Float32],
    queries: List[Float32], n_train: Int, n_queries: Int, n_features: Int,
    params: UMAPParams,
) raises -> List[Float32]:
    """`transform`, `transform.mojo:181-228`, with the device k-NN replaced by
    its host restatement. A cut fit's (umap/disconnection.mojo): its NaN
    training rows set apart first, its NaN queries told last."""
    if not params.cuts():
        var unread = List[Float32]()
        var none = List[UInt32]()
        return _host_transform[False](training_data, training_embedding, queries, n_train, n_queries, n_features,
                                      params, unread, none)
    var fitted = training_embedding.copy()
    var width = max(params.n_components, 1)
    var flags = umap_fitted_rows(fitted, width)
    var distances = List[Float32]()
    var indices = List[UInt32]()
    var result = _host_transform[True](training_data, fitted, queries, n_train, n_queries, n_features, params,
                                       distances, indices)
    var dp = _words_f(distances)
    var ip = _words_u(indices)
    var fp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(flags.unsafe_ptr()))
    for row in range(n_queries):  # native data loop (the queries, k words each)
        if umap_row_alone(dp, ip, fp, row, params.n_neighbors, params.disconnection):
            for c in range(width):
                result[row * width + c] = UMAP_NAN
    _ = len(distances)  # read through their addresses above
    _ = len(indices)
    _ = len(flags)
    return result^


def _host_transform[CUT: Bool](
    training_data: List[Float32], training_embedding: List[Float32],
    queries: List[Float32], n_train: Int, n_queries: Int, n_features: Int,
    params: UMAPParams, mut kept_distances: List[Float32], mut kept_indices: List[UInt32],
) raises -> List[Float32]:
    """`host_umap_transform`'s body. `CUT`: the neighbors at the disconnection
    distance or farther weigh 0, and the k-NN is left in `kept_*`."""
    params.validate(n_train)
    if n_queries < 1 or n_features < 1 or (params.n_components < 1 or params.n_components > 32):
        raise Error("UMAP transform supports nonempty dense queries and 1 to 32 output dimensions")
    if len(training_data) != n_train * n_features or len(queries) != n_queries * n_features or len(training_embedding) != n_train * params.n_components:
        raise Error("UMAP transform input shape mismatch")
    if not host_all_finite_f32(host_list_ptr(training_data), len(training_data)):
        raise Error("UMAP transform training input must be finite")
    if not host_all_finite_f32(host_list_ptr(queries), len(queries)):
        raise Error("UMAP transform queries must be finite")
    if not host_all_finite_f32(host_list_ptr(training_embedding), len(training_embedding)):
        raise Error("UMAP transform training embedding must be finite")
    var k = params.n_neighbors
    var distances = List[Float32](length=n_queries * k, fill=Float32(0.0))
    var indices = List[UInt32](length=n_queries * k, fill=UInt32(0))
    _host_search_metric(training_data, n_train, queries, n_queries, n_features, k, params, distances, indices)
    var weights = host_transform_memberships(distances, n_queries, k)
    comptime if CUT:
        for row in range(n_queries):  # native data loop (the queries, k words each)
            umap_cut_weights(_words_f(distances), _words_f(weights), row, k, params.disconnection)
        kept_distances = distances.copy()
        kept_indices = indices.copy()
    var initial = host_initialize_transform(indices, weights, training_embedding, n_queries, n_train, k, params.n_components)
    var epochs = max(1, params.n_epochs // 3)
    if params.n_epochs == 0:
        # BATCH INVARIANCE. This read `100 if n_queries <= 10000 else 30`, so
        # one extra row in a request of ten thousand cut every other row's
        # refinement from 100 epochs to 30 and moved a row by 1.36 on a map
        # whose clusters sit about 11 apart, while the same one-row growth at
        # 9,999 moved no bit at all. The count no longer reads the request
        # size. The cost of that was measured, not asserted.
        epochs = 100
    var ab = params.curve()
    if params.output.code != OM_EUCLIDEAN:
        # (`host_refine_transform`'s refusals, in its words)
        if not isfinite(ab[0]) or not isfinite(ab[1]) or ab[0] <= Float32(0) or ab[1] <= Float32(0):
            raise Error("UMAP transform refinement requires positive finite parameters")
        if params.negative_sample_rate > 2147483646:
            raise Error("UMAP transform optimizer controls are invalid")
        var refined = host_om_refine(
            initial, training_embedding, indices, weights, n_queries, n_train, k, params.n_components, epochs, ab[0],
            ab[1], params.random_seed, params.learning_rate, params.repulsion_strength, params.negative_sample_rate,
            params.output,
        )
        if not host_all_finite_f32(host_list_ptr(refined), len(refined)):
            raise Error("UMAP transform returned non-finite coordinates")
        return refined^
    return host_refine_transform(
        initial, training_embedding, indices, weights, n_queries, n_train, k,
        params.n_components, epochs, ab[0], ab[1], params.random_seed,
        params.learning_rate, params.repulsion_strength, params.negative_sample_rate,
    )
