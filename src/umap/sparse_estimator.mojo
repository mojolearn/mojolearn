# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CSR UMAP candidate: exact neighbors, sparse graph, same solver/optimizer.

Used by the source public estimator. For fixed k and 2D/3D output,
fuzzy graph and Lanczos basis storage are linear in n (ncv<=20). Exact
brute-force neighbor work remains quadratic in computation; its bounded
query-tile workspace is O(tile*n), not an n*n distance matrix. No whole-
process memory or speed claim follows without main-lane measurements.
"""

from core.fold_x_device import fold_x_store_into
from core.hostptr import copy_f32
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from neighbors.seam_knn import seam_knn_self_search_slot, seam_knn_self_search_slot_metric  # the nbr stack's entry
from umap.sparse_graph import (
    SparseFuzzySimplicialGraph,
    UgDeviceCsr,
    _ug_csr_up,
    categorical_intersection,
    categorical_intersection_there,
    general_intersection,
    self_first_knn_device,
    sparse_fuzzy_simplicial_graph_device,
    ug_device_all_finite,
    ug_mark_cut_device,
)
from umap.disconnection import umap_mark_isolated
from umap.output_metric_device import om_layout_device
from umap.output_metric_words import OM_EUCLIDEAN
from umap.recursive_cells import REC_FLOOR, REC_SUMS
from umap.recursive_device import rec_coarsen_device, rec_expand_device
from umap.sparse_optimizer import optimize_sparse_layout, umap_layout_scalar_checks
from umap.target_places import UMAP_TARGET_STRING, umap_target_placed, umap_target_places
from umap.target_places_device import umap_target_places_device  # lane w1144: `_supervise_graph_there`
from core.fold_x_device import fold_x_fill
from umap.text_target_device import text_intersection
from umap.optimizer_identical_device import umap_positive_coo_device
from umap.pair_metrics import UM_GIVEN, um_served, um_take_given
from umap.pair_metrics_device import umap_pair_knn_device
from umap.params import (
    UMAPParams, UMAP_MAX_COMPONENTS, UMAP_NEIGHBORS_IVF, UMAP_SPECTRAL_COMPONENTS, UMAP_SPECTRAL_SVD, umap_layout_epochs,
)
from umap.ivf_neighbors import umap_ivf_self_knn_device, umap_knn_strip_kernel
from umap.graph_out import (
    UmapFitOut, umap_graph_capacity, umap_publish_graph, umap_publish_curve, umap_publish_init_notice,
)
from umap.graph_out import UmapKnnOut, umap_publish_knn  # lane w530-t16: the graph's own intermediates on request
# lane untangle3 (untangle2-map-AUDIT I): the spectral start's solve is the cluster family's
# (spectral/umap_spectral_init.mojo, moved there unchanged), reached once per fit's start through its seam
from spectral.seam_umap_spectral import seam_umap_spectral_coo as spectral_initialize_device_coo
from spectral.seam_umap_spectral import seam_umap_spectral_coo_report_at
from umap.spectral_components_math import SpectralInitReport


def sparse_fuzzy_graph_from_data(
    ctx: DeviceContext,
    x_rowmajor: List[Float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
) raises -> SparseFuzzySimplicialGraph:
    """Reuse mojolearn's exact k-NN surface, then build UMAP memberships.
    The input goes up once (a bulk copy through pinned memory) and the rest
    is `sparse_fuzzy_graph_from_device` on that one buffer (lane
    cpu3-neighbors, 2026-10-04: the host walked every coordinate twice;
    lane vdf-scope-cluster7, 2026-11-24: the k-NN's queries are the uploaded
    rows copied on the device, where they used to go up a second time)."""
    params.validate(n_samples)
    if n_features < 1 or len(x_rowmajor) != n_samples * n_features:
        raise Error("UMAP input does not match its declared shape")
    var nx = len(x_rowmajor)
    var hx = ctx.enqueue_create_host_buffer[DType.float32](nx)
    ctx.synchronize()
    copy_f32(x_rowmajor.unsafe_ptr(), hx.unsafe_ptr(), nx)
    var d_x = ctx.enqueue_create_buffer[DType.float32](nx)
    ctx.enqueue_copy(dst_buf=d_x, src_ptr=hx.unsafe_ptr())
    # validated and shape-checked above: the body without the second pass
    var graph = _graph_from_device_body(ctx, d_x, n_samples, n_features, params)
    _ = hx^
    _ = d_x^
    return graph^


def sparse_fuzzy_graph_from_device(
    ctx: DeviceContext,
    mut d_x: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
) raises -> SparseFuzzySimplicialGraph:
    """`sparse_fuzzy_graph_from_data` over rows ALREADY ON THE DEVICE (`d_x`
    holds at least `n_samples x n_features` row-major float32 on `ctx`: the
    host form's upload, or a model-selection fold slot of the metrics
    store, lane vdf-scope-cluster7). Checked finite on the device (one word
    back), the k-NN self-search over the rows with its queries copied on the
    device (`knn_self_search_slot`: the same plan, refusals, search and
    order on the same bytes; the cosine zero-row refusal a device
    reduction), then the graph build on the device. X never comes home.

    THE RELEASED STATEMENTS (lane zero-cost-existing-1, 2026-11-28): an
    exact-search fit runs the 0f0842675b body below (the k-NN buffers made
    after the search at exactly n x n_neighbors, no length check, no
    sub-buffers); the one `neighbors` compare is the option's own test, and
    only `neighbors='ivf'` goes through `_graph_knn_device_body` with
    buffers of its own."""
    params.validate(n_samples)
    if n_features < 1:
        raise Error("UMAP input does not match its declared shape")
    return _graph_from_device_body(ctx, d_x, n_samples, n_features, params)


def _graph_from_device_body(
    ctx: DeviceContext,
    mut d_x: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
) raises -> SparseFuzzySimplicialGraph:
    """`sparse_fuzzy_graph_from_device` after its refusals (`params.validate`
    and the shape, made by the caller: `sparse_fuzzy_graph_from_data` made
    them already, so its rows are validated once, lane zero-cost-existing-1)."""
    var nx = n_samples * n_features
    var nk = n_samples * params.n_neighbors
    if params.neighbors == UMAP_NEIGHBORS_IVF:
        var d_dist_ivf = ctx.enqueue_create_buffer[DType.float32](max(nk, 1))
        var d_idx_ivf = ctx.enqueue_create_buffer[DType.uint32](max(nk, 1))
        var ivf_graph = _graph_knn_device_body(ctx, d_x, n_samples, n_features, params, d_dist_ivf, d_idx_ivf)
        _ = d_dist_ivf^
        _ = d_idx_ivf^
        return ivf_graph^
    var hd = ctx.enqueue_create_host_buffer[DType.float32](nk)
    var hi = ctx.enqueue_create_host_buffer[DType.uint32](nk)
    ctx.synchronize()
    var head = d_x.create_sub_buffer[DType.float32](0, nx)
    _exact_knn_search(ctx, head, n_samples, n_features, params, hd, hi)
    # The k-NN's rows go up once; the self-first adapter and the whole graph
    # build run on the device (`sparse_fuzzy_simplicial_graph_device`).
    var d_dist = ctx.enqueue_create_buffer[DType.float32](nk)
    var d_idx = ctx.enqueue_create_buffer[DType.uint32](nk)
    ctx.enqueue_copy(dst_buf=d_dist, src_ptr=hd.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_idx, src_ptr=hi.unsafe_ptr())
    var graph = sparse_fuzzy_simplicial_graph_device(
        ctx, d_idx, d_dist, n_samples, params.n_neighbors,
        params.set_op_mix_ratio, params.local_connectivity, canonicalize=True, disconnection=params.disconnection,
    )
    _ = hd^
    _ = hi^
    _ = d_dist^
    _ = d_idx^
    _ = head^
    _ = d_x.unsafe_ptr()  # the rows outlive the search's launches
    return graph^


def _exact_knn_search(
    ctx: DeviceContext,
    mut head: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
    mut hd: HostBuffer[DType.float32],
    mut hi: HostBuffer[DType.uint32],
) raises:
    """The released exact k-NN of the graph body: the rows checked finite on
    the device (one word back), then the self-search into the host buffers
    (the euclidean plan, or the metric's own arm). One body for the fit's
    released path and `_graph_knn_device_body`'s exact path."""
    var nx = n_samples * n_features
    if not ug_device_all_finite(ctx, head, nx):
        raise Error("UMAP input coordinates must be finite")
    if params.metric == -1:
        _ = seam_knn_self_search_slot(
            ctx, head, n_samples, n_features, params.n_neighbors, hd.unsafe_ptr(), hi.unsafe_ptr(),
        )
    elif um_served(params.metric):  # (umap/pair_metrics.mojo: hamming, the truth values', seuclidean, mahalanobis)
        var again = head.create_sub_buffer[DType.float32](0, nx)
        umap_pair_knn_device(ctx, head, n_samples, again, n_samples, n_features, params.n_neighbors, params.metric,
                             params.metric_values, Int(hd.unsafe_ptr()), Int(hi.unsafe_ptr()))
        _ = again^
    elif params.metric == UM_GIVEN:  # (precomputed_knn: the caller's own k-NN, no search)
        um_take_given(params.metric_values, n_samples * params.n_neighbors, Int(hd.unsafe_ptr()), Int(hi.unsafe_ptr()))
    else:
        # the metric option (lane/algos-decomp, 2026-09-27): the kNN's own
        # metric arms, the knn-<metric> lanes' contracts
        _ = seam_knn_self_search_slot_metric(
            ctx, head, n_samples, n_features, params.n_neighbors, hd.unsafe_ptr(), hi.unsafe_ptr(),
            params.metric, params.metric_arg,
        )


def sparse_fuzzy_graph_knn_device(
    ctx: DeviceContext,
    mut d_x: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
    mut d_dist: DeviceBuffer[DType.float32],
    mut d_idx: DeviceBuffer[DType.uint32],
    fuzzy: Bool = True,
) raises -> SparseFuzzySimplicialGraph:
    """`sparse_fuzzy_graph_from_device` with the caller's n x n_neighbors
    k-NN buffers: on return they hold the self-first euclidean (or metric)
    k-NN the graph was built from (the build's canonicalize pass runs in
    place on them), which `mojolearn.neighbors_graph` returns as its
    distances (lane sc-ann-1-umap). The refusals, then
    `_graph_knn_device_body`. `fuzzy` False: the buffers alone are asked, and
    the graph answered holds nothing (`_graph_over_knn`)."""
    params.validate(n_samples)
    if n_features < 1:
        raise Error("UMAP input does not match its declared shape")
    var nk = n_samples * params.n_neighbors
    if len(d_dist) < nk or len(d_idx) < nk:
        raise Error("UMAP k-NN buffers do not match n_samples x n_neighbors")
    return _graph_knn_device_body(ctx, d_x, n_samples, n_features, params, d_dist, d_idx, fuzzy)


def _graph_over_knn(
    ctx: DeviceContext, mut d_idx: DeviceBuffer[DType.uint32], mut d_dist: DeviceBuffer[DType.float32], n_samples: Int,
    params: UMAPParams, fuzzy: Bool,
) raises -> SparseFuzzySimplicialGraph:
    """The build over the search's k-NN, the self-first adapter first; or that adapter alone and a graph of nothing
    (`fuzzy` False: a start's nearest rows, whose memberships nobody reads; sweep w1163). Either one waits."""
    if fuzzy:
        return sparse_fuzzy_simplicial_graph_device(
            ctx, d_idx, d_dist, n_samples, params.n_neighbors,
            params.set_op_mix_ratio, params.local_connectivity, canonicalize=True, disconnection=params.disconnection,
        )
    self_first_knn_device(ctx, d_idx, d_dist, n_samples, params.n_neighbors)
    return SparseFuzzySimplicialGraph(
        n_samples, params.n_neighbors, List[Float32](), List[Float32](), List[Int](), List[UInt32](), List[Float32](),
        List[Int](), List[UInt32](), List[Float32](),
    )


def _graph_knn_device_body(
    ctx: DeviceContext,
    mut d_x: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
    mut d_dist: DeviceBuffer[DType.float32],
    mut d_idx: DeviceBuffer[DType.uint32],
    fuzzy: Bool = True,
) raises -> SparseFuzzySimplicialGraph:
    """`sparse_fuzzy_graph_knn_device` after its refusals (the caller made
    them: `params.validate`, the shape, buffers of at least n x
    n_neighbors): the IVF self-first search when `params.neighbors` asks for
    it, else (or when its plan declines) the exact search, the graph build
    over the caller's buffers."""
    var nx = n_samples * n_features
    var nk = n_samples * params.n_neighbors
    var head = d_x.create_sub_buffer[DType.float32](0, nx)
    if params.neighbors == UMAP_NEIGHBORS_IVF:
        # lane sc-ann-1-umap: the IVF graph's self-first form on the device
        # (umap/ivf_neighbors.mojo); False (the exact plan, a short probe
        # pool) falls through to the exact search below, the same bits as
        # neighbors='exact'.
        if not ug_device_all_finite(ctx, head, nx):
            raise Error("UMAP input coordinates must be finite")
        if umap_ivf_self_knn_device(ctx, head, n_samples, n_features, params, d_dist, d_idx):
            var ivf_graph = _graph_over_knn(ctx, d_idx, d_dist, n_samples, params, fuzzy)
            _ = head^
            _ = d_x.unsafe_ptr()  # the rows outlive the search's launches
            return ivf_graph^
    var hd = ctx.enqueue_create_host_buffer[DType.float32](nk)
    var hi = ctx.enqueue_create_host_buffer[DType.uint32](nk)
    ctx.synchronize()
    _exact_knn_search(ctx, head, n_samples, n_features, params, hd, hi)
    # The k-NN's rows go up once; the self-first adapter and the whole graph
    # build run on the device (`sparse_fuzzy_simplicial_graph_device`).
    var dist_head = d_dist.create_sub_buffer[DType.float32](0, nk)
    var idx_head = d_idx.create_sub_buffer[DType.uint32](0, nk)
    ctx.enqueue_copy(dst_buf=dist_head, src_ptr=hd.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=idx_head, src_ptr=hi.unsafe_ptr())
    var graph = _graph_over_knn(ctx, d_idx, d_dist, n_samples, params, fuzzy)
    _ = hd^
    _ = hi^
    _ = dist_head^
    _ = idx_head^
    _ = head^
    _ = d_x.unsafe_ptr()  # the rows outlive the search's launches
    return graph^


def sparse_spectral_initialize(
    ctx: DeviceContext, graph: SparseFuzzySimplicialGraph,
    n_components: Int, seed: UInt64, truncated_svd: Bool = False,
) raises -> List[Float32]:
    """Feed the exact dense adapter's positive row-major COO to its solver.
    The graph's validation and the COO run on the device and the COO stays
    there (`umap_positive_coo_device`, lane cpu3-neighbors).

    THE DEFAULT START (UMAP_SPECTRAL_WHOLE; lane umap-optin-1, 2026-11-28:
    the 0f0842675b body again): one eigen solve of the whole graph
    (`spectral_initialize_device_coo`), no connected-component test.
    `truncated_svd`: UMAP_SPECTRAL_SVD's solver over the same graph."""
    var coo = umap_positive_coo_device(
        ctx, graph.offsets, graph.indices, graph.values, graph.n_samples
    )
    var nnz = coo.nnz
    # shared handles (DeviceBuffer copies retain the same allocation, no data
    # copy): moving fields out of coo is refused (box-run-2 compile fix)
    var res = spectral_initialize_device_coo(
        ctx, graph.n_samples, nnz, coo.rows.copy(), coo.cols.copy(), coo.vals.copy(),
        n_components, graph.n_neighbors, seed, truncated_svd,
    )
    _ = coo^
    return res^


def sparse_spectral_initialize_report(
    ctx: DeviceContext, graph: SparseFuzzySimplicialGraph,
    n_components: Int, seed: UInt64,
) raises -> SpectralInitReport:
    """THE OPT-IN START (UMAP_SPECTRAL_COMPONENTS, `init="multi_component"`):
    the graph's connected components, then umap-learn's layout of each, with
    how the start was formed (umap/spectral_components_math.mojo
    `SpectralInitReport`): the fit publishes its fallback count for the
    door's UserWarning; nothing is printed from native code."""
    var coo = umap_positive_coo_device(
        ctx, graph.offsets, graph.indices, graph.values, graph.n_samples
    )
    var nnz = coo.nnz
    # shared handles (DeviceBuffer copies retain the same allocation, no data
    # copy): moving fields out of coo is refused (box-run-2 compile fix)
    # lane untangle3: the components report through its seam (the same call with the same arguments; the report is
    # assigned into storage this function owns)
    var res = SpectralInitReport(List[Float32](), 0, 0, 0, 0, 0, String())
    seam_umap_spectral_coo_report_at(
        ctx, graph.n_samples, nnz, coo.rows.copy(), coo.cols.copy(), coo.vals.copy(),
        n_components, graph.n_neighbors, seed, Int(Pointer(to=res)),
    )
    _ = coo^
    return res^


def _target_far(weight: Float32) -> Float64:
    """The distance of two labels, and the scale of two places: 2.5 / (1 - weight), 1e12 at weight 1."""
    if weight < Float32(1.0):
        return Float64(2.5) * (Float64(1.0) / (Float64(1.0) - Float64(weight)))
    return Float64(1.0e12)


def supervise_graph(
    ctx: DeviceContext, graph: SparseFuzzySimplicialGraph, target: List[Float32], n_samples: Int,
    target_kind: Int, target_dims: Int, target_n_neighbors: Int, target_weight: Float32, seed: UInt64,
    target_metric: Int, target_arg: Float32, target_there: Int = 0,
) raises -> SparseFuzzySimplicialGraph:
    """umap-learn's supervised graph (DEVIATION 5324): target_kind 1 is
    'categorical' (labels, -1 unknown; far_dist 2.5 / (1 - target_weight),
    1e12 at weight 1), 2 is a continuous target under `target_metric` (its
    own fuzzy graph over y by the k-NN's metric arm, local connectivity 1
    and mix 1, intersected at target_weight), an ordered one ('ordinal',
    'count': umap/target_places.mojo) or one of texts ('string':
    umap/text_target.mojo), which weigh the edges as the labels do. All end
    with reset_local_connectivity. `target_there` (lane w1144;
    UMAPParams.target_there) below 0: the slot y lies in, `target` empty."""
    if target_there < 0:
        return _supervise_graph_there(ctx, graph, target_there, n_samples, target_kind, target_dims, target_n_neighbors,
                                      target_weight, seed, target_metric, target_arg)
    if target_kind == 1 or umap_target_placed(target_metric):
        var far = _target_far(target_weight)
        if target_kind == 1:
            return categorical_intersection(ctx, graph, target, far)
        if target_metric == UMAP_TARGET_STRING:
            return text_intersection(ctx, graph, target, far)
        return categorical_intersection[True](ctx, graph, umap_target_places(target, target_dims, target_metric), far)
    var tp = UMAPParams(n_neighbors=target_n_neighbors, n_components=2, random_seed=seed, metric=target_metric,
                        metric_arg=target_arg)
    var tgraph = sparse_fuzzy_graph_from_data(ctx, target, n_samples, target_dims, tp)
    return general_intersection(ctx, graph, tgraph, target_weight)


def _supervise_graph_there(
    ctx: DeviceContext, graph: SparseFuzzySimplicialGraph, word: Int, n_samples: Int,
    target_kind: Int, target_dims: Int, target_n_neighbors: Int, target_weight: Float32, seed: UInt64,
    target_metric: Int, target_arg: Float32,
) raises -> SparseFuzzySimplicialGraph:
    """`supervise_graph` of a y in the hand-off slot `word` names (lane
    w1144): one device copy of it, then the same launches on the same
    numbers. A target of texts is host words, so it never comes here."""
    var d_y = ctx.enqueue_create_buffer[DType.float32](n_samples * target_dims)
    fold_x_fill(ctx, d_y, word, n_samples * target_dims)
    if target_kind == 1 or umap_target_placed(target_metric):
        var far = _target_far(target_weight)
        if target_kind == 1:
            var labelled = categorical_intersection_there(ctx, graph, d_y, far)
            _ = d_y^
            return labelled^
        if target_metric == UMAP_TARGET_STRING:
            raise Error("mojolearn: internal error (please report it): UMAP was handed a target of texts in a slot")
        var d_places = umap_target_places_device(ctx, d_y, n_samples, target_dims, target_metric)
        var placed = categorical_intersection_there[True](ctx, graph, d_places, far)
        _ = d_places^
        _ = d_y^  # (that call waited for every launch here)
        return placed^
    var tp = UMAPParams(n_neighbors=target_n_neighbors, n_components=2, random_seed=seed, metric=target_metric,
                        metric_arg=target_arg)
    var tgraph = sparse_fuzzy_graph_from_device(ctx, d_y, n_samples, target_dims, tp)
    _ = d_y^
    return general_intersection(ctx, graph, tgraph, target_weight)


def _sparse_fit_checks(n_samples: Int, params: UMAPParams, initial_given: List[Float32]) raises:
    """`sparse_fit_transform`'s refusals after the shape test, in its order."""
    if params.n_components < 1 or params.n_components > UMAP_MAX_COMPONENTS:
        raise Error("UMAP fit_transform supports 1 to 32 output dimensions")
    var given = len(initial_given) > 0
    if given and len(initial_given) != n_samples * params.n_components:
        raise Error("UMAP initial embedding does not match n_samples x n_components")
    if not given and n_samples < 2 * params.n_components + 4:
        raise Error("UMAP fit_transform has too few samples for spectral init")


def _fitted_graph(
    ctx: DeviceContext,
    var graph: SparseFuzzySimplicialGraph,
    n_samples: Int,
    params: UMAPParams,
    target: List[Float32],
    target_kind: Int,
    target_dims: Int,
    target_n_neighbors: Int,
    target_weight: Float32,
    fit_out: UmapFitOut,
) raises -> SparseFuzzySimplicialGraph:
    """The data's graph after the supervised intersection (umap-learn's
    `graph_`), published into `fit_out` when its `indptr` is asked: the one
    body of the fit and of `umap_fit_graph`. A fit that asks no graph (the
    public fit sends `indptr` 0) runs the release's statements plus the one
    `indptr` test: no capacity, no publish call (lane zero-cost-existing-1)."""
    if target_kind != 0:
        var tk = target_n_neighbors if target_n_neighbors > 0 else params.n_neighbors
        graph = supervise_graph(
            ctx, graph, target, n_samples, target_kind, target_dims, tk, target_weight, params.random_seed,
            params.target_metric, params.target_arg, params.target_there,
        )
    if fit_out.indptr != 0:
        var tkp = target_n_neighbors if target_n_neighbors > 0 else params.n_neighbors
        umap_publish_graph(graph, umap_graph_capacity(n_samples, params.n_neighbors, target_kind, tkp), fit_out)
    if params.isolated_at != 0:  # a cut fit (umap/disconnection.mojo): its rows without an edge, for the entry
        umap_mark_isolated(graph.offsets, params.isolated_at)
    return graph^


def umap_fit_graph(
    ctx: DeviceContext,
    x_rowmajor: List[Float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
    target: List[Float32],
    target_kind: Int,
    target_dims: Int,
    target_n_neighbors: Int,
    target_weight: Float32,
    dst: UmapFitOut,
    knn: UmapKnnOut,
) raises -> Int:
    """UMAP_OP_FIT_GRAPH (`UMAP.graph_`, lane sc-leftovers-1): the graph
    `sparse_fit_transform` builds from the same words (the same graph body
    and `_fitted_graph`), into the caller's arrays, without the start or
    the layout. The fit no longer publishes it, so a fit makes no graph
    arrays; the graph is built again only when `graph_` is read. Returns
    the edge count. The parameters and the shape are checked once, by
    `sparse_fuzzy_graph_from_data` (the same refusals in the same order;
    lane zero-cost-existing-1: they ran three and two times).

    `knn` (lane w530-t16; none: not asked, the statements below unchanged):
    the same graph body over caller-sized k-NN buffers
    (`sparse_fuzzy_graph_knn_device`, the form `mojolearn.neighbors_graph`
    reads: the same search, plan and canonical self-first order), its k-NN
    downloaded once into host words and published with the graph's rhos
    and sigmas (`umap_publish_knn`) before the supervised intersection."""
    if knn.asked():
        params.validate(n_samples)
        if n_features < 1 or len(x_rowmajor) != n_samples * n_features:
            raise Error("UMAP input does not match its declared shape")
        # the upload of `sparse_fuzzy_graph_from_data`: one bulk copy through pinned memory
        var nx = len(x_rowmajor)
        var nk = n_samples * params.n_neighbors
        var hx = ctx.enqueue_create_host_buffer[DType.float32](nx)
        ctx.synchronize()
        copy_f32(x_rowmajor.unsafe_ptr(), hx.unsafe_ptr(), nx)
        var d_x = ctx.enqueue_create_buffer[DType.float32](nx)
        ctx.enqueue_copy(dst_buf=d_x, src_ptr=hx.unsafe_ptr())
        var d_dist = ctx.enqueue_create_buffer[DType.float32](max(nk, 1))
        var d_idx = ctx.enqueue_create_buffer[DType.uint32](max(nk, 1))
        var kgraph = _graph_knn_device_body(ctx, d_x, n_samples, n_features, params, d_dist, d_idx)
        var hd = ctx.enqueue_create_host_buffer[DType.float32](max(nk, 1))
        var hi = ctx.enqueue_create_host_buffer[DType.uint32](max(nk, 1))
        if params.cuts():
            ug_mark_cut_device(ctx, d_idx, d_dist, n_samples, params.n_neighbors, params.disconnection)
        ctx.enqueue_copy(dst_ptr=hd.unsafe_ptr(), src_buf=d_dist)
        ctx.enqueue_copy(dst_ptr=hi.unsafe_ptr(), src_buf=d_idx)
        ctx.synchronize()
        umap_publish_knn(Int(hi.unsafe_ptr()), Int(hd.unsafe_ptr()), kgraph, knn)
        _ = hx^
        _ = hd^
        _ = hi^
        _ = d_dist^
        _ = d_idx^
        _ = d_x^
        kgraph = _fitted_graph(ctx, kgraph^, n_samples, params, target, target_kind, target_dims, target_n_neighbors,
                               target_weight, dst)
        return len(kgraph.indices)
    var graph = sparse_fuzzy_graph_from_data(ctx, x_rowmajor, n_samples, n_features, params)
    graph = _fitted_graph(ctx, graph^, n_samples, params, target, target_kind, target_dims, target_n_neighbors,
                          target_weight, dst)
    return len(graph.indices)


def _layout_from(
    ctx: DeviceContext, initial: List[Float32], graph: SparseFuzzySimplicialGraph, params: UMAPParams, a: Float32,
    b: Float32, there: Int,
) raises -> List[Float32]:
    """The fit's optimizer over a graph from `initial`: the fit's own layout, and each level's of the recursive start.
    `there`: UMAPParams.answer_there, 0 for a level."""
    var n = graph.n_samples
    var epochs = umap_layout_epochs(params.n_epochs, n, False)
    if params.output.code != OM_EUCLIDEAN:
        # a non-euclidean output metric (umap/output_metric_device.mojo): one compare a layout for every other
        umap_layout_scalar_checks(len(initial), n, n, params.n_components, epochs, params.learning_rate,
                                  params.negative_sample_rate, params.repulsion_strength, a, b)
        return om_layout_device(
            ctx, initial, graph.offsets, graph.indices, graph.values, n, params.n_components, epochs,
            params.learning_rate, params.negative_sample_rate, params.repulsion_strength, a, b,
            params.random_seed, params.output, there,
        )
    return optimize_sparse_layout(
        ctx, initial, graph, n, params.n_components, epochs,
        initial_learning_rate=params.learning_rate,
        negative_sample_rate=params.negative_sample_rate,
        repulsion_strength=params.repulsion_strength,
        a=a, b=b,
        seed=params.random_seed, there=there,
    )


def _recursive_start(ctx: DeviceContext, graph: SparseFuzzySimplicialGraph, params: UMAPParams) raises -> List[Float32]:
    """`init="recursive"` (umap/recursive_cells.mojo): the levels up, the coarsest one's spectral start, then down again,
    each level laid out by the fit's own optimizer and handed to the rows below. Only a fit that asked comes here."""
    var least = 2 * params.n_components + 4  # (the spectral start's own fewest rows)
    var graphs = List[SparseFuzzySimplicialGraph]()
    var parts = List[DeviceBuffer[DType.int32]]()
    var csr = _ug_csr_up(ctx, graph)
    var n = graph.n_samples
    while len(graphs) == 0 or n > REC_FLOOR:  # driver-loop: over the levels, each of fewer rows
        var made = rec_coarsen_device(ctx, csr, n, len(graphs), params.recursive, params.random_seed, least)
        if made.parts == 0:
            break
        graphs.append(made.graph(ctx, params.n_neighbors))
        parts.append(made.part.copy())
        # (every launch that read the last level's buffers has been waited for)
        csr = UgDeviceCsr(made.off.copy(), made.col.copy(),
                          made.sums.copy() if (params.recursive & REC_SUMS) != 0 else made.layout.copy(), made.nnz)
        n = made.parts
    _ = csr^
    if len(graphs) == 0:
        return sparse_spectral_initialize(ctx, graph, params.n_components, params.random_seed)
    var ab = params.curve()
    var start = sparse_spectral_initialize(ctx, graphs[len(graphs) - 1], params.n_components, params.random_seed)
    for k in range(len(graphs) - 1, -1, -1):  # driver-loop: over the levels
        var laid = _layout_from(ctx, start, graphs[k], params, ab[0], ab[1], 0)
        var below = graphs[k - 1].n_samples if k > 0 else graph.n_samples
        start = rec_expand_device(ctx, laid, parts[k], below, params.n_components, params.random_seed)
    return start^


@always_inline
def _sparse_fit_initial(
    ctx: DeviceContext,
    graph: SparseFuzzySimplicialGraph,
    params: UMAPParams,
    initial_given: List[Float32],
    fit_out: UmapFitOut,
) raises -> List[Float32]:
    """THE LAYOUT'S START of a fit over its finished graph: the given array, the opt-in start by connected component
    with its notice words, or the default whole-graph spectral start. `_sparse_fit_layout`'s own statements, moved
    here unchanged and inlined into it (lane w1008), so that the density-augmented layout (umap/densmap_fit.mojo)
    starts from the same call."""
    if len(initial_given) > 0:
        return initial_given.copy()
    if params.spectral_components == UMAP_SPECTRAL_COMPONENTS:
        # THE OPT-IN START (`init="multi_component"`, lane umap-optin-1): the
        # component test and the per-component layout, and its two notice
        # words for the caller's warning. Only a fit that asked pays for it.
        var start = sparse_spectral_initialize_report(
            ctx, graph.copy(), params.n_components, params.random_seed
        )
        umap_publish_init_notice(start.n_fallback, start.n_graph_components, fit_out)
        var initial = List[Float32]()
        swap(initial, start.embedding)  # an owned field leaves by swap (AGENTS.md part 6)
        return initial^
    if params.recursive != 0:
        return _recursive_start(ctx, graph, params)
    # THE DEFAULT START: the released whole-graph route (the 0f0842675b
    # call; two typed-word compares above are all the options cost it)
    return sparse_spectral_initialize(
        ctx, graph.copy(), params.n_components, params.random_seed,
        params.spectral_components == UMAP_SPECTRAL_SVD,
    )


def _sparse_fit_layout(
    ctx: DeviceContext,
    var graph: SparseFuzzySimplicialGraph,
    n_samples: Int,
    params: UMAPParams,
    initial_given: List[Float32],
    target: List[Float32],
    target_kind: Int,
    target_dims: Int,
    target_n_neighbors: Int,
    target_weight: Float32,
    fit_out: UmapFitOut,
) raises -> List[Float32]:
    """Everything of the fit after the data's graph: the supervised
    intersection, the start, the optimizer (one body for the host-input and
    the device-row forms). `fit_out` (lane sc-ann-1-umap): the finished
    graph (after the supervised intersection, umap-learn's `graph_`) and
    the curve's (a, b) into the caller's arrays when asked
    (umap/graph_out.mojo; addresses 0 skip them)."""
    graph = _fitted_graph(ctx, graph^, n_samples, params, target, target_kind, target_dims, target_n_neighbors,
                          target_weight, fit_out)
    var initial = _sparse_fit_initial(ctx, graph, params, initial_given, fit_out)
    var ab = params.curve()
    umap_publish_curve(ab[0], ab[1], fit_out)
    return _layout_from(ctx, initial, graph, params, ab[0], ab[1], params.answer_there)


def sparse_fit_transform(
    ctx: DeviceContext,
    x_rowmajor: List[Float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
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
    """Exact k-NN → fuzzy graph → spectral init → serial UMAP optimizer.

    FAST uses a conflict-free GPU Jacobi optimizer with one owner per output
    row and an epoch snapshot; it is tolerance-compared, not bit-compared, to
    the serial update trajectory. IDENTICAL retains the k-NN/eigensolver
    cross-vendor contracts and the optimizer's stable host update order.
    """
    params.validate(n_samples)
    if n_features < 1 or len(x_rowmajor) != n_samples * n_features:
        raise Error("UMAP input does not match its declared shape")
    _sparse_fit_checks(n_samples, params, initial_given)
    var graph = sparse_fuzzy_graph_from_data(
        ctx, x_rowmajor, n_samples, n_features, params
    )
    return _sparse_fit_layout(ctx, graph^, n_samples, params, initial_given, target, target_kind, target_dims,
        target_n_neighbors, target_weight, UmapFitOut(out_indptr, out_indices, out_data, out_ab))


def sparse_fit_transform_device(
    ctx: DeviceContext,
    mut d_x: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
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
    """`sparse_fit_transform` over rows ALREADY ON THE DEVICE (lane
    vdf-scope-cluster7: a model-selection fold slot of the metrics store,
    `d_x` at least `n_samples x n_features` on `ctx`). The same refusals in
    the same order, `sparse_fuzzy_graph_from_device` (the host form's own
    graph body), then the same layout: the same bits, and X never comes
    home."""
    params.validate(n_samples)
    if n_features < 1:
        raise Error("UMAP input does not match its declared shape")
    _sparse_fit_checks(n_samples, params, initial_given)
    var graph = sparse_fuzzy_graph_from_device(ctx, d_x, n_samples, n_features, params)
    return _sparse_fit_layout(ctx, graph^, n_samples, params, initial_given, target, target_kind, target_dims,
        target_n_neighbors, target_weight, UmapFitOut(out_indptr, out_indices, out_data, out_ab))


def umap_neighbors_graph_device(
    ctx: DeviceContext,
    mut d_x: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
    dist_indptr: Int,
    dist_indices: Int,
    dist_data: Int,
    conn: UmapFitOut,
) raises -> Int:
    """`mojolearn.neighbors_graph` on the device (lane sc-ann-1-umap): UMAP's
    own graph body (`sparse_fuzzy_graph_knn_device`, exact or IVF), its
    fuzzy simplicial set into the caller's `conn` arrays (the same CSR as
    `UMAP.graph_`, capacity `umap_graph_capacity(n, k, 0, k)`), and the
    k-NN it was built from, self dropped, as the distances CSR: one strip
    launch, three downloads into the caller's n + 1 int64, n (k - 1) int32
    and n (k - 1) float32 words. Returns the connectivities' edge count."""
    var n = n_samples
    var k = params.n_neighbors
    var nk = n * k
    var d_dist = ctx.enqueue_create_buffer[DType.float32](max(nk, 1))
    var d_idx = ctx.enqueue_create_buffer[DType.uint32](max(nk, 1))
    # (sweep w1163: a call that asks the distances alone, `conn` none, builds no fuzzy set)
    var graph = sparse_fuzzy_graph_knn_device(ctx, d_x, n, n_features, params, d_dist, d_idx, conn.indptr != 0)
    var kept = n * (k - 1)
    var s_ptr = ctx.enqueue_create_buffer[DType.int64](n + 1)
    var s_idx = ctx.enqueue_create_buffer[DType.int32](max(kept, 1))
    var s_val = ctx.enqueue_create_buffer[DType.float32](max(kept, 1))
    ctx.enqueue_function[umap_knn_strip_kernel](
        d_dist.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), d_idx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        s_ptr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), s_idx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        s_val.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int32(n), Int32(k),
        grid_dim=(n + 1 + 255) // 256, block_dim=256,
    )
    var ptr_head = s_ptr.create_sub_buffer[DType.int64](0, n + 1)
    if dist_indptr < 0:
        # (lane w911a: the distances of rows lent on the device stay there: the three addresses are hand-off words of the
        # answers' slots, core/fold_x_device.mojo; a slot counts 4-byte words)
        fold_x_store_into(ctx, dist_indptr, s_ptr.create_sub_buffer[DType.float32](0, 2 * (n + 1)), 2 * (n + 1))
        if kept > 0:
            fold_x_store_into(ctx, dist_indices, s_idx.create_sub_buffer[DType.float32](0, kept), kept)
            fold_x_store_into(ctx, dist_data, s_val, kept)
    else:
        ctx.enqueue_copy(dst_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dist_indptr),
                         src_buf=ptr_head)
    if kept > 0 and dist_indptr > 0:
        var idx_head = s_idx.create_sub_buffer[DType.int32](0, kept)
        var val_head = s_val.create_sub_buffer[DType.float32](0, kept)
        ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dist_indices),
                         src_buf=idx_head)
        ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dist_data),
                         src_buf=val_head)
        ctx.synchronize()
        _ = idx_head^
        _ = val_head^
    ctx.synchronize()
    umap_publish_graph(graph, umap_graph_capacity(n, k, 0, k), conn)
    var nnz = len(graph.indices)
    _ = ptr_head^
    _ = s_ptr^
    _ = s_idx^
    _ = s_val^
    _ = d_dist^
    _ = d_idx^
    _ = d_x.unsafe_ptr()
    return nnz
