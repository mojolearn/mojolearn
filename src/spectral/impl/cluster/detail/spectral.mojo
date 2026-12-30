# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""cuVS `cpp/src/cluster/detail/spectral.cuh` (v26.08.00):
`cuvs::cluster::spectral::detail::fit_predict`, the graph overload
(`:17-62`) and the dataset overload (`:64-80`). This is what cuML 26.08's
`ML::SpectralClustering::fit_predict` reaches.

RUNG 2 = RUNG 1 + k-MEANS, and nothing else. The graph overload (`:26-61`):
  spectral_embedding params:  n_components = config.n_components,
                              n_neighbors, norm_laplacian = TRUE,
                              drop_first = FALSE, seed = rng_state.seed,
                              tolerance = config.tolerance
  kmeans params:              n_clusters, rng_state, n_init,
                              oversampling_factor = 0.0  (classic k-means++,
                              `detail/kmeans.cuh:910-915`)
  transform -> transpose to row-major -> kmeans::fit_predict(embedding) ->
  labels.
`drop_first = false` means the embedding INCLUDES the trivial eigenvector
(a constant column after the `/ diagonal` scaling when the graph is
connected): theirs clusters on all `n_components` columns and so do we.

THE k-MEANS IS `cluster/`'s IMPLEMENTED `fit_predict` (`cluster/impl/
kmeans.mojo`), called with a `KMeansParams` whose `oversampling_factor` is
`0.0` -- the public host surface `cluster/estimator.mojo::kmeans_fit` does
not expose that field (it keeps cuVS's default `2.0`, the scalable arm), so
the device-resident entry one level down is the one whose interface fits.
The device setup around it (the row norms, the fixed-point scales) is
copied from `kmeans_fit` line for line; `cluster/` is frozen for this lane
and is READ, IMPORTED, not edited.
"""

from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_emit, fold_x_fill  # lane w1144: the embedding and the labels in slots
from max.gpu.host import DeviceBuffer, DeviceContext

# the k-means steps, in the unit that compiles their kernels (cluster/seam_kmeans_ivf.mojo; lane w1083)
from cluster.kmeans_ivf_seam import ivf_kmeans_fit_traced, ivf_kmeans_predict, ivf_plan_sum_scale
from cluster.impl.kmeans_params import (
    INIT_KMEANS_PLUS_PLUS,
    KMeansParams,
    METRIC_L2_EXPANDED,
)
from core.identity_trace import IdentityTrace
from core.row_norms import NORM_TPB, row_norm_kernel
from checks.fixed_point import choose_scale
from spectral.checks.device_io import download_f32, download_u32, upload_f32
from spectral.impl.labels_device import IDN_SPECTRAL_LABELS_DEVICE, download_labels_i32
from spectral.impl.spectral_predict_common import SpectralPredictionState
from spectral.impl.preprocessing.detail.spectral_embedding import (
    SpectralEmbeddingParams,
    _use_fast_graph,
    create_connectivity_graph,
    create_connectivity_graph_resident,
    transform_dataset_keep,
    transform_dense_keep,
    transform_graph_keep,
)
from spectral.impl.sparse.coo import CooGraph
from spectral.impl.sparse.solver.lanczos_types import SPECTRAL_SOLVER_RAW


struct SpectralClusteringParams(Copyable, Movable):
    """`cuvs::cluster::spectral::params` (`cuvs/cluster/spectral.hpp:25-43`
    of v26.08.00, VERIFIED): `n_clusters`, `n_components`, `n_init`,
    `n_neighbors`, `tolerance`, `rng_state{0}` (its seed)."""

    var n_clusters: Int
    var n_components: Int
    var n_init: Int
    var n_neighbors: Int
    var tolerance: Float32
    var seed: UInt64
    #: SPECTRAL_SOLVER_* of the embedding (lane w709)
    var solver: Int

    def __init__(out self, *, n_clusters: Int, n_components: Int, n_init: Int, n_neighbors: Int, tolerance: Float32,
                 seed: UInt64, solver: Int = SPECTRAL_SOLVER_RAW):
        self.n_clusters = n_clusters
        self.n_components = n_components
        self.n_init = n_init
        self.n_neighbors = n_neighbors
        self.tolerance = tolerance
        self.seed = seed
        self.solver = solver


def fit_predict_graph(
    ctx: DeviceContext,
    config: SpectralClusteringParams,
    connectivity_graph: CooGraph,
    mut labels: List[Int32],
    mut embedding_out: List[Float32],
    mut trace: IdentityTrace,
) raises:
    """`fit_predict_graph_keep` keeping nothing."""
    var state = SpectralPredictionState()
    fit_predict_graph_keep(ctx, config, connectivity_graph, labels, embedding_out, state, False, trace)


def fit_predict_graph_keep(
    ctx: DeviceContext,
    config: SpectralClusteringParams,
    connectivity_graph: CooGraph,
    mut labels: List[Int32],
    mut embedding_out: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    mut trace: IdentityTrace,
) raises:
    """`fit_predict` on a COO (`:17-62`). `labels` gets `n` cluster ids in
    `[0, n_clusters)`; `embedding_out` gets the `n x n_components` row-major
    embedding k-means ran on (ours exposes it for the gates)."""
    var n_samples = connectivity_graph.n
    if config.n_clusters < 1 or config.n_clusters > n_samples:
        raise Error(
            "spectral clustering: n_clusters=" + String(config.n_clusters)
            + " must satisfy 1 <= n_clusters <= n_samples"
        )
    var emb_params = _embedding_params(config, state)
    var n_out = transform_graph_keep(ctx, emb_params, connectivity_graph, embedding_out, state, keep, trace)
    _cluster_embedding(ctx, config, n_samples, n_out, labels, embedding_out, state, keep, trace)


def fit_predict_dense_keep(
    ctx: DeviceContext,
    config: SpectralClusteringParams,
    dense: DeviceBuffer[DType.float32],
    n_samples: Int,
    m: Int,
    var indptr: DeviceBuffer[DType.int32],
    mut labels: List[Int32],
    mut embedding_out: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    mut trace: IdentityTrace,
) raises:
    """`fit_predict_graph_keep` on a DENSE device affinity (lane
    cpu2-l9-neighbors): the graph is compacted on the device
    (`transform_dense_keep`), diagonal kept as the COO route keeps it."""
    if config.n_clusters < 1 or config.n_clusters > n_samples:
        raise Error(
            "spectral clustering: n_clusters=" + String(config.n_clusters)
            + " must satisfy 1 <= n_clusters <= n_samples"
        )
    var emb_params = _embedding_params(config, state)
    var n_out = transform_dense_keep(
        ctx, emb_params, dense, n_samples, m, False, indptr^, embedding_out, state, keep, trace
    )
    _cluster_embedding(ctx, config, n_samples, n_out, labels, embedding_out, state, keep, trace)


def _embedding_params(config: SpectralClusteringParams, state: SpectralPredictionState) -> SpectralEmbeddingParams:
    """The embedding's parameters, and where it is left (`state.embedding_there`)."""
    var params = SpectralEmbeddingParams(
        n_components=config.n_components,
        n_neighbors=config.n_neighbors,
        norm_laplacian=True,
        drop_first=False,
        tolerance=config.tolerance,
        has_seed=True,
        seed=config.seed,
        solver=config.solver,
    )
    params.answer_there = state.embedding_there
    return params^


def _cluster_embedding(
    ctx: DeviceContext,
    config: SpectralClusteringParams,
    n_samples: Int,
    n_out: Int,
    mut labels: List[Int32],
    mut embedding_out: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    mut trace: IdentityTrace,
) raises:
    """The k-means half of `fit_predict` (`:47-61`) on the embedding: the host
    list, or (lane w1144) the slot the embedding was left in
    (`state.embedding_there`), whose words then never visit the host. The labels
    come home, or stay in the slot `state.labels_there` names. Nothing runs for a
    fit whose labels another assignment makes (`state.labels_wanted` False: it
    ran, and its labels were thrown away), unless the kept state needs the
    centroids."""
    # embedding_row_major (:47-52): ours is row-major already.
    var n_features = n_out
    state.columns = n_out
    labels.clear()
    if not state.labels_wanted and not keep:
        return

    # --- kmeans::fit_predict (:54-61), through cluster/'s implemented entry, with
    # the device setup `cluster/estimator.mojo::kmeans_fit` performs.
    # The scale from the uploaded embedding, on the device (`plan_sum_scale`).
    var x: DeviceBuffer[DType.float32]
    if state.embedding_there < 0:
        x = ctx.enqueue_create_buffer[DType.float32](n_samples * n_features)
        fold_x_fill(ctx, x, state.embedding_there, n_samples * n_features)
    else:
        x = upload_f32(ctx, embedding_out)
    var sum_scale = ivf_plan_sum_scale(ctx, x, n_samples, n_features)
    var weight_scale = choose_scale(Float64(n_samples), n_samples)
    var cd = config.n_clusters * n_features
    var weights = ctx.enqueue_create_buffer[DType.float32](n_samples)
    enqueue_fill[DType.float32](ctx, weights, Float32(1.0))
    var centroids = ctx.enqueue_create_buffer[DType.float32](cd)
    var d_labels = ctx.enqueue_create_buffer[DType.uint32](n_samples)
    var x_norm = ctx.enqueue_create_buffer[DType.float32](n_samples)
    var min_dist = ctx.enqueue_create_buffer[DType.float32](n_samples)
    ctx.enqueue_memset(centroids, Float32(0.0))
    ctx.enqueue_memset(d_labels, UInt32(0))
    ctx.enqueue_memset(min_dist, Float32(0.0))
    ctx.synchronize()
    var take_sqrt = Int32(0)  # METRIC_L2_EXPANDED keeps squared norms (kmeans_common.mojo `metric_is_sqrt`)
    ctx.enqueue_function[row_norm_kernel](
        x_norm.unsafe_ptr(),
        x.unsafe_ptr(),
        Int32(n_features),
        take_sqrt,
        grid_dim=(n_samples, 1, 1),
        block_dim=(NORM_TPB, 1, 1),
    )
    ctx.synchronize()
    var params = KMeansParams.default()
    params.n_clusters = config.n_clusters
    params.init = INIT_KMEANS_PLUS_PLUS
    params.metric = METRIC_L2_EXPANDED
    params.seed = config.seed
    params.n_init = config.n_init
    params.oversampling_factor = 0.0  # `kmeans_config.oversampling_factor = 0.0` (:42)
    # `fit_predict` (cluster/impl/kmeans.mojo) as its two steps: the fit with a trace of its own, as
    # `kmeans_fit_main` makes one, then the fresh assignment against the final centroids.
    var fit_trace = IdentityTrace()
    ivf_kmeans_fit_traced(ctx, x, weights, centroids, d_labels, params, n_samples, n_features, Float32(sum_scale),
                          Float32(weight_scale), fit_trace, String(""))
    if state.labels_wanted:
        ivf_kmeans_predict(ctx, x, x_norm, centroids, d_labels, min_dist, params, n_samples, n_features)
        if state.labels_there < 0:
            # a cluster id is below n_clusters <= n < 2^31: the same four bytes as an int32
            fold_x_emit(ctx, d_labels, state.labels_there, n_samples)
        else:
            comptime if IDN_SPECTRAL_LABELS_DEVICE:
                labels = download_labels_i32(ctx, d_labels, n_samples)
            else:
                var got = download_u32(ctx, d_labels, n_samples)
                for i in range(n_samples):
                    labels.append(Int32(got[i]))
        trace.record_list_i32("spectral.labels", labels)
    if keep:
        # lane/spectral-predict: a COPY of the final centroids the labels
        # were assigned to, for SpectralClustering(prediction_data=True).
        state.centroids = download_f32(ctx, centroids, cd)
    _ = x^
    _ = weights^
    _ = centroids^
    _ = d_labels^
    _ = x_norm^
    _ = min_dist^


def fit_predict_dataset(
    ctx: DeviceContext,
    config: SpectralClusteringParams,
    dataset: List[Float32],
    n_samples: Int,
    n_features: Int,
    mut labels: List[Int32],
    mut embedding_out: List[Float32],
    mut trace: IdentityTrace,
) raises:
    """`fit_predict_dataset_keep` keeping nothing."""
    var state = SpectralPredictionState()
    fit_predict_dataset_keep(
        ctx, config, dataset, n_samples, n_features, labels, embedding_out, state, False, trace
    )


def fit_predict_dataset_keep(
    ctx: DeviceContext,
    config: SpectralClusteringParams,
    dataset: List[Float32],
    n_samples: Int,
    n_features: Int,
    mut labels: List[Int32],
    mut embedding_out: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    mut trace: IdentityTrace,
) raises:
    """`fit_predict` on a dataset (`:64-80`): `create_connectivity_graph`
    with `embed_params.n_neighbors = config.n_neighbors`, then the graph
    overload.

    THEIR PARAMS STRUCT IS PARTLY UNINITIALIZED HERE AND OURS IS NOT.
    `:73-74` default-constructs `spectral_embedding::params` and sets ONLY
    `n_neighbors` before handing it to
    `helpers::create_connectivity_graph` (`:76-77`, which forwards to
    `detail::create_connectivity_graph`, `spectral_embedding.cu:43-49`).
    `n_components`, `norm_laplacian` and `drop_first` are POD and are read
    by nobody on that path, so it is harmless in theirs; ours passes a
    fully-initialized struct through `default_with`. Recorded because a
    reader diffing the two will see a difference that is not one, and
    because a later edit that made `create_connectivity_graph` read one of
    those fields would be a live bug in the reference and not here."""
    if _use_fast_graph(n_samples, config.n_neighbors, trace):
        # FAST on Apple: the graph and Laplacian on the device
        # (`fast_graph.mojo`); the same matrix, so the same embedding.
        if config.n_clusters < 1 or config.n_clusters > n_samples:
            raise Error(
                "spectral clustering: n_clusters=" + String(config.n_clusters)
                + " must satisfy 1 <= n_clusters <= n_samples"
            )
        var n_out = transform_dataset_keep(
            ctx, _embedding_params(config, state), dataset, n_samples, n_features,
            embedding_out, state, keep, trace,
        )
        _cluster_embedding(ctx, config, n_samples, n_out, labels, embedding_out, state, keep, trace)
        return
    var embed_params = SpectralEmbeddingParams.default_with(
        config.n_components, config.n_neighbors
    )
    var graph = create_connectivity_graph(ctx, embed_params, dataset, n_samples, n_features, trace)
    trace.record_list_i32("spectral.W.rows", graph.rows)
    trace.record_list_i32("spectral.W.cols", graph.cols)
    trace.record_list_f32("spectral.W.vals", graph.vals)
    fit_predict_graph_keep(ctx, config, graph, labels, embedding_out, state, keep, trace)


def fit_predict_dataset_resident_keep(
    ctx: DeviceContext,
    config: SpectralClusteringParams,
    mut data: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    mut labels: List[Int32],
    mut embedding_out: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    mut trace: IdentityTrace,
) raises:
    """`fit_predict_dataset_keep` over rows already on the device (a fold of the metrics image's resident store,
    lane vdf-scope-cluster4): the connectivity graph from the device rows
    (`create_connectivity_graph_resident`), then the same graph overload. The FAST Apple graph route reads a
    host dataset: there the rows are read back once and the host form runs (Apple FAST only)."""
    if _use_fast_graph(n_samples, config.n_neighbors, trace):
        var dataset = download_f32(ctx, data, n_samples * n_features)
        fit_predict_dataset_keep(ctx, config, dataset, n_samples, n_features, labels, embedding_out, state, keep,
                                 trace)
        return
    var embed_params = SpectralEmbeddingParams.default_with(
        config.n_components, config.n_neighbors
    )
    var graph = create_connectivity_graph_resident(ctx, embed_params, data, n_samples, n_features, trace)
    trace.record_list_i32("spectral.W.rows", graph.rows)
    trace.record_list_i32("spectral.W.cols", graph.cols)
    trace.record_list_f32("spectral.W.vals", graph.vals)
    fit_predict_graph_keep(ctx, config, graph, labels, embedding_out, state, keep, trace)
