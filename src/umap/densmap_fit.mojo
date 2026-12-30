# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP's FIT WITH densmap OR output_dens ON THE DEVICE (lane w1008, 2026-12-28): the fit's own stages
(umap/sparse_estimator.mojo: the k-NN, the fuzzy simplicial set, the supervised intersection, the start, the curve)
with the density layout (umap/densmap_device.mojo) in the place of the plain one. Only a fit that asks for densmap or
output_dens reaches this file (umap/ops_entry_device.mojo, operation UMAP_OP_FIT_DENS): every other fit runs the
statements it ran.

WHAT STAYS ON THE DEVICE. The k-NN the graph is built from is searched into two device buffers of this call
(`sparse_fuzzy_graph_knn_device`, the form `mojolearn.neighbors_graph` reads; the supplied-graph form writes the same
buffers from the caller's distance CSR) and read there by the original radii's launch. (An exact search from X writes
its answer through the search's pinned buffers, as in every UMAP fit; nothing here reads it on the host.) The graph itself is the fit's host CSR, as every UMAP fit holds it between its stages. The radii of the
embedding (output_dens) are a second, small run of the same stages over the embedding's rows: its k-NN, its fuzzy
simplicial set at umap-learn's defaults for that call (mix 1, local connectivity 1, euclidean), the radius launch.

LIFETIMES. The two k-NN buffers are locals of the function that runs the layout over them and are named after it
returns (the layout waits before it returns). Nothing here outlives its call."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fold_x_device import fold_x_fill
from core.hostptr import copy_f32
from umap.densmap_device import densmap_layout_device, densmap_radii_device
from umap.graph_out import UmapFitOut, umap_publish_curve
from umap.params import UMAPParams, UmapDensity, umap_layout_epochs
from umap.sparse_estimator import (
    _fitted_graph, _sparse_fit_checks, _sparse_fit_initial, sparse_fuzzy_graph_knn_device,
)
from umap.sparse_graph import SparseFuzzySimplicialGraph
from umap.sparse_optimizer import umap_layout_scalar_checks
from umap.supplied_graph import umap_knn_csr_graph
from umap.supplied_graph_cells import umap_knn_csr_shape_check, umap_supplied_fit_checks


def _densmap_fit_layout(
    ctx: DeviceContext,
    var graph: SparseFuzzySimplicialGraph,
    mut d_idx: DeviceBuffer[DType.uint32],
    mut d_dist: DeviceBuffer[DType.float32],
    n_samples: Int,
    params: UMAPParams,
    dens: UmapDensity,
    initial_given: List[Float32],
    target: List[Float32],
    target_kind: Int,
    target_dims: Int,
    target_n_neighbors: Int,
    target_weight: Float32,
    fit_out: UmapFitOut,
) raises -> List[Float32]:
    """Everything of a density fit after the data's graph (`_sparse_fit_layout` with the density layout in the place
    of the plain one): the supervised intersection, the start, the curve, the layout over the k-NN in `d_idx` /
    `d_dist`."""
    graph = _fitted_graph(ctx, graph^, n_samples, params, target, target_kind, target_dims, target_n_neighbors,
                          target_weight, fit_out)
    var initial = _sparse_fit_initial(ctx, graph, params, initial_given, fit_out)
    var epochs = umap_layout_epochs(params.n_epochs, n_samples, dens.densmap)
    var ab = params.curve()
    umap_publish_curve(ab[0], ab[1], fit_out)
    umap_layout_scalar_checks(len(initial), graph.n_samples, n_samples, params.n_components, epochs,
                              params.learning_rate, params.negative_sample_rate, params.repulsion_strength, ab[0],
                              ab[1])
    return densmap_layout_device(
        ctx, initial, graph.offsets, graph.indices, graph.values, d_idx, d_dist, n_samples, params.n_neighbors,
        params.n_components, epochs, params.learning_rate, params.negative_sample_rate, params.repulsion_strength,
        ab[0], ab[1], params.random_seed, dens.weight(), dens.fraction(), dens.dens_var_shift,
        dens.edge_floor(params.n_epochs, n_samples), dens.rad_orig, params.output,
        params.answer_there,
    )


def densmap_fit_transform_device(
    ctx: DeviceContext,
    mut d_x: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
    dens: UmapDensity,
    initial_given: List[Float32],
    target: List[Float32],
    target_kind: Int,
    target_dims: Int,
    target_n_neighbors: Int,
    target_weight: Float32,
    fit_out: UmapFitOut,
) raises -> List[Float32]:
    """UMAP's fit with densmap or output_dens over rows on the device (`sparse_fit_transform_device`'s refusals in its
    order, its graph body with the k-NN kept in this call's device buffers, then the density layout). X never comes
    home."""
    dens.validate()
    params.validate(n_samples)
    if n_features < 1:
        raise Error("UMAP input does not match its declared shape")
    _sparse_fit_checks(n_samples, params, initial_given)
    var nk = n_samples * params.n_neighbors
    var d_dist = ctx.enqueue_create_buffer[DType.float32](max(nk, 1))
    var d_idx = ctx.enqueue_create_buffer[DType.uint32](max(nk, 1))
    var graph = sparse_fuzzy_graph_knn_device(ctx, d_x, n_samples, n_features, params, d_dist, d_idx)
    var embedding = _densmap_fit_layout(ctx, graph^, d_idx, d_dist, n_samples, params, dens, initial_given, target,
                                        target_kind, target_dims, target_n_neighbors, target_weight, fit_out)
    _ = d_dist^  # read by the layout's first launch, which the layout waited for
    _ = d_idx^
    return embedding^


def densmap_fit_transform(
    ctx: DeviceContext,
    x_rowmajor: List[Float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
    dens: UmapDensity,
    initial_given: List[Float32],
    target: List[Float32],
    target_kind: Int,
    target_dims: Int,
    target_n_neighbors: Int,
    target_weight: Float32,
    fit_out: UmapFitOut,
) raises -> List[Float32]:
    """`densmap_fit_transform_device` over host rows: the shape refusal of `sparse_fit_transform`, the rows' one
    upload (a bulk copy through pinned memory, as that fit's), then the device form."""
    params.validate(n_samples)
    if n_features < 1 or len(x_rowmajor) != n_samples * n_features:
        raise Error("UMAP input does not match its declared shape")
    var nx = len(x_rowmajor)
    var hx = ctx.enqueue_create_host_buffer[DType.float32](nx)
    ctx.synchronize()
    copy_f32(x_rowmajor.unsafe_ptr(), hx.unsafe_ptr(), nx)
    var d_x = ctx.enqueue_create_buffer[DType.float32](nx)
    ctx.enqueue_copy(dst_buf=d_x, src_ptr=hx.unsafe_ptr())
    var embedding = densmap_fit_transform_device(ctx, d_x, n_samples, n_features, params, dens, initial_given,
                                                 target, target_kind, target_dims, target_n_neighbors,
                                                 target_weight, fit_out)
    _ = hx^
    _ = d_x^
    return embedding^


def densmap_fit_from_knn_csr(
    ctx: DeviceContext,
    indptr: Int,
    indices: Int,
    data: Int,
    n_samples: Int,
    nnz: Int,
    params: UMAPParams,
    dens: UmapDensity,
    initial_given: List[Float32],
    target: List[Float32],
    target_kind: Int,
    target_dims: Int,
    target_n_neighbors: Int,
    target_weight: Float32,
    fit_out: UmapFitOut,
) raises -> List[Float32]:
    """UMAP's fit from a supplied k-NN distance graph (metric='precomputed') with densmap or output_dens:
    `umap_fit_from_knn_csr`'s refusals and graph step, the self-first k-NN left in this call's device buffers, then
    the density layout over it (the supplied distances are the input space's)."""
    dens.validate()
    var n = n_samples
    umap_supplied_fit_checks(n, params, len(initial_given))
    var k = params.n_neighbors
    umap_knn_csr_shape_check(n, k, nnz)
    var nk = n * k
    var d_idx = ctx.enqueue_create_buffer[DType.uint32](nk)
    var d_dist = ctx.enqueue_create_buffer[DType.float32](nk)
    var graph = umap_knn_csr_graph(ctx, indptr, indices, data, n, nnz, params, d_idx, d_dist)
    var embedding = _densmap_fit_layout(ctx, graph^, d_idx, d_dist, n, params, dens, initial_given, target,
                                        target_kind, target_dims, target_n_neighbors, target_weight, fit_out)
    _ = d_dist^
    _ = d_idx^
    return embedding^


def densmap_embedding_radii(ctx: DeviceContext, embedding: List[Float32], n_samples: Int, n_components: Int,
                            n_neighbors: Int, dst: Int, there: Int = 0) raises:
    """output_dens' radii of the embedding (umap-learn: the fuzzy simplicial set of the embedding's own n_neighbors
    nearest neighbours under the euclidean distance, at that function's defaults, mix 1 and local connectivity 1),
    into the n float32 at host address `dst`: the embedding's rows up once, their k-NN and graph by the fit's own
    graph body, the radius launch. The radius is the mean distance, as umap-learn reports it here
    (umap/densmap_cells.mojo "reported radius"). The caller tested the embedding finite. `there` below 0 (lane w1179;
    `embedding` empty): the embedding is in the slot that word names, where the layout left it. Waits."""
    var ep = UMAPParams(n_neighbors=n_neighbors, n_components=2)
    var nx = n_samples * n_components
    if there >= 0 and len(embedding) != nx:
        raise Error("UMAP returned an unexpected embedding shape")
    var d_e = ctx.enqueue_create_buffer[DType.float32](nx)
    var hx = ctx.enqueue_create_host_buffer[DType.float32](nx if there >= 0 else 1)
    if there < 0:
        fold_x_fill(ctx, d_e, there, nx)
    else:
        ctx.synchronize()
        copy_f32(embedding.unsafe_ptr(), hx.unsafe_ptr(), nx)
        ctx.enqueue_copy(dst_buf=d_e, src_ptr=hx.unsafe_ptr())
    var nk = n_samples * n_neighbors
    var d_dist = ctx.enqueue_create_buffer[DType.float32](max(nk, 1))
    var d_idx = ctx.enqueue_create_buffer[DType.uint32](max(nk, 1))
    var graph = sparse_fuzzy_graph_knn_device(ctx, d_e, n_samples, n_components, ep, d_dist, d_idx)
    # (the graph's loader takes any finite rows, which the radii do not read: a word a vertex, for the embedding's own)
    var rows = List[Float32](length=n_samples, fill=Float32(0.0))
    densmap_radii_device(ctx, rows, graph.offsets, graph.indices, graph.values, d_idx, d_dist, n_samples, n_neighbors, dst)
    _ = hx^
    _ = d_e^
    _ = d_dist^
    _ = d_idx^
