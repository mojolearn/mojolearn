# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FAMILIES' WHOLE k-NN SEARCHES (sub-lane split-stack-nbr, round 3, 2026-12-08): the exact k nearest neighbours
of every query row in one call (neighbors/estimator.mojo), as UMAP (fit, transform, sparse fit), spectral
clustering / embedding (the nearest-neighbors affinity and predict), HDBSCAN (core distances, approximate predict)
and the trustworthiness metric (its embedded k-NN) ask for it.

In the single library each function here is the direct call, inlined (@always_inline: the same call as before, the
same arguments, no call added). A split build stages capi/split/front/neighbors/seam_knn.mojo over this file: the
same names, each call made through the nbr stack unit (capi/split/unit_nbr.mojo answers with the direct call), so the
family units compile no k-NN search.

COST (Care): one seam call per WHOLE search (every query row, every tile, the sort inside it): once per fit,
transform, predict or metric call. The search's own loops stay inside the nbr unit. The buffers cross by address
(host pointers and device buffers are the caller's, read and written in place); no copy, no per-row call.
The metric-free forms (`seam_knn_search_slot_queries`, `seam_knn_self_search_slot`) call the search with its own
default metric, as the callers did; the `_metric` forms pass the caller's metric and its argument.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.identity_trace import IdentityTrace
from neighbors.estimator import (
    knn_search, knn_search_slot_queries, knn_self_search_slot, knn_self_search_resident, knn_search_device_resident,
    knn_self_search_device_indices,
)
from neighbors.trust_knn_run import trust_embedded_knn
from neighbors.knn_host_predict import host_knn_search


@always_inline
def seam_knn_search(
    ctx: DeviceContext,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    return_sqrt: Bool = True,
) raises -> Int:
    """neighbors/estimator.mojo `knn_search` (host rows in, host distances and indices out)."""
    return knn_search(ctx, index_ptr, n_index, queries_ptr, n_queries, n_features, k, out_dist_ptr, out_idx_ptr,
                      return_sqrt)


@always_inline
def seam_knn_search_slot_queries(
    ctx: DeviceContext,
    mut index: DeviceBuffer[DType.float32],
    n_index: Int,
    queries: DeviceBuffer[DType.float32],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
) raises -> Int:
    """neighbors/estimator.mojo `knn_search_slot_queries` with its default metric."""
    return knn_search_slot_queries(ctx, index, n_index, queries, n_queries, n_features, k, out_dist_ptr, out_idx_ptr)


@always_inline
def seam_knn_search_slot_queries_metric(
    ctx: DeviceContext,
    mut index: DeviceBuffer[DType.float32],
    n_index: Int,
    queries: DeviceBuffer[DType.float32],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    metric: Int,
    metric_arg: Float32,
) raises -> Int:
    """neighbors/estimator.mojo `knn_search_slot_queries` with the caller's metric."""
    return knn_search_slot_queries(ctx, index, n_index, queries, n_queries, n_features, k, out_dist_ptr, out_idx_ptr,
                                   metric=metric, metric_arg=metric_arg)


@always_inline
def seam_knn_self_search_slot(
    ctx: DeviceContext,
    mut data: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
) raises -> Int:
    """neighbors/estimator.mojo `knn_self_search_slot` with its default metric."""
    return knn_self_search_slot(ctx, data, n, n_features, k, out_dist_ptr, out_idx_ptr)


@always_inline
def seam_knn_self_search_slot_metric(
    ctx: DeviceContext,
    mut data: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    metric: Int,
    metric_arg: Float32,
) raises -> Int:
    """neighbors/estimator.mojo `knn_self_search_slot` with the caller's metric."""
    return knn_self_search_slot(ctx, data, n, n_features, k, out_dist_ptr, out_idx_ptr, metric=metric,
                                metric_arg=metric_arg)


@always_inline
def seam_knn_self_search_resident(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut data: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    k: Int,
    mut out_dist: DeviceBuffer[DType.float32],
    mut out_idx: DeviceBuffer[DType.uint32],
    return_sqrt: Bool = True,
) raises -> Int:
    """neighbors/estimator.mojo `knn_self_search_resident` (rows, distances and indices on the device)."""
    return knn_self_search_resident(ctx, trace, data, n, n_features, k, out_dist, out_idx, return_sqrt)


@always_inline
def seam_knn_search_device_resident(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut index: DeviceBuffer[DType.float32],
    n_index: Int,
    mut queries: DeviceBuffer[DType.float32],
    n_queries: Int,
    n_features: Int,
    k: Int,
    mut out_dist: DeviceBuffer[DType.float32],
    mut out_idx: DeviceBuffer[DType.uint32],
    return_sqrt: Bool = True,
) raises -> Int:
    """neighbors/estimator.mojo `knn_search_device_resident`."""
    return knn_search_device_resident(ctx, trace, index, n_index, queries, n_queries, n_features, k, out_dist, out_idx,
                                      return_sqrt)


@always_inline
def seam_knn_search_device_resident_metric(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut index: DeviceBuffer[DType.float32],
    n_index: Int,
    mut queries: DeviceBuffer[DType.float32],
    n_queries: Int,
    n_features: Int,
    k: Int,
    mut out_dist: DeviceBuffer[DType.float32],
    mut out_idx: DeviceBuffer[DType.uint32],
    metric: Int,
    metric_arg: Float32,
) raises -> Int:
    """neighbors/estimator.mojo `knn_search_device_resident` with the caller's metric."""
    return knn_search_device_resident(ctx, trace, index, n_index, queries, n_queries, n_features, k, out_dist, out_idx,
                                      metric=metric, metric_arg=metric_arg)


@always_inline
def seam_knn_self_search_device_indices(
    ctx: DeviceContext,
    data_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n: Int,
    n_features: Int,
    k: Int,
) raises -> DeviceBuffer[DType.uint32]:
    """neighbors/estimator.mojo `knn_self_search_device_indices` (host rows in, the n x k indices on the device)."""
    return knn_self_search_device_indices(ctx, data_ptr, n, n_features, k)


@always_inline
def seam_trust_embedded_knn(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut retained: List[DeviceBuffer[DType.uint32]],
    retain: Bool,
    emb_dev_addr: Int,
    emb_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n: Int,
    d: Int,
    k1: Int,
    dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
) raises:
    """neighbors/trust_knn_run.mojo `trust_embedded_knn` (the trustworthiness metric's embedded k-NN)."""
    trust_embedded_knn(ctx, trace, retained, retain, emb_dev_addr, emb_ptr, n, d, k1, dist_ptr, idx_ptr)


@always_inline
def seam_host_knn_search(
    index: List[Float32], n_index: Int,
    queries: List[Float32], n_queries: Int, d: Int, k: Int,
    metric: Int, return_sqrt: Bool,
    mut out_dist: List[Float32], mut out_idx: List[UInt32],
    metric_arg: Float32 = Float32(2.0),
) raises:
    """neighbors/knn_host_predict.mojo `host_knn_search`: the host column's whole exact k-NN search (every query row;
    lane untangle2-map, seam 500). Once per search of a family's host oracle; the Lists are the caller's, read and
    written in place."""
    host_knn_search(index, n_index, queries, n_queries, d, k, metric, return_sqrt, out_dist, out_idx, metric_arg)
