# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""cluster/seam_kmeans_ivf.mojo IN A SPLIT BUILD (audit of lane untangle2-map, 2026-12-09; staged over it by
tools/ops/capi_split.py, overlay "cluster/seam_kmeans_ivf.mojo", for the front and every unit): the same names, each
one call of the cluster unit (core/split_unit.mojo SPLIT_OP_SEAM, ids core/seam_ids_map.mojo 503-505;
cluster/seam_kmeans_ivf_answer.mojo answers with the direct call) with the caller's addresses as they came (its
DeviceContext, device buffers, k-means parameters, trace and words: nothing is created, copied or synchronized here).
Once per IVF-Flat index build or extend, spectral fit or predict (the single form's note): one unit call with two small
request lists. Imports no cluster module."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_CLUSTER
from core.seam_ids_map import SEAM_CLUSTER_KMEANS_FIT_TRACED, SEAM_CLUSTER_KMEANS_PREDICT, SEAM_CLUSTER_PLAN_SUM_SCALE
from core.seam_ids_map import SEAM_CLUSTER_KMEANS_ASSIGN  # lane w1083: SpectralClustering's device predict


def seam_kmeans_fit_traced_at(ctx: Int, x: Int, weights: Int, centroids: Int, labels: Int, params: Int,
                              sum_scale: Int, weight_scale: Int, trace: Int, tag_prefix: Int, n_samples: Int,
                              n_features: Int) raises:
    var addresses: List[Int] = [ctx, x, weights, centroids, labels, params, sum_scale, weight_scale, trace, tag_prefix]
    var ints: List[Int] = [n_samples, n_features]
    _ = split_unit_seam(SPLIT_UNIT_CLUSTER, SEAM_CLUSTER_KMEANS_FIT_TRACED, addresses, ints^)


def seam_kmeans_predict_at(ctx: Int, x: Int, x_norm: Int, centroids: Int, labels: Int, min_dist: Int, params: Int,
                           n_samples: Int, n_features: Int) raises:
    var addresses: List[Int] = [ctx, x, x_norm, centroids, labels, min_dist, params]
    var ints: List[Int] = [n_samples, n_features]
    _ = split_unit_seam(SPLIT_UNIT_CLUSTER, SEAM_CLUSTER_KMEANS_PREDICT, addresses, ints^)


def seam_plan_sum_scale_at(ctx: Int, x: Int, n_samples: Int, n_features: Int) raises -> Float64:
    var scale = Float64(0.0)
    var addresses: List[Int] = [ctx, x, Int(Pointer(to=scale))]
    var ints: List[Int] = [n_samples, n_features]
    _ = split_unit_seam(SPLIT_UNIT_CLUSTER, SEAM_CLUSTER_PLAN_SUM_SCALE, addresses, ints^)
    return scale


def seam_kmeans_assign_at(ctx: Int, x: Int, centroids: Int, labels: Int, n_samples: Int, n_features: Int,
                          n_clusters: Int, metric: Int) raises:
    var addresses: List[Int] = [ctx, x, centroids, labels]
    var ints: List[Int] = [n_samples, n_features, n_clusters, metric]
    _ = split_unit_seam(SPLIT_UNIT_CLUSTER, SEAM_CLUSTER_KMEANS_ASSIGN, addresses, ints^)
