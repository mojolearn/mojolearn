# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE K-MEANS STEPS OF THE IVF-FLAT DEVICE BUILD, REACHED THROUGH THE CLUSTER UNIT (audit of lane untangle2-map,
2026-12-09, section I). The typed entries the nbr stack's IVF-Flat build and extend
(ivf/impl/neighbors/ivf_flat/ivf_flat_build.mojo) call where they called the k-means modules directly: each hands its
own arguments by address to cluster/seam_kmeans_ivf.mojo (seams 503-505), which makes the same call (inlined in the
single library; in a split build the cluster unit makes it on the caller's context and buffers). The names, argument
order and types are the callees' (`kmeans_fit_main_traced` without its unread result, `predict`, `plan_sum_scale`).

A leaf of the cluster family (tools/ops/layering.json): it imports the floor, cluster/impl/kmeans_params.mojo (a leaf)
and that seam's single form, so the nbr unit links none of the k-means fit.

COST (Care): once per index build (fit, assignment, scale) or extend (assignment); in the single library the address
words of the caller's own arguments around the same inlined call (no allocation, no copy); in a split build one cluster
unit call with two small request lists. The k-means loops stay inside the callee."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.identity_trace import IdentityTrace
from cluster.impl.kmeans_params import KMeansParams
from cluster.seam_kmeans_ivf import (
    seam_kmeans_fit_traced_at, seam_kmeans_predict_at, seam_plan_sum_scale_at, seam_kmeans_assign_at,
)


@always_inline
def ivf_kmeans_fit_traced(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    mut centroids: DeviceBuffer[DType.float32],
    mut labels: DeviceBuffer[DType.uint32],
    params: KMeansParams,
    n_samples: Int,
    n_features: Int,
    sum_scale: Float32,
    weight_scale: Float32,
    mut trace: IdentityTrace,
    tag_prefix: String,
) raises:
    """cluster/impl/detail/kmeans.mojo `kmeans_fit_main_traced` (the result is not returned: the IVF build never read
    it)."""
    var sum_word = sum_scale
    var weight_word = weight_scale
    seam_kmeans_fit_traced_at(Int(Pointer(to=ctx)), Int(Pointer(to=x)), Int(Pointer(to=weights)),
                              Int(Pointer(to=centroids)), Int(Pointer(to=labels)),
                              Int(Pointer(to=params)), Int(Pointer(to=sum_word)),
                              Int(Pointer(to=weight_word)), Int(Pointer(to=trace)),
                              Int(Pointer(to=tag_prefix)), n_samples, n_features)
    # the two locals named again after the call: the callee read them through their addresses (the arguments are the
    # caller's, alive past this call)
    _ = sum_word
    _ = weight_word


@always_inline
def ivf_kmeans_predict(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    mut x_norm: DeviceBuffer[DType.float32],
    mut centroids: DeviceBuffer[DType.float32],
    mut labels: DeviceBuffer[DType.uint32],
    mut min_dist: DeviceBuffer[DType.float32],
    params: KMeansParams,
    n_samples: Int,
    n_features: Int,
) raises:
    """cluster/impl/kmeans.mojo `predict`: one assignment pass."""
    seam_kmeans_predict_at(Int(Pointer(to=ctx)), Int(Pointer(to=x)), Int(Pointer(to=x_norm)),
                           Int(Pointer(to=centroids)), Int(Pointer(to=labels)),
                           Int(Pointer(to=min_dist)), Int(Pointer(to=params)), n_samples, n_features)


@always_inline
def ivf_plan_sum_scale(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
) raises -> Float64:
    """cluster/estimator.mojo `plan_sum_scale`: the fixed-point multiplier of the design already on the device."""
    return seam_plan_sum_scale_at(Int(Pointer(to=ctx)), Int(Pointer(to=x)), n_samples, n_features)


@always_inline
def spectral_kmeans_assign(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    n_clusters: Int,
    mut centroids: DeviceBuffer[DType.float32],
    mut labels: DeviceBuffer[DType.uint32],
    metric: Int,
) raises:
    """cluster/estimator.mojo `kmeans_predict_device`: the row norms and one assignment pass, for SpectralClustering's
    device predict (lane w1083). Its fit takes the three steps above."""
    seam_kmeans_assign_at(Int(Pointer(to=ctx)), Int(Pointer(to=x)), Int(Pointer(to=centroids)),
                          Int(Pointer(to=labels)), n_samples, n_features, n_clusters, metric)
