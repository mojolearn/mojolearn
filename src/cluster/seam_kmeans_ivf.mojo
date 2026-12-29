# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE K-MEANS STEPS OF THE IVF-FLAT DEVICE BUILD, HANDED OUT (audit of lane untangle2-map, 2026-12-09, section I; seams
503-505, core/seam_ids_map.mojo). The nbr stack's IVF-Flat build (ivf/impl/neighbors/ivf_flat/ivf_flat_build.mojo)
trains its coarse quantizer with the cluster family's k-means: the traced fit, a fresh assignment and the device
fixed-point scale; its extend assigns the new rows once. It reaches them through the typed leaf
cluster/kmeans_ivf_seam.mojo, which hands its own arguments to the functions here by address.

In the single library each function here is the direct call, inlined (@always_inline: the caller's own values read
back through their addresses, the same call with the same arguments). A split build stages
capi/split/front/cluster/seam_kmeans_ivf.mojo over this file: the same names, each one call of the cluster unit
(capi/split/unit_cluster.mojo, answered by cluster/seam_kmeans_ivf_answer.mojo in a GPU build) with the caller's
DeviceContext and device buffers by address, so the nbr unit compiles none of the k-means kernels: they are compiled in,
and launched by, the cluster unit on the caller's one context.

SPECTRALCLUSTERING'S DEVICE COLUMN takes the same steps (lane w1083, 2026-12-28): its fit's k-means over the embedding
(spectral/impl/cluster/detail/spectral.mojo: the scale, the fit and the fresh assignment, once each) and its predict's
assignment (507; spectral/impl/spectral_predict.mojo), so the spectral unit compiles none of the k-means kernels either.

COST (Care): once per index build (fit, assignment, scale) and once per extend (assignment), once per spectral fit and
predict; the k-means loops, the restarts among them, stay inside the callee. Nothing per row, per list or per
iteration; no copy of a buffer."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.identity_trace import IdentityTrace
from cluster.impl.kmeans_params import KMeansParams
from cluster.impl.detail.kmeans import kmeans_fit_main_traced
from cluster.impl.kmeans import predict
from cluster.estimator import plan_sum_scale, kmeans_predict_device


@always_inline
def seam_kmeans_fit_traced_at(ctx: Int, x: Int, weights: Int, centroids: Int, labels: Int, params: Int,
                              sum_scale: Int, weight_scale: Int, trace: Int, tag_prefix: Int, n_samples: Int,
                              n_features: Int) raises:
    """cluster/impl/detail/kmeans.mojo `kmeans_fit_main_traced` (its result not read, as the build did not)."""
    var ctx_at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
    var x_at = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=x)
    var weights_at = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=weights)
    var centroids_at = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=centroids)
    var labels_at = MutPointer[DeviceBuffer[DType.uint32], MutUntrackedOrigin](unsafe_from_address=labels)
    var params_at = MutPointer[KMeansParams, MutUntrackedOrigin](unsafe_from_address=params)
    var sum_at = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=sum_scale)
    var weight_at = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=weight_scale)
    var trace_at = MutPointer[IdentityTrace, MutUntrackedOrigin](unsafe_from_address=trace)
    var tag_at = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=tag_prefix)
    _ = kmeans_fit_main_traced(ctx_at[], x_at[], weights_at[], centroids_at[], labels_at[], params_at[], n_samples,
                               n_features, sum_at[], weight_at[], trace_at[], tag_at[])


@always_inline
def seam_kmeans_predict_at(ctx: Int, x: Int, x_norm: Int, centroids: Int, labels: Int, min_dist: Int, params: Int,
                           n_samples: Int, n_features: Int) raises:
    """cluster/impl/kmeans.mojo `predict`: one assignment pass."""
    var ctx_at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
    var x_at = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=x)
    var norm_at = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=x_norm)
    var centroids_at = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=centroids)
    var labels_at = MutPointer[DeviceBuffer[DType.uint32], MutUntrackedOrigin](unsafe_from_address=labels)
    var dist_at = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=min_dist)
    var params_at = MutPointer[KMeansParams, MutUntrackedOrigin](unsafe_from_address=params)
    predict(ctx_at[], x_at[], norm_at[], centroids_at[], labels_at[], dist_at[], params_at[], n_samples, n_features)


@always_inline
def seam_plan_sum_scale_at(ctx: Int, x: Int, n_samples: Int, n_features: Int) raises -> Float64:
    """cluster/estimator.mojo `plan_sum_scale`: the fixed-point multiplier of the design already on the device."""
    var ctx_at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
    var x_at = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=x)
    return plan_sum_scale(ctx_at[], x_at[], n_samples, n_features)


@always_inline
def seam_kmeans_assign_at(ctx: Int, x: Int, centroids: Int, labels: Int, n_samples: Int, n_features: Int,
                          n_clusters: Int, metric: Int) raises:
    """cluster/estimator.mojo `kmeans_predict_device`: the row norms and one assignment pass (lane w1083)."""
    var ctx_at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
    var x_at = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=x)
    var centroids_at = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=centroids)
    var labels_at = MutPointer[DeviceBuffer[DType.uint32], MutUntrackedOrigin](unsafe_from_address=labels)
    kmeans_predict_device(ctx_at[], x_at[], n_samples, n_features, n_clusters, centroids_at[], labels_at[], metric)
