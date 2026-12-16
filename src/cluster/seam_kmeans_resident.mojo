# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER FAMILY'S RESIDENT K-MEANS FIT, HANDED OUT (audit of lane untangle2-meta, 2026-12-09; OWED O10 of
untangle-series-stats). The SeqMC GaussianHMM's device init (seqmc/hmm_device.mojo `_kmeans_centers_device`) fits
k-means on the X its fit already uploaded: cluster/estimator.mojo `kmeans_fit_rows_resident` on the caller's
DeviceContext and buffers.

In the single library the function here is that call, inlined (@always_inline: the same statement the caller made,
nothing added). A split build stages capi/split/front/cluster/seam_kmeans_resident.mojo over this file: the same name,
one call of the cluster unit (capi/split/unit_cluster.mojo answers SEAM_KMEANS_ROWS_RESIDENT) with the caller's
context and buffers by address, so the series unit compiles none of the k-means kernels; they are compiled in, and
launched by, the cluster unit on the caller's one context.

COST (Care): once per HMM fit (its k-means init); nothing per row, per iteration or per EM step. Ids:
core/seam_ids_meta.mojo."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.seam_ids_meta import SEAM_KMEANS_ROWS_RESIDENT
from cluster.estimator import kmeans_fit_rows_resident


@always_inline
def seam_kmeans_fit_rows_resident(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    n_clusters: Int,
    out_centroids_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mut labels: DeviceBuffer[DType.uint32],
    max_iter: Int,
    tol: Float64,
    seed: UInt64,
    n_init: Int,
    init: Int,
    metric: Int,
    oversampling_factor: Float64,
) raises:
    """cluster/estimator.mojo `kmeans_fit_rows_resident` (its result is not read by the caller)."""
    _ = kmeans_fit_rows_resident(
        ctx, x, n_samples, n_features, n_clusters, out_centroids_ptr, labels,
        max_iter=max_iter, tol=tol, seed=seed, n_init=n_init, init=init, metric=metric,
        oversampling_factor=oversampling_factor,
    )
