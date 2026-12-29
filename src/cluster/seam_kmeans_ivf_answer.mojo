# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER UNIT'S ANSWER TO THE IVF K-MEANS SEAMS (audit of lane untangle2-map, 2026-12-09; asked by
capi/split/unit_cluster.mojo `_seam`): the split form of cluster/seam_kmeans_ivf.mojo asks for the traced fit (503),
one assignment pass (504) or the device scale (505) of the nbr stack's IVF-Flat build / extend, answered with the
direct call on the caller's DeviceContext and buffers, read and written in place (layouts: core/seam_ids_map.mojo).

THE COLUMN GUARD (capi/split/unit_nbr.mojo `_entry_code`): the k-means device kernels are referenced only in a GPU
build, as the single library's caller (the IVF-Flat device build) is reached only there; a host build of the unit
answers False and the front refuses the seam in its words. Once per index build or extend."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.split_unit import split_int
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.identity_trace import IdentityTrace
from core.seam_ids_map import SEAM_CLUSTER_KMEANS_FIT_TRACED, SEAM_CLUSTER_KMEANS_PREDICT, SEAM_CLUSTER_PLAN_SUM_SCALE
from core.seam_ids_map import SEAM_CLUSTER_KMEANS_ASSIGN
from cluster.impl.kmeans_params import KMeansParams
from cluster.impl.detail.kmeans import kmeans_fit_main_traced
from cluster.impl.kmeans import predict
from cluster.estimator import plan_sum_scale, kmeans_predict_device


def kmeans_ivf_seam_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """True when `seam` is one of 503-505 or 507 and was answered (a GPU build); False otherwise."""
    if seam != SEAM_CLUSTER_KMEANS_FIT_TRACED and seam != SEAM_CLUSTER_KMEANS_PREDICT and (
            seam != SEAM_CLUSTER_PLAN_SUM_SCALE and seam != SEAM_CLUSTER_KMEANS_ASSIGN):
        return False
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    else:
        var ctx = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var x = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        if seam == SEAM_CLUSTER_PLAN_SUM_SCALE:
            var scale = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
            scale[] = plan_sum_scale(ctx[], x[], split_int(pp, np, 1), split_int(pp, np, 2))
            return True
        if seam == SEAM_CLUSTER_KMEANS_ASSIGN:  # lane w1083: SpectralClustering's device predict
            var centers = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](
                unsafe_from_address=split_int(aa, na, 2))
            var assigned = MutPointer[DeviceBuffer[DType.uint32], MutUntrackedOrigin](
                unsafe_from_address=split_int(aa, na, 3))
            kmeans_predict_device(ctx[], x[], split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3), centers[],
                                  assigned[], split_int(pp, np, 4))
            return True
        if seam == SEAM_CLUSTER_KMEANS_PREDICT:
            var x_norm = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](
                unsafe_from_address=split_int(aa, na, 2))
            var centroids = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](
                unsafe_from_address=split_int(aa, na, 3))
            var labels = MutPointer[DeviceBuffer[DType.uint32], MutUntrackedOrigin](
                unsafe_from_address=split_int(aa, na, 4))
            var min_dist = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](
                unsafe_from_address=split_int(aa, na, 5))
            var params = MutPointer[KMeansParams, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 6))
            predict(ctx[], x[], x_norm[], centroids[], labels[], min_dist[], params[], split_int(pp, np, 1),
                    split_int(pp, np, 2))
            return True
        # SEAM_CLUSTER_KMEANS_FIT_TRACED
        var weights = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        var centroids = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](
            unsafe_from_address=split_int(aa, na, 3))
        var labels = MutPointer[DeviceBuffer[DType.uint32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 4))
        var params = MutPointer[KMeansParams, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 5))
        var sum_scale = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 6))
        var weight_scale = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 7))
        var trace = MutPointer[IdentityTrace, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 8))
        var tag_prefix = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 9))
        _ = kmeans_fit_main_traced(ctx[], x[], weights[], centroids[], labels[], params[], split_int(pp, np, 1),
                                   split_int(pp, np, 2), sum_scale[], weight_scale[], trace[], tag_prefix[])
        return True
