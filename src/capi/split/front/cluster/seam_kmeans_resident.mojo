# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""cluster/seam_kmeans_resident.mojo IN A SPLIT BUILD (audit of lane untangle2-meta, 2026-12-09; staged over it by
tools/ops/capi_split.py, overlay "cluster/seam_kmeans_resident.mojo", for the front and every unit): the same name, one
call of the cluster unit (capi/split/unit_cluster.mojo answers SEAM_KMEANS_ROWS_RESIDENT with the direct call) with the
caller's DeviceContext, its device buffers and its centroid words BY ADDRESS (the context is the process one of the
caller's named slot: nothing is created, copied or synchronized here). Once per HMM fit. Imports no cluster module."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_CLUSTER
from core.seam_ids_meta import SEAM_KMEANS_ROWS_RESIDENT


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
    var tol_word = tol
    var seed_word = seed
    var over_word = oversampling_factor
    var addresses: List[Int] = [Int(UnsafePointer(to=ctx)), Int(UnsafePointer(to=x)), Int(out_centroids_ptr),
        Int(UnsafePointer(to=labels)), Int(UnsafePointer(to=tol_word)), Int(UnsafePointer(to=seed_word)),
        Int(UnsafePointer(to=over_word))]
    var ints: List[Int] = [n_samples, n_features, n_clusters, max_iter, n_init, init, metric]
    _ = split_unit_seam(SPLIT_UNIT_CLUSTER, SEAM_KMEANS_ROWS_RESIDENT, addresses, ints^)
    # named again after the call: the unit read them through their addresses
    _ = ctx
    _ = x
    _ = labels
    _ = tol_word
    _ = seed_word
    _ = over_word
