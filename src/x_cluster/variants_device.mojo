# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from core.hostptr import f32_ptr, read_f32, read_i32
from core.shared_slot import SharedSlot
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from cluster.kmeans_variants_api import KMEANS_VARIANTS_ABI, VARIANTS_CAP_RESIDENT, VARIANTS_CAP_DEVSCAN, VARIANTS_CAP_FOLD_X
from checks.numerics import GLOBAL_NUMERIC_MODE
from x_cluster.variants_dispatch import KMeansVariantsBackend, kmeans_variants_dispatch
from x_cluster.device_execution import cluster_device_execute
from x_cluster.device_ops import DeviceOps
from x_cluster.minibatch_ptr import MBK_DEVSCAN_ANY
from x_cluster.bisect import bisect_predict_slot
from x_cluster.resident import xc_centers_prepare, xc_centers_release, xc_resident_query
from x_cluster.out import ClusterOut


struct VariantsDeviceBackend(KMeansVariantsBackend):
    @staticmethod
    def mode() -> Int:
        return GLOBAL_NUMERIC_MODE

    @staticmethod
    def capabilities() -> Int:
        # VARIANTS_CAP_FOLD_X in every mode (lane vdf2-tail: a `fast` build's MiniBatchKMeans and BisectingKMeans
        # fits take a fold word by their slot forms, x_cluster/device_execution.mojo).
        return VARIANTS_CAP_RESIDENT | (VARIANTS_CAP_DEVSCAN if MBK_DEVSCAN_ANY else 0) | VARIANTS_CAP_FOLD_X

    @staticmethod
    def execute(which: Int, source: Int, count: Int, auxiliary: Int, auxiliary_count: Int,
                ints: List[Int], floats: List[Float64]) raises -> ClusterOut:
        return cluster_device_execute(which, source, count, auxiliary, auxiliary_count, ints, floats)

    @staticmethod
    def tree_predict(source: Int, count: Int, centers: Int, center_count: Int,
                     nodes: Int, node_count: Int, rows: Int, features: Int, labels_word: Int) raises -> List[Int32]:
        # The query rows go up straight from the caller's words (put_addr,
        # synchronised): no host List copy of the whole block first (lane
        # fb2-neighbors). The caller (bindings/cluster_public_native_pack.mojo)
        # keeps X alive through this call. Same words uploaded, same labels.
        var c = read_f32(centers, center_count) if center_count > 0 else List[Float32]()
        var tree = read_i32(nodes, node_count) if node_count > 0 else List[Int32]()
        var ops = DeviceOps()
        var xs = ops.put_addr(source, count)
        var labels = bisect_predict_slot(ops, xs, rows, features, c, tree, labels_word)
        _ = ops^
        _ = c^
        _ = tree^
        return labels^

    @staticmethod
    def prepare(centers: Int, clusters: Int, features: Int) raises -> Int:
        return xc_centers_prepare(f32_ptr(centers), clusters, features)

    @staticmethod
    def release(handle: Int) raises:
        xc_centers_release(handle)

    @staticmethod
    def resident_query(handle: Int, kind: Int, source: Int, rows: Int, clusters: Int,
                       features: Int, destination: Int) raises -> Float64:
        return xc_resident_query(handle, kind, f32_ptr(source), rows, clusters, features, destination)


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def kmeans_variants_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _kmeans_variants_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _kmeans_variants_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                             ff: Int, nf: Int, result: Int, context: Int,
                             sink: NativeDescriptorError) abi("C") -> Int:
    return kmeans_variants_dispatch[VariantsDeviceBackend](operation, aa, na, pp, np, ff, nf, result, context, sink)


struct KMeansVariantsDeviceAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(KMEANS_VARIANTS_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(kmeans_variants_device_v1)


comptime KMEANS_VARIANTS_DEVICE_API = SharedSlot[KMeansVariantsDeviceAPI,
    ("MojolearnKMeansVariantsDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnKMeansVariantsDeviceFastV1")]
