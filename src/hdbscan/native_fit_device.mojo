# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Original dedicated HDBSCAN device fit/preparation doors, without Python transport."""
from core.hostptr import f32_ptr, i32_ptr
from core.shared_slot import SharedSlot
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from hdbscan.hdbscan_fit_api import HDBSCAN_FIT_ABI, HdbscanFitRequest, HdbscanFitState, HdbscanPredictionState
from hdbscan.native_fit_dispatch import HdbscanFitBackend, hdbscan_fit_dispatch
from hdbscan.impl.hdbscan_door_impl import hdbscan_fit_door_run, prediction_data_door_run
from checks.numerics import GLOBAL_NUMERIC_MODE
# lane w520-s3a: store_centers' kernels on the binding's one context
from hdbscan.impl.centers import hdbscan_centers_device
from hdbscan.impl.hdbscan_door_impl import HDB_DEVCTX_SLOT
from core.neural_context import process_ctx
from core.hostptr import read_f32, read_i32


struct HdbscanFitDeviceBackend(HdbscanFitBackend):
    @staticmethod
    def mode() -> Int:
        return GLOBAL_NUMERIC_MODE

    @staticmethod
    def host() -> Bool:
        return False

    @staticmethod
    def fit(request: HdbscanFitRequest, mut state: HdbscanFitState) raises -> Int:
        var o = request.options.copy()
        var lp = i32_ptr(request.labels.address)
        var cp = f32_ptr(request.core_distances.address)
        var ip = i32_ptr(Int(state.info.unsafe_ptr()))
        var pp = f32_ptr(request.probabilities.address)
        var tpp = lp
        var tcp = lp
        var tlp = cp
        var tsp = lp
        var invp = lp
        if o.prediction_data:
            tpp = i32_ptr(Int(state.tree_parents.unsafe_ptr()))
            tcp = i32_ptr(Int(state.tree_children.unsafe_ptr()))
            tlp = f32_ptr(Int(state.tree_lambdas.unsafe_ptr()))
            tsp = i32_ptr(Int(state.tree_sizes.unsafe_ptr()))
            invp = i32_ptr(Int(state.inverse.unsafe_ptr()))
        # lane w530-t16 (gen_min_span_tree): the MST words when the member sized them (`ask_mst`), else 0
        var mst = state.mst_words()
        return hdbscan_fit_door_run(f32_ptr(request.source.address), lp, cp, ip, o.prediction_data, tpp, tcp, tlp, tsp, invp, True, pp, o.rows, o.features, o.min_samples, o.min_cluster_size, o.max_cluster_size, Float32(o.alpha), o.allow_single, o.method, Float32(o.epsilon), o.metric, mst, Int(state.mst_to.unsafe_ptr()) if mst != 0 else 0, Int(state.mst_distance.unsafe_ptr()) if mst != 0 else 0, state.knn_words(), state.knn_width)

    @staticmethod
    def prediction(mut state: HdbscanPredictionState, rows: Int, edges: Int,
        condensed: Int, clusters: Int, deaths: Int, selected: Int,
        offsets: Int, index_into: Int) raises -> Int:
        return prediction_data_door_run(state.parents, state.children, state.lambdas, state.sizes,
            edges, rows, condensed, state.labels, state.inverse, clusters,
            f32_ptr(deaths), i32_ptr(selected), i32_ptr(Int(state.exemplars.unsafe_ptr())),
            i32_ptr(offsets), i32_ptr(index_into))

    @staticmethod
    def centers(x: Int, labels: Int, probabilities: Int, rows: Int, features: Int, clusters: Int,
        centroids: Int, medoids: Int, measured: Int, metric: Int) raises:
        # lane w520-s3a: store_centers on the device (hdbscan/impl/centers.mojo kernels), the binding's one context
        var ctx = process_ctx[HDB_DEVCTX_SLOT]()
        hdbscan_centers_device(ctx, read_f32(x, rows * features), read_i32(labels, rows), read_f32(probabilities, rows),
            rows, features, clusters, centroids, medoids, measured, metric)


from core.device_work_lock import DeviceWorkHold, device_work_entry


def hdbscan_fit_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _hdbscan_fit_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _hdbscan_fit_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return hdbscan_fit_dispatch[HdbscanFitDeviceBackend](operation, aa, na, pp, np, ff, nf, result, context, sink)


struct HdbscanFitDeviceAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(HDBSCAN_FIT_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(hdbscan_fit_device_v1)


comptime HDBSCAN_FIT_DEVICE_API = SharedSlot[HdbscanFitDeviceAPI,
    ("MojolearnHdbscanFitDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnHdbscanFitDeviceFastV1")]
