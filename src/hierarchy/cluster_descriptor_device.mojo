# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native descriptor over the unchanged x_cluster device numerical owner.
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from x_cluster.device_ops import DeviceOps
from hierarchy.cluster_descriptor_impl import (
    hierarchy_cluster_fit, hierarchy_cluster_nearest, hierarchy_cluster_distances,
)
from hierarchy.cluster_descriptor_schema import (
    HIERARCHY_CLUSTER_ABI, HIERARCHY_CLUSTER_MODE, HIERARCHY_CLUSTER_CAPABILITIES,
    HIERARCHY_CLUSTER_CAP_FIT, HIERARCHY_CLUSTER_CAP_DEVICE, HIERARCHY_CLUSTER_CAP_FOLD_X,
    HIERARCHY_CLUSTER_NEAREST, HIERARCHY_CLUSTER_DISTANCES,
    hierarchy_cluster_validate_call, hierarchy_cluster_validate_query,
)
from core.hostptr import f32_ptr, i32_ptr
from core.shared_slot import SharedSlot


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def hierarchy_cluster_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter.
    Lane pin-rest: the fit runs on x_cluster's DeviceOps (`x_cluster_ctx`, fixed at device 0), so the entry holds the
    caller's record and device 0's (DEVICE_WORK_ROOT0)."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _hierarchy_cluster_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _hierarchy_cluster_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                                ff: Int, nf: Int, result: Int, context: Int,
                                sink: NativeDescriptorError) abi("C") -> Int:
    try:
        hierarchy_cluster_validate_call(operation, na, np, nf, result)
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var answer = 0
        if operation == HIERARCHY_CLUSTER_MODE:
            answer = GLOBAL_NUMERIC_MODE
        elif operation == HIERARCHY_CLUSTER_CAPABILITIES:
            answer = (HIERARCHY_CLUSTER_CAP_FIT | HIERARCHY_CLUSTER_CAP_DEVICE
                      | (HIERARCHY_CLUSTER_CAP_FOLD_X if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else 0))
        elif operation == HIERARCHY_CLUSTER_NEAREST or operation == HIERARCHY_CLUSTER_DISTANCES:
            # lane w735: X straight from the caller's words (or a fold slot), the answer straight into the caller's
            hierarchy_cluster_validate_query(a, p)
            var ops = DeviceOps()
            var xs = ops.put_addr(a[0], p[0] * p[2])
            if operation == HIERARCHY_CLUSTER_NEAREST:
                var labels = hierarchy_cluster_nearest(ops, xs, a, p)
                var view = ops.i[labels].create_sub_buffer[DType.int32](0, p[0])
                ops.ctx.enqueue_copy(dst_ptr=i32_ptr(a[3]), src_buf=view)
                ops.settle()
                _ = view^
            else:
                var dist = hierarchy_cluster_distances(ops, xs, a, p)
                var view = ops.f[dist].create_sub_buffer[DType.float32](0, p[0] * p[1])
                ops.ctx.enqueue_copy(dst_ptr=f32_ptr(a[2]), src_buf=view)
                ops.settle()
                _ = view^
            _ = ops^
        else:
            # The same operations owner as x_cluster_call, including its
            # context, scratch ownership and synchronization on destruction.
            var ops = DeviceOps()
            # HIERARCHY_CLUSTER_CAP_FOLD_X: a negative X word is a fold slot, put into an ops slot on the device; a negative
            # connectivity word is one too (lane w1090: a lent sparse matrix's edges)
            var edges_slot = -1
            if a[1] < 0 and p[1] > 0:
                edges_slot = ops.put_addr(a[1], p[1])
            var x_slot = -1
            if a[0] < 0 and p[0] > 0:
                comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
                    raise Error("hierarchy cluster provider: the fast image reads host X words (no fold X word)")
                x_slot = ops.put_addr(a[0], p[0])
            hierarchy_cluster_fit(ops, a, p, ff, x_slot, edges_slot)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = answer
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct HierarchyClusterDeviceAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(HIERARCHY_CLUSTER_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(hierarchy_cluster_device_v1)


# The extension image owns the table and name borrowed by PyCapsule.
comptime HIERARCHY_CLUSTER_DEVICE_API = SharedSlot[HierarchyClusterDeviceAPI, ("MojolearnHierarchyClusterDeviceAPIIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnHierarchyClusterDeviceAPIFastV3")]
