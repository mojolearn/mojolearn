# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native descriptor over the unchanged x_cluster device numerical owner.
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from x_cluster.device_ops import DeviceOps
from hierarchy.cluster_descriptor_impl import hierarchy_cluster_fit
from hierarchy.cluster_descriptor_schema import (
    HIERARCHY_CLUSTER_ABI, HIERARCHY_CLUSTER_MODE, HIERARCHY_CLUSTER_CAPABILITIES,
    HIERARCHY_CLUSTER_CAP_FIT, HIERARCHY_CLUSTER_CAP_DEVICE, HIERARCHY_CLUSTER_CAP_FOLD_X,
    hierarchy_cluster_validate_call,
)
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
        else:
            # The same operations owner as x_cluster_call, including its
            # context, scratch ownership and synchronization on destruction.
            var ops = DeviceOps()
            # HIERARCHY_CLUSTER_CAP_FOLD_X: a negative X word is a fold slot, put into an ops slot on the device.
            var x_slot = -1
            if a[0] < 0 and p[0] > 0:
                comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
                    raise Error("hierarchy cluster provider: the fast image reads host X words (no fold X word)")
                x_slot = ops.put_addr(a[0], p[0])
            hierarchy_cluster_fit(ops, a, p, ff, x_slot)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = answer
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
