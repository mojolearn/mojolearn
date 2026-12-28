# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The GPU binding's FlowSOM table (`flowsom_native_api_v1`, lane flowsom-1): the operations on DeviceOps."""
from core.shared_slot import SharedSlot
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from x_cluster.flowsom_api import FLOWSOM_ABI, FLOWSOM_MODE, FLOWSOM_MAP
from checks.numerics import GLOBAL_NUMERIC_MODE
from x_cluster.device_ops import DeviceOps
from x_cluster.flowsom_dispatch import flowsom_check, flowsom_answer, flowsom_run


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def flowsom_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _flowsom_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _flowsom_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        flowsom_check(operation, aa, na, pp, np, ff, nf, result)
        if operation == FLOWSOM_MODE:
            flowsom_answer(result, Int(GLOBAL_NUMERIC_MODE))
            return 0
        var ops = DeviceOps()
        var x_slot = -1
        if operation == FLOWSOM_MAP:
            # predict's X straight from the caller's rows, or a hand-off slot named by a negative word (lane w833)
            var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
            var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
            x_slot = ops.put_addr(a[unsafe_offset=0], max(p[unsafe_offset=0], 0) * max(p[unsafe_offset=1], 0))
        flowsom_run(ops, operation, aa, pp, ff, x_slot)
        _ = ops^
        flowsom_answer(result, 0)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct FlowsomDeviceAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(FLOWSOM_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(flowsom_device_v1)


comptime FLOWSOM_DEVICE_API = SharedSlot[FlowsomDeviceAPI,
    ("MojolearnFlowsomDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnFlowsomDeviceFastV1")]
