# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU host binding's FlowSOM table (`flowsom_native_api_v1`, lane flowsom-1): the operations on HostOps."""
from core.shared_slot import SharedSlot
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from x_cluster.flowsom_api import FLOWSOM_ABI, FLOWSOM_MODE
from checks.numerics import GLOBAL_NUMERIC_MODE
from x_cluster.host.host_ops import HostOps
from x_cluster.flowsom_dispatch import flowsom_check, flowsom_answer, flowsom_run


def flowsom_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        flowsom_check(operation, aa, na, pp, np, ff, nf, result)
        if operation == FLOWSOM_MODE:
            flowsom_answer(result, Int(GLOBAL_NUMERIC_MODE))
            return 0
        var ops = HostOps()
        flowsom_run(ops, operation, aa, pp, ff)
        _ = ops^
        flowsom_answer(result, 0)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct FlowsomHostAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(FLOWSOM_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(flowsom_host_v1)


comptime FLOWSOM_HOST_API = SharedSlot[FlowsomHostAPI,
    ("MojolearnFlowsomHostIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnFlowsomHostFastV1")]
