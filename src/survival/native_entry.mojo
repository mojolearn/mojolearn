# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SURVIVAL GPU IMAGE'S TYPED TABLE (lane typed-core-L8 wave 4g): one operation, RUN of one Cox or survival-metric
device request (survival/run.mojo words, survival/survival_device.mojo `run_device`), the body of the former by-name
`x_survival_run` export. Request: a [words address], p [word count]; the entry answers 0. A refusal propagates as the
native error (the door raised the export's returned text before: the same words). RUN only: no Python object, no
Python import. Not split across cores here: one request is one device run; the kernels own their parallel form."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from survival.cox_resid_device import survival_run_device
from survival.native_abi import SURVIVAL_NATIVE_ABI, SURVIVAL_OP_DEVICE_RUN


def survival_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation != SURVIVAL_OP_DEVICE_RUN or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            raise Error("survival native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        # task T17: survival/cox_resid_device.mojo takes RUN_COX_RESID and hands every other request to `run_device`
        survival_run_device(a[0], p[0])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct SurvivalNativeAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(SURVIVAL_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(survival_native_v1)


comptime SURVIVAL_NATIVE_API = SharedSlot[SurvivalNativeAPI, ("MojolearnSurvivalDeviceNativeAPIIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnSurvivalDeviceNativeAPIFastV1")]
