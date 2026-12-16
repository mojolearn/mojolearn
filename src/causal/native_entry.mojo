# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL GPU IMAGE'S TYPED TABLE (lane typed-core-L8 wave 4f): one operation, RUN of one causal device request
(causal/request.mojo words, causal/device.mojo `run_device`), the body of the former by-name `x_causal_run` export.
Request: a [words address], p [word count]; the entry answers 0. A refusal propagates as the native error (the door
raised the export's returned text before: the same words). RUN only: no Python object, no Python import.
Not split across cores here: one request is one device run; the kernels own their parallel form."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from causal.device import run_device
from causal.native_abi import CAUSAL_NATIVE_ABI, CAUSAL_NATIVE_COUNT, CAUSAL_OP_DEVICE_RUN


def causal_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                     result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation != CAUSAL_OP_DEVICE_RUN or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            raise Error("causal native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        run_device(a[0], p[0])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct CausalNativeAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(CAUSAL_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(causal_native_v1)


comptime CAUSAL_NATIVE_API = SharedSlot[CausalNativeAPI, ("MojolearnCausalDeviceNativeAPIIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnCausalDeviceNativeAPIFastV1")]
