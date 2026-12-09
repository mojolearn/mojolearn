# SPDX-License-Identifier: Apache-2.0
"""THE RANDOM-STREAMS GPU IMAGE'S TYPED TABLE (lane typed-core-L9, wave 6): one operation, RUN of one request on the
device column (randstreams/device.mojo `rs_run_device` over the door's words, randstreams/run.mojo layout; the
by-name `randstreams_run` export of the same body is deleted, lane FW-FN1 wave 6). The family's door (bindings/randstreams_door.mojo, in the host image)
reaches it here when the admitted device is the GPU, with the GIL released, instead of a by-name attribute read and
a call with two boxed integers whose returned error text the door raised. Request: a [words address], p [word
count]; the entry answers 0. A refusal propagates as the native error: the same words. RUN only: no Python object,
no Python import. Not split across cores here: one request is one device fill; the kernels own their parallel
form."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from randstreams.device import rs_run_device
from randstreams.native_abi import RANDSTREAMS_NATIVE_ABI, RANDSTREAMS_OP_RUN_WORDS


def randstreams_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (operation != RANDSTREAMS_OP_RUN_WORDS or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0
                or result == 0):
            raise Error("randstreams native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        rs_run_device(a[0], p[0])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct RandstreamsNativeAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(RANDSTREAMS_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(randstreams_native_v1)


comptime RANDSTREAMS_NATIVE_API = SharedSlot[RandstreamsNativeAPI, ("MojolearnRandstreamsDeviceNativeAPIIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnRandstreamsDeviceNativeAPIFastV1")]
