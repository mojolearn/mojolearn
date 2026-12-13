# SPDX-License-Identifier: Apache-2.0
"""THE RANDOM-STREAMS HOST IMAGE'S TYPED TABLE (lane typed-core-L9, wave 6): one operation, RUN of one request on
the host column (randstreams/run.mojo `rs_run_host`, split across the host's cores there; the host image's
by-name `randstreams_run` export of the same body is deleted, lane FW-FN1 wave 6). The host image routes the GPU image's names on a CPU-only installation; a door
that holds this image as its GPU image reaches it here, with the GIL released. Request: a [words address], p [word
count]; the entry answers 0. A refusal propagates as the native error: the same words. RUN only: no Python object,
no Python import. The slot's name is this image's own."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from randstreams.run import rs_run_host
from randstreams.native_abi import RANDSTREAMS_NATIVE_ABI, RANDSTREAMS_OP_RUN_WORDS


def randstreams_host_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                               result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (operation != RANDSTREAMS_OP_RUN_WORDS or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0
                or result == 0):
            raise Error("randstreams native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        rs_run_host(a[0], p[0])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct RandstreamsHostNativeAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(RANDSTREAMS_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(randstreams_host_native_v1)


comptime RANDSTREAMS_HOST_NATIVE_API = SharedSlot[RandstreamsHostNativeAPI, ("MojolearnRandstreamsHostNativeAPIIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnRandstreamsHostNativeAPIFastV1")]
