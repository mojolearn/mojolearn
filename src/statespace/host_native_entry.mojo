# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATE-SPACE HOST IMAGE'S TYPED TABLE (lane typed-core-L9, wave 6): one operation, RUN of one request on the
host column (statespace/request.mojo `ss_request_read` over the door's words, then statespace/host.mojo
`ss_run_host`, the filters split across the host's cores there; the by-name `x_statespace_run` export of the same
body is deleted, lane FW-FN1 wave 6). A GPU image's door reaches it for device="cpu" beside a GPU set, with the GIL released, instead of a by-name
attribute read and a call with two boxed integers whose returned error text the door raised. Request: a [words
address], p [word count]; the entry answers 0. A refusal propagates as the native error: the same words. RUN only:
no Python object, no Python import. The slot's name is this image's own (the host image of either mode lives beside
the GPU images in one process)."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from statespace.request import ss_request_read
from statespace.host import ss_run_host
from statespace.native_abi import STATESPACE_NATIVE_ABI, STATESPACE_OP_RUN_WORDS


def statespace_host_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                              result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (operation != STATESPACE_OP_RUN_WORDS or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0
                or result == 0):
            raise Error("statespace native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        ss_run_host(ss_request_read(a[0], p[0]))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct StatespaceHostNativeAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(STATESPACE_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(statespace_host_native_v1)


comptime STATESPACE_HOST_NATIVE_API = SharedSlot[StatespaceHostNativeAPI, ("MojolearnStatespaceHostNativeAPIIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnStatespaceHostNativeAPIFastV1")]
