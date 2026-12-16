# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PDE HOST IMAGE'S TYPED TABLE (audit lane A1, wave 5): one operation, RUN of one request on the host column
(pde/pde_plan.mojo `pde_request_read` over the door's words, then pde/host/pde_host.mojo `pde_run_host`, split across
the host's cores there), the body the by-name `x_pde_run` export runs. A GPU image's door reaches it for
device="cpu" beside a GPU set, with the GIL released, instead of a by-name attribute read and a call with two boxed
integers whose returned error text the door raised. Request: a [words address], p [word count]; the entry answers 0.
A refusal propagates as the native error: the same words. RUN only: no Python object, no Python import. The slot's
name is this image's own (the host image of either mode lives beside the GPU images in one process)."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from pde.pde_plan import pde_request_read
from pde.host.pde_host import pde_run_host
from pde.native_abi import PDE_NATIVE_ABI, PDE_OP_RUN_WORDS


def pde_host_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation != PDE_OP_RUN_WORDS or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            raise Error("pde native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        pde_run_host(pde_request_read(a[0], p[0]))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct PdeHostNativeAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(PDE_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(pde_host_native_v1)


comptime PDE_HOST_NATIVE_API = SharedSlot[PdeHostNativeAPI, ("MojolearnPdeHostNativeAPIIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnPdeHostNativeAPIFastV1")]
