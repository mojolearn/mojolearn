# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PDE HOST IMAGE'S TYPED TABLE (audit lane A1, wave 5): one operation, RUN of one request on the host column
(pde/pde_plan.mojo `pde_request_read` over the door's words, then pde/host/pde_host.mojo `pde_run_host`, split across
the host's cores there), the body the by-name `x_pde_run` export runs. A GPU image's door reaches it for
device="cpu" beside a GPU set, with the GIL released, instead of a by-name attribute read and a call with two boxed
integers whose returned error text the door raised. Request: a [words address], p [word count]; the entry answers 0.
A refusal propagates as the native error: the same words. RUN only: no Python object, no Python import."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from pde.pde_plan import pde_request_read, PDE_OP_HEAT_BACKWARD
from pde.host.pde_adjoint_host import pde_pull_host
from pde.host.pde_host import pde_run_host
from pde.native_abi import PDE_OP_RUN_WORDS


def pde_host_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation != PDE_OP_RUN_WORDS or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            raise Error("pde native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var r = pde_request_read(a[0], p[0])
        if r.op >= PDE_OP_HEAT_BACKWARD:
            pde_pull_host(r)
        else:
            pde_run_host(r)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
