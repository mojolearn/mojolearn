# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURALOPS GPU IMAGE'S TYPED TABLE (audit lane A1, wave 5): one operation, RUN of one program on the device
column (neuralops/no_plan.mojo `no_program_read` over the door's words, then neuralops/device/no_device.mojo
`no_run_device`), the body the by-name `x_neuralops_run` export runs. Another image's door reaches it here (an
explicit device or a numeric mode that is this image's), with the GIL released, instead of a by-name attribute read
and a call with two boxed integers whose returned error text the door raised. Request: a [words address], p [word
count]; the entry answers 0. A refusal propagates as the native error: the same words. RUN only: no Python object,
no Python import. Not split across cores here: one request is one device program; the kernels own their parallel
form."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from neuralops.no_plan import no_program_read
from neuralops.device.no_device import no_run_device
from neuralops.native_abi import NEURALOPS_OP_RUN_WORDS


def neuralops_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation != NEURALOPS_OP_RUN_WORDS or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            raise Error("neuralops native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        no_run_device(no_program_read(a[0], p[0]))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
