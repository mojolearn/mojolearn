# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONFORMAL GPU IMAGE'S TYPED TABLE (lane typed-core-L8 wave 5): one operation, RUN of one conformal device
request (conformal/request.mojo words, conformal/device.mojo `run_device`), the body of the former by-name
`x_conformal_run` export. Request: a [words address], p [word count]; the entry answers 0. A refusal propagates as the
native error (the door raised the export's returned text before: the same words). RUN only: no Python object, no
Python import. Not split across cores here: one request is one device run; the kernels own their parallel form."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from conformal.device import run_device
from conformal.native_abi import CONFORMAL_OP_DEVICE_RUN


def conformal_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation != CONFORMAL_OP_DEVICE_RUN or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            raise Error("conformal native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        run_device(a[0], p[0])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
