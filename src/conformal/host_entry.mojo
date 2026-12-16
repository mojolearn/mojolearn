# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONFORMAL HOST COLUMN'S TYPED ENTRY (lane P3-F6a FN-CONFCAUSAL, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md
4.4: "for the Ed families a host typed entry over the existing `run_host(address, count)` is written first"). The
host twin of the GPU image's table (conformal/native_entry.mojo `conformal_native_v1`): the SAME one operation, RUN of
one conformal request (conformal/request.mojo words) at a [words address], p [word count], answering 0, here on the
host cores (conformal/run.mojo `run_host`, the bodies the Python door's host column runs:
bindings/conformal_column_door.mojo `conf_run` calls `run_host` with the same words). A refusal is the native error.

Who calls it: the C function entry conformal/fn_entry.mojo through the route row's companion slot on the CPU column
(core/function_rows_f6a.mojo), and lane E3b's CONFORMAL member family (spec 7.2) on the CPU column. On a GPU column the
same companion slot names `conformal_native_v1` (the device column). No module state; nothing Python. Not split here:
`run_host` splits every row-independent loop across the host cores itself (conformal/run.mojo module note)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from conformal.run import run_host
from conformal.native_abi import CONFORMAL_OP_DEVICE_RUN

#: The host column's table name (the device column's is conformal/native_abi.mojo CONFORMAL_NATIVE_ABI); one
#: operation, the same request words.
comptime CONFORMAL_HOST_ABI = "mojolearn.conformal.host.v1"
comptime CONFORMAL_HOST_OPERATION_COUNT = 1
comptime CONFORMAL_HOST_OPERATIONS = "0 run -"


def conformal_host_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                             result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """RUN of the request of p[0] words at a[0] on the host column (the device entry's checks, word for word)."""
    try:
        if operation != CONFORMAL_OP_DEVICE_RUN or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            raise Error("conformal native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        run_host(a[0], p[0])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
