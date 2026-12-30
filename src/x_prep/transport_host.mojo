# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The x_prep transport entry of the CPU column (core/transport_abi.mojo has its
operations). XP_RUN runs the host program runner; the device-only operations
refuse."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from x_prep.host.program import run_program_host
from core.transport_abi import XP_RUN, xp_validate_call


def x_prep_transport_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                             ff: Int, nf: Int, result: Int, context: Int,
                             sink: NativeDescriptorError) abi("C") -> Int:
    try:
        xp_validate_call(operation, na, np, nf, result)
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        if operation != XP_RUN:
            raise Error("x_prep transport ABI: the host binding has no device operation " + String(operation))
        if a[0] == 0 or a[1] == 0 or p[0] < 0 or p[1] < 0:
            raise Error("x_prep: invalid program buffers")
        run_program_host(a[0], p[0], a[1], p[1])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = p[1]
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
