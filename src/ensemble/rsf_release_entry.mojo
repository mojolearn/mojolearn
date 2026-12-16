# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RANDOM SURVIVAL FOREST'S RESIDENT-MODEL RELEASE AS AN ENTRY (lane N-SURV, pass 3 wave 1, 2026-12-06): the
body of the device image's `x_survx_rsf_release` (bindings/_mojolearn_x_survx_rsf.mojo, the Python door's capsule
destructor), survx/rsf_device.mojo `rsf_resident_release`, as a descriptor entry the C library's route names
(core/member_route_rows_surv.mojo: `route.fourth` on a GPU column), so the survx member (survx/survx_member.mojo
`_rsf_release`) returns a fitted forest's device copy at its refit, import or free, as the door's capsule does.

Request: operation 0, no addresses, p [the handle]; answers 0. A stale or unknown handle is ignored by the store. GPU
build only (it imports the device image's store); no Python. Serial by nature: one release.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from ensemble.rsf_device import rsf_resident_release


def survx_rsf_release_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation != 0 or na != 0 or np != 1 or nf != 0 or pp == 0:
            raise Error("survx rsf release ABI: invalid request")
        var p = native_descriptor_words(pp, np)
        rsf_resident_release(p[0])
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
