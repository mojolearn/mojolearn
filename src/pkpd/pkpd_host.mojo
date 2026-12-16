# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CPU host binding's pharmacometrics table (`pkpd_native_api_v1`, pkpd/pkpd_api.mojo; lane pk-ode-1): the batched matrix
exponential, its affine (infusion) action and the subject simulation on pkpd/pkpd_host_run.mojo."""
from core.shared_slot import SharedSlot
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from pkpd.pkpd_api import PKPD_ABI, PKPD_MODE, PKPD_EXPM, PKPD_EXPM_AFFINE
from checks.numerics import GLOBAL_NUMERIC_MODE
from pkpd.pkpd_dispatch import pkpd_check, pkpd_answer, pkpd_first_failure
from pkpd.pkpd_host_run import pkpd_expm_host, pkpd_expm_affine_host, pkpd_sim_host


def pkpd_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        pkpd_check(operation, aa, na, pp, np, ff, nf, result)
        if operation == PKPD_MODE:
            pkpd_answer(result, Int(GLOBAL_NUMERIC_MODE))
            return 0
        if operation == PKPD_EXPM:
            pkpd_expm_host(aa, pp)
        elif operation == PKPD_EXPM_AFFINE:
            pkpd_expm_affine_host(aa, pp)
        else:
            pkpd_sim_host(aa, pp, ff)
        pkpd_answer(result, pkpd_first_failure(operation, aa, pp))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct PkpdHostAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(PKPD_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(pkpd_host_v1)


comptime PKPD_HOST_API = SharedSlot[PkpdHostAPI,
    ("MojolearnPkpdHostIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnPkpdHostFastV1")]
