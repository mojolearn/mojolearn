# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GPU binding's pharmacometrics table (`pkpd_native_api_v1`, pkpd/pkpd_api.mojo; lane pk-ode-1): the batched matrix
exponential, its affine (infusion) action and the subject simulation on pkpd/pkpd_device_run.mojo."""
from core.shared_slot import SharedSlot
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from pkpd.pkpd_api import PKPD_ABI, PKPD_MODE, PKPD_EXPM, PKPD_EXPM_AFFINE
from checks.numerics import GLOBAL_NUMERIC_MODE
from pkpd.pkpd_dispatch import pkpd_check, pkpd_answer, pkpd_first_failure
from pkpd.pkpd_device_run import pkpd_expm_device, pkpd_expm_affine_device, pkpd_sim_device


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def pkpd_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _pkpd_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _pkpd_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        pkpd_check(operation, aa, na, pp, np, ff, nf, result)
        if operation == PKPD_MODE:
            pkpd_answer(result, Int(GLOBAL_NUMERIC_MODE))
            return 0
        if operation == PKPD_EXPM:
            pkpd_expm_device(aa, pp)
        elif operation == PKPD_EXPM_AFFINE:
            pkpd_expm_affine_device(aa, pp)
        else:
            pkpd_sim_device(aa, pp, ff)
        pkpd_answer(result, pkpd_first_failure(operation, aa, pp))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct PkpdDeviceAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(PKPD_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(pkpd_device_v1)


comptime PKPD_DEVICE_API = SharedSlot[PkpdDeviceAPI,
    ("MojolearnPkpdDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnPkpdDeviceFastV1")]
