# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GPU binding's drug-development table (`pharmadev_native_api_v1`, pharmadev/pharmadev_api.mojo; lane
nf-pharmadev): one launch per operation on pharmadev/pharmadev_device_run.mojo."""
from core.shared_slot import SharedSlot
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from checks.numerics import GLOBAL_NUMERIC_MODE
from pharmadev.pharmadev_api import PD_ABI, PD_MODE, PD_NCA, PD_DRC, PD_PBPK, PD_BE
from pharmadev.pharmadev_dispatch import pd_check, pd_answer, pd_first_failure
from pharmadev.pharmadev_device_run import pd_nca_device, pd_drc_device, pd_pbpk_device, pd_be_device


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def pharmadev_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _pharmadev_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _pharmadev_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        pd_check(operation, aa, na, pp, np, ff, nf, result)
        if operation == PD_MODE:
            pd_answer(result, Int(GLOBAL_NUMERIC_MODE))
            return 0
        if operation == PD_NCA:
            pd_nca_device(aa, pp, ff)
        elif operation == PD_BE:
            pd_be_device(aa, pp, ff)
        elif operation == PD_DRC:
            pd_drc_device(aa, pp, ff)
        else:
            pd_pbpk_device(aa, pp, ff)
        pd_answer(result, pd_first_failure(operation, aa, pp))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct PharmadevDeviceAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(PD_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(pharmadev_device_v1)


comptime PHARMADEV_DEVICE_API = SharedSlot[PharmadevDeviceAPI,
    ("MojolearnPharmadevDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnPharmadevDeviceFastV1")]
