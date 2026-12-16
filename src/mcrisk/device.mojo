# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GPU binding's Monte Carlo pricing and risk table (`mcrisk_native_api_v1`, mcrisk/api.mojo; lane nf-montecarlo):
every operation on mcrisk/device_run.mojo (and its later files), the same unit bodies the host table runs."""
from core.shared_slot import SharedSlot
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from checks.numerics import GLOBAL_NUMERIC_MODE
from mcrisk.api import (
    MC_ABI, MC_MODE, MC_BS, MC_IV, MC_SDE, MC_PRICE, MC_AMERICAN, MC_VAR, MC_MCVAR, MC_STRESS, MC_COPULA,
)
from mcrisk.dispatch import mcrisk_check, mcrisk_answer
from mcrisk.device_run import (
    mcrisk_bs_device, mcrisk_iv_device, mcrisk_sde_device, mcrisk_price_device, mcrisk_american_device,
    mcrisk_var_device, mcrisk_mcvar_device, mcrisk_stress_device, mcrisk_copula_device,
)


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def mcrisk_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _mcrisk_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _mcrisk_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        mcrisk_check(operation, aa, na, pp, np, ff, nf, result)
        if operation == MC_MODE:
            mcrisk_answer(result, Int(GLOBAL_NUMERIC_MODE))
            return 0
        if operation == MC_BS:
            mcrisk_bs_device(aa, pp)
        elif operation == MC_IV:
            mcrisk_iv_device(aa, pp, ff)
        elif operation == MC_SDE:
            mcrisk_sde_device(aa, pp, ff)
        elif operation == MC_PRICE:
            mcrisk_price_device(aa, pp, ff)
        elif operation == MC_AMERICAN:
            mcrisk_american_device(aa, pp, ff)
        elif operation == MC_VAR:
            mcrisk_var_device(aa, pp)
        elif operation == MC_MCVAR:
            mcrisk_answer(result, mcrisk_mcvar_device(aa, pp, ff))
            return 0
        elif operation == MC_STRESS:
            mcrisk_stress_device(aa, pp)
        elif operation == MC_COPULA:
            mcrisk_answer(result, mcrisk_copula_device(aa, pp))
            return 0
        else:
            raise Error("mcrisk ABI: operation not built in this binding")
        mcrisk_answer(result, -1)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct McriskDeviceAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(MC_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(mcrisk_device_v1)


comptime MCRISK_DEVICE_API = SharedSlot[McriskDeviceAPI,
    ("MojolearnMcriskDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnMcriskDeviceFastV1")]
