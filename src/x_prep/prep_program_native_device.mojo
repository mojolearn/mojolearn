# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Image-local adapter to the existing preprocessing program executor."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.scaler_native_api import PrepProgramKernels, PrepProgramRequest
from x_prep.device import run_program_device
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0

struct PrepProgramDeviceKernels(PrepProgramKernels):
    @staticmethod
    def mode() raises -> Int:
        return Int(GLOBAL_NUMERIC_MODE)

    @staticmethod
    def run(r: PrepProgramRequest) raises:
        # THE DEVICE-WORK LOCK (lane pin-rest, core/device_work_lock.mojo DEVICE_WORK_ROOT0): the program runs on
        # x_prep/store_slot.mojo `x_prep_ctx`, fixed at device 0; the generic entry (core/scaler_native_api.mojo
        # `prep_program_v1`) takes nothing, so the device run holds the caller's record and device 0's.
        var hold = DeviceWorkHold(device_work_entry_root0())
        run_program_device(r.arena, r.words, r.program, r.stages)
        hold.give()
