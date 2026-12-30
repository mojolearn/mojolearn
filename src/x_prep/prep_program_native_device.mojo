# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Image-local adapter to the existing preprocessing program executor."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.scaler_native_api import PrepProgramKernels, PrepProgramRequest
from x_prep.device import run_program_device
from core.device_work_lock import DeviceWorkHold, device_work_entry, device_work_entry_root0
from x_prep.program_place import program_on_plan_device

struct PrepProgramDeviceKernels(PrepProgramKernels):
    @staticmethod
    def mode() raises -> Int:
        return Int(GLOBAL_NUMERIC_MODE)

    @staticmethod
    def run(r: PrepProgramRequest) raises:
        # THE DEVICE-WORK LOCK (lane pin-rest, core/device_work_lock.mojo DEVICE_WORK_ROOT0): the generic entry
        # (core/scaler_native_api.mojo `prep_program_v1`) takes nothing, so the device run holds the record of the device it
        # runs on (x_prep/program_place.mojo): the calling thread's own, or the caller's and device 0's.
        var hold = DeviceWorkHold(
            device_work_entry() if program_on_plan_device(0, 0, 0, 0) else device_work_entry_root0())
        run_program_device(r.arena, r.words, r.program, r.stages)
        hold.give()
