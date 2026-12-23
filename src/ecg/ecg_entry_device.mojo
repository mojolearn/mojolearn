# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GPU column's entry of the ECG functions (lane NEW-BIOMED, 2026-12-06): the table `mojolearn.ecg.v1` of
ecg/ecg_entry.mojo (the same operations, request words and refusals), every operation on ecg/qrs_device.mojo.
THE DEVICE-WORK LOCK (core/device_work_lock.mojo) is held once around the whole operation, for every adapter."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.device_work_lock import DeviceWorkHold, device_work_entry
from ecg.qrs import pt_design
from ecg.qrs_device import (
    pt_detect_device, correct_peaks_device, compare_device, rr_device, mean_hr_device, hrv_device,
)
from core.member_dtypes import MEMBER_F64
from ecg.ecg_entry import (
    ECG_ADDRESSES, ECG_INTS, ECG_FLOATS, ECG_OP_DETECT, ECG_OP_CORRECT, ECG_OP_COMPARE, ECG_OP_RR, ECG_OP_MEAN_HR,
    ECG_OP_HRV, ecg_check, ecg_blocks, ecg_rr_scale,
)
from ecg.qrs_body import CMP_WORDS, HRV_WORDS

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def ecg_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                  sink: NativeDescriptorError) abi("C") -> Int:
    var hold = DeviceWorkHold(device_work_entry())
    var status = _ecg_device_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _ecg_device_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if na != ECG_ADDRESSES or np != ECG_INTS or nf != ECG_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: ecg entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        ecg_check(operation, a, q, f)
        if operation == ECG_OP_DETECT:
            var design = pt_design(f[0], f[1], f[2], q[2], q[1])
            pt_detect_device(a[0], q[0], q[1], f[0], design, a[1], a[2])
        elif operation == ECG_OP_CORRECT:
            correct_peaks_device(a[0], q[0], q[1], a[1], q[2], q[3], q[4], q[5], a[2])
        elif operation == ECG_OP_COMPARE:
            compare_device(q[0], a[0], q[1], a[1], q[2], q[3], a[2], ecg_blocks(a, 3, CMP_WORDS))
        elif operation == ECG_OP_RR:
            var how = ecg_rr_scale(q)
            var lo = f[1] >= 0.0
            var hi = f[2] > 0.0
            if q[4] == MEMBER_F64:
                if how == 2:
                    rr_device[DType.uint64, True](q[0], a[0], q[1], f[0], False, f[1], lo, f[2], hi, a[1], a[2])
                else:
                    rr_device[DType.uint64, False](q[0], a[0], q[1], f[0], how == 1, f[1], lo, f[2], hi, a[1], a[2])
            elif how == 2:
                rr_device[DType.int32, True](q[0], a[0], q[1], f[0], False, f[1], lo, f[2], hi, a[1], a[2])
            else:
                rr_device[DType.int32, False](q[0], a[0], q[1], f[0], how == 1, f[1], lo, f[2], hi, a[1], a[2])
        elif operation == ECG_OP_MEAN_HR:
            mean_hr_device(q[0], a[0], q[1], f[0], q[2] == 1, f[1], f[1] >= 0.0, f[2], f[2] > 0.0, a[1])
        elif operation == ECG_OP_HRV:
            hrv_device(q[0], a[0], q[1], f[0], ecg_blocks(a, 1, HRV_WORDS))
        else:
            raise Error("RuntimeError: unknown ecg operation " + String(operation))
        _IntP(unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
