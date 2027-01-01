# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GPU column's entry of the ECG functions (lane NEW-BIOMED, 2026-12-06): the table `mojolearn.ecg.v1` of
ecg/ecg_entry.mojo (the same operations, request words and refusals), every operation on ecg/qrs_device.mojo.
THE DEVICE-WORK LOCK (core/device_work_lock.mojo) is held once around the whole operation, for every adapter."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.device_lent import LentAnswers
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import f5_addr, f5_field
from core.lent_wide import LentWide
from core.member_dtypes import MEMBER_F64, MEMBER_I32
from core.result_store import ResultArray, result_mint
from ecg.qrs import ECG_MONOTONE_TEXT, ECG_PEAK_RANGE_TEXT, pt_design
from ecg.qrs_device import (
    pt_detect_device, correct_peaks_device, compare_device, rr_device, mean_hr_device, hrv_device, rows_refused_device,
    ECG_LENT_IN0, ECG_LENT_IN1, ECG_LENT_OUT0, ECG_LENT_OUT1, ECG_LENT_STATS,
)
from ecg.ecg_entry import (
    ECG_ADDRESSES, ECG_INTS, ECG_FLOATS, ECG_I_DTYPE, ECG_OP_DETECT, ECG_OP_CORRECT, ECG_OP_COMPARE, ECG_OP_RR,
    ECG_OP_MEAN_HR, ECG_OP_HRV, ecg_check, ecg_blocks, ecg_rr_scale,
)

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def ecg_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                  sink: NativeDescriptorError) abi("C") -> Int:
    var hold = DeviceWorkHold(device_work_entry())
    var status = _ecg_device_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


struct _Answers(Movable):
    """The outputs of one call (lane w923): the caller's host buffers, and, for an array lent on the device, the fields of
    the RESULT this entry mints for every output the core gave no address. A call of host arrays holds two empty lists."""
    var answers: LentAnswers
    var fields: List[ResultArray]
    #: the drivers' lent word (ecg/qrs_device.mojo)
    var lent: Int

    def __init__(out self, lent: Int):
        self.answers = LentAnswers(lent != 0)
        self.fields = List[ResultArray]()
        self.lent = lent

    def at(mut self, address: Int, var name: String, dtype: Int, shape: List[Int], bit: Int) raises -> Int:
        """Where an output goes: `address`, or its own device words, whose bit of the lent word is set."""
        if address != 0 or not self.answers.there:
            return address
        var bytes = 4 if dtype == MEMBER_I32 else 8
        for k in range(len(shape)):  # small-loop(the output's axes)
            bytes *= shape[k]
        if bytes == 0:
            self.fields.append(f5_field(name^, dtype, shape, True))
            return f5_addr(self.fields[len(self.fields) - 1])
        self.lent |= bit
        return self.answers.make(name^, dtype, shape, bytes, len(self.fields))

    def statistics(mut self, a: _IntP, first: Int, names: List[String], m: Int) raises -> List[Int]:
        """`ecg_blocks` of the m-word statistics at a[first ..], in the schema's order."""
        if not self.answers.there:
            return ecg_blocks(a, first, len(names))
        var blocks = List[Int](capacity=len(names))
        for j in range(len(names)):  # small-loop(the statistics)
            blocks.append(self.at(a[unsafe_offset=first + j], names[j].copy(), MEMBER_F64, List[Int](length=1, fill=m),
                                  1 << (ECG_LENT_STATS + j)))
        return blocks^

    def mint(mut self) raises -> Int:
        """The result word: the RESULT of a call given an array on the device, else 0."""
        if not self.answers.there:
            return 0
        self.answers.give_into(self.fields)
        if len(self.fields) == 0:
            return 0
        var fields = List[ResultArray]()
        swap(fields, self.fields)
        return result_mint(-1, fields^)


def _lent_rows_check(dtype: Int, rows: Int, m: Int, cap: Int, limit: Int, monotone: Bool, text: String) raises:
    """ecg/ecg_entry.mojo `ecg_check`'s look at an index table, of one lent on the device."""
    if on_device(dtype) and rows_refused_device(rows, m, cap, limit, monotone):
        raise Error(text)


def _ecg_device_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if na != ECG_ADDRESSES or np != ECG_INTS or nf != ECG_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: ecg entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var wide = LentWide(aa, na, pp, np)
        if operation == ECG_OP_MEAN_HR:  # (the one operation that reads float64 alone: float32 or int32 intervals on the device widened there)
            wide.array(0, ECG_I_DTYPE, q[unsafe_offset=0] * q[unsafe_offset=1])
            a = _IntP(unsafe_from_address=wide.aa)
            q = _IntP(unsafe_from_address=wide.pp)
        ecg_check(operation, a, q, f)
        var first = q[unsafe_offset=ECG_I_DTYPE]
        # (the second dtype word is an array's in two operations only; the core packs 0 for the others)
        var second = q[unsafe_offset=ECG_I_DTYPE + 1] if operation == ECG_OP_CORRECT or operation == ECG_OP_COMPARE else 0
        var to = _Answers((ECG_LENT_IN0 if on_device(first) else 0) | (ECG_LENT_IN1 if on_device(second) else 0))
        if operation == ECG_OP_DETECT:
            var design = pt_design(f[unsafe_offset=0], f[unsafe_offset=1], f[unsafe_offset=2], q[unsafe_offset=2], q[unsafe_offset=1])
            var beats = to.at(a[unsafe_offset=1], String("qrs_inds"), MEMBER_I32, [q[unsafe_offset=0], q[unsafe_offset=1]], ECG_LENT_OUT0)
            var counts = to.at(a[unsafe_offset=2], String("counts"), MEMBER_I32, List[Int](length=1, fill=q[unsafe_offset=0]), ECG_LENT_OUT1)
            pt_detect_device(a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], design, beats, counts, to.lent)
        elif operation == ECG_OP_CORRECT:
            if q[unsafe_offset=3] >= 1:
                _lent_rows_check(second, a[unsafe_offset=1], q[unsafe_offset=0], q[unsafe_offset=2], q[unsafe_offset=1] + q[unsafe_offset=3], False, ECG_PEAK_RANGE_TEXT)
            var moved = to.at(a[unsafe_offset=2], String("corrected_peak_inds"), MEMBER_I32, [q[unsafe_offset=0], q[unsafe_offset=2]], ECG_LENT_OUT0)
            correct_peaks_device(a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=1], a[unsafe_offset=1], q[unsafe_offset=2], q[unsafe_offset=3], q[unsafe_offset=4], q[unsafe_offset=5], moved, to.lent)
        elif operation == ECG_OP_COMPARE:
            _lent_rows_check(first, a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=1], -1, True, ECG_MONOTONE_TEXT)
            _lent_rows_check(second, a[unsafe_offset=1], q[unsafe_offset=0], q[unsafe_offset=2], -1, True, ECG_MONOTONE_TEXT)
            var matching = to.at(a[unsafe_offset=2], String("matching_sample_nums"), MEMBER_I32, [q[unsafe_offset=0], q[unsafe_offset=1]], ECG_LENT_OUT0)
            var stats = to.statistics(a, 3, ["tp", "fp", "fn", "sensitivity", "positive_predictivity",
                                             "false_positive_rate", "mean_abs_error", "mean_error"], q[unsafe_offset=0])
            compare_device(q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], a[unsafe_offset=1], q[unsafe_offset=2], q[unsafe_offset=3], matching, stats, to.lent)
        elif operation == ECG_OP_RR:
            var rr = to.at(a[unsafe_offset=1], String("rr"), MEMBER_F64, [q[unsafe_offset=0], q[unsafe_offset=1]], ECG_LENT_OUT0)
            var counts = to.at(a[unsafe_offset=2], String("counts"), MEMBER_I32, List[Int](length=1, fill=q[unsafe_offset=0]), ECG_LENT_OUT1)
            var on = to.lent
            var how = ecg_rr_scale(q)
            var lo = f[unsafe_offset=1] >= 0.0
            var hi = f[unsafe_offset=2] > 0.0
            if first & ~DEVICE_ARRAY_BIT == MEMBER_F64:
                if how == 2:
                    rr_device[DType.uint64, True](q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], False, f[unsafe_offset=1], lo, f[unsafe_offset=2], hi, rr, counts, on)
                else:
                    rr_device[DType.uint64, False](q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], how == 1, f[unsafe_offset=1], lo, f[unsafe_offset=2], hi, rr, counts, on)
            elif how == 2:
                rr_device[DType.int32, True](q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], False, f[unsafe_offset=1], lo, f[unsafe_offset=2], hi, rr, counts, on)
            else:
                rr_device[DType.int32, False](q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], how == 1, f[unsafe_offset=1], lo, f[unsafe_offset=2], hi, rr, counts, on)
        elif operation == ECG_OP_MEAN_HR:
            var rate = to.at(a[unsafe_offset=1], String("mean_hr"), MEMBER_F64, List[Int](length=1, fill=q[unsafe_offset=0]), ECG_LENT_OUT0)
            mean_hr_device(q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], q[unsafe_offset=2] == 1, f[unsafe_offset=1], f[unsafe_offset=1] >= 0.0, f[unsafe_offset=2], f[unsafe_offset=2] > 0.0, rate, to.lent)
        elif operation == ECG_OP_HRV:
            var stats = to.statistics(a, 1, ["mean_nn", "sdnn", "rmssd", "sdsd", "pnn50", "mean_hr"], q[unsafe_offset=0])
            hrv_device(q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], stats, to.lent)
        else:
            raise Error("RuntimeError: unknown ecg operation " + String(operation))
        wide.keep()  # (its words are read by the run above, which has waited)
        _IntP(unsafe_from_address=result)[] = to.mint()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
