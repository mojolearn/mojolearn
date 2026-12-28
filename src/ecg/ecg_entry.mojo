# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ECG FUNCTIONS' ENTRY (lane NEW-BIOMED, 2026-12-06): one Python-free `NativeDescriptorCall` for the public
functions of ecg/qrs.mojo, called through the C library's generic function call (core/schema/functions/
biomed_ecg.json). `ecg_host_v1` is the CPU column's entry; `ecg_device_v1` (ecg/ecg_entry_device.mojo) the GPU
column's, the same table name and request.

THE OPERATIONS (ECG_OPERATIONS) and THE REQUEST (addresses borrowed until return; m lines; index tables int32,
padded with -1 after each line's last index; statistics float64):
  0 pan_tompkins_detect   a: 0 sig (m x n float32), 1 beats out (m x n), 2 counts out (m)
                          i: 0 m, 1 n, 2 order                       f: 0 fs, 1 lowcut, 2 highcut
  1 correct_peaks         a: 0 sig (m x n float32), 1 peak_inds (m x k), 2 corrected out (m x k)
                          i: 0 m, 1 n, 2 k, 3 search_radius, 4 smooth_window_size, 5 peak_dir (0 up, 1 down,
                          2 both, 3 compare)
  2 compare_annotations   a: 0 ref_sample (m x a), 1 test_sample (m x b), 2 matching_sample_nums out (m x a),
                          3 .. 10 the statistics out (m each): tp, fp, fn, sensitivity, positive_predictivity,
                          false_positive_rate, mean_abs_error, mean_error
                          i: 0 m, 1 a, 2 b, 3 window_width
  3 calc_rr               a: 0 qrs_locs (m x k), 1 rr out (m x k float64, NaN padded), 2 counts out (m)
                          i: 0 m, 1 k, 2 rr_units (0 samples, 1 seconds), 3 qrs_units (the same two); qrs_locs'
                          dtype (int 6) is MEMBER_I32, or MEMBER_F64: beats in seconds or fractions of a sample
                          f: 0 fs (0: None), 1 min_rr (-1: None; given values are >= 0, so 0 is a bound, as
                          wfdb's `rr[rr > 0]`), 2 max_rr (-1: None; given values are > 0)
  4 calc_mean_hr          a: 0 rr (m x k float64, NaN padded), 1 mean heart rate out (m)
                          i: 0 m, 1 k, 2 rr_units                                         f: as calc_rr
  5 hrv_time_domain       a: 0 qrs_locs (m x k), 1 .. 6 the measures out (m each): mean_nn, sdnn, rmssd, sdsd,
                          pnn50, mean_hr                                                  i: 0 m, 1 k     f: 0 fs
  every operation         i: 6, 7 the dtype words of arrays 0 and 1, core/device_write.mojo DEVICE_ARRAY_BIT set where
                          the array is lent on the device (GPU column only; lane w923). An output of such a call given
                          address 0 is a device field of the RESULT the entry mints, whose handle is the result word
Every refusal is the native error sink's text, in the public words.
"""
from core.device_write import on_device
from core.member_dtypes import MEMBER_F64
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from ecg.qrs import (
    pt_design, pt_detect_host, correct_peaks_host, compare_host, rr_host, mean_hr_host, hrv_host, ecg_rows_check,
    ECG_MONOTONE_TEXT, ECG_PEAK_RANGE_TEXT,
)
from ecg.qrs_body import CMP_WORDS, HRV_WORDS

comptime ECG_ABI = "mojolearn.ecg.v1"
comptime ECG_OPERATIONS = "0 pan_tompkins_detect fs;1 correct_peaks -;2 compare_annotations -;3 calc_rr fs;4 calc_mean_hr fs;5 hrv_time_domain fs"
comptime ECG_OPERATION_COUNT = 6
comptime ECG_ADDRESSES = 11
comptime ECG_INTS = 8
#: the dtype words of the first and the second array (THE REQUEST)
comptime ECG_I_DTYPE = 6
comptime ECG_FLOATS = 3
comptime ECG_OP_DETECT = 0
comptime ECG_OP_CORRECT = 1
comptime ECG_OP_COMPARE = 2
comptime ECG_OP_RR = 3
comptime ECG_OP_MEAN_HR = 4
comptime ECG_OP_HRV = 5

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def ecg_blocks(a: _IntP, first: Int, count: Int) raises -> List[Int]:
    """The output addresses a[first .. first + count) (each an m-word float64 buffer the call gives)."""
    # lane AUDIT-W2-CORE: `blocks`, not `out` (the argument convention word; AGENTS.md part 6)
    var blocks = List[Int](length=count, fill=0)
    for j in range(count):  # small-loop(the statistics' output buffers)
        if a[unsafe_offset=first + j] == 0:
            raise Error("RuntimeError: ecg entry: an output buffer is missing")
        blocks[j] = a[unsafe_offset=first + j]
    return blocks^


def ecg_rr_scale(q: _IntP) -> Int:
    """calc_rr's conversion from the beats' unit (q[3]) to the intervals' (q[2]): 0 none, 1 divide by fs, 2 times fs."""
    if q[unsafe_offset=2] == q[unsafe_offset=3]:
        return 0
    return 1 if q[unsafe_offset=2] == 1 else 2


def _host_rows_check(dtype: Int, rows: Int, m: Int, cap: Int, limit: Int, monotone: Bool, text: String) raises:
    """`ecg_rows_check` of a table the host holds; one lent on the device is checked there by the device entry."""
    if not on_device(dtype):
        ecg_rows_check(rows, m, cap, limit, monotone, text)


def ecg_check(operation: Int, a: _IntP, q: _IntP, f: _F64P) raises:
    """The refusals every column makes before its work (wfdb's and scipy's words where they have them), on the
    caller's host buffers, once per call."""
    if operation == ECG_OP_DETECT:
        if q[unsafe_offset=0] < 1 or q[unsafe_offset=1] < 1:
            raise Error("ValueError: pan_tompkins_detect: sig must hold at least one sample on each line")
    elif operation == ECG_OP_CORRECT:
        # numpy's empty argmax: a peak whose window [ind - r, ind + r] starts past the signal
        if q[unsafe_offset=3] >= 1:
            _host_rows_check(q[unsafe_offset=ECG_I_DTYPE + 1], a[unsafe_offset=1], q[unsafe_offset=0], q[unsafe_offset=2], q[unsafe_offset=1] + q[unsafe_offset=3], False, ECG_PEAK_RANGE_TEXT)
    elif operation == ECG_OP_COMPARE:
        if q[unsafe_offset=3] < 1:
            raise Error("ValueError: compare_annotations: window_width must be a positive number of samples")
        _host_rows_check(q[unsafe_offset=ECG_I_DTYPE], a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=1], -1, True, ECG_MONOTONE_TEXT)
        _host_rows_check(q[unsafe_offset=ECG_I_DTYPE + 1], a[unsafe_offset=1], q[unsafe_offset=0], q[unsafe_offset=2], -1, True, ECG_MONOTONE_TEXT)
    elif operation == ECG_OP_RR or operation == ECG_OP_MEAN_HR or operation == ECG_OP_HRV:
        var seconds = operation != ECG_OP_HRV and q[unsafe_offset=2] == 1
        # fs converts between samples and seconds: calc_rr needs it when its two units differ, calc_mean_hr for
        # rr_units='samples'
        if operation == ECG_OP_RR and q[unsafe_offset=3] != 0 and q[unsafe_offset=3] != 1:
            raise Error("ValueError: qrs_units must be 'samples' or 'seconds'")
        var needs_fs = (operation == ECG_OP_HRV or (operation == ECG_OP_RR and q[unsafe_offset=2] != q[unsafe_offset=3])
                        or (operation == ECG_OP_MEAN_HR and not seconds))
        if needs_fs and not (f[unsafe_offset=0] > 0.0):
            raise Error("ValueError: fs must be a positive sampling frequency in Hz")
        if operation != ECG_OP_HRV and q[unsafe_offset=2] != 0 and q[unsafe_offset=2] != 1:
            raise Error("ValueError: rr_units must be 'samples' or 'seconds'")


def ecg_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if na != ECG_ADDRESSES or np != ECG_INTS or nf != ECG_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: ecg entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        ecg_check(operation, a, q, f)
        if operation == ECG_OP_DETECT:
            var design = pt_design(f[unsafe_offset=0], f[unsafe_offset=1], f[unsafe_offset=2], q[unsafe_offset=2], q[unsafe_offset=1])
            pt_detect_host(a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], design, a[unsafe_offset=1], a[unsafe_offset=2])
        elif operation == ECG_OP_CORRECT:
            correct_peaks_host(a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=1], a[unsafe_offset=1], q[unsafe_offset=2], q[unsafe_offset=3], q[unsafe_offset=4], q[unsafe_offset=5], a[unsafe_offset=2])
        elif operation == ECG_OP_COMPARE:
            compare_host(q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], a[unsafe_offset=1], q[unsafe_offset=2], q[unsafe_offset=3], a[unsafe_offset=2], ecg_blocks(a, 3, CMP_WORDS))
        elif operation == ECG_OP_RR:
            var how = ecg_rr_scale(q)
            if q[unsafe_offset=ECG_I_DTYPE] == MEMBER_F64:
                if how == 2:
                    rr_host[DType.uint64, True](q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], False, f[unsafe_offset=1], f[unsafe_offset=1] >= 0.0, f[unsafe_offset=2], f[unsafe_offset=2] > 0.0, a[unsafe_offset=1], a[unsafe_offset=2])
                else:
                    rr_host[DType.uint64](q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], how == 1, f[unsafe_offset=1], f[unsafe_offset=1] >= 0.0, f[unsafe_offset=2], f[unsafe_offset=2] > 0.0, a[unsafe_offset=1], a[unsafe_offset=2])
            elif how == 2:
                rr_host[DType.int32, True](q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], False, f[unsafe_offset=1], f[unsafe_offset=1] >= 0.0, f[unsafe_offset=2], f[unsafe_offset=2] > 0.0, a[unsafe_offset=1], a[unsafe_offset=2])
            else:
                rr_host(q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], how == 1, f[unsafe_offset=1], f[unsafe_offset=1] >= 0.0, f[unsafe_offset=2], f[unsafe_offset=2] > 0.0, a[unsafe_offset=1], a[unsafe_offset=2])
        elif operation == ECG_OP_MEAN_HR:
            mean_hr_host(q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], q[unsafe_offset=2] == 1, f[unsafe_offset=1], f[unsafe_offset=1] >= 0.0, f[unsafe_offset=2], f[unsafe_offset=2] > 0.0, a[unsafe_offset=1])
        elif operation == ECG_OP_HRV:
            hrv_host(q[unsafe_offset=0], a[unsafe_offset=0], q[unsafe_offset=1], f[unsafe_offset=0], ecg_blocks(a, 1, HRV_WORDS))
        else:
            raise Error("RuntimeError: unknown ecg operation " + String(operation))
        _IntP(unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
