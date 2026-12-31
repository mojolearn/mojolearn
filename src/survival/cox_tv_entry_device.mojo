# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GPU column's entry of the time-varying survival functions (lane NEW-BIOMED, 2026-12-06): the table
`mojolearn.survival.timevarying.v1` of survival/cox_tv_entry.mojo (the same operations and request words).

  0     to_long_format: start = 0 and stop = the duration of every row, a pure relabelling of the caller's column
        with no arithmetic, the host copy of survival/cox_tv_long.mojo on every column (by design: a device round
        trip of a copy only adds two transfers); durations lent on the device are copied there and stay there
  1     add_covariate_to_timeline: on the device (lane gpu-gaps, 2026-12-08: survival/cox_tv_long_device.mojo, the
        host column's bodies over binary64 words: the delayed times and the cumulative sums are arithmetic over
        the change rows); it ran the host code of survival/cox_tv_long.mojo on this column before
  2, 3  schoenfeld_residuals, proportional_hazard_test: on the device (lane gpu-gaps, 2026-12-08:
        survival/cox_tv_diag_device.mojo over the shared device Cox step, the host column's bodies; they were
        refused here naming the CPU library)
  4     survival_along_path: the subjects found and one subject walked per device thread (survival/
        cox_tv_request_device.mojo `tv_path_run`)
  5     concordance_index_time_varying: one row per device thread, integer counts summed on the device
        (survival/cox_tv_request_device.mojo `tv_concordance_run`, the scores as a one-column linear predictor)
An array lent on the device is read where it lies, and the answers of 0, 1, 2 and 4 are then device fields (lane w911). 4 and 5
of host arrays check and code the rows on the host, where they lie (lane w928: `_path_host`, `_concordance_host`).
"""
from std.memory import unsafe_memset_zero
from max.gpu.host import DeviceBuffer
from core.device_lent import LentAnswers
from core.fn_entry_kit import FnResult
from core.lent_wide import LentWide
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from survival.common import F64P
from survival.cox_tv_entry import (
    SURVIVAL_TV_ADDRESSES, SURVIVAL_TV_DTYPE, SURVIVAL_TV_INTS, SURVIVAL_TV_FLOATS, SURVIVAL_TV_OP_LONG, SURVIVAL_TV_OP_TIMELINE,
    SURVIVAL_TV_OP_SCHOENFELD, SURVIVAL_TV_OP_PH_TEST, SURVIVAL_TV_OP_PATH, SURVIVAL_TV_OP_CONCORDANCE,
    survival_tv_timeline_names, survival_tv_path_check, survival_tv_path_codes, tv_concordance_table, tv_ties, tv_there,
    tv_long_fields, tv_timeline_fields, tv_schoenfeld_fields, tv_path_fields,
)
from survival.cox_tv import par_copy64
from survival.cox_tv_device import cox_tv_concordance_device, tv_path_device
from survival.cox_tv_long_device import covariate_timeline_run, TL_BASE, TL_COVARIATES, TL_ENUM
from survival.cox_tv_long import to_long_format_columns
from survival.cox_tv_diag import tv_path_bounds, COX_PH_IDENTITY, COX_PH_KM
from survival.cox_tv_diag_device import cox_tv_diag_run, TV_SCH_ROWS, TV_SCH_TIMES, TV_SCH_RESID, TV_SCH_SCALED
from survival.cox_tv_request_device import tv_concordance_run, tv_land, tv_long_start, tv_long_stop, tv_path_run

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


def _f(a: _IntP, slot: Int) -> F64P:
    return F64P(unsafe_from_address=a[unsafe_offset=slot])


def _kept_field(mut fields: FnResult, mut answers: LentAnswers, which: Int, shape: List[Int],
                mut kept: List[DeviceBuffer[DType.uint64]], at: Int, count: Int) raises:
    """Field `which` of the entry's RESULT, `count` float64 words the run kept in kept[at]: device words where an array
    was lent (core/device_lent.mojo LentAnswers), else a host field."""
    var address = answers.alloc(fields, which, shape)
    if count > 0:
        tv_land(kept[at], count, address, answers.there)


def _long(a: _IntP, n: Int, there: Int) raises -> Int:
    """Operation 0. Host durations: the host copy (module note). Durations lent on the device: an answer the caller gave
    no dst for is a device field of the RESULT whose handle this answers (0: none was)."""
    if there == 0:
        to_long_format_columns(_f(a, 0), n, _f(a, 1), _f(a, 2))
        return 0
    var fields = tv_long_fields()
    var answers = LentAnswers(True)
    var start_dst = answers.alloc(fields, 0, [n]) if a[unsafe_offset=1] == 0 else 0
    var stop_dst = answers.alloc(fields, 1, [n]) if a[unsafe_offset=2] == 0 else 0
    if n > 0:
        if a[unsafe_offset=1] != 0:
            unsafe_memset_zero(_f(a, 1), n)
        else:
            tv_long_start(n, start_dst)
        tv_long_stop(a[unsafe_offset=0], n, a[unsafe_offset=2] if a[unsafe_offset=2] != 0 else stop_dst, a[unsafe_offset=2] == 0)
    answers.give(fields)
    return fields.mint()


def _path_host(a: _IntP, q: _IntP) raises -> Int:
    """Operation 4 of host arrays: the subjects and the strata codes by one pass each over the rows, which are host words
    already (survival/cox_tv_entry.mojo's, as the CPU column's), then the walk; the RESULT's handle. Lane w928: no upload,
    launch or wait beside the walk's own."""
    var r = q[unsafe_offset=0]
    var bounds = tv_path_bounds(_f(a, 0), _f(a, 1), r)
    var subjects = len(bounds) - 1
    var codes = List[Int32](length=1, fill=Int32(0))
    var has_strata = a[unsafe_offset=4] != 0
    if has_strata:
        codes = survival_tv_path_codes(_f(a, 4), r, q[unsafe_offset=3])
    var fields = tv_path_fields()
    var cum_dst = fields.alloc(0, [subjects, q[unsafe_offset=4]])
    var surv_dst = fields.alloc(1, [subjects, q[unsafe_offset=4]])
    tv_path_device(bounds, a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], Int(codes.unsafe_ptr()), has_strata, r, a[unsafe_offset=5], a[unsafe_offset=6], q[unsafe_offset=1], a[unsafe_offset=7], a[unsafe_offset=8], q[unsafe_offset=2],
                   q[unsafe_offset=3], a[unsafe_offset=9], q[unsafe_offset=4], cum_dst, surv_dst)
    _ = len(codes)  # read through its address above
    return fields.mint()


def _concordance_host(a: _IntP, n: Int) raises -> Float64:
    """Operation 5 of host arrays: the checked table (one host pass, survival/cox_tv_entry.mojo `tv_concordance_table`), then
    the counts, the scores the linear predictor of one covariate of mean 0 and coefficient 1."""
    var t = tv_concordance_table(a, n)
    t.p = 1
    t.x = List[Float64](length=max(n, 1), fill=0.0)
    par_copy64(F64P(unsafe_from_address=Int(t.x.unsafe_ptr())), _f(a, 3), n)
    var zero = List[Float64](length=1, fill=0.0)
    var one = List[Float64](length=1, fill=1.0)
    return cox_tv_concordance_device(t, zero, one)


def _widened(mut wide: LentWide, operation: Int, q: _IntP) raises:
    """The inputs of the call that were lent as float32 or int32, widened where they lie (core/lent_wide.mojo). The count of
    each is the operation's (survival/cox_tv_entry.mojo THE REQUEST). Nothing for a call that was lent none."""
    if operation < SURVIVAL_TV_OP_LONG or operation > SURVIVAL_TV_OP_CONCORDANCE or tv_there(q) == 0:
        return
    var n = q[unsafe_offset=0]
    var p = q[unsafe_offset=1]
    var counts: List[Int]
    if operation == SURVIVAL_TV_OP_LONG:
        counts = [n]
    elif operation == SURVIVAL_TV_OP_TIMELINE:
        var m = q[unsafe_offset=2]
        counts = [n * p, m, m, m * q[unsafe_offset=3]]
    elif operation == SURVIVAL_TV_OP_CONCORDANCE:
        counts = [n, n, n, n, n]
    elif operation == SURVIVAL_TV_OP_PATH:
        var b = q[unsafe_offset=2]
        counts = [n, n, n, n * p, n, p, p, b, b * q[unsafe_offset=3], q[unsafe_offset=4]]
    else:
        counts = [n * p, n, n, n, n, n, p, p * p, p, p, p]
    for k in range(len(counts)):  # small-loop(the operation's inputs)
        wide.array(k, SURVIVAL_TV_DTYPE + k, counts[k])


def survival_tv_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                          context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != SURVIVAL_TV_ADDRESSES or np != SURVIVAL_TV_INTS or nf != SURVIVAL_TV_FLOATS or not aa or not pp
                or not ff or not result):
            raise Error("RuntimeError: survival time-varying entry: the request layout differs")
        var wide = LentWide(aa, na, pp, np)
        _widened(wide, operation, _IntP(unsafe_from_address=pp))
        var a = _IntP(unsafe_from_address=wide.aa)
        var q = _IntP(unsafe_from_address=wide.pp)
        var f = F64P(unsafe_from_address=ff)
        var word = 0
        # lane w911: which input addresses lie in device memory, one bit a slot (the device functions' `there` words)
        var there = tv_there(q)
        if operation == SURVIVAL_TV_OP_LONG:
            word = _long(a, q[unsafe_offset=0], there)
        elif operation == SURVIVAL_TV_OP_TIMELINE:
            # lane gpu-gaps: on the device (survival/cox_tv_long_device.mojo, the host column's bodies over words);
            # was the host code of survival/cox_tv_long.mojo on this column
            var names = survival_tv_timeline_names(a, q)
            there &= 15  # (the four tables; int 25 is cv_cols' count here, no dtype word)
            var c = q[unsafe_offset=1]
            var qv = q[unsafe_offset=3]
            var kept = List[DeviceBuffer[DType.uint64]]()
            var rows = covariate_timeline_run(a[unsafe_offset=0], q[unsafe_offset=0], c, q[unsafe_offset=4], q[unsafe_offset=5], q[unsafe_offset=6], q[unsafe_offset=7], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], q[unsafe_offset=2], qv,
                                              q[unsafe_offset=8] != 0, f[unsafe_offset=0], -1, there, kept,
                                              Int(names.unsafe_ptr()) if len(names) > 0 else 0, q[unsafe_offset=10] != 0)
            _ = len(names)  # read through its address above
            var fields = tv_timeline_fields()
            var answers = LentAnswers(there != 0)
            _kept_field(fields, answers, 0, [rows, c], kept, TL_BASE, rows * c)
            _kept_field(fields, answers, 1, [rows, qv], kept, TL_COVARIATES, rows * qv)
            if q[unsafe_offset=9] != 0:
                _kept_field(fields, answers, 2, [rows], kept, TL_ENUM, rows)
            answers.give(fields)
            word = fields.mint()
        elif operation == SURVIVAL_TV_OP_SCHOENFELD:
            # lane gpu-gaps: on the device (survival/cox_tv_diag_device.mojo); was refused naming the CPU library
            var p = q[unsafe_offset=1]
            var kept = List[DeviceBuffer[DType.uint64]]()
            var e_count = cox_tv_diag_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9], q[unsafe_offset=0], p,
                                          tv_ties(q[unsafe_offset=2]), False, 0, 0, 0, 0, there, kept)
            var fields = tv_schoenfeld_fields()
            var answers = LentAnswers(there != 0)
            _kept_field(fields, answers, 0, [e_count, p], kept, TV_SCH_RESID, e_count * p)
            _kept_field(fields, answers, 1, [e_count, p], kept, TV_SCH_SCALED, e_count * p)
            _kept_field(fields, answers, 2, [e_count], kept, TV_SCH_ROWS, e_count)
            _kept_field(fields, answers, 3, [e_count], kept, TV_SCH_TIMES, e_count)
            answers.give(fields)
            word = fields.mint()
        elif operation == SURVIVAL_TV_OP_PH_TEST:
            if q[unsafe_offset=3] < COX_PH_IDENTITY or q[unsafe_offset=3] > COX_PH_KM:
                raise Error("ValueError: time_transform must be 'rank', 'km', 'identity' or 'log'")
            var none = List[DeviceBuffer[DType.uint64]]()
            _ = cox_tv_diag_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9], q[unsafe_offset=0], q[unsafe_offset=1],
                                tv_ties(q[unsafe_offset=2]), True, q[unsafe_offset=3], a[unsafe_offset=10], a[unsafe_offset=11], a[unsafe_offset=12], there, none)
        elif operation == SURVIVAL_TV_OP_PATH:
            survival_tv_path_check(q)
            if there == 0:
                word = _path_host(a, q)
                _IntP(unsafe_from_address=result)[] = word
                return 0
            var fields = tv_path_fields()
            var answers = LentAnswers(True)
            tv_path_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9], q[unsafe_offset=0], q[unsafe_offset=1], q[unsafe_offset=2], q[unsafe_offset=3], q[unsafe_offset=4],
                        there, fields, answers)
            answers.give(fields)
            word = fields.mint()
        elif operation == SURVIVAL_TV_OP_CONCORDANCE:
            _f(a, 5)[unsafe_offset=0] = _concordance_host(a, q[unsafe_offset=0]) if there == 0 else tv_concordance_run(
                a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], q[unsafe_offset=0], there)
        else:
            raise Error("RuntimeError: unknown survival time-varying operation " + String(operation))
        wide.keep()  # its words are read by the runs above
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
