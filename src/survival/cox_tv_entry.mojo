# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TIME-VARYING SURVIVAL FUNCTIONS' ENTRY (lane NEW-BIOMED, 2026-12-06): one Python-free
`NativeDescriptorCall` for the public functions of survival/cox_tv_long.mojo and survival/cox_tv_diag.mojo and the
start-stop concordance of survival/cox_tv.mojo, called through the C library's generic function call
(core/schema/functions/biomed_survival.json; docs/plans/C_LIBRARY_PASS3_SPEC.md section 4). This file is the HOST
column's entry (`survival_tv_host_v1`); survival/cox_tv_entry_device.mojo is the GPU column's
(`survival_tv_device_v1`), the same table name and operations.

THE OPERATIONS (SURVIVAL_TV_OPERATIONS) and THE REQUEST of each (every address borrowed until return; float64
buffers unless said; `n` rows):
  0 to_long_format            a: 0 duration (n), 1 start out (n), 2 stop out (n)                     i: 0 n
  1 add_covariate_to_timeline a: 0 long_form (n x c), 1 cv id (m), 2 cv time (m), 3 cv values (m x q),
                              7 cv_cols (0 none)
                              i: 0 n, 1 c, 2 m, 3 q, 4 id_col, 5 start_col, 6 stop_col, 7 event_col,
                              8 cumulative_sum, 9 add_enum, 10 overwrite, 25 cv_cols' count f: 0 delay
                              result: the RESULT of long_form (rows x c), covariates (rows x q), enum (rows)
  2 schoenfeld_residuals      a: 0 X (n x p), 1 start (n), 2 stop (n), 3 event (n), 4 weights (n; 0 none),
                              5 strata labels (n; 0 none), 6 params (p), 7 variance (p x p), 8 norm mean (p),
                              9 norm std (p)
                              i: 0 n, 1 p, 2 ties (0 efron, 1 breslow)
                              result: the RESULT of residuals, scaled_residuals (events x p), rows, times (events)
  3 proportional_hazard_test  a: 0 .. 9 as 2, 10 standard errors (p), 11 statistics out (p), 12 p-values out (p)
                              i: 0 n, 1 p, 2 ties, 3 time_transform (0 identity, 1 log, 2 rank, 3 km)
  4 survival_along_path       a: 0 path id (r), 1 start (r), 2 stop (r), 3 X (r x p), 4 strata codes (r; 0 none:
                              the fit's one baseline column), 5 norm mean (p), 6 params (p), 7 baseline times (b),
                              8 baseline cumulative hazard (b x k), 9 evaluation times (t)
                              i: 0 r, 1 p, 2 b, 3 k, 4 t
                              result: the RESULT of cumulative_hazard, survival_function (subjects x times)
  5 concordance_index_time_varying
                              a: 0 start (n), 1 stop (n), 2 event (n), 3 predicted scores (n, higher = more risk),
                              4 strata labels (n; 0 none), 5 the index out (1)                i: 0 n
ints SURVIVAL_TV_DTYPE + s hold the dtype word of the array at address s: its device bit says the array lies in device
memory (lane w911; the GPU column's entry reads it there and then answers device fields; op 0's outputs are fields of
a RESULT only then, for an address 1 or 2 that is 0). The CPU column is never lent one.
Every refusal is the native error sink's text, in the public words. Cost: what each operation's file states; this
entry reads its words once per call.
"""
from std.math import nan
from core.device_write import on_device
from core.fn_entry_kit import FN_F64, FnResult
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from survival.common import F64P, I32P, tasks_for
from survival.cox import COX_EFRON, COX_BRESLOW
from survival.cox_tv import CoxTvTable, encode_codes, cox_tv_concordance_host, par_copy64
from survival.cox_tv_long import Timeline, to_long_format_columns, covariate_timeline, timeline_names
from survival.cox_tv_diag import (
    Schoenfeld, cox_schoenfeld_host, cox_ph_test_host, tv_path_bounds, tv_path_host, COX_PH_IDENTITY, COX_PH_KM,
)

comptime SURVIVAL_TV_ABI = "mojolearn.survival.timevarying.v1"
comptime SURVIVAL_TV_OPERATIONS = "0 to_long_format -;1 add_covariate_to_timeline delay;2 schoenfeld_residuals -;3 proportional_hazard_test -;4 survival_along_path -;5 concordance_index_time_varying -"
comptime SURVIVAL_TV_OPERATION_COUNT = 6
comptime SURVIVAL_TV_ADDRESSES = 14
comptime SURVIVAL_TV_INTS = 26
#: the int of address slot 0's dtype word (the other slots' follow; core/device_write.mojo `on_device`)
comptime SURVIVAL_TV_DTYPE = 12
comptime SURVIVAL_TV_FLOATS = 1
comptime SURVIVAL_TV_OP_LONG = 0
comptime SURVIVAL_TV_OP_TIMELINE = 1
comptime SURVIVAL_TV_OP_SCHOENFELD = 2
comptime SURVIVAL_TV_OP_PH_TEST = 3
comptime SURVIVAL_TV_OP_PATH = 4
comptime SURVIVAL_TV_OP_CONCORDANCE = 5

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


def _f(a: _IntP, slot: Int) -> F64P:
    return F64P(unsafe_from_address=a[unsafe_offset=slot])


@always_inline
def _at(address: Int) -> F64P:
    return F64P(unsafe_from_address=address)


@always_inline
def _of(words: List[Float64]) -> F64P:
    """The words of a list the caller names again after they are read."""
    return _at(Int(words.unsafe_ptr()))


def tv_there(q: _IntP) -> Int:
    """One bit per address slot whose array lies in device memory (its dtype word's device bit: lane w911); 0 for a
    call that was lent none."""
    var there = 0
    for slot in range(SURVIVAL_TV_ADDRESSES):  # small-loop(the request's 14 address slots)
        if on_device(q[unsafe_offset=SURVIVAL_TV_DTYPE + slot]):
            there |= 1 << slot
    return there


def _fields_f64(var names: List[String]) -> FnResult:
    """An entry RESULT of float64 fields, by the schema's output names in its order."""
    var n = len(names)
    return FnResult(names^, List[Int](length=n, fill=FN_F64))


def tv_long_fields() -> FnResult:
    return _fields_f64([String("start"), String("stop")])


def tv_timeline_fields() -> FnResult:
    return _fields_f64([String("long_form"), String("covariates"), String("enum")])


def tv_schoenfeld_fields() -> FnResult:
    return _fields_f64([String("residuals"), String("scaled_residuals"), String("rows"), String("times")])


def tv_path_fields() -> FnResult:
    return _fields_f64([String("cumulative_hazard"), String("survival_function")])


def tv_strata_codes(labels: Int, n: Int) -> Tuple[List[Int32], Int]:
    """Strata labels (n float64 at `labels`, 0: none) as codes 0 .. k-1 in ascending label order, and k (1 for
    none)."""
    if labels == 0:
        return (List[Int32](length=max(n, 1), fill=Int32(0)), 1)
    var coded = encode_codes(F64P(unsafe_from_address=labels), n)
    return (coded[0].copy(), len(coded[1]))


def tv_concordance_request(a: _IntP, n: Int) raises -> Float64:
    """Operation 5's inputs as a table and the scores as the linear predictor (the host column's count)."""
    var t = tv_concordance_table(a, n)
    var eta = List[Float64](length=max(n, 1), fill=0.0)
    par_copy64(F64P(unsafe_from_address=Int(eta.unsafe_ptr())), _f(a, 3), n)
    return cox_tv_concordance_host(t, eta)


def tv_concordance_table(a: _IntP, n: Int) raises -> CoxTvTable:
    """Operation 5's start, stop and event (nonzero = True, lifelines' reading) and strata as a table, checked
    (stop >= start) in one pass across the host cores; shared by both columns' entries."""
    var t = CoxTvTable()
    t.n = n
    t.p = 0
    t.start = List[Float64](length=max(n, 1), fill=0.0)
    t.stop = List[Float64](length=max(n, 1), fill=0.0)
    t.event = List[Float64](length=max(n, 1), fill=0.0)
    var s0 = _f(a, 0)
    var s1 = _f(a, 1)
    var s2 = _f(a, 2)
    var d0 = F64P(unsafe_from_address=Int(t.start.unsafe_ptr()))
    var d1 = F64P(unsafe_from_address=Int(t.stop.unsafe_ptr()))
    var d2 = F64P(unsafe_from_address=Int(t.event.unsafe_ptr()))
    var bad = List[Int](length=1, fill=0)
    var bp_ = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def take(unit: Int) {imm n, imm chunk, imm s0, imm s1, imm s2, imm d0, imm d1, imm d2, imm bp_}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            d0[unsafe_offset=i] = s0[unsafe_offset=i]
            d1[unsafe_offset=i] = s1[unsafe_offset=i]
            d2[unsafe_offset=i] = 1.0 if s2[unsafe_offset=i] != 0.0 else 0.0
            if s1[unsafe_offset=i] < s0[unsafe_offset=i] or s0[unsafe_offset=i] != s0[unsafe_offset=i] or s1[unsafe_offset=i] != s1[unsafe_offset=i]:
                bp_[unsafe_offset=0] = 1

    if n > 0:
        host_parallelize(take, units)
    if bad[0] != 0:
        raise Error("ValueError: There exist values in the `stop_col` column that are less than the `start_col`"
            + " column (stop < start), or a NaN; each interval must end after it starts.")
    var codes = tv_strata_codes(a[unsafe_offset=4], n)
    t.strata = codes[0].copy()
    t.k = codes[1]
    t.has_strata = t.k > 1
    _ = len(bad)
    return t^


def survival_tv_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != SURVIVAL_TV_ADDRESSES or np != SURVIVAL_TV_INTS or nf != SURVIVAL_TV_FLOATS or not aa or not pp
                or not ff or not result):
            raise Error("RuntimeError: survival time-varying entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = F64P(unsafe_from_address=ff)
        var word = 0
        if operation == SURVIVAL_TV_OP_LONG:
            to_long_format_columns(_f(a, 0), q[unsafe_offset=0], _f(a, 1), _f(a, 2))
        elif operation == SURVIVAL_TV_OP_TIMELINE:
            var c = q[unsafe_offset=1]
            var qv = q[unsafe_offset=3]
            var tl = _timeline_of(a, q, f)
            var fields = tv_timeline_fields()
            par_copy64(_at(fields.alloc(0, [tl.rows, c])), _of(tl.base), tl.rows * c)
            par_copy64(_at(fields.alloc(1, [tl.rows, qv])), _of(tl.covariates), tl.rows * qv)
            if q[unsafe_offset=9] != 0:
                par_copy64(_at(fields.alloc(2, [tl.rows])), _of(tl.enum), tl.rows)
            _ = tl^
            word = fields.mint()
        elif operation == SURVIVAL_TV_OP_SCHOENFELD:
            var p = q[unsafe_offset=1]
            var sch = _schoenfeld_of(a, q)
            var e_count = sch.count
            var fields = tv_schoenfeld_fields()
            par_copy64(_at(fields.alloc(0, [e_count, p])), _of(sch.residuals), e_count * p)
            par_copy64(_at(fields.alloc(1, [e_count, p])), _of(sch.scaled), e_count * p)
            par_copy64(_at(fields.alloc(2, [e_count])), _of(sch.rows), e_count)
            par_copy64(_at(fields.alloc(3, [e_count])), _of(sch.times), e_count)
            _ = sch^
            word = fields.mint()
        elif operation == SURVIVAL_TV_OP_PH_TEST:
            survival_tv_ph_test(a, q)
        elif operation == SURVIVAL_TV_OP_PATH:
            var r = q[unsafe_offset=0]
            var bounds = tv_path_bounds(_f(a, 0), _f(a, 1), r)
            var subjects = len(bounds) - 1
            survival_tv_path_check(q)
            var codes = List[Int32](length=1, fill=Int32(0))
            var strata = I32P(unsafe_from_address=Int(codes.unsafe_ptr()))
            var has_strata = a[unsafe_offset=4] != 0
            if has_strata:
                codes = survival_tv_path_codes(_f(a, 4), r, q[unsafe_offset=3])
                strata = I32P(unsafe_from_address=Int(codes.unsafe_ptr()))
            var fields = tv_path_fields()
            var cum_dst = fields.alloc(0, [subjects, q[unsafe_offset=4]])
            var surv_dst = fields.alloc(1, [subjects, q[unsafe_offset=4]])
            tv_path_host(bounds, _f(a, 1), _f(a, 2), _f(a, 3), strata, has_strata, _f(a, 5), _f(a, 6), q[unsafe_offset=1],
                         _f(a, 7), _f(a, 8), q[unsafe_offset=2], q[unsafe_offset=3], _f(a, 9), q[unsafe_offset=4], _at(cum_dst), _at(surv_dst))
            _ = len(codes)
            word = fields.mint()
        elif operation == SURVIVAL_TV_OP_CONCORDANCE:
            _f(a, 5)[unsafe_offset=0] = tv_concordance_request(a, q[unsafe_offset=0])
        else:
            raise Error("RuntimeError: unknown survival time-varying operation " + String(operation))
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def survival_tv_timeline_names(a: _IntP, q: _IntP) raises -> List[UInt64]:
    """Operation 1's names (both columns' entries): the words of survival/cox_tv_long.mojo `timeline_names` with
    overwrite=False, empty with overwrite=True, which reads no cv_cols and refuses one."""
    if q[unsafe_offset=10] != 0:
        if a[unsafe_offset=7] != 0:
            raise Error("ValueError: add_covariate_to_timeline: cv_cols names the columns overwrite=False adds to; with "
                + "overwrite=True the covariates output holds the changes")
        return List[UInt64]()
    var given = List[Float64]()
    if a[unsafe_offset=7] != 0:
        given = _copy(_f(a, 7), q[unsafe_offset=25])
    return timeline_names(q[unsafe_offset=1], q[unsafe_offset=4], q[unsafe_offset=5], q[unsafe_offset=6],
                          q[unsafe_offset=7], q[unsafe_offset=3], q[unsafe_offset=8] != 0, given)


def _timeline_of(a: _IntP, q: _IntP, f: F64P) raises -> Timeline:
    """Operation 1: the split table (survival/cox_tv_long.mojo `covariate_timeline`)."""
    var names = survival_tv_timeline_names(a, q)
    var tl = covariate_timeline(_f(a, 0), q[unsafe_offset=0], q[unsafe_offset=1], q[unsafe_offset=4], q[unsafe_offset=5], q[unsafe_offset=6], q[unsafe_offset=7], _f(a, 1), _f(a, 2), _f(a, 3), q[unsafe_offset=2], q[unsafe_offset=3],
                                q[unsafe_offset=8] != 0, f[unsafe_offset=0], Int(names.unsafe_ptr()) if len(names) > 0 else 0)
    _ = len(names)  # read through its address above
    return tl^


def survival_tv_timeline(a: _IntP, q: _IntP, f: F64P) raises -> Int:
    """Operation 1's split table into the caller's buffers (capacity rows; the native check's form); the interval
    count."""
    var c = q[1]
    var qv = q[3]
    var tl = _timeline_of(a, q, f)
    var capacity = q[11]
    if tl.rows > capacity:
        raise Error("RuntimeError: add_covariate_to_timeline: " + String(tl.rows) + " intervals, the output holds "
            + String(capacity))
    par_copy64(_f(a, 4), _of(tl.base), tl.rows * c)
    par_copy64(_f(a, 5), _of(tl.covariates), tl.rows * qv)
    if q[9] != 0 and a[6] != 0:
        par_copy64(_f(a, 6), _of(tl.enum), tl.rows)
    var rows = tl.rows
    _ = tl^
    return rows


def tv_ties(code: Int) raises -> Int:
    """The ties word (0 efron, 1 breslow) as survival/cox.mojo's code; shared by both columns' entries."""
    if code == 0:
        return COX_EFRON
    if code == 1:
        return COX_BRESLOW
    raise Error("ValueError: ties must be 'efron' or 'breslow'")


def _schoenfeld_of(a: _IntP, q: _IntP) raises -> Schoenfeld:
    """Operation 2: the residuals of the event rows, in time order."""
    var n = q[unsafe_offset=0]
    var p = q[unsafe_offset=1]
    var params = _copy(_f(a, 6), p)
    var variance = _copy(_f(a, 7), p * p)
    var mean = _copy(_f(a, 8), p)
    var std = _copy(_f(a, 9), p)
    var weights = _weights(a[unsafe_offset=4], n)
    var codes = tv_strata_codes(a[unsafe_offset=5], n)
    var sch = cox_schoenfeld_host(_f(a, 0), _f(a, 1), True, _f(a, 2), _f(a, 3),
                                  F64P(unsafe_from_address=Int(weights.unsafe_ptr())),
                                  I32P(unsafe_from_address=Int(codes[0].unsafe_ptr())), codes[1] > 1, n, p, codes[1],
                                  mean, std, params, variance, tv_ties(q[unsafe_offset=2]))
    _ = codes^
    _ = len(weights)
    return sch^


def survival_tv_schoenfeld(a: _IntP, q: _IntP) raises -> Int:
    """Operation 2's residuals into the caller's n-row buffers (the native check's form); the event count."""
    var p = q[1]
    var sch = _schoenfeld_of(a, q)
    var e_count = sch.count
    par_copy64(_f(a, 12), _of(sch.rows), e_count)
    par_copy64(_f(a, 13), _of(sch.times), e_count)
    par_copy64(_f(a, 10), _of(sch.residuals), e_count * p)
    par_copy64(_f(a, 11), _of(sch.scaled), e_count * p)
    _ = sch^
    return e_count


def _weights(address: Int, n: Int) -> List[Float64]:
    """The row weights at `address` (n float64), or ones when it is 0, as the state's own words."""
    var weights = List[Float64](length=max(n, 1), fill=1.0)
    if address != 0:
        par_copy64(F64P(unsafe_from_address=Int(weights.unsafe_ptr())), F64P(unsafe_from_address=address), n)
    return weights^


def survival_tv_ph_test(a: _IntP, q: _IntP) raises:
    """Operation 3: each covariate's statistic and p-value (survival/cox_tv_diag.mojo `cox_ph_test_host`)."""
    var n = q[unsafe_offset=0]
    var p = q[unsafe_offset=1]
    var transform = q[unsafe_offset=3]
    if transform < COX_PH_IDENTITY or transform > COX_PH_KM:
        raise Error("ValueError: time_transform must be 'rank', 'km', 'identity' or 'log'")
    var params = _copy(_f(a, 6), p)
    var variance = _copy(_f(a, 7), p * p)
    var mean = _copy(_f(a, 8), p)
    var std = _copy(_f(a, 9), p)
    var se = _copy(_f(a, 10), p)
    var weights = _weights(a[unsafe_offset=4], n)
    var wptr = F64P(unsafe_from_address=Int(weights.unsafe_ptr()))
    var codes = tv_strata_codes(a[unsafe_offset=5], n)
    var sch = cox_schoenfeld_host(_f(a, 0), _f(a, 1), True, _f(a, 2), _f(a, 3), wptr,
                                  I32P(unsafe_from_address=Int(codes[0].unsafe_ptr())), codes[1] > 1, n, p, codes[1],
                                  mean, std, params, variance, tv_ties(q[unsafe_offset=2]))
    _ = codes^
    var test = cox_ph_test_host(sch, p, se, transform, _f(a, 1), True, _f(a, 2), _f(a, 3), wptr, n)
    var so = _f(a, 11)
    var po = _f(a, 12)
    for j in range(p):  # small-loop(p: the statistic and p-value of each covariate)
        so[unsafe_offset=j] = test[2 * j]
        po[unsafe_offset=j] = test[2 * j + 1]
    _ = len(weights)


def survival_tv_path_check(q: _IntP) raises:
    if q[unsafe_offset=2] < 1:
        raise Error("ValueError: survival_along_path: the baseline has no event time")


def survival_tv_path_codes(src: F64P, r: Int, k: Int) raises -> List[Int32]:
    """The path rows' stratum codes (the fitted baseline's column of each row), each checked in 0 .. k-1."""
    var codes = List[Int32](length=max(r, 1), fill=Int32(0))
    for i in range(r):  # small-loop(a check and narrowing of the r codes; one word each)
        var v = src[unsafe_offset=i]
        if not (v >= 0.0 and v < Float64(k)) or v != Float64(Int(v)):
            raise Error("ValueError: survival_along_path: strata holds the fitted baseline's column of each row,"
                + " an integer in 0 .. " + String(k - 1))
        codes[i] = Int32(Int(v))
    return codes^


def _copy(src: F64P, count: Int) -> List[Float64]:
    var out = List[Float64](length=max(count, 1), fill=0.0)
    for i in range(count):  # small-loop(a p- or p x p-sized copy of a fitted model's words)
        out[i] = src[unsafe_offset=i]
    return out^
