# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the survival metrics (lane survival-2, 2026-11-29), reached from the survival family's entry
(bindings/survival_family_door.mojo) for SURV_OP_CONCORDANCE .. SURV_OP_INTEGRATED_BRIER.

UNPACK: the arrays as float64 words (refused when not finite or of the wrong length), the event flags (0 and 1, bool
accepted), a scikit-survival survival pair as a tuple (event, time) or a NumPy structured array whose two fields
are (event, time) in that order (its fields read once by name), the options. RUN, GIL released:
survival/metrics.mojo on the host cores (exact pair counts, fixed-order sums). PACK: floats, tuples and Arrays.
DEVICE: the metrics run on the host cores of every installation; `device="gpu"` is refused by name. No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type
from bindings.py_attr import py_attr
from bindings.classical_arrays_door import classical_address, classical_input
from bindings.admitted_family_door import admit_family_f64
from core.host_finite_scan import host_all_finite_f64
from bindings.survival_unpack import _Vec, _vec, _ones, _f64_out, _events, surv_device
from survival.common import F64P, mul, any_not_binary, tasks_for, last_at_or_before, min_max
from survival.metrics import (
    PairCounts, pair_counts, Censoring, censoring_estimate, ipcw_weights, dynamic_auc, brier_terms, trapezoid,
    PC_CONCORDANT, PC_DISCORDANT, PC_TIED_RISK, PC_TIED_TIME, PC_DENOMINATOR,
)
from survival.km import km_event_table
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk

comptime _METRICS_HAS_GPU = False
comptime _FORM_LIFELINES = 0
comptime _FORM_SKSURV = 1


struct _Surv(Movable):
    """One survival pair: its event flags and times."""
    var event: _Vec
    var time: _Vec

    def __init__(out self, var event: _Vec, var time: _Vec):
        self.event = event^
        self.time = time^


def _flags(v: _Vec, who: String, name: String) raises:
    if any_not_binary(v.ptr(), v.n):
        raise Error("ValueError: " + who + ": " + name + " must hold 0 and 1 (or False and True)")


def _surv(source: PythonObject, who: String, name: String, context: PythonObject, b: PythonObject) raises -> _Surv:
    """A survival pair: (event, time) as a tuple or list, or a structured array with the fields (event, time)."""
    var event_src = PythonObject(None)
    var time_src = PythonObject(None)
    if (py_type(source) is b.tuple or py_type(source) is b.list) and Int(py=py_call(b.len, source)) == 2:
        event_src = source[0]
        time_src = source[1]
    else:
        var dtype = py_call(b.getattr, source, PythonObject("dtype"), PythonObject(None))
        var names = PythonObject(None)
        if dtype is not None:
            names = py_call(b.getattr, dtype, PythonObject("names"), PythonObject(None))
        if names is None or Int(py=py_call(b.len, names)) != 2:
            raise Error("ValueError: " + who + ": " + name + " must be a pair (event, time) or a structured array "
                        + "with the two fields (event, time)")
        event_src = source[names[0]]
        time_src = source[names[1]]
    var ev = _vec(event_src, who, name + " event", context)
    var tm = _vec(time_src, who, name + " time", context)
    if ev.n != tm.n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(ev.n) + " events for " + String(tm.n)
                    + " times")
    if ev.n < 1:
        raise Error("ValueError: " + who + ": " + name + " must hold at least one subject")
    _flags(ev, who, name + " event")
    return _Surv(ev^, tm^)


def _tol(word: PythonObject, b: PythonObject) raises -> Float64:
    var tol = Float64(py=py_call(b.float, word))
    if not (tol >= 0.0):
        raise Error("ValueError: tied_tol must be non-negative")
    return tol


def _ints(values: List[Float64]) raises -> PythonObject:
    return Python.tuple(Int(values[PC_CONCORDANT] + 0.5), Int(values[PC_DISCORDANT] + 0.5),
                        Int(values[PC_TIED_RISK] + 0.5), Int(values[PC_TIED_TIME] + 0.5))


def _negate(src: F64P, n: Int) -> List[Float64]:
    var out = List[Float64](length=n, fill=0.0)
    var op = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def neg(unit: Int) {imm src, imm op, imm n, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            op[i] = -src[i]

    host_parallelize(neg, units)
    return out^


def survival_concordance(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """concordance_index (form 0: lifelines) or concordance_index_censored (form 1: scikit-survival):
    args = (form, times, scores, events, tied_tol, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var form = Int(py=py_call(b.int, args[0]))
    var who = String("concordance_index") if form == _FORM_LIFELINES else String("concordance_index_censored")
    _ = surv_device(args[5], "mojolearn." + who, _METRICS_HAS_GPU, context, b)
    var tm = _vec(args[1], who, "event_times" if form == _FORM_LIFELINES else "event_time", context)
    var n = tm.n
    var sc = _vec(args[2], who, "predicted_scores" if form == _FORM_LIFELINES else "estimate", context)
    if sc.n != n:
        raise Error("ValueError: " + who + ": the scores have " + String(sc.n) + " values for " + String(n) + " times")
    var ev = _events(args[3], n, who, "event_observed" if form == _FORM_LIFELINES else "event_indicator", context)
    if ev.address != 0:
        _flags(ev, who, "event_observed" if form == _FORM_LIFELINES else "event_indicator")
    var tol = 0.0 if form == _FORM_LIFELINES else _tol(args[4], b)
    var ones = _ones(n if ev.address == 0 else 0)
    var ev_ptr = ev.ptr() if ev.address != 0 else F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    var tp = tm.ptr()
    var sp = sc.ptr()
    var counts = PairCounts()
    with GILReleased(Python()):
        if form == _FORM_LIFELINES:
            # lifelines' score is a survival time: the risk is its negative
            var risk = _negate(sp, n)
            var rp = F64P(unsafe_from_address=Int(risk.unsafe_ptr()))
            counts = pair_counts(tp, ev_ptr, rp, rp, False, n, tol)
            _ = len(risk)
        else:
            counts = pair_counts(tp, ev_ptr, sp, sp, False, n, tol)
    _ = tm^
    _ = sc^
    _ = ev^
    _ = len(ones)
    mods.released()
    if not (counts.values[PC_DENOMINATOR] > 0.0):
        raise Error("ValueError: " + who + ": no comparable pairs (every subject censored, or no event before "
                    + "another subject's time)")
    var c = counts.cindex()
    if form == _FORM_LIFELINES:
        return PythonObject(c)
    var tail = _ints(counts.values)
    return Python.tuple(c, tail[0], tail[1], tail[2], tail[3])


def survival_concordance_ipcw(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """concordance_index_ipcw: args = (survival_train, survival_test, estimate, tau, tied_tol, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("concordance_index_ipcw")
    _ = surv_device(args[5], "mojolearn." + who, _METRICS_HAS_GPU, context, b)
    var train = _surv(args[0], who, "survival_train", context, b)
    var test = _surv(args[1], who, "survival_test", context, b)
    var n = test.time.n
    var est = _vec(args[2], who, "estimate", context)
    if est.n != n:
        raise Error("ValueError: " + who + ": estimate has " + String(est.n) + " values for " + String(n)
                    + " test subjects")
    var has_tau = args[3] is not None
    var tau = Float64(py=py_call(b.float, args[3])) if has_tau else 0.0
    var tol = _tol(args[4], b)
    var trp = train.time.ptr()
    var tre = train.event.ptr()
    var nt = train.time.n
    var tp = test.time.ptr()
    var ep = test.event.ptr()
    var sp = est.ptr()
    var weights = List[Float64](length=n, fill=0.0)
    var wp = F64P(unsafe_from_address=Int(weights.unsafe_ptr()))
    var counts = PairCounts()
    var failure = String("")
    with GILReleased(Python()):
        try:
            var g = censoring_estimate(trp, tre, nt)
            ipcw_weights(g, tp, ep, n, True, tau, has_tau, wp)
            # scikit-survival: a test subject at or past tau keeps its place as a partner; its own weight is 0
            counts = pair_counts(tp, ep, sp, wp, True, n, tol)
        except error:
            failure = String(error)
    _ = train^
    _ = test^
    _ = est^
    _ = len(weights)
    mods.released()
    if failure != "":
        raise Error(failure)
    if not (counts.values[PC_DENOMINATOR] > 0.0):
        raise Error("ValueError: " + who + ": no comparable pairs")
    var tail = _ints(counts.values)
    return Python.tuple(counts.cindex(), tail[0], tail[1], tail[2], tail[3])



struct _Est(Movable):
    """An admitted estimate: n rows of `cols` words (one column: the same value at every time)."""
    var array: PythonObject
    var address: Int
    var rows: Int
    var cols: Int

    def __init__(out self, array: PythonObject, address: Int, rows: Int, cols: Int):
        self.array = array
        self.address = address
        self.rows = rows
        self.cols = cols

    def ptr(self) -> F64P:
        return F64P(unsafe_from_address=self.address)


def _estimate(source: PythonObject, who: String, n: Int, n_times: Int, context: PythonObject) raises -> _Est:
    var view = classical_input(source, context, "estimate")
    var arr = admit_family_f64(view, "estimate", context)
    var nd = Int(py=arr.ndim)
    var rows = Int(py=arr.shape[0]) if nd >= 1 else 0
    var cols = Int(py=arr.shape[1]) if nd == 2 else 1
    if nd == 0 or rows != n or (cols != 1 and cols != n_times):
        raise Error("ValueError: " + who + ": estimate must have one row per test subject and one column, or one "
                    + "column per time (" + String(n) + " x " + String(n_times) + ")")
    var address = Int(py=classical_address(arr))
    if not host_all_finite_f64(F64P(unsafe_from_address=address), rows * cols):
        raise Error("ValueError: " + who + ": estimate must be finite (NaN or infinity found)")
    return _Est(arr, address, rows, cols)


def _times(source: PythonObject, who: String, test: _Surv, context: PythonObject) raises -> _Vec:
    """The evaluation times: ascending, inside the test data's follow-up [min time, max time) (scikit-survival)."""
    var tv = _vec(source, who, "times", context, True)
    if tv.n < 1:
        raise Error("ValueError: " + who + ": times must hold at least one time")
    var p = tv.ptr()
    for k in range(1, tv.n):  # small-loop(the caller's evaluation times)
        if not (p[k] > p[k - 1]):
            raise Error("ValueError: " + who + ": times must be strictly increasing")
    var range_ = min_max(test.time.ptr(), test.time.n)
    var lo = range_[0]
    var hi = range_[1]
    if not (p[0] >= lo and p[tv.n - 1] < hi):
        raise Error("ValueError: " + who + ": all times must be within follow-up time of test data: ["
                    + String(lo) + "; " + String(hi) + "[")
    return tv^


def survival_dynamic_auc(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """cumulative_dynamic_auc: args = (survival_train, survival_test, estimate, times, tied_tol, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("cumulative_dynamic_auc")
    _ = surv_device(args[5], "mojolearn." + who, _METRICS_HAS_GPU, context, b)
    var train = _surv(args[0], who, "survival_train", context, b)
    var test = _surv(args[1], who, "survival_test", context, b)
    var n = test.time.n
    var times = _times(args[3], who, test, context)
    var nt = times.n
    var est = _estimate(args[2], who, n, nt, context)
    var tol = _tol(args[4], b)
    var auc = List[Float64](length=nt, fill=0.0)
    var weights = List[Float64](length=n, fill=0.0)
    var ap = F64P(unsafe_from_address=Int(auc.unsafe_ptr()))
    var wp = F64P(unsafe_from_address=Int(weights.unsafe_ptr()))
    var trp = train.time.ptr()
    var tre = train.event.ptr()
    var ntr = train.time.n
    var tp = test.time.ptr()
    var ep = test.event.ptr()
    var xp = times.ptr()
    var sp = est.ptr()
    var cols = est.cols
    var mean_auc = 0.0
    var failure = String("")
    with GILReleased(Python()):
        try:
            var g = censoring_estimate(trp, tre, ntr)
            ipcw_weights(g, tp, ep, n, False, 0.0, False, wp)
            dynamic_auc(tp, ep, sp, cols, wp, n, xp, nt, tol, ap)
            if nt == 1:
                mean_auc = auc[0]
            else:
                # the mean over the times, weighted by the test data's Kaplan-Meier drops (scikit-survival)
                var surv_t = _km_at(tp, ep, n, xp, nt)
                var integral = 0.0
                var before = 1.0
                for k in range(nt):  # small-loop(evaluation times)
                    integral += mul(auc[k], before - surv_t[k])
                    before = surv_t[k]
                mean_auc = integral / (1.0 - surv_t[nt - 1])
        except error:
            failure = String(error)
    _ = train^
    _ = test^
    _ = est^
    _ = len(weights)
    mods.released()
    if failure != "":
        raise Error(failure)
    var am = mods.module("array")
    var out = _f64_out(auc, Python.tuple(nt), am, context)
    _ = times^
    return Python.tuple(out, mean_auc)


def _km_at(t: F64P, e: F64P, n: Int, xs: F64P, nx: Int) -> List[Float64]:
    """The Kaplan-Meier estimate of (t, e), unweighted, at the times xs (a right-continuous step)."""
    var ones = List[Float64](length=n, fill=1.0)
    var op = F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    var table = km_event_table(t, e, op, op, n, False)
    var curve = List[Float64](length=table.count(), fill=1.0)
    var running = 1.0
    for s in range(table.count()):  # serial by nature: the curve's prefix product over unique times
        if table.at_risk[s] > 0.0:
            running = mul(running, 1.0 - table.observed[s] / table.at_risk[s])
        curve[s] = running
    var out = List[Float64](length=nx, fill=1.0)
    var tt = F64P(unsafe_from_address=Int(table.times.unsafe_ptr()))
    for k in range(nx):  # small-loop(evaluation times: a binary search each)
        var j = last_at_or_before(tt, table.count(), xs[k])
        out[k] = 1.0 if j < 0 else curve[j]
    _ = len(ones)
    return out^


def _brier(args: PythonObject, context: PythonObject, who: String, need_two: Bool,
           mut times_out: List[Float64]) raises -> List[Float64]:
    """The Brier scores of args = (survival_train, survival_test, estimate, times, device) at their times."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    _ = surv_device(args[4], "mojolearn." + who, _METRICS_HAS_GPU, context, b)
    var train = _surv(args[0], who, "survival_train", context, b)
    var test = _surv(args[1], who, "survival_test", context, b)
    var n = test.time.n
    var times = _times(args[3], who, test, context)
    var nt = times.n
    if need_two and nt < 2:
        raise Error("ValueError: At least two time points must be given")
    var est = _estimate(args[2], who, n, nt, context)
    if est.cols != nt:
        raise Error("ValueError: " + who + ": estimate must hold one survival probability per test subject and time")
    var scores = List[Float64](length=nt, fill=0.0)
    var sp = F64P(unsafe_from_address=Int(scores.unsafe_ptr()))
    var trp = train.time.ptr()
    var tre = train.event.ptr()
    var ntr = train.time.n
    var tp = test.time.ptr()
    var ep = test.event.ptr()
    var xp = times.ptr()
    var es = est.ptr()
    with GILReleased(Python()):
        var g = censoring_estimate(trp, tre, ntr)
        brier_terms(tp, ep, es, n, xp, nt, g, sp)
    times_out = List[Float64](length=nt, fill=0.0)
    for k in range(nt):  # small-loop(evaluation times)
        times_out[k] = xp[k]
    _ = train^
    _ = test^
    _ = est^
    _ = times^
    mods.released()
    return scores^


def survival_brier(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """brier_score: returns (times, scores)."""
    var times = List[Float64]()
    var scores = _brier(args, context, "brier_score", False, times)
    var am = NativeModules().module("array")
    var nt = len(times)
    return Python.tuple(_f64_out(times, Python.tuple(nt), am, context), _f64_out(scores, Python.tuple(nt), am, context))


def survival_integrated_brier(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """integrated_brier_score: the trapezoid integral of the Brier scores over the times, divided by their range."""
    var times = List[Float64]()
    var scores = _brier(args, context, "integrated_brier_score", True, times)
    var nt = len(times)
    var area = trapezoid(F64P(unsafe_from_address=Int(scores.unsafe_ptr())),
                         F64P(unsafe_from_address=Int(times.unsafe_ptr())), nt)
    return PythonObject(area / (times[nt - 1] - times[0]))


def survival_metrics_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SURV_OP_CONCORDANCE (6) .. SURV_OP_INTEGRATED_BRIER (10)."""
    if op == 6:
        return survival_concordance(args, context)
    if op == 7:
        return survival_concordance_ipcw(args, context)
    if op == 8:
        return survival_dynamic_auc(args, context)
    if op == 9:
        return survival_brier(args, context)
    return survival_integrated_brier(args, context)
