# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the survival metrics (lane survival-2, 2026-11-29; the GPU route: lane survival-3), reached from the
survival family's entry (bindings/survival_family_door.mojo) for SURV_OP_CONCORDANCE .. SURV_OP_INTEGRATED_BRIER.

UNPACK: the arrays as float64 words (refused when not finite or of the wrong length), the event flags (0 and 1, bool
accepted), a scikit-survival survival pair as a tuple (event, time) or a NumPy structured array whose two fields
are (event, time) in that order (its fields read once by name), the options, the `device` and from it the image of
the call (survival_unpack `surv_image`). The door writes ONE request (survival/run.mojo `MetricRequest`) and RUN is
that request on the host cores or the device (`surv_run`): exact rank counts in the O(n log^2 n) form, fixed-order
sums, the same words on both columns. PACK: floats, tuples and Arrays. No module state.
"""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type
from bindings.py_attr import py_attr
from bindings.classical_arrays_door import classical_address, classical_input
from bindings.admitted_family_door import admit_family_f64
from core.host_finite_scan import host_all_finite_f64
from bindings.survival_unpack import _Vec, _vec, _ones, _f64_out, _events, surv_device, surv_image, surv_run
from survival.common import F64P, any_not_binary, min_max, censored_at
from survival.metrics import PC_CONCORDANT, PC_DISCORDANT, PC_TIED_RISK, PC_TIED_TIME, PC_NUMERATOR, PC_DENOMINATOR
from survival.metrics import PC_WORDS
from survival.run import MetricRequest, RUN_PAIRS, RUN_AUC, RUN_BRIER

#: the metrics run on the host cores and on the device (lane survival-3)
comptime _METRICS_HAS_GPU = True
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


@always_inline
def _cindex(values: List[Float64]) -> Float64:
    var den = values[PC_DENOMINATOR]
    return values[PC_NUMERATOR] / den if den > 0.0 else 0.0


def survival_concordance(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """concordance_index (form 0: lifelines) or concordance_index_censored (form 1: scikit-survival):
    args = (form, times, scores, events, tied_tol, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var form = Int(py=py_call(b.int, args[0]))
    var who = String("concordance_index") if form == _FORM_LIFELINES else String("concordance_index_censored")
    var device = surv_device(args[5], "mojolearn." + who, _METRICS_HAS_GPU, context, b)
    var tm = _vec(args[1], who, "event_times" if form == _FORM_LIFELINES else "event_time", context)
    var n = tm.n
    var sc = _vec(args[2], who, "predicted_scores" if form == _FORM_LIFELINES else "estimate", context)
    if sc.n != n:
        raise Error("ValueError: " + who + ": the scores have " + String(sc.n) + " values for " + String(n) + " times")
    var ev = _events(args[3], n, who, "event_observed" if form == _FORM_LIFELINES else "event_indicator", context)
    if ev.address != 0:
        _flags(ev, who, "event_observed" if form == _FORM_LIFELINES else "event_indicator")
    var tol = 0.0 if form == _FORM_LIFELINES else _tol(args[4], b)
    var image = surv_image(device, context, "mojolearn." + who, b)
    var ones = _ones(n if ev.address == 0 else 0)
    var counts = List[Float64](length=PC_WORDS, fill=0.0)
    var req = MetricRequest(RUN_PAIRS)
    req.n = n
    req.t = tm.address
    req.e = ev.address if ev.address != 0 else Int(ones.unsafe_ptr())
    req.risk = sc.address
    req.negate = form == _FORM_LIFELINES  # lifelines' score is a survival time: the risk is its negative
    req.tol = tol
    req.out = Int(counts.unsafe_ptr())
    var words = req.write()
    surv_run(image, words)
    _ = words^
    _ = tm^
    _ = sc^
    _ = ev^
    _ = len(ones)
    mods.released()
    if not (counts[PC_DENOMINATOR] > 0.0):
        raise Error("ValueError: " + who + ": no comparable pairs (every subject censored, or no event before "
                    + "another subject's time)")
    var c = _cindex(counts)
    if form == _FORM_LIFELINES:
        return PythonObject(c)
    var tail = _ints(counts)
    return Python.tuple(c, tail[0], tail[1], tail[2], tail[3])


def survival_concordance_ipcw(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """concordance_index_ipcw: args = (survival_train, survival_test, estimate, tau, tied_tol, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("concordance_index_ipcw")
    var device = surv_device(args[5], "mojolearn." + who, _METRICS_HAS_GPU, context, b)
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
    var image = surv_image(device, context, "mojolearn." + who, b)
    var counts = List[Float64](length=PC_WORDS, fill=0.0)
    var req = MetricRequest(RUN_PAIRS)
    req.n = n
    req.t = test.time.address
    req.e = test.event.address
    req.risk = est.address
    req.tol = tol
    # scikit-survival: a test subject at or past tau keeps its place as a partner; its own weight is 0
    req.weighted = True
    req.ntr = train.time.n
    req.train_t = train.time.address
    req.train_e = train.event.address
    req.has_tau = has_tau
    req.tau = tau
    req.out = Int(counts.unsafe_ptr())
    var words = req.write()
    surv_run(image, words)
    _ = words^
    _ = train^
    _ = test^
    _ = est^
    mods.released()
    if not (counts[PC_DENOMINATOR] > 0.0):
        raise Error("ValueError: " + who + ": no comparable pairs")
    var tail = _ints(counts)
    return Python.tuple(_cindex(counts), tail[0], tail[1], tail[2], tail[3])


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
    var device = surv_device(args[5], "mojolearn." + who, _METRICS_HAS_GPU, context, b)
    var train = _surv(args[0], who, "survival_train", context, b)
    var test = _surv(args[1], who, "survival_test", context, b)
    var n = test.time.n
    var times = _times(args[3], who, test, context)
    var nt = times.n
    var est = _estimate(args[2], who, n, nt, context)
    var tol = _tol(args[4], b)
    var image = surv_image(device, context, "mojolearn." + who, b)
    var auc = List[Float64](length=nt, fill=0.0)
    var mean_auc = List[Float64](length=1, fill=0.0)
    var req = MetricRequest(RUN_AUC)
    req.n = n
    req.t = test.time.address
    req.e = test.event.address
    req.risk = est.address
    req.cols = est.cols
    req.tol = tol
    req.ntr = train.time.n
    req.train_t = train.time.address
    req.train_e = train.event.address
    req.nt = nt
    req.times = times.address
    req.out = Int(auc.unsafe_ptr())
    req.out_scalar = Int(mean_auc.unsafe_ptr())
    var words = req.write()
    surv_run(image, words)
    _ = words^
    _ = train^
    _ = test^
    _ = est^
    mods.released()
    var am = mods.module("array")
    var out = _f64_out(auc, Python.tuple(nt), am, context)
    _ = times^
    return Python.tuple(out, mean_auc[0])


def _brier(args: PythonObject, context: PythonObject, who: String, need_two: Bool,
           mut times_out: List[Float64], mut integral: Float64) raises -> List[Float64]:
    """The Brier scores of args = (survival_train, survival_test, estimate, times, device) at their times, and their
    integral over the time range divided by it (when there are two times or more)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var device = surv_device(args[4], "mojolearn." + who, _METRICS_HAS_GPU, context, b)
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
    # scikit-survival 0.28 metrics.py:655-658 reads G at the test times (and the evaluation times, which lie below
    # the largest test time); nonparametric.py:582-584 raises past the last training time unless G is 0 there,
    # which holds exactly when a training subject is censored at that time. Once per call, two host scans.
    var train_hi = min_max(train.time.ptr(), train.time.n)[1]
    var test_hi = min_max(test.time.ptr(), n)[1]
    if test_hi > train_hi and not censored_at(train.time.ptr(), train.event.ptr(), train.time.n, train_hi):
        raise Error("ValueError: " + who + ": time must be smaller than largest observed time point: "
                    + String(train_hi))
    var image = surv_image(device, context, "mojolearn." + who, b)
    var scores = List[Float64](length=nt, fill=0.0)
    var area = List[Float64](length=1, fill=0.0)
    var req = MetricRequest(RUN_BRIER)
    req.n = n
    req.t = test.time.address
    req.e = test.event.address
    req.risk = est.address
    req.cols = nt
    req.ntr = train.time.n
    req.train_t = train.time.address
    req.train_e = train.event.address
    req.nt = nt
    req.times = times.address
    req.out = Int(scores.unsafe_ptr())
    req.out_scalar = Int(area.unsafe_ptr())
    var words = req.write()
    surv_run(image, words)
    _ = words^
    var xp = times.ptr()
    times_out = List[Float64](length=nt, fill=0.0)
    for k in range(nt):  # small-loop(evaluation times: the caller's grid copied for PACK)
        times_out[k] = xp[k]
    integral = area[0]
    _ = train^
    _ = test^
    _ = est^
    _ = times^
    mods.released()
    return scores^


def survival_brier(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """brier_score: returns (times, scores)."""
    var times = List[Float64]()
    var integral = 0.0
    var scores = _brier(args, context, "brier_score", False, times, integral)
    var mods = NativeModules()
    var am = mods.module("array")
    var nt = len(times)
    return Python.tuple(_f64_out(times, Python.tuple(nt), am, context), _f64_out(scores, Python.tuple(nt), am, context))


def survival_integrated_brier(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """integrated_brier_score: the trapezoid integral of the Brier scores over the times, divided by their range."""
    var times = List[Float64]()
    var integral = 0.0
    _ = _brier(args, context, "integrated_brier_score", True, times, integral)
    return PythonObject(integral)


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
