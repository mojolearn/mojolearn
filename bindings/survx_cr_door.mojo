# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The doors of `FineGrayFitter` and `CauseSpecificCoxFitter` (lane nf-survx, 2026-12-01), reached from the survx
family's entry (bindings/survx_family_door.mojo) for SURVX_OP_FG_FIT, SURVX_OP_FG_PREDICT, SURVX_OP_CS_FIT and
SURVX_OP_CS_PREDICT.

THE COX FIT IS THE SURVIVAL FAMILY'S. Both estimators fit Cox models through bindings/survival_cox_door.mojo
`survival_cox_fit`, called unchanged with an argument tuple of the same shape `CoxPHFitter.fit` hands it: its UNPACK
(admission and refusals), its RUN (survival/run.mojo `cox_fit_host`: the risk-set order, the tie rule, the Newton
schedule and stopping test pinned there) and its PACK (every fitted attribute of `CoxPHFitter`, set on the object
passed as the model). The survx context holds no `survival_gpu_image`, so that door runs the host column
(bindings/survival_unpack.mojo `surv_image`); these estimators are CPU only (`device="gpu"` is refused here by name,
before any work).

FineGrayFitter.fit: UNPACK the subjects (X, durations > 0, event codes, the cause of interest, weights), RUN
survx/finegray.mojo `fg_expand` (the weighted counting-process rows) with the GIL released, then the Cox door on
those rows with entry = start, durations = stop, events = status, weights = the IPCW weights and, when `robust`, the
subjects as clusters (the sandwich variance over subjects). The estimator object itself is the model the Cox door
packs onto (its class carries the fixed Cox fields: Breslow baseline, no strata, no spline knots); afterwards the
subject count, the cause and the row count are set and the concordance of the expanded rows (not a property of the
subjects) is removed.
FineGrayFitter.predict_cumulative_incidence: survival/run.mojo `cox_predict_host` (the survival curve read of the
Cox model, kind COX_SURVIVAL_FUNCTION, its interpolation rule) on the fitted subdistribution baseline, then
CIF = 1 - S (survx/finegray.mojo `fg_one_minus`).
CauseSpecificCoxFitter.fit: one Cox door call per cause (the causes ascending), the events of the other causes
censored; each fitted model is a fresh object of the class the Python method passes. The loop is over the causes
(a handful), each call using every core. predict_cumulative_incidence: survx/csh.mojo `csh_predict`.
No module state.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr, py_get, py_setitem
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.survival_unpack import _Vec, _vec, _ones, _f64_out, _device, _weights
from bindings.survival_cox_door import _Mat, _mat, survival_cox_fit
from bindings.survx_aj_door import survx_codes, survx_cause
from survival.common import F64P, I32P, any_not_positive, any_at_or_after
from survival.km import km_sorted
from survival.cox import COX_SURVIVAL_FUNCTION
from survival.run import CoxPredictRequest, cox_predict_host
from survx.common import distinct_causes, indicator_eq
from survx.finegray import FgRows, fg_expand, fg_one_minus
from survx.csh import csh_predict


def _renamed(error: Error, who: String) -> Error:
    """The Cox door's error with its estimator's name replaced by `who` (its text names CoxPHFitter)."""
    return Error(String(error).replace("CoxPHFitter", who))


def _cox_args(model: PythonObject, x: PythonObject, durations: PythonObject, events: PythonObject,
              weights: PythonObject, cluster: PythonObject, robust: Bool, entry: PythonObject,
              fit_options: PythonObject) raises -> PythonObject:
    """The argument tuple of `survival_cox_fit` (CoxPHFitter.fit's: model, X, durations, event_observed, strata,
    weights, cluster, robust, initial_point, timeline, entry, fit_options, show_progress, batch_mode)."""
    var none = PythonObject(None)
    return Python.tuple(model, x, durations, events, none, weights, cluster, PythonObject(robust), none, none, entry,
                        fit_options, PythonObject(False), none)


def _subjects(args: PythonObject, at_x: Int, who: String, context: PythonObject) raises -> _Mat:
    var xm = _mat(args[at_x], who, "X", context)
    if xm.cols < 1:
        raise Error("ValueError: " + who + ": X must hold at least one covariate (column)")
    if xm.rows < 2:
        raise Error("ValueError: " + who + ": X must hold at least two subjects")
    return xm^


# ---------------------------------------------------------------- Fine-Gray


def survx_fg_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """FineGrayFitter.fit: args = (model, X, durations, event_observed, event_of_interest, weights, robust,
    fit_options)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("FineGrayFitter")
    var model = args[0]
    _device(family_raw_get(model, "device"), "mojolearn.FineGrayFitter", context, b)
    var xm = _subjects(args, 1, who, context)
    var n = xm.rows
    var p = xm.cols
    var dur = _vec(args[2], who, "durations", context)
    if dur.n != n:
        raise Error("ValueError: FineGrayFitter: durations has " + String(dur.n) + " values for " + String(n) + " rows")
    if any_not_positive(dur.ptr(), n):
        raise Error("ValueError: FineGrayFitter: durations must be positive")
    var ev = survx_codes(args[3], n, who, context)
    var causes = distinct_causes(ev.ptr(), n)
    var cause = survx_cause(args[4], causes, who, b)
    var wt = _weights(args[5], n, who, "weights", context)
    var ones = _ones(n if wt.address == 0 else 0)
    var robust = Bool(py=py_call(b.bool, args[6]))
    var fit_options = args[7]
    var x_ptr = xm.ptr()
    var dur_ptr = dur.ptr()
    var ev_ptr = ev.ptr()
    # RUN: the rows (host cores, GIL released), then the survival family's Cox door on them
    var rows = FgRows()
    var failure = String("")
    with GILReleased(Python()):
        try:
            # one call per weights choice, never a pointer ternary (AGENTS.md part 6 trap)
            if wt.address != 0:
                rows = fg_expand(dur_ptr, ev_ptr, wt.ptr(), x_ptr, n, p, cause)
            else:
                rows = fg_expand(dur_ptr, ev_ptr, F64P(unsafe_from_address=Int(ones.unsafe_ptr())), x_ptr, n, p, cause)
        except error:
            failure = String(error)
    if failure != "":
        raise Error(failure)
    mods.released()
    var am = mods.module("array")
    var r_count = rows.count
    var shape_r = Python.tuple(r_count)
    var x_rows = _f64_out(rows.x, Python.tuple(r_count, p), am, context)
    var start = _f64_out(rows.start, shape_r, am, context)
    var stop = _f64_out(rows.stop, shape_r, am, context)
    var status = _f64_out(rows.status, shape_r, am, context)
    var weight = _f64_out(rows.weight, shape_r, am, context)
    var cluster = _f64_out(rows.subject, shape_r, am, context) if robust else PythonObject(None)
    try:
        _ = survival_cox_fit(_cox_args(model, x_rows, stop, status, weight, cluster, robust, start, fit_options),
                             context)
    except error:
        raise _renamed(error, who)
    # PACK: what the Cox door's attributes do not say about the subjects
    _ = py_call(b.delattr, model, PythonObject("concordance_index_"))
    py_setattr(model, "n_samples_", PythonObject(n))
    py_setattr(model, "n_rows_", PythonObject(r_count))
    py_setattr(model, "event_of_interest_", PythonObject(Int(cause)))
    var cause_list = List[Float64](length=len(causes), fill=0.0)
    for c in range(len(causes)):  # small-loop(the distinct causes: a handful)
        cause_list[c] = causes[c]
    py_setattr(model, "causes_", _f64_out(cause_list, Python.tuple(len(causes)), am, context))
    py_setattr(model, "censoring_jumps_", PythonObject(rows.jumps))
    _ = dur^
    _ = ev^
    _ = wt^
    _ = xm^
    _ = len(ones)
    _ = rows^
    return model


def _times_or(word: PythonObject, fallback: PythonObject, who: String, context: PythonObject) raises -> List[Float64]:
    """The caller's times sorted ascending, or the fitted timeline `fallback` (already ascending)."""
    if word is not None:
        var given = _vec(word, who, "times", context, True)
        if given.n < 1:
            raise Error("ValueError: " + who + ": times must hold at least one time")
        return km_sorted(given.ptr(), given.n)
    var fitted = _vec(fallback, who, "timeline_", context)
    var out = List[Float64](length=max(fitted.n, 1), fill=0.0)
    unsafe_memcpy(dest=out.unsafe_ptr(), src=fitted.ptr(), count=fitted.n)  # one copy of the fitted timeline
    if fitted.n < 1:
        return List[Float64]()
    return out^


def survx_fg_predict(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """FineGrayFitter.predict_cumulative_incidence: args = (model, X, times). An Array of shape (n_times, n_rows):
    one row per time (sorted ascending), one column per subject (lifelines' layout)."""
    var mods = NativeModules()
    var who = String("FineGrayFitter")
    var model = args[0]
    var fitted = family_raw_get_or(model, "params_", PythonObject(None))
    if fitted is None:
        raise Error("ValueError: This FineGrayFitter instance is not fitted yet. Call 'fit' first.")
    var params = _vec(fitted, who, "params_", context)
    var p = params.n
    var mean = _vec(family_raw_get(model, "norm_mean_"), who, "norm_mean_", context)
    var base_t = _vec(family_raw_get(model, "baseline_timeline_"), who, "baseline_timeline_", context)
    var cum = _vec(family_raw_get(model, "baseline_cumulative_hazard_"), who, "baseline_cumulative_hazard_", context)
    var xm = _mat(args[1], who, "X", context)
    if xm.cols != p:
        raise Error("ValueError: FineGrayFitter: X has " + String(xm.cols) + " columns; the model was fitted on "
                    + String(p))
    var m = xm.rows
    var times = _times_or(args[2], family_raw_get(model, "timeline_"), who, context)
    var nt = len(times)
    var strata = List[Int32](length=max(m, 1), fill=Int32(0))
    var surv = List[Float64](length=max(nt * m, 1), fill=0.0)
    var out_values = List[Float64](length=max(nt * m, 1), fill=0.0)
    var req = CoxPredictRequest()
    req.m = m
    req.p = p
    req.kind = COX_SURVIVAL_FUNCTION
    req.x = xm.address
    req.params = params.address
    req.mean = mean.address
    req.times = Int(times.unsafe_ptr())
    req.nt = nt
    req.base_t = base_t.address
    req.nb = base_t.n
    req.strata = Int(strata.unsafe_ptr())
    req.k = 1
    req.cumulative = cum.address
    req.out = Int(surv.unsafe_ptr())
    req.width = nt
    var sp = F64P(unsafe_from_address=Int(surv.unsafe_ptr()))
    var dp = F64P(unsafe_from_address=Int(out_values.unsafe_ptr()))
    var count = nt * m
    with GILReleased(Python()):
        cox_predict_host(req)
        fg_one_minus(sp, count, dp)
    _ = params^
    _ = mean^
    _ = base_t^
    _ = cum^
    _ = xm^
    _ = len(times)
    _ = len(strata)
    _ = len(surv)
    mods.released()
    if count < 1:
        return _f64_out(List[Float64](), Python.tuple(nt, m), mods.module("array"), context)
    return _f64_out(out_values, Python.tuple(nt, m), mods.module("array"), context)


# ---------------------------------------------------------------- cause-specific Cox


def survx_cs_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """CauseSpecificCoxFitter.fit: args = (model, X, durations, event_observed, weights, entry, robust, fit_options,
    cause_class). One Cox fit per cause (module docstring); `cause_class` builds each fitted model's object."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("CauseSpecificCoxFitter")
    var model = args[0]
    _device(family_raw_get(model, "device"), "mojolearn.CauseSpecificCoxFitter", context, b)
    var xm = _subjects(args, 1, who, context)
    var n = xm.rows
    var p = xm.cols
    var dur = _vec(args[2], who, "durations", context)
    if dur.n != n:
        raise Error("ValueError: CauseSpecificCoxFitter: durations has " + String(dur.n) + " values for " + String(n)
                    + " rows")
    var ev = survx_codes(args[3], n, who, context)
    var causes = distinct_causes(ev.ptr(), n)
    if len(causes) < 1:
        raise Error("ValueError: CauseSpecificCoxFitter: event_observed holds no event (every code is 0)")
    if args[5] is not None:
        var ent = _vec(args[5], who, "entry", context)
        if ent.n != n:
            raise Error("ValueError: CauseSpecificCoxFitter: entry has " + String(ent.n) + " values for " + String(n)
                        + " rows")
        if any_at_or_after(ent.ptr(), dur.ptr(), n):
            raise Error("ValueError: CauseSpecificCoxFitter: every entry time must be before its duration")
    var robust = Bool(py=py_call(b.bool, args[6]))
    var fit_options = args[7]
    var cause_class = args[8]
    var penalizer = family_raw_get(model, "penalizer")
    var l1_ratio = family_raw_get(model, "l1_ratio")
    var ties = family_raw_get(model, "ties")
    var alpha = family_raw_get(model, "alpha")
    var am = mods.module("array")
    var fitters = Python.dict()
    # The same models in cause order (ascending), for `digest_`: the digest walk enters a dictionary only when its
    # keys are text, and `fitters_` is keyed by the integer cause (python/mojolearn/_digest_rows_survx.py). One list
    # and one append per cause, once per fit; nothing in a loop over subjects.
    var listed = Python.list()
    var k_count = len(causes)
    var params = List[Float64](length=k_count * p, fill=0.0)
    var errors = List[Float64](length=k_count * p, fill=0.0)
    # RUN and PACK, cause by cause (the causes ascending): each one Cox door call over every core
    for c in range(k_count):  # driver-loop: over the causes (a handful), each fit parallel inside
        var flags = indicator_eq(ev.ptr(), n, causes[c])
        var flags_out = _f64_out(flags, Python.tuple(n), am, context)
        var fitted = py_call(cause_class)
        py_setattr(fitted, "penalizer", penalizer)
        py_setattr(fitted, "l1_ratio", l1_ratio)
        py_setattr(fitted, "ties", ties)
        py_setattr(fitted, "alpha", alpha)
        py_setattr(fitted, "device", PythonObject("cpu"))
        try:
            _ = survival_cox_fit(_cox_args(fitted, xm.array, args[2], flags_out, args[4], PythonObject(None), robust,
                                           args[5], fit_options), context)
        except error:
            raise _renamed(error, who + " (cause " + String(Int(causes[c])) + ")")
        py_setattr(fitted, "event_of_interest_", PythonObject(Int(causes[c])))
        var got = _vec(family_raw_get(fitted, "params_"), who, "params_", context)
        var se = _vec(family_raw_get(fitted, "standard_errors_"), who, "standard_errors_", context)
        var gp = got.ptr()
        var sp = se.ptr()
        for j in range(p):  # small-loop(p: the cause's coefficients)
            params[c * p + j] = gp[j]
            errors[c * p + j] = sp[j]
        _ = got^  # gp and sp read them through the loop above
        _ = se^
        py_setitem(fitters, PythonObject(Int(causes[c])), fitted)
        _ = py_call(listed.append, fitted)
    var cause_list = List[Float64](length=k_count, fill=0.0)
    for c in range(k_count):  # small-loop(the distinct causes: a handful)
        cause_list[c] = causes[c]
    py_setattr(model, "fitters_", fitters)
    py_setattr(model, "_fitters", listed)
    py_setattr(model, "causes_", _f64_out(cause_list, Python.tuple(k_count), am, context))
    py_setattr(model, "params_", _f64_out(params, Python.tuple(k_count, p), am, context))
    py_setattr(model, "standard_errors_", _f64_out(errors, Python.tuple(k_count, p), am, context))
    py_setattr(model, "n_samples_", PythonObject(n))
    py_setattr(model, "n_features_in_", PythonObject(p))
    _ = dur^
    _ = ev^
    _ = xm^
    return model


def survx_cs_predict(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """CauseSpecificCoxFitter.predict_cumulative_incidence: args = (model, X, times, event_of_interest). An Array of
    shape (n_times, n_rows), the times sorted ascending."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("CauseSpecificCoxFitter")
    var model = args[0]
    var fitters = family_raw_get_or(model, "fitters_", PythonObject(None))
    if fitters is None:
        raise Error("ValueError: This CauseSpecificCoxFitter instance is not fitted yet. Call 'fit' first.")
    var causes_v = _vec(family_raw_get(model, "causes_"), who, "causes_", context)
    var k_count = causes_v.n
    var causes = List[Float64](length=k_count, fill=0.0)
    var cvp = causes_v.ptr()
    for c in range(k_count):  # small-loop(the distinct causes: a handful)
        causes[c] = cvp[c]
    _ = causes_v^  # cvp reads it through the loop above
    var cause = survx_cause(args[3], causes, who, b)
    var which = 0
    for c in range(k_count):  # small-loop(the distinct causes: a handful)
        if causes[c] == cause:
            which = c
    var first = py_get(fitters, PythonObject(Int(causes[0])))
    var mean = _vec(family_raw_get(first, "norm_mean_"), who, "norm_mean_", context)
    var base_t = _vec(family_raw_get(first, "baseline_timeline_"), who, "baseline_timeline_", context)
    var p = mean.n
    var u_count = base_t.n
    var params = List[Float64](length=max(k_count * p, 1), fill=0.0)
    var hazard = List[Float64](length=max(k_count * u_count, 1), fill=0.0)
    for c in range(k_count):  # driver-loop: over the causes (a handful): their fitted words, copied once per call
        var fitted = py_get(fitters, PythonObject(Int(causes[c])))
        var got = _vec(family_raw_get(fitted, "params_"), who, "params_", context)
        var hz = _vec(family_raw_get(fitted, "baseline_hazard_"), who, "baseline_hazard_", context)
        if got.n != p or hz.n != u_count:
            raise Error("ValueError: CauseSpecificCoxFitter: the fitted models do not share one baseline grid")
        var gp = got.ptr()
        var hp = hz.ptr()
        for j in range(p):  # small-loop(p: the cause's coefficients)
            params[c * p + j] = gp[j]
        for u in range(u_count):  # small-loop(the cause's baseline hazard: a copy into the K x U table)
            hazard[c * u_count + u] = hp[u]
        _ = got^  # gp and hp read them through the loops above
        _ = hz^
    var xm = _mat(args[1], who, "X", context)
    if xm.cols != p:
        raise Error("ValueError: CauseSpecificCoxFitter: X has " + String(xm.cols) + " columns; the model was fitted "
                    + "on " + String(p))
    var m = xm.rows
    var times = _times_or(args[2], family_raw_get(first, "baseline_timeline_"), who, context)
    var nt = len(times)
    var out_values = List[Float64](length=max(nt * m, 1), fill=0.0)
    var xp = xm.ptr()
    var mp = mean.ptr()
    var pp = F64P(unsafe_from_address=Int(params.unsafe_ptr()))
    var btp = base_t.ptr()
    var hzp = F64P(unsafe_from_address=Int(hazard.unsafe_ptr()))
    var tp = F64P(unsafe_from_address=Int(times.unsafe_ptr()))
    var dp = F64P(unsafe_from_address=Int(out_values.unsafe_ptr()))
    with GILReleased(Python()):
        csh_predict(xp, m, p, mp, pp, k_count, which, btp, u_count, hzp, tp, nt, dp)
    _ = xm^
    _ = mean^
    _ = base_t^
    _ = len(params)
    _ = len(hazard)
    _ = len(times)
    mods.released()
    if nt * m < 1:
        return _f64_out(List[Float64](), Python.tuple(nt, m), mods.module("array"), context)
    return _f64_out(out_values, Python.tuple(nt, m), mods.module("array"), context)
