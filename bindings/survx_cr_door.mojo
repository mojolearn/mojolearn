# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The doors of `FineGrayFitter` and `CauseSpecificCoxFitter` (lane nf-survx, 2026-12-01), reached from the survx
family's entry (bindings/survx_family_door.mojo) for SURVX_OP_FG_FIT, SURVX_OP_FG_PREDICT, SURVX_OP_CS_FIT and
SURVX_OP_CS_PREDICT.

THE COX FIT IS THE SURVIVAL FAMILY'S. Both estimators fit Cox models through bindings/survival_cox_door.mojo
`survival_cox_fit`, called unchanged with an argument tuple of the same shape `CoxPHFitter.fit` hands it: its UNPACK
(admission and refusals), its RUN (survival/run.mojo `cox_fit_host`: the risk-set order, the tie rule, the Newton
schedule and stopping test pinned there) and its PACK (every fitted attribute of `CoxPHFitter`, set on the object
passed as the model), on the column its `device` admits (bindings/survival_unpack.mojo `surv_image`): the host
column, or the survival family's GPU image `survival_gpu_image`, which python/mojolearn/_survx_door.py connects into
the survx context (lane cov-nf-b, GPU-gap round, 2026-12-01). The cause-specific models get the caller's device
word (`survx_cox_device`).

FineGrayFitter.fit: UNPACK the subjects (X, durations > 0, event codes, the cause of interest, weights), RUN
survx/finegray.mojo `fg_expand` (the weighted counting-process rows) with the GIL released, then the Cox door on
those rows with entry = start, durations = stop, events = status, weights = the IPCW weights and, when `robust`, the
subjects as clusters (the sandwich variance over subjects). The estimator object itself is the model the Cox door
packs onto (its class carries the fixed Cox fields: Breslow baseline, no strata, no spline knots); afterwards the
subject count, the cause and the row count are set and the concordance of the expanded rows (not a property of the
subjects) is removed.
FineGrayFitter.predict_cumulative_incidence: survx/reads.mojo `fg_read_body` (the survival family's curve body
`cox_predict_body`, kind COX_SURVIVAL_FUNCTION, its interpolation rule, on the fitted subdistribution baseline, then
CIF = 1 - S in the same thread) on the host or the survx GPU image.
CauseSpecificCoxFitter.fit: one Cox door call per cause (the causes ascending), the events of the other causes
censored; each fitted model is a fresh object of the class the Python method passes. The loop is over the causes
(a handful), each call using every core. predict_cumulative_incidence: survx/reads.mojo `csh_read_body` on the
host or the survx GPU image.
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
from survx.common import distinct_causes, indicator_eq
from std.memory import bitcast
from survx.finegray import (
    FgRows, fg_expand, RUN_FG_ROWS, FGW_LEN, FGW_OP, FGW_N, FGW_P, FGW_DUR, FGW_CODES, FGW_WT, FGW_X, FGW_CAUSE,
    FGW_CAP, FGW_OX, FGW_OSTART, FGW_OSTOP, FGW_OSTATUS, FGW_OWEIGHT, FGW_OSUBJECT, FGW_OSCALARS,
)
from bindings.survx_run_door import survx_device, survx_image, survx_read_run, survx_cox_device, survx_image_run
from survx.reads import (
    ReadWords, READ_CSH, READ_FG, R_M, R_P, R_NT, R_K, R_WHICH, R_NB, R_X, R_PARAMS, R_MEAN, R_TIMES, R_BASE, R_CURVE,
    R_DST, R_NPARAMS, R_NDST, CSH_ALL_CAUSES,
)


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


def _fg_rows_on_image(image: PythonObject, dur: F64P, codes: F64P, wt: F64P, x: F64P, n: Int, p: Int,
                     cause: Float64) raises -> FgRows:
    """The Fine-Gray rows on the survx GPU image (survx/finegray.mojo FGW_*): room for one row per subject first; when
    the expansion has more rows, a second request with exactly that room (once per fit)."""
    var rows = FgRows()
    var cap = n
    var scalars = List[Float64](length=3, fill=0.0)
    for _ in range(2):  # driver-loop: the first room, then (only when it was short) the exact room
        rows.allocate(cap, p)
        var words = List[Int](length=FGW_LEN, fill=0)
        words[FGW_OP] = RUN_FG_ROWS
        words[FGW_N] = n
        words[FGW_P] = p
        words[FGW_DUR] = Int(dur)
        words[FGW_CODES] = Int(codes)
        words[FGW_WT] = Int(wt)
        words[FGW_X] = Int(x)
        words[FGW_CAUSE] = Int(bitcast[DType.int64](cause))
        words[FGW_CAP] = cap
        words[FGW_OX] = Int(rows.x.unsafe_ptr())
        words[FGW_OSTART] = Int(rows.start.unsafe_ptr())
        words[FGW_OSTOP] = Int(rows.stop.unsafe_ptr())
        words[FGW_OSTATUS] = Int(rows.status.unsafe_ptr())
        words[FGW_OWEIGHT] = Int(rows.weight.unsafe_ptr())
        words[FGW_OSUBJECT] = Int(rows.subject.unsafe_ptr())
        words[FGW_OSCALARS] = Int(scalars.unsafe_ptr())
        survx_image_run(image, Int(words.unsafe_ptr()), FGW_LEN)
        _ = len(words)
        var count = Int(scalars[0])
        if count <= cap:
            rows.count = count
            rows.t_max = scalars[1]
            rows.jumps = Int(scalars[2])
            return rows^
        cap = count
    raise Error("RuntimeError: FineGrayFitter: the row expansion did not fit its exact room (internal)")


def survx_fg_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """FineGrayFitter.fit: args = (model, X, durations, event_observed, event_of_interest, weights, robust,
    fit_options)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("FineGrayFitter")
    var model = args[0]
    # the device of the fit's Cox steps: the survival family's Cox door reads it from this same model (the host
    # column for device="cpu", else the survival GPU image of the context)
    var device = survx_device(family_raw_get(model, "device"), "mojolearn.FineGrayFitter", context, b)
    var image = survx_image(device, context, who, b)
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
    # RUN: the rows (host cores with the GIL released, or the survx GPU image: survx/finegray.mojo's bodies on both
    # columns), then the survival family's Cox door on them
    var rows = FgRows()
    var failure = String("")
    # one address per weights choice, never a pointer ternary (AGENTS.md part 6 trap)
    var wt_ptr = F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    if wt.address != 0:
        wt_ptr = wt.ptr()
    if image is None:
        with GILReleased(Python()):
            try:
                rows = fg_expand(dur_ptr, ev_ptr, wt_ptr, x_ptr, n, p, cause)
            except error:
                failure = String(error)
    else:
        try:
            rows = _fg_rows_on_image(image, dur_ptr, ev_ptr, wt_ptr, x_ptr, n, p, cause)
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
    var b = mods.module("builtins")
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
    var device = survx_device(family_raw_get(model, "device"), "mojolearn.FineGrayFitter", context, b)
    var image = survx_image(device, context, who, b)
    var out_values = List[Float64](length=max(nt * m, 1), fill=0.0)
    var count = nt * m
    # RUN: survx/reads.mojo `fg_read_body` (the survival curve body, then 1 - S) on the host or the GPU image
    var words = ReadWords(READ_FG)
    words.set(R_M, m)
    words.set(R_P, p)
    words.set(R_NT, nt)
    words.set(R_NB, base_t.n)
    words.set(R_X, xm.address)
    words.set(R_PARAMS, params.address)
    words.set(R_NPARAMS, p)
    words.set(R_MEAN, mean.address)
    words.set(R_TIMES, Int(times.unsafe_ptr()))
    words.set(R_BASE, base_t.address)
    words.set(R_CURVE, cum.address)
    words.set(R_DST, Int(out_values.unsafe_ptr()))
    words.set(R_NDST, count)
    survx_read_run(image, words)
    _ = words^
    _ = params^
    _ = mean^
    _ = base_t^
    _ = cum^
    _ = xm^
    _ = len(times)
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
    var device = survx_device(family_raw_get(model, "device"), "mojolearn.CauseSpecificCoxFitter", context, b)
    var cox_device = survx_cox_device(device)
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
        py_setattr(fitted, "device", cox_device)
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
    shape (n_times, n_rows), the times sorted ascending; for event_of_interest None, every cause in one read
    (survx/reads.mojo `csh_read_row`, CSH_ALL_CAUSES): shape (n_causes, n_times, n_rows), cause k's block the bits
    of event_of_interest = causes_[k] (lane fault-verify-2, 2026-12-02: `check` compares every cause)."""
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
    # None: every cause, one read over the (K, nt, m) block
    var all_causes = args[3] is None
    var which: Int = CSH_ALL_CAUSES
    if not all_causes:
        var cause = survx_cause(args[3], causes, who, b)
        which = 0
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
    var blocks = k_count if all_causes else 1
    var out_values = List[Float64](length=max(blocks * nt * m, 1), fill=0.0)
    var device = survx_device(family_raw_get(model, "device"), "mojolearn.CauseSpecificCoxFitter", context, b)
    var image = survx_image(device, context, who, b)
    # RUN: survx/reads.mojo `csh_read_body` on the host or the GPU image
    var words = ReadWords(READ_CSH)
    words.set(R_M, m)
    words.set(R_P, p)
    words.set(R_NT, nt)
    words.set(R_K, k_count)
    words.set(R_WHICH, which)
    words.set(R_NB, u_count)
    words.set(R_X, xm.address)
    words.set(R_MEAN, mean.address)
    words.set(R_PARAMS, Int(params.unsafe_ptr()))
    words.set(R_NPARAMS, k_count * p)
    words.set(R_BASE, base_t.address)
    words.set(R_CURVE, Int(hazard.unsafe_ptr()))
    words.set(R_TIMES, Int(times.unsafe_ptr()))
    words.set(R_DST, Int(out_values.unsafe_ptr()))
    words.set(R_NDST, blocks * nt * m)
    survx_read_run(image, words)
    _ = words^
    _ = xm^
    _ = mean^
    _ = base_t^
    _ = len(params)
    _ = len(hazard)
    _ = len(times)
    mods.released()
    if all_causes:
        if blocks * nt * m < 1:
            return _f64_out(List[Float64](), Python.tuple(blocks, nt, m), mods.module("array"), context)
        return _f64_out(out_values, Python.tuple(blocks, nt, m), mods.module("array"), context)
    if nt * m < 1:
        return _f64_out(List[Float64](), Python.tuple(nt, m), mods.module("array"), context)
    return _f64_out(out_values, Python.tuple(nt, m), mods.module("array"), context)
