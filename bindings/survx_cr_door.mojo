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

Typed core (lane typed-core-L2, wave 2, 2026-12-04; docs/plans/TYPED_CORE.md): UNPACK reads and type-checks only;
every refusal on the words read (subjects, counts, durations, codes, causes, entry, columns, the shared baseline
grid), the times' sort or copy, the GPU rows request and its room, the read requests, the cause index and blocks,
the per-cause copies and the cause integers are RUN functions of survx/cr_run.mojo, the same expressions at the same
points (the native checks build the read requests with the same `fg_read_words` / `csh_read_words`).
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr, py_get, py_setitem
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.survival_unpack import _Vec, _vec, _ones, _f64_out, _weights
from bindings.survival_cox_door import _Mat, _mat, survival_cox_fit, CoxFitJob, cox_fit_admit, cox_fit_run, cox_fit_pack
from survival.cox_door_run import CoxSummary
from bindings.survx_aj_door import survx_codes, survx_cause
from survival.common import F64P, I32P
from survx.common import distinct_causes, indicator_eq
from survx.finegray import FgRows, fg_expand, FGW_LEN
from bindings.survx_run_door import survx_device, survx_image, survx_read_run, survx_cox_device, survx_image_run
from survx.reads import CSH_ALL_CAUSES
from survx.cr_run import (
    survx_check_count, survx_check_cause, survx_cause_code, survx_cause_list, survx_check_subjects,
    survx_check_columns, survx_sorted_times, survx_words_copy, survx_read_result, fg_check_durations, fg_rows_words,
    fg_rows_take, fg_read_words, cs_check_causes, cs_check_entry, cs_take_cause, cs_check_fitted, csh_which, csh_blocks,
    csh_take_cause, csh_read_words,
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


def _cause_model(cause_class: PythonObject, penalizer: PythonObject, l1_ratio: PythonObject, ties: PythonObject,
                 alpha: PythonObject, cox_device: PythonObject) raises -> PythonObject:
    """PACK: one cause's fresh fitted-model object with the estimator's Cox fields (as the per-cause loop set them)."""
    var fitted = py_call(cause_class)
    py_setattr(fitted, "penalizer", penalizer)
    py_setattr(fitted, "l1_ratio", l1_ratio)
    py_setattr(fitted, "ties", ties)
    py_setattr(fitted, "alpha", alpha)
    py_setattr(fitted, "device", cox_device)
    return fitted


def _cs_admit(cox_args: PythonObject, context: PythonObject, named: String) raises -> CoxFitJob:
    """The Cox fit's UNPACK, once for every cause; its refusal named `named` (the first cause's, where the old
    per-cause loop raised it)."""
    try:
        return cox_fit_admit(cox_args, context)
    except error:
        raise _renamed(error, named)


def _cs_cause_fit(mut job: CoxFitJob, fitted: PythonObject, flags: List[Float64], context: PythonObject,
                  named: String) raises -> CoxSummary:
    """One cause: the typed RUN over the admitted inputs with `flags` (n words, 0/1) as the events, then the Cox
    PACK onto `fitted`; a refusal named `named` (this cause's)."""
    try:
        var o = cox_fit_run(job, Int(flags.unsafe_ptr()))
        _ = len(flags)
        var s = cox_fit_pack(job, fitted, o.out_mean, o.out_std, o.out_beta, o.out_grad, o.out_hess, o.out_variance,
                             o.out_times, o.out_hazard, o.out_cumulative, o.out_survival, o.out_scalars, context)
        _ = o^
        return s^
    except error:
        raise _renamed(error, named)


def _subjects(args: PythonObject, at_x: Int, who: String, context: PythonObject) raises -> _Mat:
    var xm = _mat(args[at_x], who, "X", context)
    survx_check_subjects(xm.rows, xm.cols, who)  # RUN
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
        var words = fg_rows_words(n, p, dur, codes, wt, x, cause, cap, rows, Int(scalars.unsafe_ptr()))  # RUN
        survx_image_run(image, Int(words.unsafe_ptr()), FGW_LEN)
        _ = len(words)
        var need = fg_rows_take(rows, scalars, cap)  # RUN: 0 when the rows fitted their room
        if need == 0:
            return rows^
        cap = need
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
    fg_check_durations(dur.ptr(), dur.n, n)  # RUN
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
        try:
            with GILReleased(Python()):
                try:
                    rows = fg_expand(dur_ptr, ev_ptr, wt_ptr, x_ptr, n, p, cause)
                except error:
                    failure = String(error)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = wt
            _ = mods
            _ = fit_options
            _ = xm
            _ = model
            _ = image
            _ = dur
            _ = b
            _ = rows
            _ = ev
            raise released_error^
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
    py_setattr(model, "event_of_interest_", PythonObject(survx_cause_code(cause)))
    var cause_list = survx_cause_list(causes)  # RUN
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
        return survx_sorted_times(given.ptr(), given.n, who, "times")  # RUN
    var fitted = _vec(fallback, who, "timeline_", context)
    return survx_words_copy(fitted.ptr(), fitted.n)  # RUN: one copy of the fitted timeline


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
    survx_check_columns(xm.cols, p, who)  # RUN
    var m = xm.rows
    var times = _times_or(args[2], family_raw_get(model, "timeline_"), who, context)
    var nt = len(times)
    var device = survx_device(family_raw_get(model, "device"), "mojolearn.FineGrayFitter", context, b)
    var image = survx_image(device, context, who, b)
    var out_values = List[Float64](length=max(nt * m, 1), fill=0.0)
    var count = nt * m
    # RUN: survx/reads.mojo `fg_read_body` (the survival curve body, then 1 - S) on the host or the GPU image
    var words = fg_read_words(m, p, nt, base_t.n, xm.address, params.address, mean.address, Int(times.unsafe_ptr()),
                              base_t.address, cum.address, Int(out_values.unsafe_ptr()))  # RUN
    survx_read_run(image, words)
    _ = words^
    _ = params^
    _ = mean^
    _ = base_t^
    _ = cum^
    _ = xm^
    _ = len(times)
    mods.released()
    return _f64_out(survx_read_result(out_values^, count), Python.tuple(nt, m), mods.module("array"), context)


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
    survx_check_count(dur.n, n, who, "durations", "rows")  # RUN
    var ev = survx_codes(args[3], n, who, context)
    var causes = distinct_causes(ev.ptr(), n)
    cs_check_causes(len(causes))  # RUN
    if args[5] is not None:
        var ent = _vec(args[5], who, "entry", context)
        cs_check_entry(ent.ptr(), ent.n, dur.ptr(), n)  # RUN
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
    # keys are text, and `fitters_` is keyed by the integer cause (bindings/mojolearn/_digest_rows_survx.py). One list
    # and one append per cause, once per fit; nothing in a loop over subjects.
    var listed = Python.list()
    var k_count = len(causes)
    var params = List[Float64](length=k_count * p, fill=0.0)
    var errors = List[Float64](length=k_count * p, fill=0.0)
    # Lane typed-core-L9 (wave 6): the Cox fit is admitted ONCE (bindings/survival_cox_door.mojo `cox_fit_admit`, the
    # same UNPACK and refusals, read from the first cause's fresh model: every cause's model carries the same fields)
    # and each cause is one typed RUN (`cox_fit_run`) over the admitted inputs with that cause's indicator as the
    # events, then the Cox PACK onto its model; the coefficients and standard errors come from the PACK's summary.
    # Was: per cause a Python Array of the indicator, the whole Cox door (re-admitting X, durations, weights and entry,
    # and scanning the indicator) and the two fitted arrays read back from Python attributes. Refusals keep their words:
    # an admission refusal names the first cause (where the old loop raised it), a RUN or PACK refusal its cause.
    var fitted = _cause_model(cause_class, penalizer, l1_ratio, ties, alpha, cox_device)
    var job = _cs_admit(_cox_args(fitted, xm.array, args[2], PythonObject(None), args[4], PythonObject(None), robust,
                                  args[5], fit_options), context,
                        who + " (cause " + String(survx_cause_code(causes[0])) + ")")
    for c in range(k_count):  # driver-loop: over the causes (a handful), each fit parallel inside
        if c > 0:
            fitted = _cause_model(cause_class, penalizer, l1_ratio, ties, alpha, cox_device)
        var flags = indicator_eq(ev.ptr(), n, causes[c])
        var s = _cs_cause_fit(job, fitted, flags, context,
                              who + " (cause " + String(survx_cause_code(causes[c])) + ")")
        py_setattr(fitted, "event_of_interest_", PythonObject(survx_cause_code(causes[c])))
        var got = F64P(unsafe_from_address=Int(s.params.unsafe_ptr()))
        var se = F64P(unsafe_from_address=Int(s.se.unsafe_ptr()))
        cs_check_fitted(got, se, p, who)  # RUN: the refusals the read-back of params_ / standard_errors_ made
        cs_take_cause(params, errors, c, p, got, se)  # RUN
        _ = s^
        py_setitem(fitters, PythonObject(survx_cause_code(causes[c])), fitted)
        _ = py_call(listed.append, fitted)
    _ = job^
    var cause_list = survx_cause_list(causes)  # RUN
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
    var causes = survx_words_copy(causes_v.ptr(), k_count)  # RUN: the fitted causes, one copy
    _ = causes_v^  # the copy above read it
    # None: every cause, one read over the (K, nt, m) block
    var all_causes = args[3] is None
    var which: Int = CSH_ALL_CAUSES
    if not all_causes:
        which = csh_which(causes, survx_cause(args[3], causes, who, b))  # RUN
    var first = py_get(fitters, PythonObject(survx_cause_code(causes[0])))
    var mean = _vec(family_raw_get(first, "norm_mean_"), who, "norm_mean_", context)
    var base_t = _vec(family_raw_get(first, "baseline_timeline_"), who, "baseline_timeline_", context)
    var p = mean.n
    var u_count = base_t.n
    var params = List[Float64](length=max(k_count * p, 1), fill=0.0)
    var hazard = List[Float64](length=max(k_count * u_count, 1), fill=0.0)
    for c in range(k_count):  # driver-loop: over the causes (a handful): their fitted words, copied once per call
        var fitted = py_get(fitters, PythonObject(survx_cause_code(causes[c])))
        var got = _vec(family_raw_get(fitted, "params_"), who, "params_", context)
        var hz = _vec(family_raw_get(fitted, "baseline_hazard_"), who, "baseline_hazard_", context)
        csh_take_cause(params, hazard, c, p, u_count, got.ptr(), got.n, hz.ptr(), hz.n)  # RUN
        _ = got^  # the copy above read them
        _ = hz^
    var xm = _mat(args[1], who, "X", context)
    survx_check_columns(xm.cols, p, who)  # RUN
    var m = xm.rows
    var times = _times_or(args[2], family_raw_get(first, "baseline_timeline_"), who, context)
    var nt = len(times)
    var blocks = csh_blocks(k_count, which)  # RUN
    var out_values = List[Float64](length=max(blocks * nt * m, 1), fill=0.0)
    var device = survx_device(family_raw_get(model, "device"), "mojolearn.CauseSpecificCoxFitter", context, b)
    var image = survx_image(device, context, who, b)
    # RUN: survx/reads.mojo `csh_read_body` on the host or the GPU image
    var words = csh_read_words(m, p, nt, k_count, which, u_count, xm.address, mean.address, Int(params.unsafe_ptr()),
                               base_t.address, Int(hazard.unsafe_ptr()), Int(times.unsafe_ptr()),
                               Int(out_values.unsafe_ptr()))  # RUN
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
        return _f64_out(survx_read_result(out_values^, blocks * nt * m), Python.tuple(blocks, nt, m),
                        mods.module("array"), context)
    return _f64_out(survx_read_result(out_values^, nt * m), Python.tuple(nt, m), mods.module("array"), context)
