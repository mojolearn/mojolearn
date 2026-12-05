# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the accelerated failure time models (lane nf-survx, 2026-12-01): `WeibullAFTFitter`,
`ExponentialAFTFitter`, `LogNormalAFTFitter` and `LogLogisticAFTFitter`, reached from the survx family's entry
(bindings/survx_family_door.mojo) for SURVX_OP_AFT_FIT and SURVX_OP_AFT_PREDICT. The model kind is the word the
Python class passes (survx/aft.mojo AFT_*).

UNPACK: the constructor fields and the call's arguments, once, before any work: X (n x p float64, or None for the
intercept-only model), durations (positive), events (0 or 1), weights (positive), `fit_options` (precision,
r_precision, max_steps); the parameters this build cannot honour are refused by name (l1_ratio other than 0,
fit_intercept=False, model_ancillary / ancillary, initial_point). RUN: survx/aft.mojo `aft_fit` with the GIL
released. PACK: the fitted attributes as float64 Arrays, the summary dict (lifelines' columns), the parameter
names. Predictions: survx/reads.mojo `aft_read_body`. Both run on the host cores or, for a call whose admitted device
is the GPU, on the survx GPU image (bindings/survx_run_door.mojo; lane cov-nf-b, GPU-gap round, 2026-12-01): one body
for both columns. No module state.

Typed core (lane typed-core-L2, waves 1 and 2, 2026-12-04; docs/plans/TYPED_CORE.md): UNPACK reads and type-checks
only; every refusal on the values read, the fit_options' step count, the GPU fit request, the summary columns, the
information criteria, the fitted vector's covariate count and log scale, the read's width and request are RUN
functions of survx/aft_run.mojo, the same expressions at the same points (the native checks build the read request
with the same `aft_read_words`).
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr, py_get, py_setitem
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.survival_unpack import _Vec, _vec, _ones, _f64_out, _alpha, _events, _weights
from bindings.survival_cox_door import _Mat, _mat, _text, _option, _percent
from survival.common import F64P
from bindings.survx_run_door import survx_device, survx_image, survx_read_run, survx_image_run
from survx.aft_run import (
    aft_kind_check, aft_who, aft_location_name, aft_ancillary_name, AFT_PRECISION, AFT_R_PRECISION, AFT_MAX_STEPS,
    aft_check_penalizer, aft_check_l1, aft_check_intercept, aft_check_model_ancillary, aft_check_ancillary,
    aft_check_initial_point, aft_check_durations, aft_check_rows, aft_check_events, aft_check_option_key, aft_max_steps,
    aft_check_options, aft_fit_words, aft_summary, aft_aic, aft_bic, aft_coef_count, aft_log_scale, aft_curve_read,
    aft_check_read, aft_check_quantile, aft_read_width, aft_read_words,
)
from survx.cr_run import survx_check_columns, survx_sorted_times, survx_read_result
from survx.aft import (
    AftFit, aft_fit, aft_param_count, aft_read_back, FW_LEN, AFT_SCALARS, aft_has_scale, AFT_PERCENTILE,
)


def _kind(word: PythonObject, b: PythonObject) raises -> Int:
    """UNPACK: `int(word)`; RUN refuses an unknown kind."""
    return aft_kind_check(Int(py=py_call(b.int, word)))


def survx_aft_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """<model>.fit: args = (model, kind, X, durations, event_observed, weights, ancillary, fit_options,
    initial_point)."""
    # UNPACK: every constructor field and argument, once, before any work
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = args[0]
    var kind = _kind(args[1], b)
    var who = aft_who(kind)
    var device = survx_device(family_raw_get(model, "device"), "mojolearn." + who, context, b)
    var image = survx_image(device, context, who, b)
    var alpha = _alpha(family_raw_get(model, "alpha"), who, b)
    var penalizer = Float64(py=py_call(b.float, family_raw_get(model, "penalizer")))
    aft_check_penalizer(penalizer, who)  # RUN
    var l1 = Float64(py=py_call(b.float, family_raw_get(model, "l1_ratio")))
    aft_check_l1(l1, who)  # RUN
    aft_check_intercept(Bool(py=py_call(b.bool, family_raw_get(model, "fit_intercept"))), who)  # RUN
    aft_check_model_ancillary(Bool(py=py_call(b.bool, family_raw_get(model, "model_ancillary"))), who)  # RUN
    var ancillary_none = args[6] is None
    var ancillary_false = False
    if not ancillary_none and py_type(args[6]) is b.bool:
        ancillary_false = not Bool(py=args[6])
    aft_check_ancillary(ancillary_none, ancillary_false, who)  # RUN
    aft_check_initial_point(args[8] is not None, who)  # RUN
    var dur = _vec(args[3], who, "durations", context)
    var n = dur.n
    aft_check_durations(dur.ptr(), n, who)  # RUN
    var p = 0
    var xm = _Mat(PythonObject(None), 0, n, 0)
    if args[2] is not None:
        xm = _mat(args[2], who, "X", context)
        aft_check_rows(xm.rows, n, who)  # RUN
        p = xm.cols
    var ev = _events(args[4], n, who, "event_observed", context)
    aft_check_events(ev.ptr(), ev.address != 0, n, who)  # RUN
    var wt = _weights(args[5], n, who, "weights", context)
    var precision = AFT_PRECISION
    var r_precision = AFT_R_PRECISION
    var max_steps = AFT_MAX_STEPS
    var options = args[7]
    if options is not None:
        if py_type(options) is not b.dict:
            raise Error("TypeError: " + who + ": fit_options must be a dict")
        var keys = py_call(b.list, options)
        for q in range(Int(py=py_call(b.len, keys))):  # small-loop(the caller's fit_options keys)
            aft_check_option_key(_text(keys[q], b), who)  # RUN
        precision = _option(options, "precision", AFT_PRECISION, b)
        r_precision = _option(options, "r_precision", AFT_R_PRECISION, b)
        max_steps = aft_max_steps(_option(options, "max_steps", Float64(AFT_MAX_STEPS), b))  # RUN
        aft_check_options(precision, r_precision, max_steps, who)  # RUN
    var ones = _ones(n if (ev.address == 0 or wt.address == 0) else 0)
    var dummy = List[Float64](length=1, fill=0.0)
    # if statements, never a pointer ternary (AGENTS.md part 6 trap)
    var x_ptr = F64P(unsafe_from_address=Int(dummy.unsafe_ptr()))
    if p > 0:
        x_ptr = xm.ptr()
    var ev_ptr = F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    if ev.address != 0:
        ev_ptr = ev.ptr()
    var wt_ptr = F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    if wt.address != 0:
        wt_ptr = wt.ptr()
    var dur_ptr = dur.ptr()
    # RUN: on the host cores, or the GPU image (survx/survx_device.mojo `aft_fit_device_run`, the same prepare,
    # row body, fixed-order sums and Newton driver)
    var fit = AftFit()
    var failure = String("")
    if image is None:
        try:
            with GILReleased(Python()):
                try:
                    fit = aft_fit(kind, x_ptr, n, p, dur_ptr, ev_ptr, wt_ptr, penalizer, precision, r_precision, max_steps,
                                  who)
                except error:
                    failure = String(error)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = wt
            _ = mods
            _ = xm
            _ = model
            _ = image
            _ = dur
            _ = b
            _ = ev
            raise released_error^
    else:
        var big_p_run = aft_param_count(kind, p)
        var o_params = List[Float64](length=big_p_run, fill=0.0)
        var o_var = List[Float64](length=big_p_run * big_p_run, fill=0.0)
        var o_grad = List[Float64](length=big_p_run, fill=0.0)
        var o_mean = List[Float64](length=max(p, 1), fill=0.0)
        var o_std = List[Float64](length=max(p, 1), fill=1.0)
        var o_timeline = List[Float64](length=max(n, 1), fill=0.0)
        var o_scalars = List[Float64](length=AFT_SCALARS, fill=0.0)
        var words = aft_fit_words(kind, n, p, x_ptr, dur_ptr, ev_ptr, wt_ptr, penalizer, precision, r_precision,
                                  max_steps, Int(o_params.unsafe_ptr()), Int(o_var.unsafe_ptr()),
                                  Int(o_grad.unsafe_ptr()), Int(o_mean.unsafe_ptr()), Int(o_std.unsafe_ptr()),
                                  Int(o_timeline.unsafe_ptr()), Int(o_scalars.unsafe_ptr()))  # RUN
        try:
            survx_image_run(image, Int(words.unsafe_ptr()), FW_LEN)
            fit = aft_read_back(o_params, o_var, o_grad, o_mean, o_std, o_timeline, o_scalars, big_p_run, p)
        except error:
            failure = String(error)
        _ = len(words)
    _ = dur^
    _ = ev^
    _ = wt^
    _ = xm^
    _ = len(ones)
    _ = len(dummy)
    if failure != "":
        raise Error(failure)
    mods.released()
    # PACK
    var am = mods.module("array")
    var big_p = aft_param_count(kind, p)
    var se = List[Float64](length=big_p, fill=0.0)
    var hr = List[Float64](length=big_p, fill=0.0)
    var z = List[Float64](length=big_p, fill=0.0)
    var pv = List[Float64](length=big_p, fill=0.0)
    var lo = List[Float64](length=big_p, fill=0.0)
    var hi = List[Float64](length=big_p, fill=0.0)
    var elo = List[Float64](length=big_p, fill=0.0)
    var ehi = List[Float64](length=big_p, fill=0.0)
    var nlp = List[Float64](length=big_p, fill=0.0)
    var ci = List[Float64](length=2 * big_p, fill=0.0)
    var zero = List[Float64](length=big_p, fill=0.0)
    aft_summary(fit, big_p, alpha, se, hr, z, pv, lo, hi, elo, ehi, nlp, ci)  # RUN
    var shape_p = Python.tuple(big_p)
    py_setattr(model, "params_", _f64_out(fit.params, shape_p, am, context))
    py_setattr(model, "standard_errors_", _f64_out(se, shape_p, am, context))
    py_setattr(model, "variance_matrix_", _f64_out(fit.variance, Python.tuple(big_p, big_p), am, context))
    py_setattr(model, "confidence_intervals_", _f64_out(ci, Python.tuple(big_p, 2), am, context))
    var summary = Python.dict()
    var pct = _percent(alpha)
    py_setitem(summary, PythonObject("coef"), _f64_out(fit.params, shape_p, am, context))
    py_setitem(summary, PythonObject("exp(coef)"), _f64_out(hr, shape_p, am, context))
    py_setitem(summary, PythonObject("se(coef)"), _f64_out(se, shape_p, am, context))
    py_setitem(summary, PythonObject("coef lower " + pct), _f64_out(lo, shape_p, am, context))
    py_setitem(summary, PythonObject("coef upper " + pct), _f64_out(hi, shape_p, am, context))
    py_setitem(summary, PythonObject("exp(coef) lower " + pct), _f64_out(elo, shape_p, am, context))
    py_setitem(summary, PythonObject("exp(coef) upper " + pct), _f64_out(ehi, shape_p, am, context))
    py_setitem(summary, PythonObject("cmp to"), _f64_out(zero, shape_p, am, context))
    py_setitem(summary, PythonObject("z"), _f64_out(z, shape_p, am, context))
    py_setitem(summary, PythonObject("p"), _f64_out(pv, shape_p, am, context))
    py_setitem(summary, PythonObject("-log2(p)"), _f64_out(nlp, shape_p, am, context))
    py_setattr(model, "summary", summary)
    # the parameter names, lifelines' (parameter, covariate) pairs; covariates are x0 .. x{p-1}
    var names = Python.list()
    var loc = aft_location_name(kind)
    for j in range(p):  # small-loop(p: covariate names)
        _ = py_call(names.append, Python.tuple(PythonObject(loc), PythonObject("x" + String(j))))
    _ = py_call(names.append, Python.tuple(PythonObject(loc), PythonObject("Intercept")))
    if aft_has_scale(kind):
        _ = py_call(names.append, Python.tuple(PythonObject(aft_ancillary_name(kind)), PythonObject("Intercept")))
    py_setattr(model, "param_names_", py_call(b.tuple, names))
    var ll = fit.loglik
    py_setattr(model, "log_likelihood_", PythonObject(ll))
    py_setattr(model, "AIC_", PythonObject(aft_aic(ll, big_p)))
    py_setattr(model, "BIC_", PythonObject(aft_bic(ll, big_p, n)))
    py_setattr(model, "score_", _f64_out(fit.grad, shape_p, am, context))
    var shape_x = Python.tuple(p)
    if p > 0:
        py_setattr(model, "norm_mean_", _f64_out(fit.mean, shape_x, am, context))
        py_setattr(model, "norm_std_", _f64_out(fit.std, shape_x, am, context))
    else:
        py_setattr(model, "norm_mean_", _f64_out(List[Float64](), shape_x, am, context))
        py_setattr(model, "norm_std_", _f64_out(List[Float64](), shape_x, am, context))
    var nt = len(fit.timeline)
    py_setattr(model, "timeline_", _f64_out(fit.timeline, Python.tuple(nt), am, context))
    py_setattr(model, "iterations_", PythonObject(fit.iterations))
    py_setattr(model, "converged_", PythonObject(fit.converged))
    py_setattr(model, "alpha_", PythonObject(alpha))
    py_setattr(model, "n_samples_", PythonObject(n))
    py_setattr(model, "n_features_in_", PythonObject(p))
    _ = fit^
    return model


def survx_aft_predict(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """<model>.predict_*: args = (model, kind, X, read, value): read AFT_SURVIVAL or AFT_CUMULATIVE_HAZARD with value
    the times (None: the fitted timeline_), AFT_PERCENTILE with value the survival probability p, AFT_EXPECTATION.
    Curves are Arrays of shape (n_times, n_rows), the times sorted ascending; the rest of shape (n_rows,)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = args[0]
    var kind = _kind(args[1], b)
    var who = aft_who(kind)
    var fitted = family_raw_get_or(model, "params_", PythonObject(None))
    if fitted is None:
        raise Error("ValueError: This " + who + " instance is not fitted yet. Call 'fit' first.")
    var params = _vec(fitted, who, "params_", context)
    var big_p = params.n
    var p = aft_coef_count(kind, big_p)  # RUN
    var log_scale = aft_log_scale(kind, params.ptr(), big_p)  # RUN
    var read = Int(py=py_call(b.int, args[3]))
    var xm = _mat(args[2], who, "X", context)
    var m = xm.rows
    survx_check_columns(xm.cols, p, who)  # RUN
    var q = 0.5
    var times = List[Float64]()
    var nt = 0
    aft_check_read(read)  # RUN: an unknown read word ran neither branch below before its refusal
    if read == AFT_PERCENTILE:
        q = Float64(py=py_call(b.float, args[4]))
        aft_check_quantile(q, who)  # RUN
    elif aft_curve_read(read):
        var given = _vec(args[4] if args[4] is not None else family_raw_get(model, "timeline_"), who, "times",
                         context, True)
        times = survx_sorted_times(given.ptr(), given.n, who, "times")  # RUN
        nt = given.n
    var device = survx_device(family_raw_get(model, "device"), "mojolearn." + who, context, b)
    var image = survx_image(device, context, who, b)
    var width = aft_read_width(read, nt)  # RUN
    var out_values = List[Float64](length=max(width * m, 1), fill=0.0)
    var dummy = List[Float64](length=1, fill=0.0)
    # one address per times choice, never a pointer ternary (AGENTS.md part 6 trap)
    var times_address = Int(dummy.unsafe_ptr())
    if nt > 0:
        times_address = Int(times.unsafe_ptr())
    var words = aft_read_words(kind, read, q, m, p, nt, log_scale, xm.address, params.address, big_p, times_address,
                               Int(out_values.unsafe_ptr()))  # RUN
    survx_read_run(image, words)
    _ = words^
    _ = params^
    _ = xm^
    _ = len(times)
    _ = len(dummy)
    mods.released()
    var am = mods.module("array")
    if width * m < 1:
        var shape = Python.tuple(width, m) if width != 1 else Python.tuple(m)
        return _f64_out(survx_read_result(out_values^, width * m), shape, am, context)
    if aft_curve_read(read):
        return _f64_out(out_values, Python.tuple(nt, m), am, context)
    return _f64_out(out_values, Python.tuple(m), am, context)
