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
"""
from std.math import inf, sqrt
from std.memory import bitcast
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr, py_get, py_setitem
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.survival_unpack import _Vec, _vec, _ones, _f64_out, _device, _alpha, _events, _weights
from bindings.survival_cox_door import _Mat, _mat, _text, _option, _percent
from survival.common import F64P, mul, expd, logd, any_not_positive, any_not_binary, normal_quantile
from survival.common import normal_two_sided
from survival.km import km_sorted
from bindings.survx_run_door import survx_device, survx_image, survx_read_run, survx_image_run
from survx.reads import (
    ReadWords, READ_AFT, R_M, R_P, R_NT, R_KIND, R_READ, R_EPS, R_LOGS, R_X, R_PARAMS, R_TIMES, R_DST, R_NPARAMS,
    R_NDST,
)
from survx.aft import (
    AftFit, aft_fit, aft_quantile_eps, aft_param_count, aft_read_back, RUN_AFT_FIT, FW_LEN, FW_OP, FW_KIND, FW_N,
    FW_P, FW_X, FW_T, FW_D, FW_WT, FW_PEN, FW_PREC, FW_RPREC, FW_MAXSTEPS, FW_PARAMS, FW_VAR, FW_GRAD, FW_MEAN, FW_STD,
    FW_TIMELINE, FW_SCALARS, AFT_SCALARS, aft_has_scale, aft_ancillary_sign, AFT_WEIBULL, AFT_EXPONENTIAL,
    AFT_LOGNORMAL, AFT_LOGLOGISTIC, AFT_SURVIVAL, AFT_CUMULATIVE_HAZARD, AFT_PERCENTILE, AFT_EXPECTATION,
)


def _aft_who(kind: Int) -> String:
    if kind == AFT_WEIBULL:
        return "WeibullAFTFitter"
    if kind == AFT_EXPONENTIAL:
        return "ExponentialAFTFitter"
    if kind == AFT_LOGNORMAL:
        return "LogNormalAFTFitter"
    return "LogLogisticAFTFitter"


def _location_name(kind: Int) -> String:
    """lifelines' name of the location parameter group."""
    if kind == AFT_LOGNORMAL:
        return "mu_"
    if kind == AFT_LOGLOGISTIC:
        return "alpha_"
    return "lambda_"


def _ancillary_name(kind: Int) -> String:
    if kind == AFT_LOGNORMAL:
        return "sigma_"
    if kind == AFT_LOGLOGISTIC:
        return "beta_"
    return "rho_"


def _kind(word: PythonObject, b: PythonObject) raises -> Int:
    var kind = Int(py=py_call(b.int, word))
    if kind < AFT_WEIBULL or kind > AFT_LOGLOGISTIC:
        raise Error("RuntimeError: unknown accelerated failure time model " + String(kind))
    return kind


def survx_aft_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """<model>.fit: args = (model, kind, X, durations, event_observed, weights, ancillary, fit_options,
    initial_point)."""
    # UNPACK: every constructor field and argument, once, before any work
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = args[0]
    var kind = _kind(args[1], b)
    var who = _aft_who(kind)
    var device = survx_device(family_raw_get(model, "device"), "mojolearn." + who, context, b)
    var image = survx_image(device, context, who, b)
    var alpha = _alpha(family_raw_get(model, "alpha"), who, b)
    var penalizer = Float64(py=py_call(b.float, family_raw_get(model, "penalizer")))
    if not (penalizer >= 0.0):
        raise Error("ValueError: " + who + ": penalizer must be non-negative")
    var l1 = Float64(py=py_call(b.float, family_raw_get(model, "l1_ratio")))
    if l1 != 0.0:
        raise Error("ValueError: " + who + ": l1_ratio other than 0 is not available for the parametric models; "
                    + "use penalizer (an L2 penalty on the standardized coefficients)")
    if not Bool(py=py_call(b.bool, family_raw_get(model, "fit_intercept"))):
        raise Error("ValueError: " + who + ": fit_intercept=False is not available; the intercept is always fitted")
    if Bool(py=py_call(b.bool, family_raw_get(model, "model_ancillary"))):
        raise Error("ValueError: " + who + ": model_ancillary=True is not available; the scale parameter has an "
                    + "intercept only")
    if args[6] is not None and not (py_type(args[6]) is b.bool and not Bool(py=args[6])):
        raise Error("ValueError: " + who + ": ancillary covariates are not available; leave ancillary False")
    if args[8] is not None:
        raise Error("ValueError: " + who + ": initial_point is not available; the fit starts from the pinned point "
                    + "(the intercept at the weighted mean log duration)")
    var dur = _vec(args[3], who, "durations", context)
    var n = dur.n
    if n < 2:
        raise Error("ValueError: " + who + ": durations must hold at least two subjects")
    if any_not_positive(dur.ptr(), n):
        raise Error("ValueError: " + who + ": durations must be positive (the model is on the log time)")
    var p = 0
    var xm = _Mat(PythonObject(None), 0, n, 0)
    if args[2] is not None:
        xm = _mat(args[2], who, "X", context)
        if xm.rows != n:
            raise Error("ValueError: " + who + ": X has " + String(xm.rows) + " rows for " + String(n) + " durations")
        p = xm.cols
    var ev = _events(args[4], n, who, "event_observed", context)
    if ev.address != 0 and any_not_binary(ev.ptr(), n):
        raise Error("ValueError: " + who + ": event_observed must hold 0 and 1 (or False and True)")
    var wt = _weights(args[5], n, who, "weights", context)
    var precision = 1.0e-7
    var r_precision = 1.0e-9
    var max_steps = 500
    var options = args[7]
    if options is not None:
        if py_type(options) is not b.dict:
            raise Error("TypeError: " + who + ": fit_options must be a dict")
        var keys = py_call(b.list, options)
        for q in range(Int(py=py_call(b.len, keys))):  # small-loop(the caller's fit_options keys)
            var key = _text(keys[q], b)
            if key != "precision" and key != "r_precision" and key != "max_steps":
                raise Error("ValueError: " + who + ": fit_options accepts precision, r_precision and max_steps")
        precision = _option(options, "precision", 1.0e-7, b)
        r_precision = _option(options, "r_precision", 1.0e-9, b)
        max_steps = Int(_option(options, "max_steps", 500.0, b))
        if not (precision > 0.0 and r_precision > 0.0 and max_steps >= 1):
            raise Error("ValueError: " + who + ": fit_options values must be positive")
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
        with GILReleased(Python()):
            try:
                fit = aft_fit(kind, x_ptr, n, p, dur_ptr, ev_ptr, wt_ptr, penalizer, precision, r_precision, max_steps,
                              who)
            except error:
                failure = String(error)
    else:
        var big_p_run = aft_param_count(kind, p)
        var o_params = List[Float64](length=big_p_run, fill=0.0)
        var o_var = List[Float64](length=big_p_run * big_p_run, fill=0.0)
        var o_grad = List[Float64](length=big_p_run, fill=0.0)
        var o_mean = List[Float64](length=max(p, 1), fill=0.0)
        var o_std = List[Float64](length=max(p, 1), fill=1.0)
        var o_timeline = List[Float64](length=max(n, 1), fill=0.0)
        var o_scalars = List[Float64](length=AFT_SCALARS, fill=0.0)
        var words = List[Int](length=FW_LEN, fill=0)
        words[FW_OP] = RUN_AFT_FIT
        words[FW_KIND] = kind
        words[FW_N] = n
        words[FW_P] = p
        words[FW_X] = Int(x_ptr)
        words[FW_T] = Int(dur_ptr)
        words[FW_D] = Int(ev_ptr)
        words[FW_WT] = Int(wt_ptr)
        words[FW_PEN] = Int(bitcast[DType.int64](penalizer))
        words[FW_PREC] = Int(bitcast[DType.int64](precision))
        words[FW_RPREC] = Int(bitcast[DType.int64](r_precision))
        words[FW_MAXSTEPS] = max_steps
        words[FW_PARAMS] = Int(o_params.unsafe_ptr())
        words[FW_VAR] = Int(o_var.unsafe_ptr())
        words[FW_GRAD] = Int(o_grad.unsafe_ptr())
        words[FW_MEAN] = Int(o_mean.unsafe_ptr())
        words[FW_STD] = Int(o_std.unsafe_ptr())
        words[FW_TIMELINE] = Int(o_timeline.unsafe_ptr())
        words[FW_SCALARS] = Int(o_scalars.unsafe_ptr())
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
    var q = normal_quantile(1.0 - alpha / 2.0)
    for j in range(big_p):  # small-loop(P: parameters)
        var c = fit.params[j]
        se[j] = sqrt(fit.variance[j * big_p + j])
        hr[j] = expd(c)
        z[j] = c / se[j]
        pv[j] = normal_two_sided(z[j])
        lo[j] = c - mul(q, se[j])
        hi[j] = c + mul(q, se[j])
        ci[2 * j] = lo[j]
        ci[2 * j + 1] = hi[j]
        elo[j] = expd(lo[j])
        ehi[j] = expd(hi[j])
        nlp[j] = -logd(pv[j]) / logd(2.0) if pv[j] > 0.0 else inf[DType.float64]()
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
    var loc = _location_name(kind)
    for j in range(p):  # small-loop(p: covariate names)
        _ = py_call(names.append, Python.tuple(PythonObject(loc), PythonObject("x" + String(j))))
    _ = py_call(names.append, Python.tuple(PythonObject(loc), PythonObject("Intercept")))
    if aft_has_scale(kind):
        _ = py_call(names.append, Python.tuple(PythonObject(_ancillary_name(kind)), PythonObject("Intercept")))
    py_setattr(model, "param_names_", py_call(b.tuple, names))
    var ll = fit.loglik
    py_setattr(model, "log_likelihood_", PythonObject(ll))
    py_setattr(model, "AIC_", PythonObject(-2.0 * ll + 2.0 * Float64(big_p)))
    py_setattr(model, "BIC_", PythonObject(-2.0 * ll + mul(Float64(big_p), logd(Float64(n)))))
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
    var who = _aft_who(kind)
    var fitted = family_raw_get_or(model, "params_", PythonObject(None))
    if fitted is None:
        raise Error("ValueError: This " + who + " instance is not fitted yet. Call 'fit' first.")
    var params = _vec(fitted, who, "params_", context)
    var big_p = params.n
    var has_scale = aft_has_scale(kind)
    var p = big_p - (2 if has_scale else 1)
    var pp = params.ptr()
    var log_scale = mul(aft_ancillary_sign(kind), pp[big_p - 1]) if has_scale else 0.0
    var read = Int(py=py_call(b.int, args[3]))
    var xm = _mat(args[2], who, "X", context)
    var m = xm.rows
    if xm.cols != p:
        raise Error("ValueError: " + who + ": X has " + String(xm.cols) + " columns; the model was fitted on "
                    + String(p))
    var q = 0.5
    var times = List[Float64]()
    var nt = 0
    if read == AFT_PERCENTILE:
        q = Float64(py=py_call(b.float, args[4]))
        if not (q > 0.0 and q < 1.0):
            raise Error("ValueError: " + who + ": p must be in (0, 1)")
    elif read == AFT_SURVIVAL or read == AFT_CUMULATIVE_HAZARD:
        var given = _vec(args[4] if args[4] is not None else family_raw_get(model, "timeline_"), who, "times",
                         context, True)
        if given.n < 1:
            raise Error("ValueError: " + who + ": times must hold at least one time")
        times = km_sorted(given.ptr(), given.n)
        nt = given.n
    elif read != AFT_EXPECTATION:
        raise Error("RuntimeError: unknown accelerated failure time read " + String(read))
    var device = survx_device(family_raw_get(model, "device"), "mojolearn." + who, context, b)
    var image = survx_image(device, context, who, b)
    var width = nt if (read == AFT_SURVIVAL or read == AFT_CUMULATIVE_HAZARD) else 1
    var out_values = List[Float64](length=max(width * m, 1), fill=0.0)
    var dummy = List[Float64](length=1, fill=0.0)
    # the percentile's eps: one scalar of the call's parameter q, computed once here and handed to both columns as
    # the same word
    var eps = aft_quantile_eps(kind, q) if read == AFT_PERCENTILE else 0.0
    var words = ReadWords(READ_AFT)
    words.set(R_M, m)
    words.set(R_P, p)
    words.set(R_NT, nt)
    words.set(R_KIND, kind)
    words.set(R_READ, read)
    words.set_word(R_EPS, eps)
    words.set_word(R_LOGS, log_scale)
    words.set(R_X, xm.address)
    words.set(R_PARAMS, params.address)
    words.set(R_NPARAMS, big_p)
    # one address per times choice, never a pointer ternary (AGENTS.md part 6 trap)
    if nt > 0:
        words.set(R_TIMES, Int(times.unsafe_ptr()))
    else:
        words.set(R_TIMES, Int(dummy.unsafe_ptr()))
    words.set(R_DST, Int(out_values.unsafe_ptr()))
    words.set(R_NDST, width * m)
    survx_read_run(image, words)
    _ = words^
    _ = params^
    _ = xm^
    _ = len(times)
    _ = len(dummy)
    mods.released()
    var am = mods.module("array")
    if width * m < 1:
        return _f64_out(List[Float64](), Python.tuple(width, m) if width != 1 else Python.tuple(m), am, context)
    if read == AFT_SURVIVAL or read == AFT_CUMULATIVE_HAZARD:
        return _f64_out(out_values, Python.tuple(nt, m), am, context)
    return _f64_out(out_values, Python.tuple(m), am, context)
