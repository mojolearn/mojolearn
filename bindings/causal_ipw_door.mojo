# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the propensity model, trimming, the overlap diagnostics, inverse probability weighting and the
interval helper (lane nf-causal, 2026-12-01), reached from the causal family's entry
(bindings/causal_family_door.mojo `x_causal_c`).

UNPACK: the model's fields and the call's arguments (bindings/causal_unpack.mojo). RUN: causal/propensity.mojo and
causal/ipw.mojo on the host cores with the GIL released, or (the admitted device the GPU) one device request to the
GPU binding `_mojolearn_x_causal` (causal/device.mojo; lane cov-nf-c-gpu-causal, 2026-12-01). The propensity
model's FIT is the linear family's LogisticRegression MEMBER admitted on the call's device
(bindings/causal_members_unpack.mojo, causal/nuisance.mojo): the GPU image's solver on a device call; its scores, the
clip, the trimming and the weighting then run on the same column. PACK: the fitted attributes on the model or the result
object the public function passed in. No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr
from bindings.family_raw_attr_pack import family_raw_get_or
from bindings.py_attr import py_attr
from bindings.admitted_input_unpack import AdmittedX
from bindings.causal_unpack import (
    CVec, vec64, vec64_n, treatment64, mat32, x_ptr, f64_out, f32_out, u8_out, causal_device, causal_image, causal_run, as_float, as_bool,
    float_pair, clip_pair, logit_spec, alpha_level, class_name, is_mojolearn,
)
from causal.common import F64P, F32P, U8P, ptr32, ptr64, inference, Inference, copy64, any_outside_open_unit
from causal.nuisance import LogitSpec
from causal.propensity import (
    PropensityFit, propensity_fit, propensity_predict, crump_alpha, trim_mask, overlap, Overlap, clip_into,
    TRIM_NONE, TRIM_BOUNDS, TRIM_CRUMP,
)
from causal.ipw import ipw, IpwResult, EST_ATE, EST_ATT, W_HORVITZ_THOMPSON, W_HAJEK, W_STABILIZED
from causal.request import Words, DOP_PREDICT, DOP_TRIM, DOP_OVERLAP, DOP_IPW
from bindings.causal_members_unpack import CausalHold, logit_member, member_on_gpu, causal_work_at
from core.device_work_lock import device_work_take, device_work_give
from causal.bodies import IS_M, IS_M1, IS_MU1, IS_MU0, IS_TAU, IS_SE, IS_COUNT
from std.memory import bitcast


def _not_implemented(text: String) -> Error:
    return Error("NotImplementedError: " + text)


def fit_propensity(xp: F32P, tp: F64P, n: Int, d: Int, spec: LogitSpec) raises -> PropensityFit:
    """RUN of the propensity model's member fit on its route (the call's column), with the GIL released when the
    member allows it (MEMBER_GIL_FREE / MEMBER_GIL_DOOR), else held."""
    var fit = PropensityFit(List[Float32](), 0)
    var failure = String("")
    if spec.release:
        var work = causal_work_at(member_on_gpu(spec.plan))
        with GILReleased(Python()):
            var token = device_work_take(work)
            try:
                fit = propensity_fit(xp, tp, n, d, spec)
            except error:
                failure = String(error)
            device_work_give(token)
    else:
        fit = propensity_fit(xp, tp, n, d, spec)
    if failure != "":
        raise Error(failure)
    return fit^


def _estimand(value: PythonObject, who: String, b: PythonObject) raises -> Int:
    if py_type(value) is b.str:
        var text = String(value)
        if text == "ate":
            return EST_ATE
        if text == "att":
            return EST_ATT
    raise Error("ValueError: " + who + ": estimand must be 'ate' or 'att'")


def _weighting(value: PythonObject, who: String, b: PythonObject) raises -> Int:
    if py_type(value) is b.str:
        var text = String(value)
        if text == "horvitz_thompson":
            return W_HORVITZ_THOMPSON
        if text == "hajek":
            return W_HAJEK
        if text == "stabilized":
            return W_STABILIZED
    raise Error("ValueError: " + who + ": weighting must be 'horvitz_thompson', 'hajek' or 'stabilized'")


@fieldwise_init
struct TrimRule(Copyable, Movable):
    """The trimming rule: TRIM_NONE, TRIM_BOUNDS with (lower, upper), or TRIM_CRUMP."""
    var kind: Int
    var lower: Float64
    var upper: Float64


def trim_rule(value: PythonObject, who: String, b: PythonObject) raises -> TrimRule:
    """None, 'crump', or a (lower, upper) pair with 0 <= lower <= upper <= 1."""
    if value is None:
        return TrimRule(TRIM_NONE, 0.0, 1.0)
    if py_type(value) is b.str:
        if String(value) == "crump":
            return TrimRule(TRIM_CRUMP, 0.0, 1.0)
        raise Error("ValueError: " + who + ": trim must be None, 'crump' or a (lower, upper) pair")
    var lh = float_pair(value, who, "trim", b)
    if not (lh[0] >= 0.0 and lh[0] <= lh[1] and lh[1] <= 1.0):
        raise Error("ValueError: " + who + ": trim bounds must satisfy 0 <= lower <= upper <= 1")
    return TrimRule(TRIM_BOUNDS, lh[0], lh[1])


def _open_unit(p: F64P, n: Int, who: String) raises:
    """A propensity read by the Crump rule or the overlap diagnostics must lie strictly inside (0, 1)."""
    if any_outside_open_unit(p, n):
        raise Error("ValueError: " + who + ": propensity scores must lie strictly between 0 and 1")


def apply_trim(rule: TrimRule, p: F64P, n: Int, mut mask: List[UInt8]) -> Tuple[Int, Float64, Float64]:
    """RUN of a trimming rule over n clipped propensities: (kept count, lower, upper); mask holds n words."""
    var lower = rule.lower
    var upper = rule.upper
    if rule.kind == TRIM_CRUMP:
        var a = crump_alpha(p, n)
        lower = a
        upper = 1.0 - a
    var kept = trim_mask(p, n, lower, upper, U8P(unsafe_from_address=Int(mask.unsafe_ptr())))
    return (kept, lower, upper)


# ------------------------------------------------------------------ the propensity model


def _default_propensity_model(spec: PythonObject, b: PythonObject) raises -> PythonObject:
    """compute_propensity_score's model when p_model is None: spec = (the model class, clip_bounds, device). The
    instance is made by `object.__new__` and its constructor's own defaults (read from its signature metadata), then
    clip_bounds and device, as ``LogisticRegressionPropensityModel(clip_bounds=clip_bounds, device=device)``; no
    Python constructor runs (lane no-python-runtime, 2026-12-02: was made in Python before the call)."""
    var cls = spec[0]
    # The class's own constructor: the connection pass wraps it in the compiled device check
    # (bindings/mojolearn/_mode.py `install_own_device_check`, lane tfix-a), whose `__wrapped__` is the body whose
    # parameters and defaults are read here.
    var public_init = py_attr(cls, "__init__")
    var init = py_call(b.getattr, public_init, PythonObject("__wrapped__"), public_init)
    var code = py_attr(init, "__code__")
    var names = py_attr(code, "co_varnames")
    var argcount = Int(py=py_attr(code, "co_argcount"))
    var defaults = py_attr(init, "__defaults__")
    var first = argcount - len(defaults)
    var model = py_call(b.object.__new__, cls)
    for i in range(first, argcount):  # small-loop(the constructor's parameters)
        py_setattr(model, String(py=names[i]), defaults[i - first])
    py_setattr(model, "clip_bounds", spec[1])
    py_setattr(model, "device", spec[2])
    return model


def causal_propensity_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """LogisticRegressionPropensityModel.fit / fit_predict: args = (model, X, treatment, X_pred or None, want,
    calibrate_p). compute_propensity_score adds a seventh, (the model class, clip_bounds, device): a None model is
    then made here and the call returns (p, model)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("LogisticRegressionPropensityModel")
    var model = args[0]
    var pair = len(args) == 7
    if pair and model is None:
        model = _default_propensity_model(args[6], b)
    if class_name(model) != "LogisticRegressionPropensityModel" or not is_mojolearn(model):
        raise Error("TypeError: compute_propensity_score: p_model must be None or a mojolearn "
                    + "LogisticRegressionPropensityModel (got " + class_name(model) + ")")
    if as_bool(args[5], b):
        raise _not_implemented("compute_propensity_score: calibrate_p=True (an isotonic calibration of the "
                                       + "scores) is not available; pass calibrate_p=False")
    var device = causal_device(py_attr(model, "device"), "mojolearn." + who, context, b)
    var image = causal_image(device, context, "mojolearn." + who, b)
    var x = mat32(args[1], who, "X", context)
    var n = x.rows
    var d = x.cols
    var t = treatment64(args[2], n, who, context, "y")
    var spec = logit_spec(model, who, "model", b)
    var hold = CausalHold()
    logit_member(spec, model, py_attr(model, "device"), who, context, b, hold)
    var clip = clip_pair(py_attr(model, "clip_bounds"), who, b)
    var want = as_bool(args[4], b)
    var has_pred = args[3] is not None
    var xq = x.copy()
    if has_pred:
        xq = mat32(args[3], who, "X_pred", context)
        if xq.cols != d:
            raise Error("ValueError: " + who + ": X_pred has " + String(xq.cols) + " features, X has " + String(d))
    var m = xq.rows
    var xp = x_ptr(x)
    var xqp = x_ptr(xq)
    var tp = t.ptr()
    # RUN: the member's fit on the call's column, then the scores on the same column
    var p = List[Float64](length=m if want else 0, fill=0.0)
    var failure = String("")
    var fit = PropensityFit(List[Float32](), 0)
    try:
        fit = fit_propensity(xp, tp, n, d, spec)
        if want:
            if image is None:
                with GILReleased(Python()):
                    propensity_predict(xqp, ptr32(fit.coef), m, d, spec.intercept, clip[0], clip[1], ptr64(p))
            else:
                var w = Words(DOP_PREDICT)
                w.put(Int(xqp))
                w.put(Int(fit.coef.unsafe_ptr()))
                w.put(m)
                w.put(d)
                w.put(1 if spec.intercept else 0)
                w.put_word(clip[0])
                w.put_word(clip[1])
                w.put(Int(p.unsafe_ptr()))
                causal_run(image, w)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = t
        _ = x
        _ = model
        _ = hold
        _ = image
        failure = String(error)
    _ = hold.pins
    _ = x.address
    _ = xq.address
    _ = t.address
    if failure != "":
        raise Error(failure)
    # PACK
    mods.released()
    var array_module = mods.module("array")
    var coef = List[Float32](length=d, fill=0.0)
    for j in range(d):  # small-loop(the d coefficients copied out of the d + 1 words)
        coef[j] = fit.coef[j]
    py_setattr(model, "coef_", f32_out(coef, Python.tuple(d), array_module, context))
    py_setattr(model, "intercept_", PythonObject(Float64(fit.coef[d])))
    py_setattr(model, "n_iter_", PythonObject(fit.iterations))
    py_setattr(model, "n_features_in_", PythonObject(d))
    if pair:
        return Python.tuple(f64_out(p, Python.tuple(m), array_module, context), model)
    if want:
        return f64_out(p, Python.tuple(m), array_module, context)
    return model


def causal_propensity_predict(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """LogisticRegressionPropensityModel.predict: args = (model, X)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("LogisticRegressionPropensityModel")
    var model = args[0]
    # scikit-learn's fitted check before any argument is read (lane tfix-c, 2026-12-05): an unfitted model raises
    # NotFittedError (the context's class, through x_causal_c's ERR_NOT_FITTED_CTX); before, reading the missing
    # coef_ raised a ValueError. One attribute read per call.
    if family_raw_get_or(model, "coef_", PythonObject(None)) is None:
        raise Error("NotFittedError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")
    var device = causal_device(py_attr(model, "device"), "mojolearn." + who, context, b)
    var image = causal_image(device, context, "mojolearn." + who, b)
    var coef64 = vec64(py_attr(model, "coef_"), who, "coef_", context)
    var d = coef64.n
    var x = mat32(args[1], who, "X", context)
    if x.cols != d:
        raise Error("ValueError: " + who + ": X has " + String(x.cols) + " features, the model " + String(d))
    var intercept = as_bool(py_attr(model, "fit_intercept"), b)
    var clip = clip_pair(py_attr(model, "clip_bounds"), who, b)
    var coef = List[Float32](length=d + 1, fill=0.0)
    var cp = coef64.ptr()
    for j in range(d):  # small-loop(the stored float32 coefficients, exact through float64)
        coef[j] = Float32(cp[j])
    coef[d] = Float32(as_float(py_attr(model, "intercept_"), b))
    var n = x.rows
    var xp = x_ptr(x)
    var p = List[Float64](length=n, fill=0.0)
    if image is None:
        try:
            with GILReleased(Python()):
                propensity_predict(xp, ptr32(coef), n, d, intercept, clip[0], clip[1], ptr64(p))
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = mods
            _ = coef64
            _ = x
            _ = image
            raise released_error^
    else:
        var w = Words(DOP_PREDICT)
        w.put(Int(xp))
        w.put(Int(coef.unsafe_ptr()))
        w.put(n)
        w.put(d)
        w.put(1 if intercept else 0)
        w.put_word(clip[0])
        w.put_word(clip[1])
        w.put(Int(p.unsafe_ptr()))
        causal_run(image, w)
    _ = len(coef)
    _ = x.address
    _ = coef64.address
    mods.released()
    return f64_out(p, Python.tuple(n), mods.module("array"), context)


# ------------------------------------------------------------------ trimming and overlap


def causal_trim(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """trim_propensity(propensity, method, bounds): args = (propensity, method, bounds, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("trim_propensity")
    var device = causal_device(args[3], "mojolearn." + who, context, b)
    var image = causal_image(device, context, "mojolearn." + who, b)
    var p = vec64(args[0], who, "propensity", context)
    var n = p.n
    var rule = TrimRule(TRIM_CRUMP, 0.0, 1.0)
    var method = args[1]
    if py_type(method) is not b.str or (String(method) != "crump" and String(method) != "bounds"):
        raise Error("ValueError: trim_propensity: method must be 'crump' or 'bounds'")
    if String(method) == "bounds":
        rule = trim_rule(args[2], who, b)
    else:
        _open_unit(p.ptr(), n, who)
    var pp = p.ptr()
    var mask = List[UInt8](length=n, fill=0)
    var got: Tuple[Int, Float64, Float64] = (0, 0.0, 0.0)
    if image is None:
        try:
            with GILReleased(Python()):
                got = apply_trim(rule, pp, n, mask)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = mods
            _ = rule
            _ = p
            _ = image
            raise released_error^
    else:
        var sc = List[Int64](length=3, fill=Int64(0))  # kept, lower word, upper word
        var w = Words(DOP_TRIM)
        w.put(Int(pp))
        w.put(n)
        w.put(rule.kind)
        w.put_word(rule.lower)
        w.put_word(rule.upper)
        w.put(Int(mask.unsafe_ptr()))
        w.put(Int(sc.unsafe_ptr()))
        causal_run(image, w)
        got = (Int(sc[0]), bitcast[DType.float64](sc[1]), bitcast[DType.float64](sc[2]))
    _ = p.address
    mods.released()
    var out_mask = u8_out(mask, Python.tuple(n), mods.module("array"), context)
    return Python.tuple(out_mask, Python.tuple(PythonObject(got[1]), PythonObject(got[2])))


def causal_overlap(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """overlap_diagnostics(X, treatment, propensity): args = (result, X or None, treatment, propensity, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("overlap_diagnostics")
    var device = causal_device(args[4], "mojolearn." + who, context, b)
    var image = causal_image(device, context, "mojolearn." + who, b)
    var result = args[0]
    var p = vec64(args[3], who, "propensity", context)
    var n = p.n
    var t = treatment64(args[2], n, who, context)
    _open_unit(p.ptr(), n, who)
    var has_x = args[1] is not None
    var d = 0
    var x = AdmittedX(PythonObject(None), PythonObject(None), 0, 0, 0, 0, False)
    if has_x:
        x = mat32(args[1], who, "X", context)
        if x.rows != n:
            raise Error("ValueError: " + who + ": X has " + String(x.rows) + " rows for " + String(n)
                        + " propensity scores")
        d = x.cols
    var xp = x_ptr(x)
    var tp = t.ptr()
    var pp = p.ptr()
    var o = Overlap(d)
    if image is None:
        try:
            with GILReleased(Python()):
                o = overlap(xp, d, tp, pp, n)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = result
            _ = mods
            _ = p
            _ = t
            _ = x
            _ = image
            raise released_error^
    else:
        var res = List[Float64](length=11 + 2 * d, fill=0.0)  # causal/device.mojo OV_* layout
        var w = Words(DOP_OVERLAP)
        w.put(Int(xp) if has_x else 0)
        w.put(d)
        w.put(Int(tp))
        w.put(Int(pp))
        w.put(n)
        w.put(Int(res.unsafe_ptr()))
        causal_run(image, w)
        for a in range(2):  # small-loop(the two arms: PACK copies of finished device words)
            o.p_min[a] = res[a]
            o.p_max[a] = res[2 + a]
            o.p_mean[a] = res[4 + a]
            o.support[a] = res[6 + a]
            o.ess[a] = res[8 + a]
        o.outside = Int(bitcast[DType.int64](res[10]))
        for j in range(d):  # small-loop(the covariates' finished device words)
            o.smd[j] = res[11 + j]
            o.smd_weighted[j] = res[11 + d + j]
        _ = len(res)
    _ = x.address
    _ = t.address
    _ = p.address
    mods.released()
    var am = mods.module("array")
    py_setattr(result, "propensity_min", f64_out(o.p_min, Python.tuple(2), am, context))
    py_setattr(result, "propensity_max", f64_out(o.p_max, Python.tuple(2), am, context))
    py_setattr(result, "propensity_mean", f64_out(o.p_mean, Python.tuple(2), am, context))
    py_setattr(result, "common_support", f64_out(o.support, Python.tuple(2), am, context))
    py_setattr(result, "n_outside_support", PythonObject(o.outside))
    py_setattr(result, "effective_sample_size", f64_out(o.ess, Python.tuple(2), am, context))
    if has_x:
        py_setattr(result, "smd_unweighted", f64_out(o.smd, Python.tuple(d), am, context))
        py_setattr(result, "smd_weighted", f64_out(o.smd_weighted, Python.tuple(d), am, context))
    else:
        py_setattr(result, "smd_unweighted", PythonObject(None))
        py_setattr(result, "smd_weighted", PythonObject(None))
    # The result is complete: `digest_` (bindings/mojolearn/causal.py, the shared `_mode.CheckMixin`) reads this flag as
    # "fitted", since the result's names (causalml's) carry no trailing "_" (lane cov-nf-c, 2026-12-01). Once per call.
    py_setattr(result, "_mojolearn_fitted", PythonObject(True))
    return result


# ------------------------------------------------------------------ inverse probability weighting


def causal_ipw_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """IPWEstimator.fit(X, treatment, y, p): args = (model, X or None, treatment, y, p or None, as_ate). With as_ate
    (IPWEstimator.estimate_ate) the call returns (effect, lower, upper) instead of the model (lane no-python-runtime,
    2026-12-02: was read off the fitted fields in Python)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("IPWEstimator")
    var model = args[0]
    var as_ate = len(args) > 5 and as_bool(args[5], b)
    var device = causal_device(py_attr(model, "device"), "mojolearn." + who, context, b)
    var image = causal_image(device, context, "mojolearn." + who, b)
    var y = vec64(args[3], who, "y", context)
    var n = y.n
    var t = treatment64(args[2], n, who, context)
    var estimand = _estimand(py_attr(model, "estimand"), who, b)
    var weighting = _weighting(py_attr(model, "weighting"), who, b)
    var alpha = alpha_level(py_attr(model, "alpha"), who, b)
    var clip = clip_pair(py_attr(model, "clip_bounds"), who, b)
    var rule = trim_rule(py_attr(model, "trim"), who, b)
    var given_p = args[4] is not None
    var spec = logit_spec(py_attr(model, "propensity_model"), who, "propensity_model", b)
    var hold = CausalHold()
    var x = AdmittedX(PythonObject(None), PythonObject(None), 0, 0, 0, 0, False)
    var d = 0
    var pin = CVec(PythonObject(None), 0, 0)
    if given_p:
        pin = vec64_n(args[4], n, who, "p", context)
    else:
        if args[1] is None:
            raise Error("ValueError: " + who + ": X is required when p is not given")
        x = mat32(args[1], who, "X", context)
        if x.rows != n:
            raise Error("ValueError: " + who + ": X has " + String(x.rows) + " rows for " + String(n) + " outcomes")
        d = x.cols
        logit_member(spec, py_attr(model, "propensity_model"), py_attr(model, "device"), who, context, b, hold)
    var xp = x_ptr(x)
    var tp = t.ptr()
    var yp = y.ptr()
    var pinp = pin.ptr()
    # RUN
    var e = List[Float64](length=n, fill=0.0)
    var mask = List[UInt8](length=n, fill=1)
    var iterations = 0
    var bounds: Tuple[Int, Float64, Float64] = (n, 0.0, 1.0)
    var res = IpwResult(inference(0.0, 0.0, 0.05), List[Float64](), 0.0, 0.0, 0, 0)
    var failure = String("")
    var fit = PropensityFit(List[Float32](), 0)
    if not given_p:
        # the propensity model's member fit on the call's column (its route: the GPU image's solver on a device call)
        try:
            fit = fit_propensity(xp, tp, n, d, spec)
            iterations = fit.iterations
        except error:
            failure = String(error)
    if failure == "" and image is None:
        try:
            with GILReleased(Python()):
                try:
                    if given_p:
                        copy64(pinp, n, ptr64(e))
                    else:
                        propensity_predict(xp, ptr32(fit.coef), n, d, spec.intercept, clip[0], clip[1], ptr64(e))
                    clip_into(ptr64(e), n, clip[0], clip[1])
                    if rule.kind != TRIM_NONE:
                        bounds = apply_trim(rule, ptr64(e), n, mask)
                    res = ipw(yp, tp, ptr64(e), U8P(unsafe_from_address=Int(mask.unsafe_ptr())), rule.kind != TRIM_NONE,
                              n, estimand, weighting, alpha)
                except error:
                    failure = String(error)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = mods
            _ = rule
            _ = t
            _ = x
            _ = y
            _ = model
            _ = hold
            _ = image
            _ = pin
            raise released_error^
    elif failure == "":
        var st = List[Float64](length=IS_COUNT, fill=0.0)
        var trim_sc = List[Int64](length=3, fill=Int64(0))
        var weights = List[Float64](length=n, fill=0.0)
        var w = Words(DOP_IPW)
        w.put(Int(yp))
        w.put(Int(tp))
        w.put(n)
        w.put(1 if given_p else 0)
        w.put(Int(pinp) if given_p else 0)
        w.put(Int(xp) if not given_p else 0)
        w.put(Int(fit.coef.unsafe_ptr()) if not given_p else 0)
        w.put(d)
        w.put(1 if spec.intercept else 0)
        w.put_word(clip[0])
        w.put_word(clip[1])
        w.put(rule.kind)
        w.put_word(rule.lower)
        w.put_word(rule.upper)
        w.put(1 if estimand == EST_ATT else 0)
        w.put(weighting)
        w.put(Int(e.unsafe_ptr()))
        w.put(Int(weights.unsafe_ptr()))
        w.put(Int(mask.unsafe_ptr()))
        w.put(Int(st.unsafe_ptr()))
        w.put(Int(trim_sc.unsafe_ptr()))
        causal_run(image, w)
        if rule.kind != TRIM_NONE:
            bounds = (Int(trim_sc[0]), bitcast[DType.float64](trim_sc[1]), bitcast[DType.float64](trim_sc[2]))
        # PACK formatting of the finished device words: the normal interval and p-value of (estimate, error)
        res = IpwResult(inference(st[IS_TAU], st[IS_SE], alpha), weights^, st[IS_MU1], st[IS_MU0], Int(st[IS_M]),
                        Int(st[IS_M1]))
        _ = len(st)
        _ = len(trim_sc)
    _ = len(fit.coef)
    _ = hold.pins
    _ = x.address
    _ = t.address
    _ = y.address
    _ = pin.address
    if failure != "":
        raise Error(failure)
    if res.kept_treated == 0 or res.kept_treated == res.kept:
        raise Error("ValueError: " + who + ": the trimming rule kept no " + ("treated" if res.kept_treated == 0
                    else "control") + " row")
    # PACK
    mods.released()
    var am = mods.module("array")
    py_setattr(model, "effect_", PythonObject(res.effect.estimate))
    py_setattr(model, "stderr_", PythonObject(res.effect.stderr))
    py_setattr(model, "conf_int_", Python.tuple(PythonObject(res.effect.lower), PythonObject(res.effect.upper)))
    py_setattr(model, "pvalue_", PythonObject(res.effect.pvalue))
    py_setattr(model, "mu1_", PythonObject(res.mu1))
    py_setattr(model, "mu0_", PythonObject(res.mu0))
    py_setattr(model, "propensity_", f64_out(e, Python.tuple(n), am, context))
    py_setattr(model, "weights_", f64_out(res.weights, Python.tuple(n), am, context))
    py_setattr(model, "kept_", u8_out(mask, Python.tuple(n), am, context))
    py_setattr(model, "n_kept_", PythonObject(res.kept))
    py_setattr(model, "trim_bounds_", Python.tuple(PythonObject(bounds[1]), PythonObject(bounds[2])))
    py_setattr(model, "n_iter_", PythonObject(iterations))
    if as_ate:
        return Python.tuple(PythonObject(res.effect.estimate), PythonObject(res.effect.lower),
                            PythonObject(res.effect.upper))
    return model


def causal_interval(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The normal interval of an estimate: args = (estimate, stderr, alpha) -> (lower, upper)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var alpha = alpha_level(args[2], "interval", b)
    var r = inference(as_float(args[0], b), as_float(args[1], b), alpha)
    return Python.tuple(PythonObject(r.lower), PythonObject(r.upper))
