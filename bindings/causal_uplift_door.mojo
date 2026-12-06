# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the meta-learners and the uplift curves (lane nf-causal, 2026-12-01), reached from the causal
family's entry (bindings/causal_family_door.mojo `x_causal_c`) for CAUSAL_OP_META_FIT, CAUSAL_OP_META_EFFECT,
CAUSAL_OP_UPLIFT_CURVE and CAUSAL_OP_UPLIFT_SCORE.

UNPACK: the learner's fields and the call's arguments (bindings/causal_unpack.mojo). RUN: causal/meta.mojo and
causal/uplift.mojo on the host cores with the GIL released; the curves and scores, on a device call, one request to
the GPU binding `_mojolearn_x_causal` (causal/device.mojo; lane cov-nf-c-gpu-causal, 2026-12-01). The learners' fits
and effects run on the host cores. PACK: the learner's coefficient words, the effects,
the curves or the scores. No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr
from bindings.family_raw_attr_pack import family_raw_get_or
from bindings.py_attr import py_attr
from bindings.causal_unpack import (
    CVec, vec64, vec64_n, treatment64, mat32, x_ptr, f64_out, f32_out, causal_device, causal_image, causal_run, as_float, as_int,
    as_bool,
    logit_spec, linear_spec,
)
from causal.common import F32P, F64P, ptr32, ptr64, count_treated, any_not_binary, mean_of
from causal.nuisance import LogitSpec, LinearSpec
from causal.meta import (
    META_S, META_T, META_X, meta_fit_stage1, meta_impute, meta_fit_stage2, meta_effect, meta_rows, meta_width,
)
from bindings.causal_members_unpack import CausalHold, logit_member, linear_member, member_on_gpu, causal_work_at
from core.device_work_lock import device_work_take, device_work_give
from causal.uplift import Curve, curve, perfect_uplift, perfect_qini, uplift_auc, qini_auc
from causal.request import Words, DOP_CURVE, DOP_SCORE, DOP_X_IMPUTE, DOP_EFFECT

#: The curve kinds of CAUSAL_OP_UPLIFT_CURVE and the score kinds of CAUSAL_OP_UPLIFT_SCORE.
comptime CURVE_UPLIFT = 0
comptime CURVE_QINI = 1
comptime CURVE_PERFECT_UPLIFT = 2
comptime CURVE_PERFECT_QINI = 3
comptime SCORE_UPLIFT = 0
comptime SCORE_QINI = 1


def _meta_name(kind: Int) -> String:
    if kind == META_S:
        return "SLearner"
    if kind == META_T:
        return "TLearner"
    return "XLearner"


def _pair(models: PythonObject, who: String, name: String, b: PythonObject) raises -> Tuple[LinearSpec, LinearSpec]:
    """econml's `models`: one estimator for both arms, or a tuple or list of two (control first, then treated)."""
    if py_type(models) is b.tuple or py_type(models) is b.list:
        if Int(py=py_call(b.len, models)) != 2:
            raise Error("ValueError: " + who + ": " + name + " must be one estimator or two (control, treated)")
        return (linear_spec(models[0], who, name + "[0]", b), linear_spec(models[1], who, name + "[1]", b))
    var one = linear_spec(models, who, name, b)
    return (one.copy(), one.copy())


def _common_checks(model: PythonObject, who: String, b: PythonObject) raises:
    var cats = py_attr(model, "categories")
    if not (py_type(cats) is b.str and String(cats) == "auto"):
        raise Error("NotImplementedError: " + who + ": categories must be 'auto' (the treatment is 0 or 1)")
    if as_bool(py_attr(model, "allow_missing"), b):
        raise Error("NotImplementedError: " + who + ": allow_missing must be False (X must be finite)")


def _stage1(kind: Int, release: Bool, xp: F32P, d: Int, yp: F64P, tp: F64P, n: Int, spec0: LinearSpec,
           spec1: LinearSpec, logit: LogitSpec, cfp: F32P) raises:
    var failure = String("")
    if release:
        var work = causal_work_at(member_on_gpu(spec0.plan) or member_on_gpu(spec1.plan) or member_on_gpu(logit.plan))
        with GILReleased(Python()):
            var token = device_work_take(work)
            try:
                meta_fit_stage1(kind, xp, d, yp, tp, n, spec0, spec1, logit, cfp)
            except error:
                failure = String(error)
            device_work_give(token)
    else:
        meta_fit_stage1(kind, xp, d, yp, tp, n, spec0, spec1, logit, cfp)
    if failure != "":
        raise Error(failure)


def _stage2(release: Bool, xp: F32P, d: Int, tp: F64P, n: Int, ip: F64P, cate0: LinearSpec, cate1: LinearSpec,
           cfp: F32P) raises:
    var failure = String("")
    if release:
        var work = causal_work_at(member_on_gpu(cate0.plan) or member_on_gpu(cate1.plan))
        with GILReleased(Python()):
            var token = device_work_take(work)
            try:
                meta_fit_stage2(xp, d, tp, n, ip, cate0, cate1, cfp)
            except error:
                failure = String(error)
            device_work_give(token)
    else:
        meta_fit_stage2(xp, d, tp, n, ip, cate0, cate1, cfp)
    if failure != "":
        raise Error(failure)


def causal_meta_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SLearner / TLearner / XLearner.fit(Y, T, X=X, inference): args = (model, kind, Y, T, X, inference)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = args[0]
    var kind = as_int(args[1], b)
    var who = _meta_name(kind)
    var device = causal_device(py_attr(model, "device"), "mojolearn." + who, context, b)
    var image = causal_image(device, context, "mojolearn." + who, b)
    _common_checks(model, who, b)
    var inf = args[5]
    if inf is not None:
        raise Error("NotImplementedError: " + who + ": inference must be None")
    var y = vec64(args[2], who, "Y", context)
    var n = y.n
    var t = treatment64(args[3], n, who, context, "T")
    if args[4] is None:
        raise Error("ValueError: " + who + ": X is required")
    var x = mat32(args[4], who, "X", context)
    if x.rows != n:
        raise Error("ValueError: " + who + ": X has " + String(x.rows) + " rows for " + String(n) + " outcomes")
    var d = x.cols
    var n1 = count_treated(t.ptr(), n)
    if n1 < 2 or n - n1 < 2:
        raise Error("ValueError: " + who + ": each arm needs at least two rows")
    var spec0 = linear_spec(PythonObject(None), who, "model", b)
    var spec1 = spec0.copy()
    var cate0 = spec0.copy()
    var cate1 = spec0.copy()
    var logit = logit_spec(PythonObject(None), who, "propensity_model", b)
    if kind == META_S:
        spec0 = linear_spec(py_attr(model, "overall_model"), who, "overall_model", b)
    else:
        var ms = _pair(py_attr(model, "models"), who, "models", b)
        spec0 = ms[0].copy()
        spec1 = ms[1].copy()
        if kind == META_X:
            var cm = py_attr(model, "cate_models")
            if cm is None:
                cate0 = spec0.copy()
                cate1 = spec1.copy()
            else:
                var cs = _pair(cm, who, "cate_models", b)
                cate0 = cs[0].copy()
                cate1 = cs[1].copy()
            logit = logit_spec(py_attr(model, "propensity_model"), who, "propensity_model", b)
    # the members on the call's column (bindings/causal_members_unpack.mojo): the GPU image's solvers on a device call
    var dev = py_attr(model, "device")
    var hold = CausalHold()
    linear_member(spec0, dev, who, context, b, hold)
    var release = spec0.release
    if kind != META_S:
        linear_member(spec1, dev, who, context, b, hold)
        release = release and spec1.release
    if kind == META_X:
        linear_member(cate0, dev, who, context, b, hold)
        linear_member(cate1, dev, who, context, b, hold)
        logit_member(logit, py_attr(model, "propensity_model"), dev, who, context, b, hold)
        release = release and cate0.release and cate1.release and logit.release
    var xp = x_ptr(x)
    var yp = y.ptr()
    var tp = t.ptr()
    # RUN: the member fits on the call's column; the X-learner's imputed effects on the same column
    var width = meta_width(kind, d)
    var coefs = List[Float32](length=meta_rows(kind) * width, fill=0.0)
    var cfp = ptr32(coefs)
    var failure = String("")
    try:
        _stage1(kind, release, xp, d, yp, tp, n, spec0, spec1, logit, cfp)
        if kind == META_X:
            var imputed = List[Float64](length=n, fill=0.0)
            if image is None:
                with GILReleased(Python()):
                    meta_impute(xp, d, yp, tp, n, cfp, ptr64(imputed))
            else:
                var w = Words(DOP_X_IMPUTE)
                w.put(Int(xp))
                w.put(d)
                w.put(n)
                w.put(Int(cfp))
                w.put(Int(cfp + width))
                w.put(Int(yp))
                w.put(Int(tp))
                w.put(Int(imputed.unsafe_ptr()))
                causal_run(image, w)
            _stage2(release, xp, d, tp, n, ptr64(imputed), cate0, cate1, cfp)
            _ = len(imputed)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = t
        _ = x
        _ = y
        _ = model
        _ = hold
        _ = image
        failure = String(error)
    _ = hold.pins
    _ = x.address
    _ = y.address
    _ = t.address
    if failure != "":
        raise Error(failure)
    # PACK
    mods.released()
    py_setattr(model, "models_coef_",
               f32_out(coefs, Python.tuple(meta_rows(kind), meta_width(kind, d)), mods.module("array"), context))
    py_setattr(model, "n_features_in_", PythonObject(d))
    return model


def causal_meta_effect(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """effect(X) / ate(X) of a fitted learner: args = (model, kind, X, want_mean, T0, T1)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = args[0]
    var kind = as_int(args[1], b)
    var who = _meta_name(kind)
    # scikit-learn's fitted check before any argument is read (lane tfix-c, 2026-12-05): an unfitted model raises
    # NotFittedError (the context's class, through x_causal_c's ERR_NOT_FITTED_CTX); before, reading the missing
    # models_coef_ raised a ValueError. One attribute read per call.
    if family_raw_get_or(model, "models_coef_", PythonObject(None)) is None:
        raise Error("NotFittedError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")
    var device = causal_device(py_attr(model, "device"), "mojolearn." + who, context, b)
    var image = causal_image(device, context, "mojolearn." + who, b)
    if as_float(args[4], b) != 0.0 or as_float(args[5], b) != 1.0:
        raise Error("ValueError: " + who + ": the treatment is binary; T0 must be 0 and T1 must be 1")
    var want_mean = as_bool(args[3], b)
    var c = mat32(py_attr(model, "models_coef_"), who, "models_coef_", context)
    var d = Int(py=py_attr(model, "n_features_in_"))
    if c.rows != meta_rows(kind) or c.cols != meta_width(kind, d):
        raise Error("ValueError: " + who + ": models_coef_ does not hold this learner's coefficients")
    if args[2] is None:
        raise Error("ValueError: " + who + ": X is required")
    var x = mat32(args[2], who, "X", context)
    if x.cols != d:
        raise Error("ValueError: " + who + ": X has " + String(x.cols) + " features, the learner " + String(d))
    var n = x.rows
    var cp = x_ptr(c)
    var xp = x_ptr(x)
    var eff = List[Float64](length=n, fill=0.0)
    var mean = Float64(0.0)
    if image is None:
        try:
            with GILReleased(Python()):
                meta_effect(kind, cp, xp, d, n, ptr64(eff))
                if want_mean:
                    mean = mean_of(ptr64(eff), n)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = mods
            _ = x
            _ = image
            _ = c
            raise released_error^
    else:
        var mw = List[Float64](length=1, fill=0.0)
        var w = Words(DOP_EFFECT)
        w.put(kind)  # META_S / META_T / META_X are the device's EF_S / EF_T / EF_X
        w.put(Int(xp))
        w.put(d)
        w.put(n)
        w.put(Int(cp))
        w.put(1 if want_mean else 0)
        w.put(Int(eff.unsafe_ptr()))
        w.put(Int(mw.unsafe_ptr()))
        causal_run(image, w)
        mean = mw[0]
    _ = c.address
    _ = x.address
    if want_mean:
        return PythonObject(mean)
    mods.released()
    return f64_out(eff, Python.tuple(n), mods.module("array"), context)


def _binary_y(y: CVec, who: String) raises:
    if any_not_binary(y.ptr(), y.n):
        raise Error("ValueError: " + who + ": y_true must be binary (0 or 1)")


def causal_uplift_curve(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """uplift_curve / qini_curve / perfect_uplift_curve / perfect_qini_curve: args = (kind, y_true, uplift or None,
    treatment, negative_effect, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var kind = as_int(args[0], b)
    var who = String("uplift_curve")
    if kind == CURVE_QINI:
        who = "qini_curve"
    elif kind == CURVE_PERFECT_UPLIFT:
        who = "perfect_uplift_curve"
    elif kind == CURVE_PERFECT_QINI:
        who = "perfect_qini_curve"
    var device = causal_device(args[5], "mojolearn." + who, context, b)
    var image = causal_image(device, context, "mojolearn." + who, b)
    var y = vec64(args[1], who, "y_true", context)
    var n = y.n
    var t = treatment64(args[3], n, who, context)
    var u = CVec(PythonObject(None), 0, 0)
    if kind == CURVE_UPLIFT or kind == CURVE_QINI:
        u = vec64_n(args[2], n, who, "uplift", context)
    else:
        _binary_y(y, who)
    var negative = as_bool(args[4], b)
    var yp = y.ptr()
    var tp = t.ptr()
    var up = u.ptr()
    var c = Curve(List[Float64](), List[Float64]())
    if image is None:
        try:
            with GILReleased(Python()):
                if kind == CURVE_UPLIFT:
                    c = curve(yp, up, tp, n, False)
                elif kind == CURVE_QINI:
                    c = curve(yp, up, tp, n, True)
                elif kind == CURVE_PERFECT_UPLIFT:
                    c = perfect_uplift(yp, tp, n)
                else:
                    c = perfect_qini(yp, tp, n, negative)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = mods
            _ = t
            _ = u
            _ = y
            _ = image
            raise released_error^
    else:
        var xs = List[Float64](length=n + 3, fill=0.0)
        var ys = List[Float64](length=n + 3, fill=0.0)
        var count = List[Int64](length=1, fill=Int64(0))
        var w = Words(DOP_CURVE)
        w.put(kind)
        w.put(Int(yp))
        w.put(Int(up) if (kind == CURVE_UPLIFT or kind == CURVE_QINI) else 0)
        w.put(Int(tp))
        w.put(n)
        w.put(1 if negative else 0)
        w.put(Int(xs.unsafe_ptr()))
        w.put(Int(ys.unsafe_ptr()))
        w.put(Int(count.unsafe_ptr()))
        causal_run(image, w)
        var m = Int(count[0])
        xs.resize(m, 0.0)
        ys.resize(m, 0.0)
        c = Curve(xs^, ys^)
        _ = len(count)
    _ = y.address
    _ = t.address
    _ = u.address
    mods.released()
    var am = mods.module("array")
    var m = len(c.x)
    return Python.tuple(f64_out(c.x, Python.tuple(m), am, context), f64_out(c.y, Python.tuple(m), am, context))


def causal_uplift_score(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """uplift_auc_score / qini_auc_score: args = (kind, y_true, uplift, treatment, negative_effect, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var kind = as_int(args[0], b)
    var who = String("uplift_auc_score") if kind == SCORE_UPLIFT else String("qini_auc_score")
    var device = causal_device(args[5], "mojolearn." + who, context, b)
    var image = causal_image(device, context, "mojolearn." + who, b)
    var y = vec64(args[1], who, "y_true", context)
    var n = y.n
    _binary_y(y, who)
    var u = vec64_n(args[2], n, who, "uplift", context)
    var t = treatment64(args[3], n, who, context)
    var negative = as_bool(args[4], b)
    var yp = y.ptr()
    var up = u.ptr()
    var tp = t.ptr()
    var score = Float64(0.0)
    if image is None:
        try:
            with GILReleased(Python()):
                if kind == SCORE_UPLIFT:
                    score = uplift_auc(yp, up, tp, n)
                else:
                    score = qini_auc(yp, up, tp, n, negative)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = t
            _ = u
            _ = y
            _ = image
            raise released_error^
    else:
        var out = List[Float64](length=1, fill=0.0)
        var w = Words(DOP_SCORE)
        w.put(0 if kind == SCORE_UPLIFT else 1)
        w.put(Int(yp))
        w.put(Int(up))
        w.put(Int(tp))
        w.put(n)
        w.put(1 if negative else 0)
        w.put(Int(out.unsafe_ptr()))
        causal_run(image, w)
        score = out[0]
        _ = len(out)
    _ = y.address
    _ = u.address
    _ = t.address
    return PythonObject(score)
