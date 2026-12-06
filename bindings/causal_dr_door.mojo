# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the doubly robust learner (lane nf-causal, 2026-12-01), reached from the causal family's entry
(bindings/causal_family_door.mojo `x_causal_c`) for CAUSAL_OP_DR_FIT and CAUSAL_OP_DR_EFFECT.

UNPACK: the learner's fields and the call's arguments (bindings/causal_unpack.mojo) and its three members on the
call's device (bindings/causal_members_unpack.mojo). RUN: causal/folds.mojo, the members' fits on the call's column
(the GPU image's solvers on a device call), then the estimate on the host cores (causal/dr.mojo) or on the device
(one request to `_mojolearn_x_causal`, causal/device_dr.mojo; lane cov-nf-c-gpu-causal, 2026-12-01), then the final
model's member fit. PACK: the fitted attributes on the learner. No module
state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_type, py_setattr
from bindings.py_attr import py_attr
from bindings.admitted_input_unpack import AdmittedX
from bindings.causal_unpack import (
    CVec, vec64, vec64_n, treatment64, mat32, x_ptr, f64_out, f32_out, i64_out, causal_device, causal_image,
    causal_run, as_float, as_int,
    logit_spec, linear_spec, as_bool,
)
from causal.common import F32P, F64P, ptr32, ptr64, hstack_f32, count_treated, mean_of, to_i64
from causal.folds import crossfit_folds
from causal.dr import DrResult, dr_nuisance_fits, dr_post, dr_finish, effect_rows
from causal.nuisance import LogitSpec, LinearSpec, REG_OLS
from causal.bodies import DRS_COUNT
from causal.request import Words, DOP_DR, DOP_EFFECT
from bindings.causal_members_unpack import CausalHold, logit_member, linear_member, member_on_gpu, causal_work_at
from core.device_work_lock import device_work_take, device_work_give
from std.memory import bitcast


def _seed(value: PythonObject, who: String, b: PythonObject) raises -> UInt64:
    """random_state: None is 0 (an `identical` fit needs one stream); an integer >= 0 otherwise."""
    if value is None:
        return UInt64(0)
    var s = as_int(value, b)
    if s < 0:
        raise Error("ValueError: " + who + ": random_state must be None or a non-negative integer")
    return UInt64(s)


def _empty_x() -> AdmittedX:
    return AdmittedX(PythonObject(None), PythonObject(None), 0, 0, 0, 0, False)


def _fits(release: Bool, xn: F32P, d: Int, yp: F64P, tp: F64P, n: Int, k: Int, seed: UInt64, logit: LogitSpec,
          reg: LinearSpec, mut folds: List[Int]) raises -> List[Float32]:
    """THE FOLDS and the 3 k member fits, the GIL released when every member allows it."""
    var coefs = List[Float32]()
    var failure = String("")
    if release:
        var work = causal_work_at(member_on_gpu(logit.plan) or member_on_gpu(reg.plan))
        with GILReleased(Python()):
            var token = device_work_take(work)
            try:
                folds = crossfit_folds(tp, n, k, seed)
                coefs = dr_nuisance_fits(xn, d, yp, tp, n, folds, k, logit, reg)
            except error:
                failure = String(error)
            device_work_give(token)
    else:
        folds = crossfit_folds(tp, n, k, seed)
        coefs = dr_nuisance_fits(xn, d, yp, tp, n, folds, k, logit, reg)
    if failure != "":
        raise Error(failure)
    return coefs^


def _finish(release: Bool, mut r: DrResult, n: Int, xf: F32P, df: Int, final: LinearSpec) raises:
    var failure = String("")
    if release:
        var work = causal_work_at(member_on_gpu(final.plan))
        with GILReleased(Python()):
            var token = device_work_take(work)
            try:
                dr_finish(r, n, 0.05, xf, df, final)
            except error:
                failure = String(error)
            device_work_give(token)
    else:
        dr_finish(r, n, 0.05, xf, df, final)
    if failure != "":
        raise Error(failure)


def causal_dr_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """DRLearner.fit(Y, T, X, W, sample_weight, groups, inference): args = (model, Y, T, X, W, sample_weight,
    groups, inference)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("DRLearner")
    var model = args[0]
    var device = causal_device(py_attr(model, "device"), "mojolearn." + who, context, b)
    var image = causal_image(device, context, "mojolearn." + who, b)
    if args[5] is not None:
        raise Error("NotImplementedError: DRLearner: sample_weight is not supported; pass None")
    if args[6] is not None:
        raise Error("NotImplementedError: DRLearner: groups is not supported; pass None")
    var inf = args[7]
    if inf is not None and not (py_type(inf) is b.str and String(inf) == "auto"):
        raise Error("NotImplementedError: DRLearner: inference must be None or 'auto' (the normal-theory inference "
                    + "of the ATE and the ATT is always computed)")
    var y = vec64(args[1], who, "Y", context)
    var n = y.n
    var t = treatment64(args[2], n, who, context, "T")
    var has_x = args[3] is not None
    var has_w = args[4] is not None
    if not has_x and not has_w:
        raise Error("ValueError: DRLearner: X or W is required (the nuisance models need covariates)")
    var x = _empty_x()
    var w = _empty_x()
    var dx = 0
    var dw = 0
    if has_x:
        x = mat32(args[3], who, "X", context)
        dx = x.cols
        if x.rows != n:
            raise Error("ValueError: DRLearner: X has " + String(x.rows) + " rows for " + String(n) + " outcomes")
    if has_w:
        w = mat32(args[4], who, "W", context)
        dw = w.cols
        if w.rows != n:
            raise Error("ValueError: DRLearner: W has " + String(w.rows) + " rows for " + String(n) + " outcomes")
    var k = as_int(py_attr(model, "cv"), b)
    if k < 2:
        raise Error("ValueError: DRLearner: cv must be an integer >= 2")
    var n1 = count_treated(t.ptr(), n)
    var n0 = n - n1
    var small = n1 if n1 < n0 else n0
    if small - (small + k - 1) // k < 2:
        raise Error("ValueError: DRLearner: each arm needs at least two rows outside every fold (the smaller arm "
                    + "has " + String(small) + " rows for cv=" + String(k) + ")")
    if py_attr(model, "model_final") is not None:
        raise Error("NotImplementedError: DRLearner: model_final must be None (the final CATE model is the "
                    + "least-squares regression of the pseudo-outcome on X)")
    if py_attr(model, "featurizer") is not None:
        raise Error("NotImplementedError: DRLearner: featurizer must be None; pass the features in X")
    if py_attr(model, "mc_iters") is not None:
        raise Error("NotImplementedError: DRLearner: mc_iters must be None (one cross-fitting split)")
    var cats = py_attr(model, "categories")
    if not (py_type(cats) is b.str and String(cats) == "auto"):
        raise Error("NotImplementedError: DRLearner: categories must be 'auto' (the treatment is 0 or 1)")
    var mp = as_float(py_attr(model, "min_propensity"), b)
    if not (mp > 0.0 and mp < 0.5):
        raise Error("ValueError: DRLearner: min_propensity must be in (0, 0.5)")
    var seed = _seed(py_attr(model, "random_state"), who, b)
    var logit = logit_spec(py_attr(model, "model_propensity"), who, "model_propensity", b)
    var reg = linear_spec(py_attr(model, "model_regression"), who, "model_regression", b)
    var dev = py_attr(model, "device")
    var hold = CausalHold()
    logit_member(logit, py_attr(model, "model_propensity"), dev, who, context, b, hold)
    linear_member(reg, dev, who, context, b, hold)
    var final = LinearSpec(REG_OLS, 0.0, True)
    if dx > 0:
        linear_member(final, dev, who, context, b, hold)
    var release = logit.release and reg.release and (dx == 0 or final.release)
    var xp = x_ptr(x)
    var wp = x_ptr(w)
    var yp = y.ptr()
    var tp = t.ptr()
    var dn = dx + dw
    # RUN
    var res = DrResult(n)
    var folds = List[Int]()
    var failure = String("")
    var both = List[Float32](length=n * dn if (has_x and has_w) else 0, fill=0.0)
    # the nuisance covariates: [X, W], X or W (an address chosen once, never a pointer ternary: AGENTS.md part 6)
    var xn_addr = Int(wp)
    if has_x and has_w:
        hstack_f32(xp, dx, wp, dw, n, ptr32(both))
        xn_addr = Int(both.unsafe_ptr())
    elif has_x:
        xn_addr = Int(xp)
    var xn = F32P(unsafe_from_address=xn_addr)
    try:
        var coefs = _fits(release, xn, dn, yp, tp, n, k, seed, logit, reg, folds)
        if image is None:
            with GILReleased(Python()):
                dr_post(xn, dn, yp, tp, n, folds, k, coefs, logit.intercept, mp, res)
        else:
            var fw = to_i64(folds)
            var st = List[Float64](length=DRS_COUNT, fill=0.0)
            var rq = Words(DOP_DR)
            rq.put(xn_addr)
            rq.put(dn)
            rq.put(Int(yp))
            rq.put(Int(tp))
            rq.put(n)
            rq.put(Int(fw.unsafe_ptr()))
            rq.put(k)
            rq.put(Int(coefs.unsafe_ptr()))
            rq.put(1 if logit.intercept else 0)
            rq.put_word(mp)
            rq.put_word(1.0 - mp)
            rq.put(Int(res.e.unsafe_ptr()))
            rq.put(Int(res.mu0.unsafe_ptr()))
            rq.put(Int(res.mu1.unsafe_ptr()))
            rq.put(Int(res.phi.unsafe_ptr()))
            rq.put(Int(st.unsafe_ptr()))
            causal_run(image, rq)
            res.stats = st^
            _ = len(fw)
        # the final model's member fit on the same column, and the inference of the two finished estimates
        _finish(release, res, n, xp, dx, final)
        _ = len(coefs)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = t
        _ = w
        _ = x
        _ = y
        _ = model
        _ = hold
        _ = image
        failure = String(error)
    _ = len(both)
    _ = hold.pins
    _ = x.address
    _ = w.address
    _ = y.address
    _ = t.address
    if failure != "":
        raise Error(failure)
    # PACK
    mods.released()
    var am = mods.module("array")
    py_setattr(model, "ate_", PythonObject(res.ate.estimate))
    py_setattr(model, "ate_stderr_", PythonObject(res.ate.stderr))
    py_setattr(model, "ate_pvalue_", PythonObject(res.ate.pvalue))
    py_setattr(model, "att_", PythonObject(res.att.estimate))
    py_setattr(model, "att_stderr_", PythonObject(res.att.stderr))
    py_setattr(model, "att_pvalue_", PythonObject(res.att.pvalue))
    py_setattr(model, "propensity_", f64_out(res.e, Python.tuple(n), am, context))
    py_setattr(model, "mu0_", f64_out(res.mu0, Python.tuple(n), am, context))
    py_setattr(model, "mu1_", f64_out(res.mu1, Python.tuple(n), am, context))
    py_setattr(model, "pseudo_outcome_", f64_out(res.phi, Python.tuple(n), am, context))
    var fold_words = to_i64(folds)
    py_setattr(model, "folds_", i64_out(fold_words, Python.tuple(n), am, context))
    if dx > 0:
        var coef = List[Float32](length=dx, fill=0.0)
        for j in range(dx):  # small-loop(the final model's dx coefficients)
            coef[j] = res.final[j]
        py_setattr(model, "coef_", f32_out(coef, Python.tuple(dx), am, context))
        py_setattr(model, "intercept_", PythonObject(Float64(res.final[dx])))
    else:
        py_setattr(model, "coef_", PythonObject(None))
        py_setattr(model, "intercept_", PythonObject(res.ate.estimate))
    py_setattr(model, "n_features_in_", PythonObject(dx))
    return model


def causal_dr_effect(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """DRLearner.effect(X, T0, T1) / ate(X, T0, T1): args = (model, X or None, want_mean, T0, T1)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("DRLearner")
    var model = args[0]
    var device = causal_device(py_attr(model, "device"), "mojolearn." + who, context, b)
    var image = causal_image(device, context, "mojolearn." + who, b)
    if as_float(args[3], b) != 0.0 or as_float(args[4], b) != 1.0:
        raise Error("ValueError: DRLearner: the treatment is binary; T0 must be 0 and T1 must be 1")
    var want_mean = as_bool(args[2], b)
    var coef_word = py_attr(model, "coef_")
    var intercept = as_float(py_attr(model, "intercept_"), b)
    if coef_word is None:
        if args[1] is not None:
            raise Error("ValueError: DRLearner: the learner was fitted without X; call effect() without X")
        if want_mean:
            return PythonObject(intercept)
        var one = List[Float64](length=1, fill=intercept)
        mods.released()
        return f64_out(one, Python.tuple(1), mods.module("array"), context)
    if args[1] is None:
        if want_mean:
            return py_attr(model, "ate_")
        raise Error("ValueError: DRLearner: X is required (the learner was fitted with X)")
    var c64 = vec64(coef_word, who, "coef_", context)
    var d = c64.n
    var x = mat32(args[1], who, "X", context)
    if x.cols != d:
        raise Error("ValueError: DRLearner: X has " + String(x.cols) + " features, the learner " + String(d))
    var coef = List[Float32](length=d + 1, fill=0.0)
    var cp = c64.ptr()
    for j in range(d):  # small-loop(the stored float32 coefficients, exact through float64)
        coef[j] = Float32(cp[j])
    coef[d] = Float32(intercept)
    var n = x.rows
    var xp = x_ptr(x)
    var eff = List[Float64](length=n, fill=0.0)
    var mean = Float64(0.0)
    if image is None:
        try:
            with GILReleased(Python()):
                effect_rows(xp, ptr32(coef), n, d, ptr64(eff))
                if want_mean:
                    mean = mean_of(ptr64(eff), n)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = mods
            _ = c64
            _ = x
            _ = model
            _ = image
            raise released_error^
    else:
        var mw = List[Float64](length=1, fill=0.0)
        var rq = Words(DOP_EFFECT)
        rq.put(3)  # causal/device_dr.mojo EF_LINEAR: the final model's decision
        rq.put(Int(xp))
        rq.put(d)
        rq.put(n)
        rq.put(Int(coef.unsafe_ptr()))
        rq.put(1 if want_mean else 0)
        rq.put(Int(eff.unsafe_ptr()))
        rq.put(Int(mw.unsafe_ptr()))
        causal_run(image, rq)
        mean = mw[0]
    _ = len(coef)
    _ = x.address
    _ = c64.address
    if want_mean:
        return PythonObject(mean)
    mods.released()
    return f64_out(eff, Python.tuple(n), mods.module("array"), context)
