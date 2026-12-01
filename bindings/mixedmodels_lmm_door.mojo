# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The doors of `MixedLM.fit` and `MixedGLM.fit` (lane nf-mixed, 2026-12-01), reached from the family's entry
(bindings/mixedmodels_family_door.mojo) for MM_OP_LMM_FIT and MM_OP_GLMM_FIT.

UNPACK, once per call, every refusal before any work: the model's fields (endog, exog, groups, exog_re and the
reference parameters this family fixes) and the fit's arguments. RUN, with the GIL released: the group layout and
mixedmodels/lmm.mojo `lmm_fit` or mixedmodels/glmm.mojo `glmm_fit` on the host cores. PACK: the results object the
public method passed in gets statsmodels' `MixedLMResults` names. No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_setattr
from bindings.family_raw_attr_pack import family_raw_get
from bindings.mixedmodels_unpack import (
    MmArr, mm_vec, mm_mat, mm_groups, mm_text, mm_family_code, mm_device, mm_f64_out, mm_int, mm_float,
    mm_fixed_none, mm_publish_coefs,
)
from mixedmodels.common import (
    mul, logd, mm_layout, mm_endog_bad, mm_theta_count, mm_nan, MM_LOG_2PI, MM_FAMILY_GAUSSIAN, MM_FAMILY_BINOMIAL,
)
from mixedmodels.lmm import LmmFit, lmm_fit
from mixedmodels.glmm import GlmmFit, glmm_fit


struct _Design(Movable):
    """The admitted response, fixed and random designs and groups of a mixed model."""
    var y: MmArr
    var x: MmArr
    var z: MmArr
    var ones: List[Float64]
    var n: Int
    var p: Int
    var q: Int

    def __init__(out self, var y: MmArr, var x: MmArr, var z: MmArr, var ones: List[Float64], n: Int, p: Int,
                 q: Int):
        self.y = y^
        self.x = x^
        self.z = z^
        self.ones = ones^
        self.n = n
        self.p = p
        self.q = q


def _design(model: PythonObject, who: String, context: PythonObject) raises -> _Design:
    var y = mm_vec(family_raw_get(model, "endog"), who, "endog", context)
    var n = y.rows
    var x = mm_mat(family_raw_get(model, "exog"), who, "exog", context)
    if x.rows != n:
        raise Error("ValueError: " + who + ": exog has " + String(x.rows) + " rows for " + String(n)
                    + " endog values")
    if x.cols < 1:
        raise Error("ValueError: " + who + ": exog must have at least one column")
    var ones = List[Float64](length=1, fill=1.0)
    var re_src = family_raw_get(model, "exog_re")
    var z = MmArr(PythonObject(None), 0, n, 1)
    if re_src is None:
        # statsmodels: exog_re None is a random intercept (a column of ones)
        ones = List[Float64](length=n if n > 0 else 1, fill=1.0)
        z = MmArr(PythonObject(None), Int(ones.unsafe_ptr()), n, 1)
    else:
        z = mm_mat(re_src, who, "exog_re", context)
        if z.rows != n:
            raise Error("ValueError: " + who + ": exog_re has " + String(z.rows) + " rows for " + String(n)
                        + " endog values")
        if z.cols < 1:
            raise Error("ValueError: " + who + ": exog_re must have at least one column")
    var p = x.cols
    var q = z.cols
    return _Design(y^, x^, z^, ones^, n, p, q)


def _optimizer(args: PythonObject, at: Int, who: String, b: PythonObject) raises -> Tuple[Int, Float64, Float64]:
    """(maxiter, xatol, fatol) at args[at], args[at + 1], args[at + 2]."""
    var maxiter = mm_int(args[at], who, "maxiter", b)
    if maxiter < 0:
        raise Error("ValueError: " + who + ": maxiter must be non-negative")
    var xatol = mm_float(args[at + 1], who, "xatol", b)
    var fatol = mm_float(args[at + 2], who, "fatol", b)
    if not (xatol >= 0.0) or not (fatol >= 0.0):
        raise Error("ValueError: " + who + ": xatol and fatol must be non-negative")
    return (maxiter, xatol, fatol)


def _method(word: PythonObject, who: String, b: PythonObject) raises:
    if word is None:
        return
    var text = mm_text(word, b).lower()
    if text != "nm" and text != "nelder-mead":
        raise Error("ValueError: " + who + ": method must be 'nm' (Nelder-Mead, the one optimizer available); got "
                    + String(word))


def _publish_re(results: PythonObject, fe: List[Float64], cov_fe: List[Float64], cov_re: List[Float64],
                re: List[Float64], fitted: List[Float64], resid: List[Float64], p: Int, q: Int, groups: Int, n: Int,
                am: PythonObject, context: PythonObject) raises:
    mm_publish_coefs(results, fe, cov_fe, p, am, context)
    py_setattr(results, "fe_params", mm_f64_out(fe, p, Python.tuple(p), am, context))
    py_setattr(results, "bse_fe", family_raw_get(results, "bse"))
    py_setattr(results, "cov_re", mm_f64_out(cov_re, q * q, Python.tuple(q, q), am, context))
    py_setattr(results, "random_effects", mm_f64_out(re, groups * q, Python.tuple(groups, q), am, context))
    py_setattr(results, "fittedvalues", mm_f64_out(fitted, n, Python.tuple(n), am, context))
    py_setattr(results, "resid", mm_f64_out(resid, n, Python.tuple(n), am, context))
    py_setattr(results, "k_fe", PythonObject(p))
    py_setattr(results, "k_re", PythonObject(q))
    py_setattr(results, "nobs", PythonObject(n))
    py_setattr(results, "n_groups", PythonObject(groups))


def mm_lmm_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """MixedLM.fit: args = (model, results, start_params, reml, niter_sa, do_cg, fe_pen, cov_pen, free, full_output,
    method, maxiter, xatol, fatol)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("MixedLM")
    var model = args[0]
    var results = args[1]
    mm_device(family_raw_get(model, "device"), "mojolearn.mixedmodels.MixedLM", context, b)
    var des = _design(model, who, context)
    var n = des.n
    var p = des.p
    var q = des.q
    var groups = mm_groups(family_raw_get(model, "groups"), n, who, context, b)
    mm_fixed_none(model, "exog_vc", who, "variance components beyond exog_re")
    var missing = mm_text(family_raw_get(model, "missing"), b)
    if missing != "none":
        raise Error("ValueError: MixedLM: missing must be 'none' (rows with missing values are refused, not dropped)")
    if args[2] is not None:
        raise Error("ValueError: MixedLM: start_params is not available; the optimizer starts at Psi = I")
    var reml = Bool(py=py_call(b.bool, args[3]))
    if mm_int(args[4], who, "niter_sa", b) != 0:
        raise Error("ValueError: MixedLM: niter_sa must be 0 (no simulated annealing)")
    if args[6] is not None or args[7] is not None:
        raise Error("ValueError: MixedLM: fe_pen and cov_pen are not available (penalized fits); leave them None")
    if args[8] is not None:
        raise Error("ValueError: MixedLM: free is not available (every parameter is estimated); leave it None")
    _method(args[10], who, b)
    var opt = _optimizer(args, 11, who, b)
    var dof = n - p if reml else n
    if not (dof > 0):
        raise Error("ValueError: MixedLM: there must be more rows (" + String(n) + ") than fixed effects ("
                    + String(p) + ")")
    var yp = des.y.ptr()
    var xp = des.x.ptr()
    var zp = des.z.ptr()
    var cp = groups.ptr()
    var g_count = groups.count
    # RUN
    var fit = LmmFit()
    var failure = String("")
    with GILReleased(Python()):
        try:
            var layout = mm_layout(cp, n, g_count, yp, False)
            fit = lmm_fit(yp, xp, zp, cp, n, p, q, layout, reml, opt[0], opt[1], opt[2])
        except error:
            failure = String(error)
    mods.released()
    if failure != "":
        raise Error(failure)
    # PACK
    var am = mods.module("array")
    _publish_re(results, fit.fe_params, fit.cov_fe, fit.cov_re, fit.random_effects, fit.fitted, fit.resid, p, q,
                g_count, n, am, context)
    var llf = mul(-0.5, fit.objective)
    var k = p + mm_theta_count(q) + 1
    py_setattr(results, "llf", PythonObject(llf))
    if reml:
        py_setattr(results, "aic", PythonObject(mm_nan()))
        py_setattr(results, "bic", PythonObject(mm_nan()))
    else:
        py_setattr(results, "aic", PythonObject(mul(-2.0, llf) + mul(2.0, Float64(k))))
        py_setattr(results, "bic", PythonObject(mul(-2.0, llf) + mul(Float64(k), logd(Float64(n)))))
    py_setattr(results, "scale", PythonObject(fit.scale))
    py_setattr(results, "method", PythonObject(String("REML") if reml else String("ML")))
    py_setattr(results, "reml", PythonObject(reml))
    py_setattr(results, "converged", PythonObject(fit.converged))
    py_setattr(results, "n_iter", PythonObject(fit.n_iter))
    py_setattr(results, "n_eval", PythonObject(fit.n_eval))
    py_setattr(results, "theta_", mm_f64_out(fit.theta, mm_theta_count(q), Python.tuple(mm_theta_count(q)), am,
                                             context))
    py_setattr(results, "groups_", groups.classes)
    py_setattr(results, "family_code_", PythonObject(MM_FAMILY_GAUSSIAN))
    py_setattr(results, "model", model)
    _ = des^
    _ = groups^
    return results


def mm_glmm_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """MixedGLM.fit: args = (model, results, method, maxiter, xatol, fatol)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("MixedGLM")
    var model = args[0]
    var results = args[1]
    mm_device(family_raw_get(model, "device"), "mojolearn.mixedmodels.MixedGLM", context, b)
    var des = _design(model, who, context)
    var n = des.n
    var p = des.p
    var q = des.q
    var groups = mm_groups(family_raw_get(model, "groups"), n, who, context, b)
    var family = mm_family_code(family_raw_get(model, "family"), who, b)
    if family == MM_FAMILY_GAUSSIAN:
        raise Error("ValueError: MixedGLM: family must be Binomial or Poisson (use MixedLM for a Gaussian response)")
    var missing = mm_text(family_raw_get(model, "missing"), b)
    if missing != "none":
        raise Error("ValueError: MixedGLM: missing must be 'none' (rows with missing values are refused, not dropped)")
    _method(args[2], who, b)
    var opt = _optimizer(args, 3, who, b)
    var yp = des.y.ptr()
    if mm_endog_bad(yp, n, family, True):
        raise Error("ValueError: MixedGLM: endog must hold 0 and 1 for the binomial family and non-negative integers "
                    + "for the Poisson family")
    var xp = des.x.ptr()
    var zp = des.z.ptr()
    var cp = groups.ptr()
    var g_count = groups.count
    # RUN
    var fit = GlmmFit()
    var failure = String("")
    with GILReleased(Python()):
        try:
            var layout = mm_layout(cp, n, g_count, yp, False)
            fit = glmm_fit(yp, xp, zp, cp, n, p, q, layout, family, opt[0], opt[1], opt[2])
        except error:
            failure = String(error)
    mods.released()
    if failure != "":
        raise Error(failure)
    # PACK
    var am = mods.module("array")
    _publish_re(results, fit.fe_params, fit.cov_fe, fit.cov_re, fit.random_effects, fit.mu, fit.resid, p, q,
                g_count, n, am, context)
    var llf = mul(-0.5, fit.objective) - fit.log_factorials
    var k = p + mm_theta_count(q)
    py_setattr(results, "llf", PythonObject(llf))
    py_setattr(results, "aic", PythonObject(mul(-2.0, llf) + mul(2.0, Float64(k))))
    py_setattr(results, "bic", PythonObject(mul(-2.0, llf) + mul(Float64(k), logd(Float64(n)))))
    py_setattr(results, "deviance", PythonObject(fit.objective))
    py_setattr(results, "approximation", PythonObject("laplace"))
    py_setattr(results, "converged", PythonObject(fit.converged))
    py_setattr(results, "n_iter", PythonObject(fit.n_iter))
    py_setattr(results, "n_eval", PythonObject(fit.n_eval))
    py_setattr(results, "theta_", mm_f64_out(fit.theta, mm_theta_count(q), Python.tuple(mm_theta_count(q)), am,
                                             context))
    py_setattr(results, "groups_", groups.classes)
    py_setattr(results, "family_code_", PythonObject(family))
    py_setattr(results, "model", model)
    _ = des^
    _ = groups^
    return results
