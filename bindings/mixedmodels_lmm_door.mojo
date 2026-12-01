# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The doors of `MixedLM.fit` and `MixedGLM.fit` (lane nf-mixed, 2026-12-01), reached from the family's entry
(bindings/mixedmodels_family_door.mojo) for MM_OP_LMM_FIT and MM_OP_GLMM_FIT.

UNPACK, once per call, every refusal before any work: the model's fields (endog, exog, groups, exog_re and the
reference parameters this family fixes) and the fit's arguments. RUN, with the GIL released: the operation LMM_FIT or GLMM_FIT of the table
"mojolearn.mixedmodels.v1" (mixedmodels/plan.mojo) of the image the call runs on (bindings/mixedmodels_route_door.mojo:
the device image, or the host image for device="cpu" and on a CPU-only install); both run the one word bodies
(mixedmodels/lmm_words.mojo, mixedmodels/glmm_words.mojo; GPU-gap round, lane cov-nf-b, 2026-12-01). PACK: the results object the
public method passed in gets statsmodels' `MixedLMResults` names. No module state.
"""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_setattr
from bindings.family_raw_attr_pack import family_raw_get
from bindings.mixedmodels_unpack import (
    MmArr, mm_vec, mm_mat, mm_groups, mm_text, mm_family_code, mm_f64_out, mm_int, mm_float,
    mm_fixed_none, mm_publish_coefs,
)
from mixedmodels.common import (
    mul, logd, mm_endog_bad, mm_theta_count, mm_nan, MM_LOG_2PI, MM_FAMILY_GAUSSIAN, MM_FAMILY_BINOMIAL,
)
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_execute
from bindings.mixedmodels_route_door import mm_call_device, mm_provider
from mixedmodels.plan import (
    MM_NATIVE_OP_LMM_FIT, MM_NATIVE_OP_GLMM_FIT, GLW_FAMILY, LA_LEN, LW_LEN, LA_Y, LA_X, LA_Z, LA_CODES, LA_FE, LA_COV_FE, LA_COV_RE, LA_RE, LA_FITTED,
    LA_RESID, LA_THETA, LA_SCALARS, LA_COUNTS, LW_N, LW_P, LW_Q, LW_GROUPS, LW_REML, LW_MAXITER,
)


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
    var device = mm_call_device(family_raw_get(model, "device"), "mojolearn.mixedmodels.MixedLM", context, b)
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
    # RUN: the image of the call (read once, after every refusal), then LMM_FIT with the GIL released
    var provider = mm_provider(device, context)
    var tq = mm_theta_count(q)
    var fe = List[Float64](length=p, fill=0.0)
    var cov_fe = List[Float64](length=p * p, fill=0.0)
    var cov_re = List[Float64](length=q * q, fill=0.0)
    var re = List[Float64](length=g_count * q, fill=0.0)
    var fitted = List[Float64](length=n, fill=0.0)
    var resid = List[Float64](length=n, fill=0.0)
    var theta = List[Float64](length=tq, fill=0.0)
    var scalars = List[Float64](length=2, fill=0.0)
    var counts = List[Int](length=3, fill=0)
    var addresses = List[Int](length=LA_LEN, fill=0)
    addresses[LA_Y] = Int(yp)
    addresses[LA_X] = Int(xp)
    addresses[LA_Z] = Int(zp)
    addresses[LA_CODES] = Int(cp)
    addresses[LA_FE] = Int(fe.unsafe_ptr())
    addresses[LA_COV_FE] = Int(cov_fe.unsafe_ptr())
    addresses[LA_COV_RE] = Int(cov_re.unsafe_ptr())
    addresses[LA_RE] = Int(re.unsafe_ptr())
    addresses[LA_FITTED] = Int(fitted.unsafe_ptr())
    addresses[LA_RESID] = Int(resid.unsafe_ptr())
    addresses[LA_THETA] = Int(theta.unsafe_ptr())
    addresses[LA_SCALARS] = Int(scalars.unsafe_ptr())
    addresses[LA_COUNTS] = Int(counts.unsafe_ptr())
    var words = List[Int](length=LW_LEN, fill=0)
    words[LW_N] = n
    words[LW_P] = p
    words[LW_Q] = q
    words[LW_GROUPS] = g_count
    words[LW_REML] = 1 if reml else 0
    words[LW_MAXITER] = opt[0]
    var floats: List[Float64] = [opt[1], opt[2]]
    _ = neural_descriptor_execute(provider, MM_NATIVE_OP_LMM_FIT, addresses, words, floats)
    mods.released()  # the call above released the GIL: the next request re-checks
    # PACK
    var am = mods.module("array")
    _publish_re(results, fe, cov_fe, cov_re, re, fitted, resid, p, q, g_count, n, am, context)
    var objective = scalars[1]
    var llf = mul(-0.5, objective)
    var k = p + tq + 1
    py_setattr(results, "llf", PythonObject(llf))
    if reml:
        py_setattr(results, "aic", PythonObject(mm_nan()))
        py_setattr(results, "bic", PythonObject(mm_nan()))
    else:
        py_setattr(results, "aic", PythonObject(mul(-2.0, llf) + mul(2.0, Float64(k))))
        py_setattr(results, "bic", PythonObject(mul(-2.0, llf) + mul(Float64(k), logd(Float64(n)))))
    py_setattr(results, "scale", PythonObject(scalars[0]))
    py_setattr(results, "method", PythonObject(String("REML") if reml else String("ML")))
    py_setattr(results, "reml", PythonObject(reml))
    py_setattr(results, "converged", PythonObject(counts[2] != 0))
    py_setattr(results, "n_iter", PythonObject(counts[0]))
    py_setattr(results, "n_eval", PythonObject(counts[1]))
    py_setattr(results, "theta_", mm_f64_out(theta, tq, Python.tuple(tq), am, context))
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
    var device = mm_call_device(family_raw_get(model, "device"), "mojolearn.mixedmodels.MixedGLM", context, b)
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
    # RUN: the image of the call (read once, after every refusal), then GLMM_FIT with the GIL released
    var provider = mm_provider(device, context)
    var tq = mm_theta_count(q)
    var fe = List[Float64](length=p, fill=0.0)
    var cov_fe = List[Float64](length=p * p, fill=0.0)
    var cov_re = List[Float64](length=q * q, fill=0.0)
    var re = List[Float64](length=g_count * q, fill=0.0)
    var mu = List[Float64](length=n, fill=0.0)
    var resid = List[Float64](length=n, fill=0.0)
    var theta = List[Float64](length=tq, fill=0.0)
    var scalars = List[Float64](length=2, fill=0.0)
    var counts = List[Int](length=3, fill=0)
    var addresses = List[Int](length=LA_LEN, fill=0)
    addresses[LA_Y] = Int(yp)
    addresses[LA_X] = Int(xp)
    addresses[LA_Z] = Int(zp)
    addresses[LA_CODES] = Int(cp)
    addresses[LA_FE] = Int(fe.unsafe_ptr())
    addresses[LA_COV_FE] = Int(cov_fe.unsafe_ptr())
    addresses[LA_COV_RE] = Int(cov_re.unsafe_ptr())
    addresses[LA_RE] = Int(re.unsafe_ptr())
    addresses[LA_FITTED] = Int(mu.unsafe_ptr())
    addresses[LA_RESID] = Int(resid.unsafe_ptr())
    addresses[LA_THETA] = Int(theta.unsafe_ptr())
    addresses[LA_SCALARS] = Int(scalars.unsafe_ptr())
    addresses[LA_COUNTS] = Int(counts.unsafe_ptr())
    var words = List[Int](length=LW_LEN, fill=0)
    words[LW_N] = n
    words[LW_P] = p
    words[LW_Q] = q
    words[LW_GROUPS] = g_count
    words[GLW_FAMILY] = family
    words[LW_MAXITER] = opt[0]
    var floats: List[Float64] = [opt[1], opt[2]]
    _ = neural_descriptor_execute(provider, MM_NATIVE_OP_GLMM_FIT, addresses, words, floats)
    mods.released()  # the call above released the GIL: the next request re-checks
    # PACK
    var am = mods.module("array")
    _publish_re(results, fe, cov_fe, cov_re, re, mu, resid, p, q, g_count, n, am, context)
    var objective = scalars[0]
    var llf = mul(-0.5, objective) - scalars[1]
    var k = p + tq
    py_setattr(results, "llf", PythonObject(llf))
    py_setattr(results, "aic", PythonObject(mul(-2.0, llf) + mul(2.0, Float64(k))))
    py_setattr(results, "bic", PythonObject(mul(-2.0, llf) + mul(Float64(k), logd(Float64(n)))))
    py_setattr(results, "deviance", PythonObject(objective))
    py_setattr(results, "approximation", PythonObject("laplace"))
    py_setattr(results, "converged", PythonObject(counts[2] != 0))
    py_setattr(results, "n_iter", PythonObject(counts[0]))
    py_setattr(results, "n_eval", PythonObject(counts[1]))
    py_setattr(results, "theta_", mm_f64_out(theta, tq, Python.tuple(tq), am, context))
    py_setattr(results, "groups_", groups.classes)
    py_setattr(results, "family_code_", PythonObject(family))
    py_setattr(results, "model", model)
    _ = des^
    _ = groups^
    return results
