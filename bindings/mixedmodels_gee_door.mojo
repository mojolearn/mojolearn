# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `GEE.fit` (lane nf-mixed, 2026-12-01), reached from the family's entry
(bindings/mixedmodels_family_door.mojo) for MM_OP_GEE_FIT.

UNPACK, once per call, every refusal before any work: the model's fields (endog, exog, groups, time, family,
cov_struct, offset, exposure, missing, dep_data, constraint, update_dep, weights, device) and the fit's arguments
(maxiter, ctol, start_params, cov_type, ddof_scale, scaling_factor, params_niter, first_dep_update, scale).
RUN, with the GIL released: the group layout and mixedmodels/gee.mojo `gee_fit` on the host cores. PACK: the
results object the public method passed in gets statsmodels' `GEEResults` names. No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_setattr
from bindings.family_raw_attr_pack import family_raw_get
from core.host_finite_scan import host_all_finite_f64
from bindings.mixedmodels_unpack import (
    MmArr, mm_vec, mm_mat, mm_groups, mm_text, mm_family_code, mm_cov_code, mm_device, mm_f64_out, mm_int,
    mm_float, mm_fixed_none, mm_publish_coefs,
)
from mixedmodels.common import mm_layout, mm_offset, mm_endog_bad, mm_ptr
from mixedmodels.gee import GeeFit, gee_fit, MM_COV_ROBUST, MM_COV_NAIVE


def mm_gee_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """GEE.fit: args = (model, results, maxiter, ctol, start_params, cov_type, ddof_scale, scaling_factor,
    params_niter, first_dep_update, scale)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("GEE")
    var model = args[0]
    var results = args[1]
    mm_device(family_raw_get(model, "device"), "mojolearn.mixedmodels.GEE", context, b)
    var y = mm_vec(family_raw_get(model, "endog"), who, "endog", context)
    var n = y.rows
    var x = mm_mat(family_raw_get(model, "exog"), who, "exog", context)
    if x.rows != n:
        raise Error("ValueError: GEE: exog has " + String(x.rows) + " rows for " + String(n) + " endog values")
    var p = x.cols
    if p < 1:
        raise Error("ValueError: GEE: exog must have at least one column")
    var groups = mm_groups(family_raw_get(model, "groups"), n, who, context, b)
    var family = mm_family_code(family_raw_get(model, "family"), who, b)
    var cov = mm_cov_code(family_raw_get(model, "cov_struct"), who, b)
    var missing = mm_text(family_raw_get(model, "missing"), b)
    if missing != "none":
        raise Error("ValueError: GEE: missing must be 'none' (rows with missing values are refused, not dropped)")
    mm_fixed_none(model, "dep_data", who, "the working correlations here need no extra data")
    mm_fixed_none(model, "constraint", who, "constrained estimation")
    mm_fixed_none(model, "weights", who, "observation weights")
    var update_dep = Bool(py=py_call(b.bool, family_raw_get(model, "update_dep")))
    var none_word = List[Float64](length=1, fill=0.0)
    var has_time = family_raw_get(model, "time") is not None
    var time = MmArr(PythonObject(None), Int(none_word.unsafe_ptr()), 0, 1)
    if has_time:
        time = mm_vec(family_raw_get(model, "time"), who, "time", context)
        if time.rows != n:
            raise Error("ValueError: GEE: time has " + String(time.rows) + " values for " + String(n) + " rows")
    var has_offset = family_raw_get(model, "offset") is not None
    var offset = MmArr(PythonObject(None), Int(none_word.unsafe_ptr()), 0, 1)
    if has_offset:
        offset = mm_vec(family_raw_get(model, "offset"), who, "offset", context)
        if offset.rows != n:
            raise Error("ValueError: GEE: offset has " + String(offset.rows) + " values for " + String(n) + " rows")
    var has_exposure = family_raw_get(model, "exposure") is not None
    var exposure = MmArr(PythonObject(None), Int(none_word.unsafe_ptr()), 0, 1)
    if has_exposure:
        exposure = mm_vec(family_raw_get(model, "exposure"), who, "exposure", context)
        if exposure.rows != n:
            raise Error("ValueError: GEE: exposure has " + String(exposure.rows) + " values for " + String(n)
                        + " rows")
    var maxiter = mm_int(args[2], who, "maxiter", b)
    if maxiter < 0:
        raise Error("ValueError: GEE: maxiter must be non-negative")
    var ctol = mm_float(args[3], who, "ctol", b)
    if not (ctol > 0.0):
        raise Error("ValueError: GEE: ctol must be positive")
    var beta0 = List[Float64](length=p, fill=0.0)
    if args[4] is not None:
        var start = mm_vec(args[4], who, "start_params", context)
        if start.rows != p:
            raise Error("ValueError: GEE: start_params has " + String(start.rows) + " values for " + String(p)
                        + " coefficients")
        var sp = start.ptr()
        for k in range(p):  # small-loop(coefficients)
            beta0[k] = sp[k]
        _ = start^  # sp reads it through the loop above
    var cov_word = mm_text(args[5], b)
    var cov_type = MM_COV_ROBUST
    if cov_word == "robust":
        cov_type = MM_COV_ROBUST
    elif cov_word == "naive":
        cov_type = MM_COV_NAIVE
    elif cov_word == "bias_reduced":
        raise Error("ValueError: GEE: cov_type='bias_reduced' is not available; use 'robust' or 'naive'")
    else:
        raise Error("ValueError: GEE: cov_type must be 'robust' or 'naive'")
    var ddof = p
    if args[6] is not None:
        ddof = mm_int(args[6], who, "ddof_scale", b)
        if ddof < 0:
            raise Error("ValueError: GEE: ddof_scale must be non-negative")
    if not (n > ddof):
        raise Error("ValueError: GEE: there must be more rows (" + String(n) + ") than ddof_scale (" + String(ddof)
                    + ")")
    var scaling = mm_float(args[7], who, "scaling_factor", b)
    if mm_int(args[8], who, "params_niter", b) != 1:
        raise Error("ValueError: GEE: params_niter must be 1 (one mean-parameter step per dependence update)")
    if mm_int(args[9], who, "first_dep_update", b) != 0:
        raise Error("ValueError: GEE: first_dep_update must be 0 (the dependence parameter is updated from the "
                    + "first iteration)")
    if args[10] is not None:
        raise Error("ValueError: GEE: scale is estimated (statsmodels' default); a fixed scale is not available")
    var yp = y.ptr()
    if mm_endog_bad(yp, n, family, False):
        raise Error("ValueError: GEE: endog must be in [0, 1] for the binomial family and non-negative for the "
                    + "Poisson family")
    var off = mm_offset(offset.ptr(), has_offset, exposure.ptr(), has_exposure, n)
    if has_exposure and not host_all_finite_f64(mm_ptr(off), n):
        raise Error("ValueError: GEE: exposure must be positive")
    var xp = x.ptr()
    var tp = time.ptr()
    var cp = groups.ptr()
    var g_count = groups.count
    # RUN
    var fit = GeeFit()
    var failure = String("")
    with GILReleased(Python()):
        try:
            var layout = mm_layout(cp, n, g_count, tp, has_time)
            fit = gee_fit(yp, xp, mm_ptr(off), n, p, layout, family, cov, update_dep, maxiter, ctol, beta0, ddof,
                          scaling)
        except error:
            failure = String(error)
    _ = y^  # the admitted inputs stay alive through the run above
    _ = x^
    _ = time^
    _ = offset^
    _ = exposure^
    _ = len(none_word)
    _ = len(off)
    mods.released()  # the GIL window above ended: the next request re-checks
    if failure != "":
        raise Error(failure)
    # PACK
    var am = mods.module("array")
    var chosen = fit.cov_robust.copy() if cov_type == MM_COV_ROBUST else fit.cov_naive.copy()
    mm_publish_coefs(results, fit.params, chosen, p, am, context)
    py_setattr(results, "cov_robust", mm_f64_out(fit.cov_robust, p * p, Python.tuple(p, p), am, context))
    py_setattr(results, "cov_naive", mm_f64_out(fit.cov_naive, p * p, Python.tuple(p, p), am, context))
    py_setattr(results, "cov_type", PythonObject(cov_word))
    py_setattr(results, "scale", PythonObject(fit.scale))
    py_setattr(results, "dep_params", PythonObject(fit.alpha))
    var fitted = mm_f64_out(fit.mu, n, Python.tuple(n), am, context)
    py_setattr(results, "fittedvalues", fitted)
    py_setattr(results, "resid", mm_f64_out(fit.resid, n, Python.tuple(n), am, context))
    py_setattr(results, "converged", PythonObject(fit.converged))
    py_setattr(results, "n_iter", PythonObject(fit.n_iter))
    py_setattr(results, "score_norm", PythonObject(fit.score_norm))
    py_setattr(results, "nobs", PythonObject(n))
    py_setattr(results, "n_groups", PythonObject(g_count))
    py_setattr(results, "groups_", groups.classes)
    py_setattr(results, "family_code_", PythonObject(family))
    py_setattr(results, "model", model)
    _ = groups^
    return results
