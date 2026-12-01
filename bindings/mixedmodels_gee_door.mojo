# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `GEE.fit` (lane nf-mixed, 2026-12-01), reached from the family's entry
(bindings/mixedmodels_family_door.mojo) for MM_OP_GEE_FIT.

UNPACK, once per call, every refusal before any work: the model's fields (endog, exog, groups, time, family,
cov_struct, offset, exposure, missing, dep_data, constraint, update_dep, weights, device) and the fit's arguments
(maxiter, ctol, start_params, cov_type, ddof_scale, scaling_factor, params_niter, first_dep_update, scale).
RUN, with the GIL released: the operation GEE_FIT of the table "mojolearn.mixedmodels.v1" (mixedmodels/plan.mojo)
of the image the call runs on: the device image `_mojolearn_x_mixedmodels` (mixedmodels/native.mojo, GEE on the
device column, mixedmodels/gee_device.mojo) or, for `device="cpu"` and on a CPU-only install, the host image
(mixedmodels/host/native.mojo, mixedmodels/gee.mojo); both run the one word body mixedmodels/gee_words.mojo (GPU-gap
round, lane cov-nf-b, 2026-12-01). The image is chosen here, once per call, after every refusal (astro's door form:
`function_device_admit`, `estimator_binding_device`, `neural_descriptor_connect_once`). PACK: the results object the
public method passed in gets statsmodels' `GEEResults` names. No module state.
"""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_setattr
from bindings.family_raw_attr_pack import family_raw_get
from core.host_finite_scan import host_all_finite_f64
from bindings.mixedmodels_unpack import (
    MmArr, mm_vec, mm_mat, mm_groups, mm_text, mm_family_code, mm_cov_code, mm_f64_out, mm_int,
    mm_float, mm_fixed_none, mm_publish_coefs,
)
from core.function_device import function_device_default
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from mixedmodels.common import mm_offset, mm_endog_bad, mm_ptr
from mixedmodels.gee import MM_COV_ROBUST, MM_COV_NAIVE
from mixedmodels.plan import (
    MM_NATIVE_ABI_NAME, MM_NATIVE_OPERATIONS, MM_NATIVE_OP_GEE_FIT, GA_LEN, GW_LEN, GA_Y, GA_X, GA_OFF, GA_CODES,
    GA_TIME, GA_BETA0, GA_PARAMS, GA_ROBUST, GA_NAIVE, GA_MU, GA_RESID, GA_SCALARS, GA_COUNTS, GW_N, GW_P,
    GW_GROUPS, GW_FAMILY, GW_COV, GW_UPDATE_DEP, GW_MAXITER, GW_DDOF, GW_HAS_TIME,
)

#: The family's device image (bindings/_mojolearn_x_mixedmodels.mojo); its host twin is `_mojolearn_x_mixedmodels_host`.
comptime MM_BINDING = "_mojolearn_x_mixedmodels"
#: GEE has both columns (the device image and its host twin), so device="cpu" beside a GPU set runs the host image.
comptime MM_GEE_HAS_GPU = True
comptime MM_GEE_HAS_CPU = True


def mm_gee_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """GEE.fit: args = (model, results, maxiter, ctol, start_params, cov_type, ddof_scale, scaling_factor,
    params_niter, first_dep_update, scale)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("GEE")
    var model = args[0]
    var results = args[1]
    var device = function_device_default()
    var device_word = family_raw_get(model, "device")
    if device_word is not None:
        device = function_device_admit(device_word, "mojolearn.mixedmodels.GEE", MM_GEE_HAS_GPU, MM_GEE_HAS_CPU,
                                       context, b)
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
    # RUN: the image of the call (read once, after every refusal), then GEE_FIT with the GIL released
    var binding = estimator_binding_device(device, PythonObject(None), MM_BINDING, context, True)
    var provider = neural_descriptor_connect_once(binding, "mixedmodels_native_api_v1", MM_NATIVE_ABI_NAME,
                                                  MM_NATIVE_OPERATIONS)
    var params = List[Float64](length=p, fill=0.0)
    var cov_robust = List[Float64](length=p * p, fill=0.0)
    var cov_naive = List[Float64](length=p * p, fill=0.0)
    var mu = List[Float64](length=n, fill=0.0)
    var resid = List[Float64](length=n, fill=0.0)
    var scalars = List[Float64](length=3, fill=0.0)
    var counts = List[Int](length=2, fill=0)
    var addresses = List[Int](length=GA_LEN, fill=0)
    addresses[GA_Y] = Int(yp)
    addresses[GA_X] = Int(xp)
    addresses[GA_OFF] = Int(off.unsafe_ptr())
    addresses[GA_CODES] = Int(cp)
    addresses[GA_TIME] = Int(tp)
    addresses[GA_BETA0] = Int(beta0.unsafe_ptr())
    addresses[GA_PARAMS] = Int(params.unsafe_ptr())
    addresses[GA_ROBUST] = Int(cov_robust.unsafe_ptr())
    addresses[GA_NAIVE] = Int(cov_naive.unsafe_ptr())
    addresses[GA_MU] = Int(mu.unsafe_ptr())
    addresses[GA_RESID] = Int(resid.unsafe_ptr())
    addresses[GA_SCALARS] = Int(scalars.unsafe_ptr())
    addresses[GA_COUNTS] = Int(counts.unsafe_ptr())
    var words = List[Int](length=GW_LEN, fill=0)
    words[GW_N] = n
    words[GW_P] = p
    words[GW_GROUPS] = g_count
    words[GW_FAMILY] = family
    words[GW_COV] = cov
    words[GW_UPDATE_DEP] = 1 if update_dep else 0
    words[GW_MAXITER] = maxiter
    words[GW_DDOF] = ddof
    words[GW_HAS_TIME] = 1 if has_time else 0
    var floats: List[Float64] = [ctol, scaling]
    _ = neural_descriptor_execute(provider, MM_NATIVE_OP_GEE_FIT, addresses, words, floats)
    mods.released()  # the call above released the GIL: the next request re-checks
    _ = y^  # the admitted inputs stay alive through the run above
    _ = x^
    _ = time^
    _ = offset^
    _ = exposure^
    _ = len(none_word)
    _ = len(off)
    _ = len(beta0)
    # PACK
    var am = mods.module("array")
    var chosen = cov_robust.copy() if cov_type == MM_COV_ROBUST else cov_naive.copy()
    mm_publish_coefs(results, params, chosen, p, am, context)
    py_setattr(results, "cov_robust", mm_f64_out(cov_robust, p * p, Python.tuple(p, p), am, context))
    py_setattr(results, "cov_naive", mm_f64_out(cov_naive, p * p, Python.tuple(p, p), am, context))
    py_setattr(results, "cov_type", PythonObject(cov_word))
    py_setattr(results, "scale", PythonObject(scalars[0]))
    py_setattr(results, "dep_params", PythonObject(scalars[1]))
    var fitted = mm_f64_out(mu, n, Python.tuple(n), am, context)
    py_setattr(results, "fittedvalues", fitted)
    py_setattr(results, "resid", mm_f64_out(resid, n, Python.tuple(n), am, context))
    py_setattr(results, "converged", PythonObject(counts[1] != 0))
    py_setattr(results, "n_iter", PythonObject(counts[0]))
    py_setattr(results, "score_norm", PythonObject(scalars[2]))
    py_setattr(results, "nobs", PythonObject(n))
    py_setattr(results, "n_groups", PythonObject(g_count))
    py_setattr(results, "groups_", groups.classes)
    py_setattr(results, "family_code_", PythonObject(family))
    py_setattr(results, "model", model)
    _ = groups^
    return results
