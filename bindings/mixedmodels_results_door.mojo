# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The reads of a fitted mixed-models result (lane nf-mixed, 2026-12-01), reached from the family's entry
(bindings/mixedmodels_family_door.mojo) for MM_OP_CONF_INT and MM_OP_PREDICT; the three result classes of
python/mojolearn/mixedmodels.py share them.

MM_OP_CONF_INT: args = (results, alpha); the (p, 2) interval params -/+ z bse, z the normal quantile of
1 - alpha / 2 (statsmodels' `conf_int` for these models). MM_OP_PREDICT: args = (results, exog, offset,
exposure); the mean g^-1(exog . params + offset + log exposure) of each row (the fixed effects only: the random
effects of a new row's group are not known), the model's own exog, offset and exposure when exog is None.
No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from core.host_finite_scan import host_all_finite_f64
from bindings.mixedmodels_unpack import MmArr, mm_vec, mm_mat, mm_f64_out, mm_float
from mixedmodels.common import mul, mm_offset, mm_means, mm_ptr, mm_normal_quantile


def _fitted(results: PythonObject, who: String) raises -> PythonObject:
    var params = family_raw_get_or(results, "params", PythonObject(None))
    if params is None:
        raise Error("ValueError: " + who + ": this result holds no fitted parameters")
    return params


def mm_conf_int(args: PythonObject, context: PythonObject) raises -> PythonObject:
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("conf_int")
    var results = args[0]
    var params = mm_vec(_fitted(results, who), who, "params", context)
    var bse = mm_vec(family_raw_get(results, "bse"), who, "bse", context)
    var alpha = mm_float(args[1], who, "alpha", b)
    if not (alpha > 0.0 and alpha < 1.0):
        raise Error("ValueError: conf_int: alpha must be in (0, 1)")
    var p = params.rows
    var z = mm_normal_quantile(1.0 - alpha / 2.0)
    var out = List[Float64](length=2 * p if p > 0 else 1, fill=0.0)
    var pp = params.ptr()
    var sp = bse.ptr()
    for k in range(p):  # small-loop(coefficients)
        var half = mul(z, sp[k])
        out[2 * k] = pp[k] - half
        out[2 * k + 1] = pp[k] + half
    _ = params^
    _ = bse^
    return mm_f64_out(out, 2 * p, Python.tuple(p, 2), mods.module("array"), context)


def mm_predict(args: PythonObject, context: PythonObject) raises -> PythonObject:
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("predict")
    var results = args[0]
    var params = mm_vec(_fitted(results, who), who, "params", context)
    var family = Int(py=py_call(b.int, family_raw_get(results, "family_code_")))
    var model = family_raw_get(results, "model")
    var own = args[1] is None
    var exog_src = args[1]
    var offset_src = args[2]
    var exposure_src = args[3]
    if own:
        exog_src = family_raw_get(model, "exog")
        offset_src = family_raw_get_or(model, "offset", PythonObject(None))
        exposure_src = family_raw_get_or(model, "exposure", PythonObject(None))
    var x = mm_mat(exog_src, who, "exog", context)
    var p = params.rows
    if x.cols != p:
        raise Error("ValueError: predict: exog has " + String(x.cols) + " columns for " + String(p)
                    + " coefficients")
    var n = x.rows
    var none_word = List[Float64](length=1, fill=0.0)
    var has_offset = offset_src is not None
    var offset = MmArr(PythonObject(None), Int(none_word.unsafe_ptr()), 0, 1)
    if has_offset:
        offset = mm_vec(offset_src, who, "offset", context)
        if offset.rows != n:
            raise Error("ValueError: predict: offset has " + String(offset.rows) + " values for " + String(n)
                        + " rows")
    var has_exposure = exposure_src is not None
    var exposure = MmArr(PythonObject(None), Int(none_word.unsafe_ptr()), 0, 1)
    if has_exposure:
        exposure = mm_vec(exposure_src, who, "exposure", context)
        if exposure.rows != n:
            raise Error("ValueError: predict: exposure has " + String(exposure.rows) + " values for " + String(n)
                        + " rows")
    var beta = List[Float64](length=p if p > 0 else 1, fill=0.0)
    var bp = params.ptr()
    for k in range(p):  # small-loop(coefficients)
        beta[k] = bp[k]
    var xp = x.ptr()
    var op = offset.ptr()
    var ep = exposure.ptr()
    var mu = List[Float64]()
    var bad = False
    with GILReleased(Python()):
        var off = mm_offset(op, has_offset, ep, has_exposure, n)
        bad = has_exposure and not host_all_finite_f64(mm_ptr(off), n)
        mu = mm_means(xp, mm_ptr(off), n, p, beta, family)
        _ = len(off)
    _ = x^
    _ = offset^
    _ = exposure^
    _ = params^
    _ = len(none_word)
    mods.released()
    if bad:
        raise Error("ValueError: predict: exposure must be positive")
    return mm_f64_out(mu, n, Python.tuple(n), mods.module("array"), context)
