# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The reads of a fitted mixed-models result (lane nf-mixed, 2026-12-01), reached from the family's entry
(bindings/mixedmodels_family_door.mojo) for MM_OP_CONF_INT and MM_OP_PREDICT; the three result classes of
python/mojolearn/mixedmodels.py share them.

MM_OP_CONF_INT: args = (results, alpha); the (p, 2) interval params -/+ z bse, z the normal quantile of
1 - alpha / 2 (statsmodels' `conf_int` for these models). MM_OP_PREDICT: args = (results, exog, offset,
exposure); the mean g^-1(exog . params + offset + log exposure) of each row (the fixed effects only: the random
effects of a new row's group are not known), the model's own exog, offset and exposure when exog is None.
GPU-gap round (lane cov-nf-b, 2026-12-01): both reads run as the operations CONF_INT and PREDICT of the table
"mojolearn.mixedmodels.v1" on the image of the call (bindings/mixedmodels_route_door.mojo; the model's `device`),
over the word bodies of mixedmodels/reads_words.mojo. The normal quantile z is resolved here from the parameter
alpha, once per call (a function of the argument alone, as a parameter's default is resolved: no data is read).
No module state.
"""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.mixedmodels_unpack import MmArr, mm_vec, mm_mat, mm_f64_out, mm_float
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_execute
from bindings.mixedmodels_route_door import mm_call_device, mm_provider
from mixedmodels.common import mm_normal_quantile
from mixedmodels.plan import (
    MM_NATIVE_OP_CONF_INT, MM_NATIVE_OP_PREDICT, CA_PARAMS, CA_BSE, CA_OUT, CA_LEN, PA_X, PA_OFFSET, PA_EXPOSURE,
    PA_PARAMS, PA_OUT, PA_BAD, PA_LEN, PW_N, PW_P, PW_FAMILY, PW_HAS_OFFSET, PW_HAS_EXPOSURE, PW_LEN,
)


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
    var device = mm_call_device(family_raw_get(family_raw_get(results, "model"), "device"),
                                "mojolearn.mixedmodels.conf_int", context, b)
    var z = mm_normal_quantile(1.0 - alpha / 2.0)
    var out = List[Float64](length=2 * p if p > 0 else 1, fill=0.0)
    var provider = mm_provider(device, context)
    var addresses = List[Int](length=CA_LEN, fill=0)
    addresses[CA_PARAMS] = Int(params.ptr())
    addresses[CA_BSE] = Int(bse.ptr())
    addresses[CA_OUT] = Int(out.unsafe_ptr())
    var words: List[Int] = [p]
    var floats: List[Float64] = [z]
    _ = neural_descriptor_execute(provider, MM_NATIVE_OP_CONF_INT, addresses, words, floats)
    mods.released()  # the call above released the GIL: the next request re-checks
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
    var device = mm_call_device(family_raw_get(model, "device"), "mojolearn.mixedmodels.predict", context, b)
    var mu = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var bad_word = List[Int](length=1, fill=0)
    var provider = mm_provider(device, context)
    var addresses = List[Int](length=PA_LEN, fill=0)
    addresses[PA_X] = Int(x.ptr())
    addresses[PA_OFFSET] = Int(offset.ptr())
    addresses[PA_EXPOSURE] = Int(exposure.ptr())
    addresses[PA_PARAMS] = Int(params.ptr())
    addresses[PA_OUT] = Int(mu.unsafe_ptr())
    addresses[PA_BAD] = Int(bad_word.unsafe_ptr())
    var words = List[Int](length=PW_LEN, fill=0)
    words[PW_N] = n
    words[PW_P] = p
    words[PW_FAMILY] = family
    words[PW_HAS_OFFSET] = 1 if has_offset else 0
    words[PW_HAS_EXPOSURE] = 1 if has_exposure else 0
    var floats = List[Float64]()
    _ = neural_descriptor_execute(provider, MM_NATIVE_OP_PREDICT, addresses, words, floats)
    var bad = bad_word[0] != 0
    _ = x^
    _ = offset^
    _ = exposure^
    _ = params^
    _ = len(none_word)
    mods.released()  # the call above released the GIL: the next request re-checks
    if bad:
        raise Error("ValueError: predict: exposure must be positive")
    return mm_f64_out(mu, n, Python.tuple(n), mods.module("array"), context)
