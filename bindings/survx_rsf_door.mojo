# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE DOOR OF python/mojolearn/_survx_rsf.py (lane nf-portfolio-rsf, 2026-12-01): RandomSurvivalForest.fit, its
# three predictions, get_params and set_params, ONE native call each: `x_survx_rsf_call(op, args, context)`, compiled
# into both random survival forest bindings (`_mojolearn_x_survx_rsf`, `_mojolearn_x_survx_rsf_host`). The operation
# codes are `RSF_DOOR_*` below (literals in _survx_rsf.py).
#
# UNPACK / RUN / PACK. fit admits X (float32 rows, the optimize door's one float32 admission path), y (scikit-survival's
# structured array: its first field the event indicator, its second the time, as `sksurv.util.Surv.from_arrays`
# makes it) and the estimator's settings (scikit-survival's names: n_estimators, max_depth, min_samples_split,
# min_samples_leaf, max_features, bootstrap, max_samples, random_state; the forest builder's n_bins and
# max_leaf_nodes), then runs, with the GIL released, operation 1 (the event-time grid and the class codes,
# survx/rsf_grid.mojo) and operation 2 (the forest, survx/rsf_device.mojo or survx/rsf_host.mojo) of the table
# "mojolearn.survx_rsf.v1"; PACK sets the fitted arrays on the estimator (copied to their exact sizes). The predictions
# run operation 3 over the fitted arrays. No Python callback, no Python arithmetic on data; the admission loops over
# the time and event words are the refusals (NaN or infinite time, an event word other than 0 or 1).
# THE RESIDENT MODEL (lane care-2-trees, 2026-12-02): on an image that exports `x_survx_rsf_release` (the device
# image), predict keeps the fitted model on the device in the model's native prepared record (`_rsf_resident_record`,
# operations 4 and 5); the host image runs operation 3 over the host arrays in place.
# Defines read here: none.
from std.math import sqrt
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_balanced import py_call, py_setattr, py_setitem, py_contains
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.admitted_input_unpack import AdmittedBuf, admitted_unfilled
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.family_common_unpack import family_type_name, family_is_str
from bindings.family_raw_attr_pack import family_raw_get_or
from bindings.optimize_door import _opt_int, _opt_real, _opt_flag, _opt_admit, _python_error, _inf32
from bindings.native_prepared_owner_unpack import prepared_get, prepared_put, prepared_drop
from bindings.native_resident_capsule_pack import resident_capsule
from checks.numerics import portable_log2_64
from core.function_device import function_device_default
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from survx.rsf_words import (
    RSF_OPERATIONS, RSF_OP_GRID, RSF_OP_FIT, RSF_OP_PREDICT, RSF_OP_RESIDENT, RSF_OP_PREDICT_RESIDENT,
    RSF_NATIVE_ABI_NAME, GI_T, GI_LEN, FI_NODES, FI_LEN, rsf_node_bound, RSF_OUT_RISK, RSF_OUT_CHF, RSF_OUT_SURV,
)

comptime RSF_DOOR_FIT = 1
comptime RSF_DOOR_PREDICT = 2
comptime RSF_DOOR_GET_PARAMS = 3
comptime RSF_DOOR_SET_PARAMS = 4
#: The prediction a RSF_DOOR_PREDICT call returns (its `which` word).
comptime RSF_PREDICT_RISK = 0
comptime RSF_PREDICT_CHF = 1
comptime RSF_PREDICT_SURVIVAL = 2

comptime RSF_BINDING = "_mojolearn_x_survx_rsf"
comptime RSF_MAX_WORD = 2147483647
#: The forest builder's defaults the estimator does not expose (python/mojolearn/randomforest.py: cuML's
#: n_streams=4, max_batch_size=4096).
comptime RSF_STREAMS = 4
comptime RSF_BATCH = 4096
comptime RSF_WHO = "mojolearn.survx.RandomSurvivalForest"


def _binding(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The binding this call runs on: the last argument is `device`, the one before it `numeric_mode`."""
    var last = len(args) - 1
    var b = native_loaded_module("builtins")
    var device = function_device_default()
    if args[last] is not None:
        device = function_device_admit(args[last], RSF_WHO, True, True, context, b)
    return estimator_binding_device(device, args[last - 1], RSF_BINDING, context, True)


def _table(binding: PythonObject) raises -> PythonObject:
    return neural_descriptor_connect_once(binding, "survx_rsf_native_api_v1", RSF_NATIVE_ABI_NAME, RSF_OPERATIONS)


def _provider(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The table of the binding this call runs on."""
    return _table(_binding(args, context))


#: The model's resident device copy (lane care-2-trees, 2026-12-02): one native prepared record per fitted model
#: (bindings/native_prepared_owner_unpack.mojo: weakly keyed, outside the instance dictionary, so pickling and copying
#: are unchanged), the tuple (_offsets, _colid, _quesval, _left, _curves, release, capsule, handle, n_trees, nodes).
#: The five arrays and the binding's `x_survx_rsf_release` are held and compared by identity: a refit, a replaced
#: fitted array or another binding (tier or device) makes a new copy, and dropping the record (the model's death, a
#: refit, a replacement) runs the capsule's native destructor, which returns the device copy.
comptime _RSF_RESIDENT_SLOT = "survx_rsf_resident_v1"


def _rsf_resident_record(model: PythonObject, provider: PythonObject, release: PythonObject,
                         sources: List[PythonObject], context: PythonObject) raises -> PythonObject:
    """The model's record for this binding, made (one upload of the fitted arrays, operation 4) when missing or
    stale. `sources` are the five fitted arrays as the model holds them."""
    var mods = NativeModules()
    var held = prepared_get(mods, _RSF_RESIDENT_SLOT, model)
    if held is not None:
        var same = held[5] is release
        for i in range(5):  # small-loop(the five fitted arrays): identity check of the record
            if held[i] is not sources[i]:
                same = False
        if same:
            return held
    var offsets = _opt_admit(sources[0], "<i4", "_offsets", RSF_WHO, context)
    var colid = _opt_admit(sources[1], "<i4", "_colid", RSF_WHO, context)
    var quesval = _opt_admit(sources[2], "<f4", "_quesval", RSF_WHO, context)
    var left = _opt_admit(sources[3], "<i4", "_left", RSF_WHO, context)
    var curves = _opt_admit(sources[4], "<f4", "_curves", RSF_WHO, context)
    var slots = _opt_int(family_raw_get_or(model, "_slots", PythonObject(None)), "_slots", RSF_WHO, context)
    var n_trees = offsets.shape[0] - 1
    var nodes = colid.shape[0]
    if quesval.shape[0] != nodes or left.shape[0] != nodes or curves.shape[0] != nodes * 2 * slots:
        raise Error("ValueError: " + RSF_WHO + ": the fitted arrays do not agree")
    var rw: List[Int] = [n_trees, slots, nodes]
    var handle = neural_descriptor_execute(provider, RSF_OP_RESIDENT,
                                           [offsets.addr, colid.addr, quesval.addr, left.addr, curves.addr], rw,
                                           List[Float64]())
    var capsule = resident_capsule(release, handle)
    var record = Python.tuple(sources[0], sources[1], sources[2], sources[3], sources[4], release, capsule,
                              PythonObject(handle), PythonObject(n_trees), PythonObject(nodes))
    prepared_put(mods, _RSF_RESIDENT_SLOT, model, record)
    _ = offsets^
    _ = colid^
    _ = quesval^
    _ = left^
    _ = curves^
    return record


def _run(provider: PythonObject, op: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises:
    _ = neural_descriptor_execute(provider, op, addresses, ints, floats)


@always_inline
def _f32(addr: Int) -> MutPointer[Float32, MutUntrackedOrigin]:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr)


def _rows(source: PythonObject, what: String, context: PythonObject) raises -> AdmittedBuf:
    """X as C-order float32 rows (n, d)."""
    var x = _opt_admit(source, "<f4", what, RSF_WHO, context)
    if len(x.shape) != 2:
        raise Error("ValueError: " + RSF_WHO + ": " + what + " must be two-dimensional (n_samples, n_features), got "
                    + String(len(x.shape)) + " dimensions")
    return x^


def _column(source: PythonObject, n: Int, what: String, context: PythonObject) raises -> AdmittedBuf:
    var v = _opt_admit(source, "<f4", what, RSF_WHO, context)
    if len(v.shape) != 1 or v.shape[0] != n:
        raise Error("ValueError: " + RSF_WHO + ": " + what + " must hold one value per sample (" + String(n) + ")")
    return v^


def _features_fraction(v: PythonObject, d: Int, context: PythonObject) raises -> Float64:
    """scikit-survival's max_features as the builder's fraction (bindings/forest_config_run.mojo
    `forest_features_fraction`: 'sqrt' the correctly rounded root, 'log2' the pinned `portable_log2_64`)."""
    if v is None:
        return 1.0
    if family_is_str(v):
        var s = String(py=v)
        if s == "sqrt":
            return sqrt(Float64(d)) / Float64(d)
        if s == "log2":
            return portable_log2_64(Float64(max(2, d))) / Float64(d)
        raise Error("ValueError: " + RSF_WHO + ": max_features must be 'sqrt', 'log2', None, an int or a float in "
                    + "(0, 1], got '" + s + "'")
    var b = native_loaded_module("builtins")
    if Bool(py=py_call(b.isinstance, v, b.int)) and not Bool(py=py_call(b.isinstance, v, b.bool)):
        var k = _opt_int(v, "max_features", RSF_WHO, context)
        if k < 1 or k > d:
            raise Error("ValueError: " + RSF_WHO + ": max_features=" + String(k) + " is outside [1, " + String(d)
                        + "]")
        return Float64(k) / Float64(d)
    var x = _opt_real(v, "max_features", RSF_WHO, context)
    if not (x > Float64(0) and x <= Float64(1)):
        raise Error("ValueError: " + RSF_WHO + ": max_features must be in (0, 1] as a float, got " + String(x))
    return x


def _copy_out(src_addr: Int, count: Int, typestr: String, context: PythonObject) raises -> PythonObject:
    """A new Array of `count` words (4 bytes each) holding the first `count` words at `src_addr` (PACK)."""
    var buf = admitted_unfilled([count], typestr, context)
    if count > 0:
        unsafe_memcpy(dest=_f32(buf.addr), src=_f32(src_addr), count=count)
    return buf.keep


def _rsf_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: model, X, y, n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features, bootstrap,
    max_samples, random_state, n_bins, max_leaf_nodes, min_impurity_decrease, numeric_mode, device."""
    # the settings first
    var n_trees = _opt_int(args[3], "n_estimators", RSF_WHO, context)
    var max_depth = RSF_MAX_WORD
    if args[4] is not None:
        max_depth = _opt_int(args[4], "max_depth", RSF_WHO, context)
    var min_split = _opt_int(args[5], "min_samples_split", RSF_WHO, context)
    var min_leaf = _opt_int(args[6], "min_samples_leaf", RSF_WHO, context)
    var bootstrap = _opt_flag(args[8], "bootstrap", RSF_WHO, context)
    var seed = 0
    if args[10] is not None:
        seed = _opt_int(args[10], "random_state", RSF_WHO, context)
    var n_bins = _opt_int(args[11], "n_bins", RSF_WHO, context)
    var max_leaves = 0
    if args[12] is not None:
        max_leaves = _opt_int(args[12], "max_leaf_nodes", RSF_WHO, context)
    var min_impurity = _opt_real(args[13], "min_impurity_decrease", RSF_WHO, context)
    if n_trees < 1 or n_trees > 100000:
        raise Error("ValueError: " + RSF_WHO + ": n_estimators must be in [1, 100000], got " + String(n_trees))
    if max_depth < 0 or max_depth > RSF_MAX_WORD:
        raise Error("ValueError: " + RSF_WHO + ": max_depth must be None or a nonnegative int")
    if min_split < 2:
        raise Error("ValueError: " + RSF_WHO + ": min_samples_split must be at least 2, got " + String(min_split))
    if min_leaf < 1:
        raise Error("ValueError: " + RSF_WHO + ": min_samples_leaf must be at least 1, got " + String(min_leaf))
    if seed < 0 or seed > RSF_MAX_WORD:
        raise Error("ValueError: " + RSF_WHO + ": random_state must be None or an int in [0, 2^31 - 1]")
    if n_bins < 2 or n_bins > 1024:
        raise Error("ValueError: " + RSF_WHO + ": n_bins must be in [2, 1024], got " + String(n_bins))
    if args[12] is not None and max_leaves < 2:
        raise Error("ValueError: " + RSF_WHO + ": max_leaf_nodes must be None or at least 2")
    if not (min_impurity >= Float64(0)):
        raise Error("ValueError: " + RSF_WHO + ": min_impurity_decrease must be nonnegative")
    # the data
    var x = _rows(args[1], "X", context)
    var n = x.shape[0]
    var d = x.shape[1]
    var y = args[2]
    var dtype = family_raw_get_or(y, "dtype", PythonObject(None))
    var names = PythonObject(None)
    if dtype is not None:
        names = family_raw_get_or(dtype, "names", PythonObject(None))
    if names is None or len(names) != 2:
        raise Error("ValueError: " + RSF_WHO + ": y must be a structured array with two fields, the event indicator "
                    + "then the time (sksurv.util.Surv.from_arrays), got " + family_type_name(y))
    var ev_src = y[names[0]]
    var tm_src = y[names[1]]
    var ev = _column(ev_src, n, "y's event field", context)
    var tm = _column(tm_src, n, "y's time field", context)
    var any_event = False
    var ep = _f32(ev.addr)
    var tp = _f32(tm.addr)
    for i in range(n):  # driver-loop: over the samples (admission of the event and time words)
        var e = ep[i]
        if not (e == Float32(0) or e == Float32(1)):
            raise Error("ValueError: " + RSF_WHO + ": the event field must hold 0/1 or False/True (sample "
                        + String(i) + ")")
        var t = tp[i]
        if not (t == t) or t == _inf32() or t == -_inf32():
            raise Error("ValueError: " + RSF_WHO + ": the time field must be finite (sample " + String(i) + ")")
        if e == Float32(1):
            any_event = True
    if not any_event:
        raise Error("ValueError: " + RSF_WHO + ": all samples are censored")
    var max_samples = Float64(1)
    if args[9] is not None:
        var b = native_loaded_module("builtins")
        if Bool(py=py_call(b.isinstance, args[9], b.int)) and not Bool(py=py_call(b.isinstance, args[9], b.bool)):
            var k = _opt_int(args[9], "max_samples", RSF_WHO, context)
            if k < 1 or k > n:
                raise Error("ValueError: " + RSF_WHO + ": max_samples=" + String(k) + " is outside [1, " + String(n)
                            + "]")
            max_samples = Float64(k) / Float64(n)
        else:
            max_samples = _opt_real(args[9], "max_samples", RSF_WHO, context)
            if not (max_samples > Float64(0) and max_samples <= Float64(1)):
                raise Error("ValueError: " + RSF_WHO + ": max_samples must be in (0, 1] as a float")
    var max_features = _features_fraction(args[7], d, context)
    var provider = _provider(args, context)
    # RUN 1: the event-time grid and the class codes
    var times = admitted_unfilled([n], "<f4", context)
    var codes = admitted_unfilled([n], "<i4", context)
    var ginfo = admitted_unfilled([GI_LEN], "<f4", context)
    _run(provider, RSF_OP_GRID, [tm.addr, ev.addr, times.addr, codes.addr, ginfo.addr], [n], List[Float64]())
    var T = Int(_f32(ginfo.addr)[GI_T])
    var slots = T + 1
    var bound = rsf_node_bound(n, max_depth, max_leaves, min_leaf, bootstrap, max_samples)
    var cap = n_trees * bound
    if cap * 2 * slots > RSF_MAX_WORD:
        raise Error("ValueError: " + RSF_WHO + ": the forest's leaf curves could hold " + String(cap * 2 * slots)
                    + " words, above " + String(RSF_MAX_WORD) + "; raise min_samples_leaf, lower max_depth or "
                    + "n_estimators")
    var offsets = admitted_unfilled([n_trees + 1], "<i4", context)
    var colid = admitted_unfilled([cap], "<i4", context)
    var quesval = admitted_unfilled([cap], "<f4", context)
    var left = admitted_unfilled([cap], "<i4", context)
    var curves = admitted_unfilled([cap * 2 * slots], "<f4", context)
    var finfo = admitted_unfilled([FI_LEN], "<f4", context)
    var ints: List[Int] = [n, d, slots, n_trees, max_depth, max_leaves, n_bins, min_leaf, min_split,
                           1 if bootstrap else 0, seed, RSF_STREAMS, RSF_BATCH, bound]
    var floats: List[Float64] = [max_features, max_samples, min_impurity]
    # RUN 2: the forest
    _run(provider, RSF_OP_FIT, [x.addr, codes.addr, offsets.addr, colid.addr, quesval.addr, left.addr, curves.addr,
                                finfo.addr], ints, floats)
    # PACK: the fitted arrays at their exact sizes
    var nodes = Int(_f32(finfo.addr)[FI_NODES])
    var model = args[0]
    # the previous fit's device copy goes now, not at the next predict (lane care-2-trees)
    var drop_mods = NativeModules()
    prepared_drop(drop_mods, _RSF_RESIDENT_SLOT, model)
    py_setattr(model, "unique_times_", _copy_out(times.addr, T, "<f4", context))
    py_setattr(model, "n_features_in_", PythonObject(d))
    py_setattr(model, "_offsets", offsets.keep)
    py_setattr(model, "_colid", _copy_out(colid.addr, nodes, "<i4", context))
    py_setattr(model, "_quesval", _copy_out(quesval.addr, nodes, "<f4", context))
    py_setattr(model, "_left", _copy_out(left.addr, nodes, "<i4", context))
    py_setattr(model, "_curves", _copy_out(curves.addr, nodes * 2 * slots, "<f4", context))
    py_setattr(model, "_slots", PythonObject(slots))
    _ = x^
    _ = ev^
    _ = tm^
    _ = codes^
    _ = ginfo^
    _ = finfo^
    return model


def _rsf_predict(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: model, X, which, return_array, numeric_mode, device."""
    var model = args[0]
    var off_src = family_raw_get_or(model, "_offsets", PythonObject(None))
    if off_src is None:
        raise Error("ValueError: This RandomSurvivalForest instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")
    var which = _opt_int(args[2], "which", RSF_WHO, context)
    if which < RSF_PREDICT_RISK or which > RSF_PREDICT_SURVIVAL:
        raise Error("RuntimeError: " + RSF_WHO + ": unknown prediction " + String(which))
    if not _opt_flag(args[3], "return_array", RSF_WHO, context):
        raise Error("NotImplementedError: " + RSF_WHO + ": return_array=False (step-function objects) is not "
                    + "available; the values at unique_times_ are returned as an array")
    var x = _rows(args[1], "X", context)
    var n = x.shape[0]
    var d = x.shape[1]
    var d_fit = _opt_int(family_raw_get_or(model, "n_features_in_", PythonObject(None)), "n_features_in_", RSF_WHO,
                         context)
    if d != d_fit:
        raise Error("ValueError: " + RSF_WHO + ": X has " + String(d) + " features, but the forest was fitted with "
                    + String(d_fit))
    var slots = _opt_int(family_raw_get_or(model, "_slots", PythonObject(None)), "_slots", RSF_WHO, context)
    var T = slots - 1
    var chf = admitted_unfilled([n, max(T, 0)], "<f4", context)
    var surv = admitted_unfilled([n, max(T, 0)], "<f4", context)
    var risk = admitted_unfilled([n], "<f4", context)
    var binding = _binding(args, context)
    var provider = _table(binding)
    # the one output this call returns (survx/rsf_words.mojo PW_OUTPUTS): the device column downloads only it
    var outputs = RSF_OUT_RISK
    if which == RSF_PREDICT_CHF:
        outputs = RSF_OUT_CHF
    elif which == RSF_PREDICT_SURVIVAL:
        outputs = RSF_OUT_SURV
    var sources: List[PythonObject] = [
        off_src,
        family_raw_get_or(model, "_colid", PythonObject(None)),
        family_raw_get_or(model, "_quesval", PythonObject(None)),
        family_raw_get_or(model, "_left", PythonObject(None)),
        family_raw_get_or(model, "_curves", PythonObject(None)),
    ]
    # THE RESIDENT MODEL (lane care-2-trees, 2026-12-02): an image with the resident store (the device image exports
    # `x_survx_rsf_release`) keeps the fitted model on the device across calls; only X goes up. Before, every call
    # uploaded the five fitted arrays (nodes x 2 x slots curve floats: tens of MB for a large forest). The host
    # image reads the host arrays in place (operation 3).
    var release = family_raw_get_or(binding, "x_survx_rsf_release", PythonObject(None))
    if release is not None:
        var held = _rsf_resident_record(model, provider, release, sources, context)
        var qw: List[Int] = [n, d, Int(py=held[8]), slots, Int(py=held[9]), outputs, Int(py=held[7])]
        _run(provider, RSF_OP_PREDICT_RESIDENT, [x.addr, chf.addr, surv.addr, risk.addr], qw, List[Float64]())
        # the record (and so its capsule) is held through the call: the device copy cannot go under it
        _ = held^
    else:
        var offsets = _opt_admit(sources[0], "<i4", "_offsets", RSF_WHO, context)
        var colid = _opt_admit(sources[1], "<i4", "_colid", RSF_WHO, context)
        var quesval = _opt_admit(sources[2], "<f4", "_quesval", RSF_WHO, context)
        var left = _opt_admit(sources[3], "<i4", "_left", RSF_WHO, context)
        var curves = _opt_admit(sources[4], "<f4", "_curves", RSF_WHO, context)
        var n_trees = offsets.shape[0] - 1
        var nodes = colid.shape[0]
        var ints: List[Int] = [n, d, n_trees, slots, nodes, outputs]
        _run(provider, RSF_OP_PREDICT, [x.addr, offsets.addr, colid.addr, quesval.addr, left.addr, curves.addr,
                                        chf.addr, surv.addr, risk.addr], ints, List[Float64]())
        _ = offsets^
        _ = colid^
        _ = quesval^
        _ = left^
        _ = curves^
    _ = x^
    if which == RSF_PREDICT_CHF:
        return chf.keep
    if which == RSF_PREDICT_SURVIVAL:
        return surv.keep
    return risk.keep


def _rsf_get_params(args: PythonObject) raises -> PythonObject:
    """`get_params()`: args = (model, names); {name: value} for the constructor's names, in their order (lane
    no-python-runtime, 2026-12-02: was a Python comprehension)."""
    var b = native_loaded_module("builtins")
    if len(args) != 2:
        raise Error("TypeError: " + RSF_WHO + ".get_params takes (model, names)")
    var model = args[0]
    var names = args[1]
    var out = py_call(b.dict)
    var missing = py_call(b.object)
    for i in range(len(names)):  # small-loop(the constructor's parameter names)
        var name = names[i]
        var value = family_raw_get_or(model, String(py=name), missing)
        if value is missing:
            raise Error("TypeError: " + RSF_WHO + ".get_params: the instance has no parameter attribute "
                        + String(py_call(b.repr, name)))
        py_setitem(out, name, value)
    return out


def _rsf_set_params(args: PythonObject) raises -> PythonObject:
    """`set_params(**params)`: args = (model, names, params); scikit-learn's refusal of an unknown name, before any
    attribute changes (lane no-python-runtime, 2026-12-02: was a Python loop and check)."""
    var b = native_loaded_module("builtins")
    if len(args) != 3:
        raise Error("TypeError: " + RSF_WHO + ".set_params takes (model, names, params)")
    var model = args[0]
    var names = args[1]
    var params = args[2]
    var keys = py_call(b.list, params)
    var count = len(keys)
    for i in range(count):  # small-loop(the given parameters: checked first)
        if not py_contains(names, keys[i]):
            raise Error("ValueError: Invalid parameter " + String(py_call(b.repr, keys[i]))
                        + " for estimator RandomSurvivalForest")
    for i in range(count):  # small-loop(the given parameters)
        py_setattr(model, String(py=keys[i]), params[keys[i]])
    return model


def x_survx_rsf_operation(operation: Int, var args: PythonObject, context: PythonObject) raises -> PythonObject:
    if operation == RSF_DOOR_GET_PARAMS:
        return _rsf_get_params(args)
    if operation == RSF_DOOR_SET_PARAMS:
        return _rsf_set_params(args)
    classical_connect_numpy(context)
    if operation == RSF_DOOR_FIT:
        return _rsf_fit(args, context)
    if operation == RSF_DOOR_PREDICT:
        return _rsf_predict(args, context)
    raise Error("RuntimeError: " + RSF_WHO + ": unknown operation " + String(operation))


def x_survx_rsf_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_survx_rsf_call(op, args, context)`: the estimator's one native call."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        if len(call) != 3:
            raise Error("TypeError: x_survx_rsf_call takes (op, args, context)")
        var op = Int(py=call[0])
        var result = x_survx_rsf_operation(op, call[1], call[2])
        return result.steal_data()
    except error:
        return _python_error(error)
