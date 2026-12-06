# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE DOOR OF bindings/mojolearn/_survx_rsf.py (lane nf-portfolio-rsf, 2026-12-01): RandomSurvivalForest.fit, its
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
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_balanced import py_call, py_setattr, py_setitem, py_contains
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.admitted_input_unpack import AdmittedBuf, admitted_unfilled
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.family_common_unpack import family_type_name, family_is_str
from bindings.family_raw_attr_pack import family_raw_get_or
from bindings.optimize_door import _opt_int, _opt_real, _opt_flag, _opt_admit
from bindings.py_error_raise import native_error_raise_ctx, ERR_TYPE, ERR_RUNTIME, ERR_IMPORT, ERR_NOT_IMPLEMENTED, ERR_NOT_FITTED_CTX
from bindings.native_prepared_owner_unpack import prepared_get, prepared_put, prepared_drop
from bindings.native_resident_capsule_pack import resident_capsule
from survx.rsf_run import (
    RSF_WHO, RSF_FEATURES_ALL, rsf_features_word, rsf_features_fraction, rsf_features_count, rsf_features_real,
    RSF_MAX_WORD, RSF_PREDICT_RISK, RSF_PREDICT_CHF, RSF_PREDICT_SURVIVAL, rsf_check_settings, rsf_check_labels,
    rsf_samples_count, rsf_samples_real, rsf_fit_plan, rsf_fit_refuse, rsf_fit_ints, rsf_fit_floats,
    rsf_unique_times, rsf_fit_nodes, rsf_curve_words, rsf_check_which, rsf_check_return_array, rsf_check_features,
    rsf_outputs, rsf_check_fitted, rsf_check_rows, rsf_check_column,
)
from core.function_device import function_device_default
from bindings.function_device_boundary_door import function_device_admit
from bindings.estimator_binding_pyapi_door import estimator_binding_device
from bindings.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from survx.rsf_words import (
    RSF_OPERATIONS, RSF_OP_GRID, RSF_OP_FIT, RSF_OP_PREDICT, RSF_OP_RESIDENT, RSF_OP_PREDICT_RESIDENT,
    RSF_NATIVE_ABI_NAME, GI_T, GI_LEN, FI_LEN,
)
from bindings.py_c_entry import c_entry_args
from bindings.family_image_vendor_pack import family_image_vendor

comptime RSF_DOOR_FIT = 1
comptime RSF_DOOR_PREDICT = 2
comptime RSF_DOOR_GET_PARAMS = 3
comptime RSF_DOOR_SET_PARAMS = 4
comptime RSF_DOOR_VENDOR_USED = 5
#: The prediction words (RSF_PREDICT_*), RSF_MAX_WORD and the builder's defaults live in RUN survx/rsf_run.mojo.

comptime RSF_BINDING = "_mojolearn_x_survx_rsf"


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
    rsf_check_fitted(nodes, quesval.shape[0], left.shape[0], curves.shape[0], slots)  # RUN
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
    rsf_check_rows(len(x.shape), what)  # RUN
    return x^


def _column(source: PythonObject, n: Int, what: String, context: PythonObject) raises -> AdmittedBuf:
    var v = _opt_admit(source, "<f4", what, RSF_WHO, context)
    rsf_check_column(len(v.shape), v.shape[0] if len(v.shape) == 1 else -1, n, what)  # RUN
    return v^


def _features_fraction(v: PythonObject, d: Int, context: PythonObject) raises -> Float64:
    """UNPACK of scikit-survival's max_features (None, 'sqrt', 'log2', an int or a float); RUN
    (survx/rsf_run.mojo) codes the word, makes the fraction and the range refusals."""
    if v is None:
        return rsf_features_fraction(RSF_FEATURES_ALL, d)
    if family_is_str(v):
        return rsf_features_fraction(rsf_features_word(String(py=v)), d)
    var b = native_loaded_module("builtins")
    if Bool(py=py_call(b.isinstance, v, b.int)) and not Bool(py=py_call(b.isinstance, v, b.bool)):
        return rsf_features_count(_opt_int(v, "max_features", RSF_WHO, context), d)
    return rsf_features_real(_opt_real(v, "max_features", RSF_WHO, context))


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
    rsf_check_settings(n_trees, max_depth, min_split, min_leaf, seed, n_bins, args[12] is not None, max_leaves,
                       min_impurity)  # RUN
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
    rsf_check_labels(ev.addr, tm.addr, n)  # RUN
    var max_samples = Float64(1)
    if args[9] is not None:
        var b = native_loaded_module("builtins")
        if Bool(py=py_call(b.isinstance, args[9], b.int)) and not Bool(py=py_call(b.isinstance, args[9], b.bool)):
            max_samples = rsf_samples_count(_opt_int(args[9], "max_samples", RSF_WHO, context), n)  # RUN
        else:
            max_samples = rsf_samples_real(_opt_real(args[9], "max_samples", RSF_WHO, context))  # RUN
    var max_features = _features_fraction(args[7], d, context)
    var provider = _provider(args, context)
    # RUN 1: the event-time grid and the class codes
    var times = admitted_unfilled([n], "<f4", context)
    var codes = admitted_unfilled([n], "<i4", context)
    var ginfo = admitted_unfilled([GI_LEN], "<f4", context)
    _run(provider, RSF_OP_GRID, [tm.addr, ev.addr, times.addr, codes.addr, ginfo.addr], [n], List[Float64]())
    var T = rsf_unique_times(_f32(ginfo.addr)[GI_T])  # RUN
    var plan = rsf_fit_plan(n, d, T, n_trees, max_depth, max_leaves, n_bins, min_leaf, min_split, bootstrap, seed,
                            max_samples)  # RUN
    rsf_fit_refuse(plan)  # RUN
    var slots = plan.slots
    var cap = plan.cap
    var offsets = admitted_unfilled([n_trees + 1], "<i4", context)
    var colid = admitted_unfilled([cap], "<i4", context)
    var quesval = admitted_unfilled([cap], "<f4", context)
    var left = admitted_unfilled([cap], "<i4", context)
    var curves = admitted_unfilled([cap * 2 * slots], "<f4", context)
    var finfo = admitted_unfilled([FI_LEN], "<f4", context)
    var ints = rsf_fit_ints(plan)  # RUN
    var floats = rsf_fit_floats(max_features, max_samples, min_impurity)  # RUN
    # RUN 2: the forest
    _run(provider, RSF_OP_FIT, [x.addr, codes.addr, offsets.addr, colid.addr, quesval.addr, left.addr, curves.addr,
                                finfo.addr], ints, floats)
    # PACK: the fitted arrays at their exact sizes
    var nodes = rsf_fit_nodes(finfo.addr)  # RUN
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
    py_setattr(model, "_curves", _copy_out(curves.addr, rsf_curve_words(nodes, slots), "<f4", context))
    py_setattr(model, "_slots", PythonObject(slots))
    # The five output buffers the PACK above copies from live to here (lane tfix-a, 2026-12-05): each was last
    # named as `buf.addr` in its `_copy_out` call, so ASAP destruction could free its array before the copy read it,
    # and the fitted `_colid` / `_left` held freed memory (children 0, feature 51 of 3: predict looped in `rsf_walk`
    # or read out of bounds).
    _ = times^
    _ = colid^
    _ = quesval^
    _ = left^
    _ = curves^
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
        raise Error("NotFittedError: This RandomSurvivalForest instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")
    var which = _opt_int(args[2], "which", RSF_WHO, context)
    rsf_check_which(which)  # RUN
    rsf_check_return_array(_opt_flag(args[3], "return_array", RSF_WHO, context))  # RUN
    var x = _rows(args[1], "X", context)
    var n = x.shape[0]
    var d = x.shape[1]
    var d_fit = _opt_int(family_raw_get_or(model, "n_features_in_", PythonObject(None)), "n_features_in_", RSF_WHO,
                         context)
    rsf_check_features(d, d_fit)  # RUN
    var slots = _opt_int(family_raw_get_or(model, "_slots", PythonObject(None)), "_slots", RSF_WHO, context)
    var T = slots - 1
    var chf = admitted_unfilled([n, max(T, 0)], "<f4", context)
    var surv = admitted_unfilled([n, max(T, 0)], "<f4", context)
    var risk = admitted_unfilled([n], "<f4", context)
    var binding = _binding(args, context)
    var provider = _table(binding)
    # the one output this call returns (survx/rsf_words.mojo PW_OUTPUTS): the device column downloads only it
    var outputs = rsf_outputs(which)  # RUN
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


def _rsf_vendor_used(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`vendor_used()`: args = (model, numeric_mode, device). The vendor word of the binding fit and predict run on
    for these words (`_binding`, the one selection every operation makes; "cpu" for the CPU image) (lane PYFIX-E,
    2026-12-05). Metadata, no input."""
    if len(args) != 3:
        raise Error("TypeError: " + RSF_WHO + ".vendor_used takes (model, numeric_mode, device)")
    var binding = _binding(args, context)
    return family_image_vendor(binding, "x_survx_rsf")


def x_survx_rsf_operation(operation: Int, var args: PythonObject, context: PythonObject) raises -> PythonObject:
    if operation == RSF_DOOR_GET_PARAMS:
        return _rsf_get_params(args)
    if operation == RSF_DOOR_SET_PARAMS:
        return _rsf_set_params(args)
    if operation == RSF_DOOR_VENDOR_USED:
        return _rsf_vendor_used(args, context)
    classical_connect_numpy(context)
    if operation == RSF_DOOR_FIT:
        return _rsf_fit(args, context)
    if operation == RSF_DOOR_PREDICT:
        return _rsf_predict(args, context)
    raise Error("RuntimeError: " + RSF_WHO + ": unknown operation " + String(operation))


def x_survx_rsf_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_survx_rsf_call(op, args, context)`: the estimator's one native call."""
    try:
        var call = c_entry_args(args_ptr, 3, "TypeError: x_survx_rsf_call takes (op, args, context)")
        var op = Int(py=call[0])
        var result = x_survx_rsf_operation(op, call[1], call[2])
        return result.steal_data()
    except error:
        # optimize_door `_python_error`'s classes, plus a `NotFittedError:` refusal raised as the context's (item 2 of
        # the call) `active_not_fitted_class`, scikit-survival's NotFittedError (lane tfix-c, 2026-12-05).
        return native_error_raise_ctx(error, ERR_TYPE | ERR_RUNTIME | ERR_IMPORT | ERR_NOT_IMPLEMENTED | ERR_NOT_FITTED_CTX,
                                      args_ptr, 2)
