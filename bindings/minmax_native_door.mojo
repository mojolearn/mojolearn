# SPDX-License-Identifier: Apache-2.0
# MinMaxScaler's door: parameters, archives and the lifecycle. Its data operations (fit, fit_transform,
# partial_fit, transform, inverse_transform) are UNPACK -> member_call -> PACK over the Scaler member
# (providers/python/scaler_minmax_public_door.mojo, lane pyout-w4-L6 wave 4b); the explicit host class's
# transform stays here (`minmax_transform`: its kernel is a compiled Python entry, no scaler table). The
# configuration and selection helpers live in bindings/minmax_configuration_unpack.mojo.
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import raise_python_exception
from bindings.py_scalars import builtin_types, read_int
from bindings.py_error_raise import native_error_raise, ERR_PENDING, ERR_TYPE, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME
from bindings.scaler_native_run import scaler_check_features
from bindings.native_error_class import error_without_class
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_contains, py_setattr
from bindings.native_loaded_module_door import NativeModules
from bindings.native_prepared_owner_unpack import prepared_get, prepared_put
from bindings.mode_metadata_native_door import _fields
from bindings.classical_attributes_door import classical_connect_numpy, classical_check_layout
from bindings.classical_arrays_door import classical_address, classical_typed
from bindings.classical_exceptions_door import classical_not_fitted_class
from bindings.causal_exception_unpack import causal_borrowed_item, causal_set_exception
from providers.python.preprocessing_input_pyapi_door import ScalerInputSnapshot, scaler_operation_input
from bindings.scaler_native_door import _ptr, scaler_transform_calls, ScalerDoorCalls
from core.scaler_core import ScalerTransformSpec, scaler_transform_rows, scaler_transform_rows_valid, scaler_transform_core
from bindings.scaler_lifecycle_native_door import _fitted, _write_back, _public_result
from bindings.minmax_configuration_unpack import _configuration, _features, _minmax_entries, _statistic
from providers.python.scaler_minmax_public_door import (
    minmax_public_fit, minmax_public_partial_fit, minmax_public_transform,
)
from bindings.minmax_metadata_unpack import _flag
from bindings.minmax_metadata_pack import minmax_range_pair
from bindings.minmax_archive_native_unpack import minmax_archive_load, minmax_archive_save
from bindings.py_optional import py_or_none, py_present
from bindings.minmax_keys_unpack import (
    minmax_keys, MINMAX_OPN_INIT, MINMAX_OPN_GET_PARAMS, MINMAX_OPN_SET_PARAMS, MINMAX_OPN_IS_FITTED, MINMAX_OPN_FIT,
    MINMAX_OPN_PARTIAL_FIT, MINMAX_OPN_FIT_TRANSFORM, MINMAX_OPN_TRANSFORM, MINMAX_OPN_SAVE, MINMAX_OPN_LOAD,
    MINMAX_OPN_VENDOR_USED, MINMAX_OPN_NUMERIC_MODE_USED,
)
from bindings.py_keys import py_op_code
from bindings.scaler_route_unpack import (
    scaler_route_context, scaler_route_clear, scaler_device_admit, scaler_route_vendor_used,
    scaler_route_numeric_mode_used,
)
from bindings.py_balanced import py_item
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.

comptime F32P = MutPointer[Float32, MutUntrackedOrigin]
#: The classes MinMaxScaler's lifecycle raises after its NotFittedError (its ladder before the conversion: these,
#: else ValueError).
comptime _MINMAX_ERRORS = ERR_PENDING | ERR_TYPE | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME


comptime _ROWS_SLOT = "minmax_transform_rows_v1"


def minmax_rows(calls: ScalerDoorCalls, min_value: PythonObject, scale_value: PythonObject, d: Int,
                context: PythonObject) raises -> List[Float32]:
    """UNPACK the fitted min_ / scale_ rows and RUN the core's derived-rows
    program; shared by the public transform and the shard worker."""
    var center = _statistic(min_value,d,"min_",context)
    var spread = _statistic(scale_value,d,"scale_",context)
    var rows = scaler_transform_rows(calls, Int(py=classical_address(center)), Int(py=classical_address(spread)), d, True, True)
    _ = center  # keep the Python objects alive through the native call above
    _ = spread
    return rows^


def minmax_initialize(model: PythonObject, args: PythonObject) raises -> PythonObject:
    var fields = _fields(model)
    var names = Python.tuple("feature_range","copy","clip","numeric_mode")
    for k in range(4):  # small-loop(params: constructor metadata)
        py_setitem(fields,names[k],args[k])
    return PythonObject(None)


# TOMBSTONE: `_fit_fill` moved to core/scaler_core.mojo `scaler_minmax_fit_core` (lane
# scaler-typed-core, 2026-11-12); the NaN fill runs once there for the door and the shard worker.


def minmax_transform(model: PythonObject, source: PythonObject, inverse: Bool, context: PythonObject) raises -> PythonObject:
    return minmax_transform(model, source, inverse, context, PythonObject(None), PythonObject(None))


def minmax_transform(model: PythonObject, source: PythonObject, inverse: Bool, context: PythonObject,
                     input_cache: PythonObject) raises -> PythonObject:
    return minmax_transform(model, source, inverse, context, input_cache, PythonObject(None))


def minmax_transform(model: PythonObject, source: PythonObject, inverse: Bool, context: PythonObject,
                  input_cache: PythonObject,
                  configuration: PythonObject) raises -> PythonObject:
    var fields = _fields(model)
    var nk = minmax_keys()
    var copy = _flag(py_item(fields, nk[].k_copy),"copy",context) if configuration is None else Bool(py=configuration[3])
    if not _fitted(fields):
        _ = classical_not_fitted_class(context)
        raise Error("NotFittedError: MinMaxScaler is not fitted")
    var mode = py_item(fields, nk[].k_numeric_mode_) if configuration is None else configuration[0]
    var entries = _minmax_entries(model, mode, context)
    var calls = scaler_transform_calls(model, entries, context)  # the explicit host's transform entry
    var snapshot = scaler_operation_input(source, context, input_cache)
    var captured = snapshot.downcast_value_ptr[ScalerInputSnapshot]()
    var values = captured[].values
    var n = captured[].metadata.source.rows
    var d = captured[].metadata.source.cols
    scaler_check_features(_features(fields), d, "MinMaxScaler input feature count differs from fit")  # RUN
    var bounds = minmax_range_pair(py_item(fields, nk[].k_feature_range_),context) if configuration is None else Python.tuple(configuration[1],configuration[2])
    var clip = _flag(py_item(fields, nk[].k_clip_),"clip_",context) if configuration is None else Bool(py=configuration[4])
    var arena = List[Float32](length=7*d+5, fill=0)
    var ap = F32P(unsafe_from_address=Int(arena.unsafe_ptr()))
    # The derived and validated rows of the fitted min_ / scale_ (the stage
    # 264 + 248 program, core `scaler_transform_rows`) are kept per model in
    # the prepared-owner registry (weakly keyed, outside __dict__), keyed by
    # the identity of min_ and scale_, d and the numeric mode (p3-prep). When
    # the record is taken both Arrays are made read-only (hazard class A): an
    # in-place write through the public view raises NumPy's read-only error;
    # replacing min_ or scale_ (refit, partial_fit, load, assignment) misses
    # and rebuilds.
    var mods = NativeModules()
    var min_value = py_item(fields, nk[].k_min_)
    var scale_value = py_item(fields, nk[].k_scale_)
    var held = prepared_get(mods, _ROWS_SLOT, model)
    if (held is not None and held[0] is min_value and held[1] is scale_value and Int(py=held[3]) == d
            and String(held[4]) == String(mode)):
        unsafe_memcpy(dest=ap, src=_ptr(held[2]), count=7*d+5)
        _ = held  # keep the Python object alive through the copy above
    else:
        arena = minmax_rows(calls, min_value, scale_value, d, context)
        ap = F32P(unsafe_from_address=Int(arena.unsafe_ptr()))
        if scaler_transform_rows_valid(ap, d):
            var rows = classical_typed(Python.tuple(7*d+5), "<f4", py_item(context, nk[].k_output_context))
            unsafe_memcpy(dest=_ptr(rows), src=ap, count=7*d+5)
            _ = rows  # keep the Python object alive through the copy above
            py_setattr(min_value, "_readonly", PythonObject(True))
            py_setattr(scale_value, "_readonly", PythonObject(True))
            prepared_put(mods, _ROWS_SLOT, model, Python.tuple(min_value, scale_value, rows, d, String(mode)))
    var output = classical_typed(Python.tuple(n,d), "<f4", py_item(context, nk[].k_output_context))
    # RUN: the typed core (statistic refusals, kernel, NaN fill and restore,
    # overflow refusal).
    scaler_transform_core(calls, ScalerTransformSpec(True, inverse, True, True, clip,
                                                     Float32(Float64(py=bounds[0])), Float32(Float64(py=bounds[1]))),
                          ap, _ptr(values), n, d, _ptr(output))
    _ = arena^
    return _write_back(source, values, output, copy, context, snapshot)



def minmax_lifecycle_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var all = PythonObject(from_borrowed=args_ptr)
        var model = all[0]
        var nk = minmax_keys()
        var operation = py_op_code(nk[].ops, all[1])
        var args = all[2]
        var root = all[3]
        var context = root
        var b = builtin_types()
        var is_class = py_type(model) is b[].t_type
        var cls = model if is_class else py_type(model)
        if py_type(cls) is not b[].t_type:
            raise Error("TypeError: native MinMaxScaler refuses Python metaclass hooks")
        if not is_class and (operation == MINMAX_OPN_FIT or operation == MINMAX_OPN_PARTIAL_FIT
                or operation == MINMAX_OPN_FIT_TRANSFORM or operation == MINMAX_OPN_TRANSFORM):
            # A data operation runs in the estimator's route
            # (bindings/scaler_route_unpack.mojo): the process's
            # context, the CPU one of `device="cpu"`, or an explicit Host*
            # class's own. One record read and one pointer compare; the
            # route's first resolution reads `device` and the host table.
            context = scaler_route_context(model, root)
        else:
            # Parameter, archive and class-level operations compute nothing
            # on a device: the explicit host table by class, as before.
            var host = py_get(py_item(context, nk[].k_scaler_host_contexts),cls)
            if host is not None:
                context = host
        classical_connect_numpy(context)
        classical_check_layout(model,context)
        # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
        var result = Optional[PythonObject]()
        if operation == MINMAX_OPN_INIT:
            # `device` is the fifth constructor argument (absent from a
            # four-argument caller: this installation's device). Refused in
            # words before any field changes.
            var device = PythonObject(None)
            if len(args) > 4:
                device = args[4]
            scaler_device_admit(device, cls, root)
            result = py_present(minmax_initialize(model,args))
            py_setitem(_fields(model), nk[].k_device, device)
            scaler_route_clear(model)
        elif operation == MINMAX_OPN_GET_PARAMS:
            var fields = _fields(model)
            var params = Python.dict(feature_range=py_item(fields, nk[].k_feature_range),copy=py_item(fields, nk[].k_copy),clip=py_item(fields, nk[].k_clip),numeric_mode=py_item(fields, nk[].k_numeric_mode))
            # None on an instance built before the parameter existed.
            py_setitem(params, nk[].k_device, py_get(fields, nk[].k_device))
            result = params
        elif operation == MINMAX_OPN_VENDOR_USED:
            result = py_present(scaler_route_vendor_used(model, root))
        elif operation == MINMAX_OPN_SET_PARAMS:
            var fields = _fields(model)
            var options = args[0]
            if py_type(options) is not b[].t_dict:
                raise Error("TypeError: MinMaxScaler parameters require an ordinary keyword dictionary")
            var names = py_call(b[].t_list,options)
            var known = Python.tuple(nk[].k_feature_range,nk[].k_copy,nk[].k_clip,nk[].k_numeric_mode,nk[].k_device)
            for k in range(len(names)):  # driver-loop: proposed estimator parameter names
                if py_type(names[k]) is not b[].t_str or not py_contains(known,names[k]):
                    raise Error("Invalid MinMaxScaler parameters")
            if len(names):
                var device = py_get(options,nk[].k_device,py_get(fields, nk[].k_device))
                # Refused in words before the estimator changes.
                scaler_device_admit(device, cls, root)
                var values = Python.tuple(py_get(options,nk[].k_feature_range,py_item(fields, nk[].k_feature_range)),py_get(options,nk[].k_copy,py_item(fields, nk[].k_copy)),py_get(options,nk[].k_clip,py_item(fields, nk[].k_clip)),py_get(options,nk[].k_numeric_mode,py_item(fields, nk[].k_numeric_mode)))
                _ = py_call(fields.clear)
                _ = minmax_initialize(model,values)
                py_setitem(fields, nk[].k_device, device)
                scaler_route_clear(model)
            result = py_present(model)
        elif operation == MINMAX_OPN_IS_FITTED:
            result = PythonObject(_fitted(_fields(model)))
        elif operation == MINMAX_OPN_FIT:
            result = py_present(minmax_public_fit(model,args[0],context,PythonObject(None),
                                                  _configuration(_fields(model),context),False))
        elif operation == MINMAX_OPN_PARTIAL_FIT:
            result = py_present(minmax_public_partial_fit(model,args[0],context))
        elif operation == MINMAX_OPN_FIT_TRANSFORM:
            if len(args[2]):
                raise Error("TypeError: MinMaxScaler.fit got an unexpected keyword argument")
            var input_cache = Python.list()
            var configuration = _configuration(_fields(model),context)
            if Bool(py=py_get(context,nk[].k_scaler_explicit_host,False)):
                # The explicit host class: the member's fit, then its own transform (no combined entry).
                _ = minmax_public_fit(model,args[0],context,input_cache,configuration,False)
                result = py_present(minmax_transform(model,args[0],False,context,input_cache,configuration))
            else:
                result = py_present(minmax_public_fit(model,args[0],context,input_cache,configuration,True))
            result = py_present(_public_result(py_or_none(result),context,input_cache))
        elif operation == MINMAX_OPN_TRANSFORM:
            var input_cache = Python.list()
            if Bool(py=py_get(context,nk[].k_scaler_explicit_host,False)):
                result = py_present(minmax_transform(model,args[0],Bool(py=args[1]),context,input_cache))
            else:
                result = py_present(minmax_public_transform(model,args[0],Bool(py=args[1]),context,input_cache,
                                                            PythonObject(None)))
            result = py_present(_public_result(py_or_none(result),context,input_cache))
        elif operation == MINMAX_OPN_SAVE:
            result = py_present(minmax_archive_save(model,args[0],context))
        elif operation == MINMAX_OPN_LOAD:
            # `load(path, device=...)` (gd-verify-view, 2026-11-25): as StandardScaler's load
            # (bindings/scaler_lifecycle_native_door.mojo).
            var device = PythonObject(None)
            if len(args) > 1:
                device = args[1]
            scaler_device_admit(device, cls, root)
            var loaded = minmax_archive_load(model,args[0],context)
            if device is not None:
                py_setitem(_fields(loaded), nk[].k_device, device)
            result = py_present(loaded)
        elif operation == MINMAX_OPN_NUMERIC_MODE_USED:
            # Tested after every older code (lane smoke-fix-attrs): no
            # existing operation pays this compare.
            result = py_present(scaler_route_numeric_mode_used(model, root))
        else:
            raise Error("unknown native MinMaxScaler operation")
        return py_or_none(result).steal_data()
    except error:
        if String(error).startswith("NotFittedError:"):
            # The not-fitted class of the explicit Host* class's own context where it has one (the shared ladder
            # reads the call's context only).
            try:
                ref cpy = Python().cpython()
                var root = cpy.PyTuple_GetItem(args_ptr,3)
                var model = PythonObject(from_borrowed=cpy.PyTuple_GetItem(args_ptr,0))
                var model_cls = py_type(model)
                var hosts = causal_borrowed_item(root,"scaler_host_contexts")
                var host = cpy.PyDict_GetItemWithError(hosts,model_cls._obj_ptr)
                if host:
                    root = host
                var cls = causal_borrowed_item(root,"active_not_fitted_class")
                return causal_set_exception(error_without_class(error,"NotFittedError"),cls)
            except nested:
                return raise_python_exception(nested)
        return native_error_raise(error, _MINMAX_ERRORS)
