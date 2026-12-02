# SPDX-License-Identifier: Apache-2.0
# MaxAbsScaler owns its existing x_prep program and complete public operation.
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem, py_contains
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.
from bindings.classical_attributes_door import classical_connect_numpy, classical_check_layout
from bindings.classical_arrays_door import classical_address, classical_typed
from providers.python.linear_metadata_boundary_door import classical_is_fitted
from bindings.classical_exceptions_door import classical_not_fitted_class
from bindings.causal_exception_unpack import causal_borrowed_item, causal_set_exception
from bindings.scaler_native_door import _input, _ptr, _copy_row
from core.preprocessing_program import prep_program_stage as _stage
from x_prep.maxabs_native_run import _maxabs_fit_program
from bindings.p3_prep_fitted_unpack import prep_fitted_vector
from bindings.scaler_lifecycle_native_door import scaler_entries, _public_result, scaler_requested_mode
from bindings.x_prep_native_inputs_door import _target, _values
from bindings.x_prep_native_owner_run import xprep_r3
from bindings.x_prep_native_owner_door import xprep_storage, xprep_take, xprep_values, xprep_run_caps
from core.scaler_fit_impl import scaler_refuse_infinite
from bindings.py_optional import py_or_none, py_present
from bindings.scaler_route_unpack import (
    scaler_route_context, scaler_route_clear, scaler_device_admit, scaler_route_vendor_used, scaler_route_numeric_mode_used, scaler_route_held,
    scaler_held_flags, scaler_held_caps, ScalerHeld, SCALER_CAP_RUN_OUT, SCALER_CAP_RUN_SCRATCH,
    SCALER_CAP_MAXABS_DIRECT,
)


def maxabs_fit(model: PythonObject, source: PythonObject, target: PythonObject, context: PythonObject,
               project: Bool = False) raises -> PythonObject:
    """The fit; with `project` (fit_transform) the transform's affine stage
    runs in the fit's own program on the X it already uploaded, and the
    scaled X is returned (None when this route cannot carry it: the direct
    Apple fast entry, or an output large enough for the device output
    region, which the separate transform keeps)."""
    var fields = py_fields(model)
    var mode = scaler_requested_mode(fields,context)
    # The selection, the image's capability bits and its transport entry
    # come from the estimator's device route, resolved once per estimator
    # (bindings/scaler_route_unpack.mojo): two record reads in place of the
    # dictionary reads, mode probes and by-name capability reads per fit.
    var entries = scaler_entries(model,mode,context)
    var held = scaler_route_held(model,entries)
    var flags = scaler_held_flags(held,entries)
    var direct = PythonObject(None)
    if (flags & SCALER_CAP_MAXABS_DIRECT) != 0:
        direct = py_get(entries,"x_prep_maxabs_fit_direct")
    # The existing Apple fast direct entry owns its upload; retain that
    # route, including its host row materialization. Other routes preserve
    # the established device rows, resident cache and scratch transports.
    var values = PythonObject(None)
    if direct is not None:
        var dense = _values(source,context,True)
        values = Python.tuple(0,dense,PythonObject(None),dense.shape[0],dense.shape[1])
    else:
        values = xprep_values(source,entries,context)
    var n = Int(py=values[3])
    var d = Int(py=values[4])
    _target(target,n,context)
    var maximum = PythonObject(None)
    var scale = PythonObject(None)
    var fused = False
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var scaled = Optional[PythonObject]()
    if direct is not None:
        var output = classical_typed(Python.tuple(2*d),"<f4",context["output_context"])
        _ = py_call(direct,classical_address(values[1]),classical_address(output),Python.list(n,d))
        _ = output  # keep the Python object alive through the native call above
        maximum = _copy_row(_ptr(output),d,context)
        _ = output  # keep the Python object alive through the native call above
        scale = _copy_row(_ptr(output)+d,d,context)
        _ = output  # keep the Python object alive through the native call above
        _ = output^
    else:
        # Existing row blocks are 2048 rows, independent of benchmark shapes.
        # TOMBSTONE: MOJOLEARN_XPREP_BLOCKED (unmeasured run-time arm; the blocked folds are the only route where the image has them) deleted 2026-12-02 by lane/owed-deletions; code recoverable at f40496d988.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XPREP_BLOCKED.patch
        var blocks = (n+2047)//2048
        var work = xprep_r3("work")
        var scratch = 5*blocks*d if work else 0
        var host = n*d+2*d+(0 if work else 5*blocks*d)
        # fit_transform: the scaled X takes n*d words after the fit's host
        # words. The same affine stage, operands and order the transform
        # program runs, so the words are the same.
        fused = project and n*d < 134217728
        var dest = host
        if fused:
            host += n*d
        if host+scratch > 2147483647:
            raise Error("x_prep: the program exceeds the native Int32 indexing bound")
        var device_scratch = scratch > 0 and (flags & (SCALER_CAP_RUN_OUT | SCALER_CAP_RUN_SCRATCH)) != 0
        var arena = xprep_storage(host+(0 if device_scratch else scratch),context)
        var sc = n*d
        var program = List[Int32]()
        var ma = _maxabs_fit_program(program,True,work,fused,n,d,blocks,host,sc,dest)
        xprep_run_caps(arena,host,scratch,PythonObject(None),0,program^,Python.tuple(Python.tuple(0,values)),entries,context,scaler_held_caps(held))
        maximum = xprep_take(arena[0],ma,d,0,context["output_context"])
        scale = xprep_take(arena[0],sc,d,0,context["output_context"])
        if fused:
            scaled = py_present(xprep_take(arena[0],dest,n,d,context["output_context"]))
        _ = arena^
    # scikit-learn refuses an infinite input (NaN alone is allowed); the
    # native column maxima of |X| are infinite exactly for those columns.
    scaler_refuse_infinite(_ptr(maximum),d,"ValueError: Input X contains infinity or a value too large for dtype('float64').")
    _ = maximum  # keep the Python object alive through the native call above
    py_setitem(fields,"max_abs_",maximum)
    py_setitem(fields,"scale_",scale)
    py_setitem(fields,"n_features_in_",d)
    py_setitem(fields,"n_samples_seen_",n)
    py_setitem(fields,"numeric_mode_",mode)
    py_setitem(fields,"_mojolearn_fitted",True)
    if py_contains(fields,"feature_names_in_"):
        _ = py_call(fields.pop,"feature_names_in_")
    if project and not scaled:
        # fit_transform without the fused projection (the direct entry, or
        # n*d >= 2^27): the transform runs on the values prepared above.
        return _maxabs_apply(fields,values^,entries,held,context)
    _ = values^
    if project:
        return scaled.value()
    return model


def maxabs_transform(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    if not Bool(py=classical_is_fitted(model)):
        _ = classical_not_fitted_class(context)
        raise Error("NotFittedError: This MaxAbsScaler instance is not fitted yet. Call 'fit' with appropriate arguments before using transform.")
    var fields = py_fields(model)
    if not py_contains(fields,"n_features_in_"):
        raise Error("RuntimeError: mojolearn: this MaxAbsScaler instance is not fitted yet")
    var entries = scaler_entries(model,fields["numeric_mode_"],context)
    var held = scaler_route_held(model,entries)
    var values = xprep_values(source,entries,context)
    return _maxabs_apply(fields,values,entries,held,context)


def _maxabs_apply(fields: PythonObject, var values: PythonObject, entries: PythonObject, held: ScalerHeld,
                  context: PythonObject) raises -> PythonObject:
    # The transform program over already prepared `values` (the transform's
    # own, or the ones fit_transform's fit prepared: X is not validated,
    # converted and uploaded a second time, p3-prep).
    var n = Int(py=values[3])
    var d = Int(py=values[4])
    if py_type(fields["n_features_in_"]) is not native_loaded_module("builtins").int or Int(py=fields["n_features_in_"]) != d:
        raise Error("MaxAbsScaler input feature count differs from fit")
    var scale = fields["scale_"]
    if scale is not None:
        scale = prep_fitted_vector(scale,context)  # exact fitted Array: no re-admission (p3-prep)
        if Int(py=scale.size) != d:
            raise Error("MaxAbsScaler scale_ must hold one divisor per feature")
    var dest = n*d+(d if scale is not None else 0)
    if dest+n*d > 2147483647:
        raise Error("x_prep: the program exceeds the native Int32 indexing bound")
    # TOMBSTONE: MOJOLEARN_XPREP_FAST_OUT_OFF (NOISE: B kept large outputs as host words on a binding with an output region; A/B abn9 NVIDIA L40S, 48 cells 0.91-1.13 arm/base, median 1.00) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_XPREP_FAST_OUT_OFF.patch; record in docs/TOMBSTONES.md.
    var dev_out = n*d >= 134217728 and (scaler_held_flags(held,entries) & SCALER_CAP_RUN_OUT) != 0
    var host = dest+(0 if dev_out else n*d)
    var arena = xprep_storage(host,context)
    var output_store = xprep_storage(n*d,context) if dev_out else PythonObject(None)
    var inputs = Python.list(Python.tuple(0,values))
    if scale is not None:
        _ = py_call(inputs.append,Python.tuple(n*d,Python.tuple(0,scale,PythonObject(None),d,1)))
    var program = List[Int32]()
    _stage(program,3,n*d,0,n*d,d,-1,n*d if scale is not None else -1,dest)
    xprep_run_caps(arena,host,0,output_store,n*d if dev_out else 0,program^,inputs,entries,context,scaler_held_caps(held),n*d if n*d >= 134217728 else 0)
    var output = xprep_take(output_store[0] if dev_out else arena[0],0 if dev_out else dest,n,d,context["output_context"])
    _ = arena^
    _ = values^
    return output


def maxabs_lifecycle_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var model = call[0]
        var operation = String(call[1])
        var args = call[2]
        var context = call[3]
        classical_connect_numpy(context)
        classical_check_layout(model,context)
        var fields = py_fields(model)
        # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
        var result = Optional[PythonObject]()
        if operation == "init":
            # `device` is the third constructor argument (absent from a
            # two-argument caller: this installation's device). Refused in
            # words before any field changes.
            var device = PythonObject(None)
            if len(args) > 2:
                device = args[2]
            scaler_device_admit(device,py_type(model),context)
            py_setitem(fields,"copy",args[0])
            py_setitem(fields,"numeric_mode",args[1])
            py_setitem(fields,"device",device)
            scaler_route_clear(model)
        elif operation == "get_params":
            # `numeric_mode` and `device` read None on an instance pickled
            # before the parameter existed.
            var params = Python.dict(copy=fields["copy"])
            py_setitem(params,"numeric_mode",py_get(fields,"numeric_mode"))
            py_setitem(params,"device",py_get(fields,"device"))
            result = params
        elif operation == "vendor_used":
            result = py_present(scaler_route_vendor_used(model,context))
        elif operation == "set_params":
            var options = args[0]
            var builtins = native_loaded_module("builtins")
            var string_type = builtins.str
            var names = py_call(builtins.list,options)
            # A given `device` is refused in words before the estimator changes.
            scaler_device_admit(py_get(options,"device"),py_type(model),context)
            for k in range(len(names)):  # driver-loop: proposed parameter names, in declared order
                if py_type(names[k]) is not string_type or (String(names[k]) != "copy" and String(names[k]) != "numeric_mode" and String(names[k]) != "device"):
                    raise Error("mojolearn: invalid parameter for MaxAbsScaler")
                py_setitem(fields,names[k],options[names[k]])
            if len(names):
                scaler_route_clear(model)
            result = py_present(model)
        elif operation == "is_fitted":
            result = py_present(classical_is_fitted(model))
        elif operation == "fit" or operation == "fit_transform":
            if operation == "fit_transform" and len(args[2]) != 0:
                raise Error("TypeError: MaxAbsScaler.fit got an unexpected keyword argument")
            # The estimator's route (bindings/scaler_route_unpack.mojo):
            # the process's context or the CPU one of `device="cpu"`. One
            # record read and one pointer compare per data operation.
            var run = scaler_route_context(model,context)
            result = py_present(maxabs_fit(model,args[0],args[1],run,operation == "fit_transform"))
            if operation == "fit_transform":
                if not result:
                    result = py_present(maxabs_transform(model,args[0],run))
                result = py_present(_public_result(py_or_none(result),run))
        elif operation == "transform":
            var run = scaler_route_context(model,context)
            result = py_present(_public_result(maxabs_transform(model,args[0],run),run))
        elif operation == "numeric_mode_used":
            # `numeric_mode_used()` (lane mode-readback-2): the tier word of the
            # x_prep image of this estimator's route, the image `vendor_used`
            # reads. Tested after every older operation: none of them pays it.
            result = py_present(scaler_route_numeric_mode_used(model,context))
        else:
            raise Error("unknown native MaxAbsScaler operation")
        return py_or_none(result).steal_data()
    except error:
        if String(error).startswith("NotFittedError:") or String(error).startswith("DataConversionWarning:"):
            try:
                ref cpy = Python().cpython()
                var context = cpy.PyTuple_GetItem(args_ptr,3)
                var warning = String(error).startswith("DataConversionWarning:")
                var cls = causal_borrowed_item(context,"warning_category" if warning else "active_not_fitted_class")
                return causal_set_exception(error_without_class(error,"DataConversionWarning" if warning else "NotFittedError"),cls)
            except nested:
                return raise_python_exception(nested)
        if String(error).startswith("TypeError:"):
            return raise_python_exception(error_without_class(error,"TypeError"),ExceptionType.TypeError)
        if String(error).startswith("AttributeError:"):
            return raise_python_exception(error_without_class(error,"AttributeError"),ExceptionType("PyExc_AttributeError"))
        if String(error).startswith("ImportError:"):
            return raise_python_exception(error_without_class(error,"ImportError"),ExceptionType("PyExc_ImportError"))
        if String(error).startswith("RuntimeError:"):
            return raise_python_exception(error_without_class(error,"RuntimeError"),ExceptionType("PyExc_RuntimeError"))
        return raise_python_exception(error_without_class(error,"ValueError"),ExceptionType.ValueError)
