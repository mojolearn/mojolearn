# SPDX-License-Identifier: Apache-2.0
"""RobustScaler's public operations as UNPACK -> RUN -> PACK (lane typed-core-L1, 2026-12-04, on the MaxAbsScaler
template; the contract is docs/plans/TYPED_CORE.md).

    UNPACK  the fitted and constructor fields, the image's entries and capability bits from the estimator's device
            route, X as an x_prep record (`PinnedArray`), quantile_range as two Float64 (`_quantiles`, with the
            admission of bindings/robust_native_unpack.mojo)
    RUN     x_prep/robust_native_run.mojo: the quantile route, the range refusals, the arena layout, the programs, the
            feature-count refusal. The native member (core/prep_member.mojo) and the native checks build the same
            plans.
    PACK    `robust_fit_pack` (the fitted fields), the transform's output array

Names are held keys (bindings/robust_keys_unpack.mojo, generated from tools/keys_tables/robust.keys), the operation
is one code (`py_op_code`), the builtin types one slot fetch (bindings/py_scalars.mojo), and the error classes the
one ladder (bindings/py_error_raise.mojo).
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem, py_contains, py_item
from bindings.py_keys import py_op_code
from bindings.py_scalars import builtin_types, read_int_or, read_str_choice, BuiltinTypes
from bindings.py_error_raise import (
    native_error_raise_ctx, ERR_NOT_FITTED_CTX, ERR_WARNING_CTX, ERR_TYPE, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
)
from bindings.py_array_desc import PinnedArray, pinned_xprep
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.
from bindings.classical_attributes_door import classical_connect_numpy, classical_check_layout, classical_getattribute
from bindings.classical_arrays_door import classical_typed, classical_is_array, classical_input
from providers.python.linear_metadata_boundary_door import classical_is_fitted
from bindings.classical_exceptions_door import classical_not_fitted_class
from bindings.sequential_admission_door import sequential_admit_value
from bindings.x_prep_native_inputs_door import _target
from bindings.scaler_native_door import _ptr
from x_prep.robust_native_run import (
    robust_select_route, robust_range_valid, robust_unit_refuse, robust_fill_fractions, robust_fit_plan,
    robust_fit_device_scratch, robust_fit_program, robust_check_features, robust_apply_large, robust_apply_plan, robust_apply_program,
)
from bindings.p3_prep_fitted_unpack import prep_fitted_vector
from bindings.scaler_lifecycle_native_door import scaler_entries, _public_result, scaler_requested_mode
from bindings.x_prep_native_owner_run import xprep_r3
from bindings.x_prep_native_owner_door import xprep_storage, xprep_take, xprep_values, xprep_run_caps
from gemm.f16_widen import f16_bits_to_f32
from bindings.py_optional import py_or_none, py_present
from bindings.scaler_route_unpack import (
    scaler_route_context, scaler_route_clear, scaler_device_admit, scaler_route_vendor_used, scaler_route_numeric_mode_used, scaler_route_held,
    scaler_held_flags, scaler_held_caps, ScalerHeld, SCALER_CAP_RUN_OUT, SCALER_CAP_RUN_SCRATCH,
)
from bindings.robust_keys_unpack import (
    robust_keys, RobustKeys, ROBUST_OPN_INIT, ROBUST_OPN_GET_PARAMS, ROBUST_OPN_VENDOR_USED, ROBUST_OPN_SET_PARAMS,
    ROBUST_OPN_IS_FITTED, ROBUST_OPN_FIT, ROBUST_OPN_FIT_TRANSFORM, ROBUST_OPN_TRANSFORM, ROBUST_OPN_NUMERIC_MODE_USED,
)
from bindings.robust_native_unpack import (
    _number,
    _quantile_array,
    _truth,
)

comptime _KEYS = UnsafePointer[RobustKeys, MutUntrackedOrigin]
comptime _TYPES = UnsafePointer[BuiltinTypes, MutUntrackedOrigin]
#: The classes this door's errors raise (its ladder before the conversion: these, else ValueError).
comptime _ROBUST_ERRORS = ERR_NOT_FITTED_CTX | ERR_WARNING_CTX | ERR_TYPE | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME


# ---------------------------------------------------------------- UNPACK

def _quantiles(value: PythonObject, context: PythonObject, nk: _KEYS) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var cls = py_type(value)
    var source = value
    if classical_is_array(value,context):
        var shape = py_call(py_item(py_item(context, nk[].k_array_fields), nk[].k_shape),value,py_item(context, nk[].k_array_class))
        var dtype = py_call(py_item(py_item(context, nk[].k_array_fields), nk[].k_dtype),value,py_item(context, nk[].k_array_class))
        var order = py_call(py_item(py_item(context, nk[].k_array_fields), nk[].k_order),value,py_item(context, nk[].k_array_class))
        if py_type(dtype) is not b.str:
            raise Error("TypeError: RobustScaler quantile Array dtype must be native metadata")
        if py_type(shape) is not b.tuple or len(shape) != 1 or py_type(shape[0]) is not b.int or py_type(order) is not b.str or (String(order) != "C" and String(order) != "F"):
            raise Error("TypeError: RobustScaler quantile Array shape and order must be native metadata")
        var code = String(dtype)
        if code != "<f2" and code != "<f4" and code != "<f8" and code != "<i1" and code != "<i4" and code != "<i8" and code != "<u1" and code != "<u2" and code != "<u4":
            raise Error("TypeError: RobustScaler quantile Array requires supported numeric storage")
        source = py_call(py_item(py_item(context, nk[].k_array_fields), nk[].k__mv),value,py_item(context, nk[].k_array_class))
        if py_type(source) is not b.memoryview:
            raise Error("TypeError: RobustScaler quantile Array requires a native memoryview")
        sequential_admit_value(source,context)
        if py_get(context,nk[].k_ndarray) is not None:
            source = classical_input(value,context)
        elif code == "<f2":
            if String(source.format) != "H":
                raise Error("TypeError: RobustScaler half quantile Array requires native half-word storage")
            if len(source) != 2:
                raise Error("RobustScaler quantile_range must contain two values")
            return Python.tuple(Float64(f16_bits_to_f32(UInt16(Int(py=source[0])))),Float64(f16_bits_to_f32(UInt16(Int(py=source[1])))))
    if py_type(source) is b.memoryview:
        # Admission checks the exact exporter before any native buffer
        # acquisition/release or element access. Object/structured formats
        # are refused before they can produce callback-bearing scalars.
        sequential_admit_value(source,context)
        var format = String(source.format)
        if format.byte_length() == 2 and (format.startswith("@") or format.startswith("=") or format.startswith("<") or format.startswith(">") or format.startswith("!")):
            var scalar_format = String(format[byte=1:2])
            format = scalar_format
        if format != "?" and format != "b" and format != "B" and format != "h" and format != "H" and format != "i" and format != "I" and format != "l" and format != "L" and format != "q" and format != "Q" and format != "n" and format != "N" and format != "e" and format != "f" and format != "d":
            raise Error("TypeError: RobustScaler quantile buffers require native numeric formats")
        if Int(py=source.ndim) != 1:
            raise Error("TypeError: RobustScaler quantile_range requires one-dimensional scalar metadata")
        if py_get(context,nk[].k_ndarray) is not None:
            # Native ndarray buffer access also preserves half and endian
            # formats that CPython memoryview scalar indexing cannot read.
            source = classical_input(source,context)
    if py_type(source) is py_get(context,nk[].k_ndarray):
        _quantile_array(source,context)
    elif cls is not b.list and cls is not b.tuple and cls is not b.range and cls is not b.str and cls is not b.bytes and cls is not b.memoryview and cls is not py_get(context,nk[].k_ndarray):
        if not classical_is_array(value,context):
            raise Error("TypeError: RobustScaler quantile_range requires native sequence metadata")
    if len(source) != 2:
        raise Error("RobustScaler quantile_range must contain two values")
    return Python.tuple(_number(source[0],context),_number(source[1],context))


def robust_select_unpack(mode: PythonObject, entries: PythonObject, context: PythonObject, nk: _KEYS) raises -> Bool:
    """The quantile route's four words, each read only when the ones before it hold (the door's order before the
    conversion); RUN `robust_select_route` decides."""
    var fast = String(mode) == "fast"
    var qselect = fast and Bool(py=py_item(context, nk[].k_robust_qselect))
    var host_column = qselect and py_contains(entries, nk[].k_x_prep_host_column)
    var metal = False
    if qselect and not host_column:
        var vendor = py_get(entries, nk[].k_x_prep_vendor)
        metal = vendor is not None and String(py_call(vendor)) == "metal"
    return robust_select_route(fast, qselect, host_column, metal)


def robust_range_refuse(given: PythonObject) raises:
    """The refusal of a quantile_range outside [0, 100] (RUN `robust_range_valid` decided it). Only an exact builtin
    sequence of builtin scalars is shown by repr on this error path; an ndarray repr would run NumPy's Python
    formatting."""
    var b = native_loaded_module("builtins")
    if py_type(given) is b.tuple or py_type(given) is b.list:
        var safe = True
        for k in range(2):  # small-loop(params: the two admitted quantile metadata values)
            var cls = py_type(given[k])
            safe = safe and (cls is b.float or cls is b.int or cls is b.bool or cls is b.str or cls is b.bytes)
        if safe:
            raise Error("mojolearn: invalid quantile range " + String(py_call(b.repr,given)))
    raise Error("mojolearn: invalid quantile range")


# ---------------------------------------------------------------- PACK

def robust_fit_pack(fields: PythonObject, arena: PythonObject, center: Int, scale: Int, d: Int, centering: Bool,
                    scaling: Bool, mode: PythonObject, output_context: PythonObject, nk: _KEYS) raises:
    """The fitted fields (center_ and scale_ taken from the arena words RUN placed them at); a refit forgets the
    feature names of an earlier fit."""
    py_setitem(fields, nk[].k_center_, xprep_take(arena[0], center, d, 0, output_context) if centering else PythonObject(None))
    py_setitem(fields, nk[].k_scale_, xprep_take(arena[0], scale, d, 0, output_context) if scaling else PythonObject(None))
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    py_setitem(fields, nk[].k_n_features_in_, d)
    py_setitem(fields, nk[].k__mojolearn_fitted, True)
    if py_contains(fields, nk[].k_feature_names_in_):
        _ = py_call(fields.pop, nk[].k_feature_names_in_)


# ---------------------------------------------------------------- the operations

def robust_fit(model: PythonObject, source: PythonObject, target: PythonObject, context: PythonObject,
               project: Bool = False) raises -> PythonObject:
    """The fit; with `project` (fit_transform) the transform's affine stage
    runs in the fit's own program on the X it already uploaded and the
    scaled X is returned (None when the output is large enough for the
    device output region, which the separate transform keeps)."""
    var nk = robust_keys()
    var fields = py_fields(model)
    # UNPACK. The selection, the image's capability bits and its transport entry come from the estimator's device
    # route, resolved once per estimator (bindings/scaler_route_unpack.mojo).
    var mode = scaler_requested_mode(fields, context)
    var entries = scaler_entries(model, mode, context)
    var held = scaler_route_held(model, entries)
    var x = pinned_xprep(xprep_values(source, entries, context))
    var n = x.desc.rows
    var d = x.desc.cols
    _target(target, n, context)
    var given = py_item(fields, nk[].k_quantile_range)
    var quantiles = _quantiles(given, context, nk)
    var lo = Float64(py=quantiles[0])
    var hi = Float64(py=quantiles[1])
    if not robust_range_valid(lo, hi):  # RUN: the interval
        robust_range_refuse(given)
    var unit = _truth(py_item(fields, nk[].k_unit_variance), context)
    robust_unit_refuse(unit, lo, hi)  # RUN
    var centering = _truth(py_item(fields, nk[].k_with_centering), context)
    var scaling = _truth(py_item(fields, nk[].k_with_scaling), context)
    var select = robust_select_unpack(mode, entries, context, nk)
    # RUN: the layout and the program (x_prep/robust_native_run.mojo), then the transport run. The capability bits
    # are read only after the layout's Int32 bound refusal and only when the layout has scratch words, as before.
    var work = xprep_r3("work")
    var plan = robust_fit_plan(n, d, work, select, project, False)
    if plan.scratch > 0 and (scaler_held_flags(held, entries) & (SCALER_CAP_RUN_OUT | SCALER_CAP_RUN_SCRATCH)) != 0:
        robust_fit_device_scratch(plan)
    var arena = xprep_storage(plan.arena, context)
    var output_context = py_item(context, nk[].k_output_context)
    var fraction_values = classical_typed(Python.tuple(3), "<f4", output_context)
    robust_fill_fractions(_ptr(fraction_values), lo, hi)
    _ = fraction_values  # keep the Python object alive through the native writes above
    var inputs = Python.tuple(Python.tuple(0, x.owner),
                              Python.tuple(plan.fractions, Python.tuple(0, fraction_values, PythonObject(None), 3, 1)))
    var program = List[Int32]()
    robust_fit_program(program, plan, unit, centering, scaling)
    xprep_run_caps(arena, plan.host, plan.scratch, PythonObject(None), 0, program^, inputs, entries, context,
                   scaler_held_caps(held))
    var scaled = xprep_take(arena[0], plan.dest, n, d, output_context) if plan.fused else PythonObject(None)
    # PACK
    robust_fit_pack(fields, arena, plan.center, plan.scale, d, centering, scaling, mode, output_context, nk)
    _ = arena^
    _ = x^
    return scaled if project else model


def robust_transform(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    if not Bool(py=classical_is_fitted(model)):
        _ = classical_not_fitted_class(context)
        raise Error("NotFittedError: This RobustScaler instance is not fitted yet. Call 'fit' with appropriate arguments before using transform.")
    var nk = robust_keys()
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k_n_features_in_):
        raise Error("RuntimeError: mojolearn: this RobustScaler instance is not fitted yet")
    var entries = scaler_entries(model, py_item(fields, nk[].k_numeric_mode_), context)
    var held = scaler_route_held(model, entries)
    var x = pinned_xprep(xprep_values(source, entries, context))
    var n = x.desc.rows
    var d = x.desc.cols
    # UNPACK the fitted words; RUN refuses another width.
    robust_check_features(read_int_or(py_item(fields, nk[].k_n_features_in_), builtin_types(), -1), d)
    var center = py_item(fields, nk[].k_center_)
    var scale = py_item(fields, nk[].k_scale_)
    if center is not None:
        center = prep_fitted_vector(center, context)  # exact fitted Array: no re-admission (p3-prep)
        if Int(py=center.size) != d:
            raise Error("RobustScaler center_ must hold one value per feature")
    if scale is not None:
        scale = prep_fitted_vector(scale, context)  # exact fitted Array: no re-admission (p3-prep)
        if Int(py=scale.size) != d:
            raise Error("RobustScaler scale_ must hold one divisor per feature")
    # RUN: the layout. The capability bits are read only for an output large enough to use the output region.
    var route_out = robust_apply_large(n, d) and (scaler_held_flags(held, entries) & SCALER_CAP_RUN_OUT) != 0
    var plan = robust_apply_plan(n, d, center is not None, scale is not None, route_out)
    var arena = xprep_storage(plan.host, context)
    var output_store = xprep_storage(n*d, context) if plan.dev_out else PythonObject(None)
    var inputs = Python.list()
    _ = py_call(inputs.append, Python.tuple(0, x.owner))
    if center is not None:
        _ = py_call(inputs.append, Python.tuple(plan.center_at, Python.tuple(0, center, PythonObject(None), d, 1)))
    if scale is not None:
        _ = py_call(inputs.append, Python.tuple(plan.scale_at, Python.tuple(0, scale, PythonObject(None), d, 1)))
    var program = List[Int32]()
    robust_apply_program(program, plan)
    xprep_run_caps(arena, plan.host, 0, output_store, n*d if plan.dev_out else 0, program^, inputs, entries, context,
                   scaler_held_caps(held), n*d if robust_apply_large(n, d) else 0)
    # PACK
    var output = xprep_take(output_store[0] if plan.dev_out else arena[0], 0 if plan.dev_out else plan.dest, n, d,
                            py_item(context, nk[].k_output_context))
    _ = arena^
    _ = x^
    return output


def robust_lifecycle_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var model = call[0]
        var nk = robust_keys()
        var operation = py_op_code(nk[].ops, call[1])
        var args = call[2]
        var context = call[3]
        classical_connect_numpy(context)
        classical_check_layout(model, context)
        var fields = py_fields(model)
        var names = Python.tuple(nk[].k_with_centering, nk[].k_with_scaling, nk[].k_quantile_range, nk[].k_copy,
                                 nk[].k_unit_variance)
        # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
        var result = Optional[PythonObject]()
        if operation == ROBUST_OPN_INIT:
            # `device` is the seventh constructor argument (absent from a
            # six-argument caller: this installation's device). Refused in
            # words before any field changes.
            var device = PythonObject(None)
            if len(args) > 6:
                device = args[6]
            scaler_device_admit(device, py_type(model), context)
            for k in range(5):  # small-loop(params: the five stored constructor parameters)
                py_setitem(fields, names[k], args[k])
            py_setitem(fields, nk[].k_numeric_mode, args[5])
            py_setitem(fields, nk[].k_device, device)
            scaler_route_clear(model)
        elif operation == ROBUST_OPN_GET_PARAMS:
            result = Python.dict()
            for k in range(5):  # small-loop(params: the five constructor parameters)
                py_setitem(result.value(), names[k], py_item(fields, names[k]))
            # None on an instance pickled before the parameter existed.
            py_setitem(result.value(), nk[].k_numeric_mode, py_get(fields, nk[].k_numeric_mode))
            py_setitem(result.value(), nk[].k_device, py_get(fields, nk[].k_device))
        elif operation == ROBUST_OPN_VENDOR_USED:
            result = py_present(scaler_route_vendor_used(model, context))
        elif operation == ROBUST_OPN_SET_PARAMS:
            var options = args[0]
            var bt = builtin_types()
            var keys = py_call(bt[].t_list, options)
            # A given `device` is refused in words before the estimator changes.
            scaler_device_admit(py_get(options, nk[].k_device), py_type(model), context)
            for k in range(len(keys)):  # driver-loop: proposed parameter names in caller order
                if read_str_choice(keys[k], bt, "with_centering", "with_scaling", "quantile_range", "copy",
                                   "unit_variance", "numeric_mode", "device") < 0:
                    raise Error("mojolearn: invalid parameter for RobustScaler")
                py_setitem(fields, keys[k], options[keys[k]])
            if len(keys):
                scaler_route_clear(model)
            result = py_present(model)
        elif operation == ROBUST_OPN_IS_FITTED:
            result = py_present(classical_is_fitted(model))
        elif operation == ROBUST_OPN_FIT or operation == ROBUST_OPN_FIT_TRANSFORM:
            var project = operation == ROBUST_OPN_FIT_TRANSFORM
            if project and len(args[2]) != 0:
                raise Error("TypeError: RobustScaler.fit got an unexpected keyword argument")
            if project:
                # An inherited combined method must never silently bypass
                # application overrides or invoke them as Python callbacks.
                var fit = classical_getattribute(model, nk[].k_fit, context)
                var transform = classical_getattribute(model, nk[].k_transform, context)
                var method_type = py_item(context, nk[].k_robust_method_type)
                if py_type(fit) is not method_type or py_type(transform) is not method_type:
                    raise Error("TypeError: native fit_transform requires native fit and transform; call application operations explicitly")
                if (fit.__func__ is not py_item(context, nk[].k_robust_fit_method)
                        or transform.__func__ is not py_item(context, nk[].k_robust_transform_method)):
                    raise Error("TypeError: native fit_transform cannot invoke Python estimator overrides; call application operations explicitly")
            # The estimator's route (bindings/scaler_route_unpack.mojo):
            # the process's context or the CPU one of `device="cpu"`. One
            # record read and one pointer compare per data operation.
            var run = scaler_route_context(model, context)
            result = py_present(robust_fit(model, args[0], args[1], run, project))
            if project:
                if not result:
                    result = py_present(robust_transform(model, args[0], run))
                result = py_present(_public_result(py_or_none(result), run))
        elif operation == ROBUST_OPN_TRANSFORM:
            var run = scaler_route_context(model, context)
            result = py_present(_public_result(robust_transform(model, args[0], run), run))
        elif operation == ROBUST_OPN_NUMERIC_MODE_USED:
            # `numeric_mode_used()` (lane mode-readback-2): the tier word of the
            # x_prep image of this estimator's route, the image `vendor_used`
            # reads. Tested after every older operation: none of them pays it.
            result = py_present(scaler_route_numeric_mode_used(model, context))
        else:
            raise Error("unknown native RobustScaler operation")
        return py_or_none(result).steal_data()
    except error:
        # Input/target admission is the same native preparation shared with
        # MaxAbsScaler. Keep this estimator's public diagnostic identity.
        return native_error_raise_ctx(Error(String(error).replace("MaxAbsScaler", "RobustScaler")), _ROBUST_ERRORS,
                                      args_ptr, 3)
