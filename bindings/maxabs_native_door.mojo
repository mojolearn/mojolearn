# SPDX-License-Identifier: Apache-2.0
"""MaxAbsScaler's public operations as UNPACK -> RUN -> PACK (the template family of lane typed-core-pilot,
2026-12-04; the contract is docs/plans/TYPED_CORE.md).

    UNPACK  `maxabs_select_unpack` (the mode, the image's entries and capability bits from the estimator's device
            route), `maxabs_x_unpack` (X as an x_prep record, `PinnedArray`), the fitted fields as typed words
    RUN     x_prep/maxabs_native_run.mojo: the route, the arena layout, the program, the refusals. The native member
            (core/prep_member.mojo) and the oracle and native checks build the same plans.
    PACK    `maxabs_fit_pack` (the fitted fields), the transform's output array

Names are held keys (bindings/maxabs_keys_unpack.mojo, generated from tools/keys_tables/maxabs.keys), the operation
is one code (`py_op_code`), the builtin types one slot fetch (bindings/py_scalars.mojo), and the error classes the
one ladder (bindings/py_error_raise.mojo).
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_balanced import py_call, py_type, py_get, py_item, py_fields, py_setitem, py_contains
from bindings.py_keys import py_op_code
from bindings.py_scalars import builtin_types, read_int_or, read_str_choice, BuiltinTypes
from bindings.py_error_raise import (
    native_error_raise_ctx, ERR_NOT_FITTED_CTX, ERR_WARNING_CTX, ERR_TYPE, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
)
from bindings.py_array_desc import PinnedArray, pinned_xprep
from bindings.maxabs_keys_unpack import (
    maxabs_keys, MaxAbsKeys, MAXABS_OPN_INIT, MAXABS_OPN_GET_PARAMS, MAXABS_OPN_VENDOR_USED, MAXABS_OPN_SET_PARAMS,
    MAXABS_OPN_IS_FITTED, MAXABS_OPN_FIT, MAXABS_OPN_FIT_TRANSFORM, MAXABS_OPN_TRANSFORM, MAXABS_OPN_NUMERIC_MODE_USED,
)
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.
from bindings.classical_attributes_door import classical_connect_numpy, classical_check_layout
from bindings.classical_arrays_door import classical_address, classical_typed
from providers.python.linear_metadata_boundary_door import classical_is_fitted
from bindings.classical_exceptions_door import classical_not_fitted_class
from bindings.scaler_native_door import _ptr, _copy_row
from x_prep.maxabs_native_run import (
    maxabs_fit_route, maxabs_fit_plan, maxabs_fit_program, maxabs_fit_refuse, maxabs_check_features,
    maxabs_apply_plan, maxabs_apply_program, maxabs_apply_large, MAXABS_ROUTE_DIRECT,
)
from bindings.p3_prep_fitted_unpack import prep_fitted_vector
from bindings.scaler_lifecycle_native_door import scaler_entries, _public_result, scaler_requested_mode
from bindings.x_prep_native_inputs_door import _target, _values
from bindings.x_prep_native_owner_run import xprep_r3
from bindings.x_prep_native_owner_door import xprep_storage, xprep_take, xprep_values, xprep_run_caps
from bindings.py_optional import py_or_none, py_present
from bindings.scaler_route_unpack import (
    scaler_route_context, scaler_route_clear, scaler_device_admit, scaler_route_vendor_used, scaler_route_numeric_mode_used, scaler_route_held,
    scaler_held_flags, scaler_held_caps, ScalerHeld, SCALER_CAP_RUN_OUT, SCALER_CAP_RUN_SCRATCH,
    SCALER_CAP_MAXABS_DIRECT,
)

comptime _KEYS = UnsafePointer[MaxAbsKeys, MutUntrackedOrigin]
comptime _TYPES = UnsafePointer[BuiltinTypes, MutUntrackedOrigin]
#: The classes this door's errors raise (its ladder before the conversion: these, else ValueError).
comptime _MAXABS_ERRORS = ERR_NOT_FITTED_CTX | ERR_WARNING_CTX | ERR_TYPE | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME


# ---------------------------------------------------------------- UNPACK

struct MaxAbsSelection(Movable):
    """The compiled image a data operation runs on: the mode word, its entries (they pin the image), the route's held
    selection, its capability bits and the image's direct fit entry (None where it publishes none)."""
    var mode: PythonObject
    var entries: PythonObject
    var held: ScalerHeld
    var flags: Int
    var direct: PythonObject

    def __init__(out self, var mode: PythonObject, var entries: PythonObject, held: ScalerHeld, flags: Int,
                 var direct: PythonObject):
        self.mode = mode^
        self.entries = entries^
        self.held = held
        self.flags = flags
        self.direct = direct^


def maxabs_select_unpack(model: PythonObject, fields: PythonObject, context: PythonObject,
                         nk: _KEYS) raises -> MaxAbsSelection:
    """The fit's selection. The selection, the image's capability bits and its transport entry come from the
    estimator's device route, resolved once per estimator (bindings/scaler_route_unpack.mojo): two record reads in
    place of the dictionary reads, mode probes and by-name capability reads per fit."""
    var mode = scaler_requested_mode(fields, context)
    var entries = scaler_entries(model, mode, context)
    var held = scaler_route_held(model, entries)
    var flags = scaler_held_flags(held, entries)
    var direct = PythonObject(None)
    if (flags & SCALER_CAP_MAXABS_DIRECT) != 0:
        direct = py_get(entries, nk[].k_x_prep_maxabs_fit_direct)
    return MaxAbsSelection(mode^, entries^, held, flags, direct^)


def maxabs_x_unpack(source: PythonObject, sel: MaxAbsSelection, route: Int, context: PythonObject) raises -> PinnedArray:
    """X for the fit's route. The direct entry owns its upload: X as host rows (its row materialization); the
    program route keeps the established device rows, resident cache and scratch transports (`xprep_values`)."""
    if route == MAXABS_ROUTE_DIRECT:
        var dense = _values(source, context, True)
        return pinned_xprep(Python.tuple(0, dense, PythonObject(None), dense.shape[0], dense.shape[1]))
    return pinned_xprep(xprep_values(source, sel.entries, context))


# ---------------------------------------------------------------- PACK

def maxabs_fit_pack(fields: PythonObject, maximum: PythonObject, scale: PythonObject, n: Int, d: Int,
                    mode: PythonObject, nk: _KEYS) raises:
    """The fitted fields; a refit forgets the feature names of an earlier fit."""
    py_setitem(fields, nk[].k_max_abs_, maximum)
    py_setitem(fields, nk[].k_scale_, scale)
    py_setitem(fields, nk[].k_n_features_in_, d)
    py_setitem(fields, nk[].k_n_samples_seen_, n)
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    py_setitem(fields, nk[].k__mojolearn_fitted, True)
    if py_contains(fields, nk[].k_feature_names_in_):
        _ = py_call(fields.pop, nk[].k_feature_names_in_)


# ---------------------------------------------------------------- the operations

def maxabs_fit(model: PythonObject, source: PythonObject, target: PythonObject, context: PythonObject,
               project: Bool = False) raises -> PythonObject:
    """The fit; with `project` (fit_transform) the transform's affine stage
    runs in the fit's own program on the X it already uploaded, and the
    scaled X is returned (None when this route cannot carry it: the direct
    Apple fast entry, or an output large enough for the device output
    region, which the separate transform keeps)."""
    var nk = maxabs_keys()
    var fields = py_fields(model)
    # UNPACK
    var sel = maxabs_select_unpack(model, fields, context, nk)
    var route = maxabs_fit_route(sel.direct is not None)  # RUN: the route
    var x = maxabs_x_unpack(source, sel, route, context)
    var n = x.desc.rows
    var d = x.desc.cols
    _target(target, n, context)
    var output_context = py_item(context, nk[].k_output_context)
    var maximum = PythonObject(None)
    var scale = PythonObject(None)
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var scaled = Optional[PythonObject]()
    if route == MAXABS_ROUTE_DIRECT:
        # The image's direct entry writes the maxima and the scale (2*d words).
        var output = classical_typed(Python.tuple(2*d), "<f4", output_context)
        _ = py_call(sel.direct, classical_address(x.owner[1]), classical_address(output), Python.list(n, d))
        _ = output  # keep the Python object alive through the native call above
        maximum = _copy_row(_ptr(output), d, context)
        _ = output  # keep the Python object alive through the native call above
        scale = _copy_row(_ptr(output)+d, d, context)
        _ = output  # keep the Python object alive through the native call above
        _ = output^
    else:
        # RUN: the layout and the program (x_prep/maxabs_native_run.mojo), then the transport run.
        var plan = maxabs_fit_plan(n, d, xprep_r3("work"), project,
                                   (sel.flags & (SCALER_CAP_RUN_OUT | SCALER_CAP_RUN_SCRATCH)) != 0)
        var arena = xprep_storage(plan.arena, context)
        var program = List[Int32]()
        maxabs_fit_program(program, plan)
        xprep_run_caps(arena, plan.host, plan.scratch, PythonObject(None), 0, program^,
                       Python.tuple(Python.tuple(0, x.owner)), sel.entries, context, scaler_held_caps(sel.held))
        maximum = xprep_take(arena[0], plan.ma, d, 0, output_context)
        scale = xprep_take(arena[0], plan.sc, d, 0, output_context)
        if plan.fused:
            scaled = py_present(xprep_take(arena[0], plan.dest, n, d, output_context))
        _ = arena^
    maxabs_fit_refuse(_ptr(maximum), d)  # RUN: the infinite-input refusal
    _ = maximum  # keep the Python object alive through the native call above
    # PACK
    maxabs_fit_pack(fields, maximum, scale, n, d, sel.mode, nk)
    if project and not scaled:
        # fit_transform without the fused projection (the direct entry, or
        # n*d >= 2^27): the transform runs on the values prepared above.
        return _maxabs_apply(fields, x, sel.entries, sel.held, context, nk, builtin_types())
    _ = x^
    if project:
        return scaled.value()
    return model


def maxabs_transform(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    if not Bool(py=classical_is_fitted(model)):
        _ = classical_not_fitted_class(context)
        raise Error("NotFittedError: This MaxAbsScaler instance is not fitted yet. Call 'fit' with appropriate arguments before using transform.")
    var nk = maxabs_keys()
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k_n_features_in_):
        raise Error("RuntimeError: mojolearn: this MaxAbsScaler instance is not fitted yet")
    var entries = scaler_entries(model, py_item(fields, nk[].k_numeric_mode_), context)
    var held = scaler_route_held(model, entries)
    var x = pinned_xprep(xprep_values(source, entries, context))
    return _maxabs_apply(fields, x, entries, held, context, nk, builtin_types())


def _maxabs_apply(fields: PythonObject, x: PinnedArray, entries: PythonObject, held: ScalerHeld,
                  context: PythonObject, nk: _KEYS, bt: _TYPES) raises -> PythonObject:
    # The transform program over already prepared X (the transform's own, or
    # the record fit_transform's fit prepared: X is not validated, converted
    # and uploaded a second time, p3-prep).
    var n = x.desc.rows
    var d = x.desc.cols
    # UNPACK the fitted words; RUN refuses another width.
    maxabs_check_features(read_int_or(py_item(fields, nk[].k_n_features_in_), bt, -1), d)
    var scale = py_item(fields, nk[].k_scale_)
    if scale is not None:
        scale = prep_fitted_vector(scale, context)  # exact fitted Array: no re-admission (p3-prep)
        if Int(py=scale.size) != d:
            raise Error("MaxAbsScaler scale_ must hold one divisor per feature")
    # RUN: the layout. The capability bits are read only for an output large enough to use the output region.
    var route_out = maxabs_apply_large(n, d) and (scaler_held_flags(held, entries) & SCALER_CAP_RUN_OUT) != 0
    var plan = maxabs_apply_plan(n, d, scale is not None, route_out)
    var arena = xprep_storage(plan.host, context)
    var output_store = xprep_storage(n*d, context) if plan.dev_out else PythonObject(None)
    var inputs = Python.list(Python.tuple(0, x.owner))
    if scale is not None:
        _ = py_call(inputs.append, Python.tuple(n*d, Python.tuple(0, scale, PythonObject(None), d, 1)))
    var program = List[Int32]()
    maxabs_apply_program(program, plan)
    xprep_run_caps(arena, plan.host, 0, output_store, n*d if plan.dev_out else 0, program^, inputs, entries, context,
                   scaler_held_caps(held), n*d if maxabs_apply_large(n, d) else 0)
    # PACK
    var output = xprep_take(output_store[0] if plan.dev_out else arena[0], 0 if plan.dev_out else plan.dest, n, d,
                            py_item(context, nk[].k_output_context))
    _ = arena^
    return output


def maxabs_lifecycle_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var model = call[0]
        var nk = maxabs_keys()
        var operation = py_op_code(nk[].ops, call[1])
        var args = call[2]
        var context = call[3]
        classical_connect_numpy(context)
        classical_check_layout(model, context)
        var fields = py_fields(model)
        # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
        var result = Optional[PythonObject]()
        if operation == MAXABS_OPN_INIT:
            # `device` is the third constructor argument (absent from a
            # two-argument caller: this installation's device). Refused in
            # words before any field changes.
            var device = PythonObject(None)
            if len(args) > 2:
                device = args[2]
            scaler_device_admit(device, py_type(model), context)
            py_setitem(fields, nk[].k_copy, args[0])
            py_setitem(fields, nk[].k_numeric_mode, args[1])
            py_setitem(fields, nk[].k_device, device)
            scaler_route_clear(model)
        elif operation == MAXABS_OPN_GET_PARAMS:
            # `numeric_mode` and `device` read None on an instance pickled
            # before the parameter existed.
            var params = Python.dict(copy=py_item(fields, nk[].k_copy))
            py_setitem(params, nk[].k_numeric_mode, py_get(fields, nk[].k_numeric_mode))
            py_setitem(params, nk[].k_device, py_get(fields, nk[].k_device))
            result = params
        elif operation == MAXABS_OPN_VENDOR_USED:
            result = py_present(scaler_route_vendor_used(model, context))
        elif operation == MAXABS_OPN_SET_PARAMS:
            var options = args[0]
            var bt = builtin_types()
            var names = py_call(bt[].t_list, options)
            # A given `device` is refused in words before the estimator changes.
            scaler_device_admit(py_get(options, nk[].k_device), py_type(model), context)
            for k in range(len(names)):  # driver-loop: proposed parameter names, in declared order
                if read_str_choice(names[k], bt, "copy", "numeric_mode", "device") < 0:
                    raise Error("mojolearn: invalid parameter for MaxAbsScaler")
                py_setitem(fields, names[k], options[names[k]])
            if len(names):
                scaler_route_clear(model)
            result = py_present(model)
        elif operation == MAXABS_OPN_IS_FITTED:
            result = py_present(classical_is_fitted(model))
        elif operation == MAXABS_OPN_FIT or operation == MAXABS_OPN_FIT_TRANSFORM:
            var project = operation == MAXABS_OPN_FIT_TRANSFORM
            if project and len(args[2]) != 0:
                raise Error("TypeError: MaxAbsScaler.fit got an unexpected keyword argument")
            # The estimator's route (bindings/scaler_route_unpack.mojo):
            # the process's context or the CPU one of `device="cpu"`. One
            # record read and one pointer compare per data operation.
            var run = scaler_route_context(model, context)
            result = py_present(maxabs_fit(model, args[0], args[1], run, project))
            if project:
                if not result:
                    result = py_present(maxabs_transform(model, args[0], run))
                result = py_present(_public_result(py_or_none(result), run))
        elif operation == MAXABS_OPN_TRANSFORM:
            var run = scaler_route_context(model, context)
            result = py_present(_public_result(maxabs_transform(model, args[0], run), run))
        elif operation == MAXABS_OPN_NUMERIC_MODE_USED:
            # `numeric_mode_used()` (lane mode-readback-2): the tier word of the
            # x_prep image of this estimator's route, the image `vendor_used`
            # reads. Tested after every older operation: none of them pays it.
            result = py_present(scaler_route_numeric_mode_used(model, context))
        else:
            raise Error("unknown native MaxAbsScaler operation")
        return py_or_none(result).steal_data()
    except error:
        return native_error_raise_ctx(error, _MAXABS_ERRORS, args_ptr, 3)
