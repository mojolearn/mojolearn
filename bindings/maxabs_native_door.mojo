# SPDX-License-Identifier: Apache-2.0
"""MaxAbsScaler's public operations. Parameters and lifecycle (init, get_params, set_params, vendor_used,
numeric_mode_used, is_fitted) are read and written here; the data operations (fit, fit_transform, transform) are the
adapter over the Prep member kind 1 (providers/python/prep_maxabs_public_door.mojo: UNPACK -> member_call -> PACK,
the fitted arrays views of the held member state; lane pyout-w4-L6). RUN: core/prep_member.mojo over
x_prep/maxabs_native_run.mojo and the direct fit (x_prep/fastmaxabs.mojo).

Names are held keys (bindings/maxabs_keys_unpack.mojo, generated from tools/keys_tables/maxabs.keys), the operation
is one code (`py_op_code`), the builtin types one slot fetch (bindings/py_scalars.mojo), and the error classes the
one ladder (bindings/py_error_raise.mojo).
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_balanced import py_call, py_type, py_get, py_item, py_fields, py_setitem, py_contains
from bindings.py_keys import py_op_code
from bindings.py_scalars import builtin_types, read_str_choice
from bindings.py_error_raise import (
    native_error_raise_ctx, ERR_NOT_FITTED_CTX, ERR_WARNING_CTX, ERR_TYPE, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
)
from bindings.maxabs_keys_unpack import (
    maxabs_keys, MAXABS_OPN_INIT, MAXABS_OPN_GET_PARAMS, MAXABS_OPN_VENDOR_USED, MAXABS_OPN_SET_PARAMS,
    MAXABS_OPN_IS_FITTED, MAXABS_OPN_FIT, MAXABS_OPN_FIT_TRANSFORM, MAXABS_OPN_TRANSFORM, MAXABS_OPN_NUMERIC_MODE_USED,
)
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.
from bindings.classical_attributes_door import classical_connect_numpy, classical_check_layout
from providers.python.linear_metadata_boundary_door import classical_is_fitted
from bindings.classical_exceptions_door import classical_not_fitted_class
from bindings.scaler_lifecycle_native_door import _public_result
from bindings.py_optional import py_or_none, py_present
from bindings.scaler_route_unpack import (
    scaler_route_context, scaler_route_clear, scaler_device_admit, scaler_route_vendor_used,
    scaler_route_numeric_mode_used,
)
from providers.python.prep_maxabs_public_door import maxabs_public_fit, maxabs_public_transform

#: The classes this door's errors raise (its ladder before the conversion: these, else ValueError).
comptime _MAXABS_ERRORS = ERR_NOT_FITTED_CTX | ERR_WARNING_CTX | ERR_TYPE | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME


# ---------------------------------------------------------------- the data operations
# The door's own fit, transform and pack (`maxabs_select_unpack`, `maxabs_x_unpack`, `maxabs_fit_pack`, `maxabs_fit`,
# `_maxabs_apply`) were replaced by the public adapter over the Prep member kind 1
# (providers/python/prep_maxabs_public_door.mojo; lane pyout-w4-L6): the same routes (the direct fit where the image
# ships it, else the x_prep program), the same plans, programs and refusals, run by core/prep_member.mojo.
# Recoverable at f2ed0dbf1e.


def maxabs_transform(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    if not Bool(py=classical_is_fitted(model)):
        _ = classical_not_fitted_class(context)
        raise Error("NotFittedError: This MaxAbsScaler instance is not fitted yet. Call 'fit' with appropriate arguments before using transform.")
    var nk = maxabs_keys()
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k_n_features_in_):
        raise Error("RuntimeError: mojolearn: this MaxAbsScaler instance is not fitted yet")
    return maxabs_public_transform(model, fields, source, context)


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
            result = py_present(maxabs_public_fit(model, fields, args[0], args[1], run, project))
            if project:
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
