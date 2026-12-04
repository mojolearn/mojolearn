# SPDX-License-Identifier: Apache-2.0
"""RobustScaler's public door: the ADAPTER over the Prep member (lane pyout-L6, 2026-12-04; was the typed door of
lane typed-core-L1 on the MaxAbsScaler template, docs/plans/TYPED_CORE.md).

    parameters  init / get_params / set_params / is_fitted / vendor_used / numeric_mode_used: the estimator's fields
                and its device route (bindings/scaler_route_unpack.mojo), as before.
    data        fit / fit_transform / transform: the route context, the door's refusals that precede any data
                (fit_transform's override test, transform's not-fitted words), then
                providers/python/prep_public_member_door.mojo: UNPACK (route, X, y, the family's admission
                providers/python/member_prep_boundary_door.mojo) -> the Prep member (core/prep_member.mojo kind 0,
                `_fit_robust` / `_transform_robust`: x_prep/robust_native_run.mojo plans and programs over the x_prep
                transport) -> PACK (`prep_member_pack`: center_, scale_, numeric_mode_, n_features_in_; the
                output array; the fitted state held by the estimator).

Names are held keys (bindings/robust_keys_unpack.mojo, generated from tools/keys_tables/robust.keys), the operation
is one code (`py_op_code`), the builtin types one slot fetch (bindings/py_scalars.mojo), and the error classes the
one ladder (bindings/py_error_raise.mojo).
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem, py_contains, py_item
from bindings.py_keys import py_op_code
from bindings.py_scalars import builtin_types, read_str_choice
from bindings.py_error_raise import (
    native_error_raise_ctx, ERR_NOT_FITTED_CTX, ERR_WARNING_CTX, ERR_TYPE, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
)
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.
from bindings.classical_attributes_door import classical_connect_numpy, classical_check_layout, classical_getattribute
from providers.python.linear_metadata_boundary_door import classical_is_fitted
from bindings.classical_exceptions_door import classical_not_fitted_class
from bindings.scaler_lifecycle_native_door import _public_result
from bindings.py_optional import py_or_none, py_present
from bindings.scaler_route_unpack import (
    scaler_route_context, scaler_route_clear, scaler_device_admit, scaler_route_vendor_used, scaler_route_numeric_mode_used,
)
from bindings.robust_keys_unpack import (
    robust_keys, RobustKeys, ROBUST_OPN_INIT, ROBUST_OPN_GET_PARAMS, ROBUST_OPN_VENDOR_USED, ROBUST_OPN_SET_PARAMS,
    ROBUST_OPN_IS_FITTED, ROBUST_OPN_FIT, ROBUST_OPN_FIT_TRANSFORM, ROBUST_OPN_TRANSFORM, ROBUST_OPN_NUMERIC_MODE_USED,
)
from core.prep_member import PREP_KIND_ROBUST
from providers.python.prep_public_member_door import prep_public_fit, prep_public_transform

comptime _KEYS = UnsafePointer[RobustKeys, MutUntrackedOrigin]
#: The classes this door's errors raise (its ladder before the conversion: these, else ValueError).
comptime _ROBUST_ERRORS = ERR_NOT_FITTED_CTX | ERR_WARNING_CTX | ERR_TYPE | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME


def _robust_fitted(model: PythonObject, fields: PythonObject, context: PythonObject, nk: _KEYS) raises:
    """The transform's fitted-state refusals, in the door's words and order (before X is read)."""
    if not Bool(py=classical_is_fitted(model)):
        _ = classical_not_fitted_class(context)
        raise Error("NotFittedError: This RobustScaler instance is not fitted yet. Call 'fit' with appropriate arguments before using transform.")
    if not py_contains(fields, nk[].k_n_features_in_):
        raise Error("RuntimeError: mojolearn: this RobustScaler instance is not fitted yet")


# TOMBSTONE (lane pyout-L6, 2026-12-04): the door's own fit / fit_transform / transform (`robust_fit`,
# `robust_transform`, `robust_fit_pack`: the route, the x_prep arena layout and programs, the transport run and the
# fitted-field pack, a second implementation beside the member's) are deleted; the public operations run the Prep
# member (core/prep_member.mojo `_fit_robust` / `_transform_robust`: the same x_prep/robust_native_run.mojo plans and
# programs over the same transport, so the same outputs) through providers/python/prep_public_member_door.mojo.
# Code recoverable at the parent of the deleting commit (bindings/robust_native_pack.mojo).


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
            # UNPACK -> the Prep member's FIT (fit_output TRANSFORM for fit_transform) -> PACK
            # (providers/python/prep_public_member_door.mojo).
            result = py_present(prep_public_fit(model, fields, PREP_KIND_ROBUST, args[0], args[1], run, project,
                                                py_item(run, "prep_member_plan")))
            if project:
                result = py_present(_public_result(py_or_none(result), run))
        elif operation == ROBUST_OPN_TRANSFORM:
            var run = scaler_route_context(model, context)
            _robust_fitted(model, fields, run, nk)
            result = py_present(_public_result(prep_public_transform(model, fields, PREP_KIND_ROBUST, args[0], run,
                                                                     py_item(run, "prep_member_plan")), run))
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
