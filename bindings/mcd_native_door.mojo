# SPDX-License-Identifier: Apache-2.0
# The native owner of python/mojolearn/_expansion_decomp.py's MinCovDet and
# EllipticEnvelope: fit, score, mahalanobis, get_precision, score_samples,
# decision_function, predict and fit_predict are each one call into mcd_c.
# The owner runs the steps the Python shells ran (fast_mcd's one-feature
# shortcut or the one `x_decomp_mcd` call, correct_covariance,
# reweight_covariance, `_pinvh`, `_mahal`, `_slogdet`, the offset's order
# statistics) through bindings/decomp_kit_native.mojo: the same x_decomp
# entries with the same words in the same order, so the bits are unchanged.
# fit_predict labels the X the fit converted and uploaded (one of each).
#
# The fitted location and precision are read back from `location_` and the
# private `_precision` (kept also when store_precision=False, for
# get_precision), the values the Python shell held as device matrices.
# Since lane typed-core-L5 wave 5 this file is the entry, the lifecycle, the
# contamination check and elliptic_score's accuracy step only; fit and the
# queries are the XDecomp member's public door (`mcd_public_fit`,
# `mcd_public_query`, providers/python/member_xdecomp_boundary_door.mojo).
from std.python import Python, PythonObject
from bindings.py_c_entry import c_entry_args
from bindings.native_loaded_module_door import native_loaded_module
from std.python._cpython import PyObjectPtr
from bindings.py_error_raise import (
    native_error_raise, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
    ERR_ZERO_DIVISION,
)
from bindings.py_balanced import py_call, py_type, py_get, py_fields
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_labels_door import classical_accuracy_routed, labels_shape_of
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.admitted_input_unpack import classical_view
from bindings.decomp_public_lifecycle_unpack import decomp_public_begin
from bindings.decomp_public_lifecycle_pack import decomp_public_finish
from x_decomp.decomp_public_lifecycle_run import decomp_public_method
from bindings.public_lifecycle_owner_door import lifecycle_end
from bindings.decomp_kit_native_door import (
    decomp_entries_routed, decomp_kit_device_operation, decomp_kit_numeric_mode_used, decomp_is_a,
)
from bindings.mcd_run import mcd_check_contamination
from bindings.py_scalars import builtin_types
from bindings.mcd_keys_unpack import (
    mcd_keys,
    MCD_OPN_FIT,
    MCD_OPN_FIT_PREDICT,
    MCD_OPN_GET_PRECISION,
    MCD_OPN_PREDICT,
    MCD_OPN_ELLIPTIC_SCORE,
    MCD_OPN_DEVICE_SET,
    MCD_OPN_VENDOR_USED, MCD_OPN_NUMERIC_MODE_USED,
)
from bindings.py_keys import py_op_code
from bindings.py_balanced import py_item
from providers.python.member_xdecomp_boundary_door import mcd_public_fit, mcd_public_query

#: The classes this door's errors raise (its ladder before typed-core-L6: these, ZeroDivisionError, else ValueError).
comptime _MCD_ERRORS = ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME | ERR_ZERO_DIVISION


# TOMBSTONE-NOTE (lane typed-core-L5, wave 5): `mcd_fit`, `mcd_operation`'s query body, `_fitted`, `_support_pack`,
# `_labels_pack`, `_check_fitted` and `_name` are gone: every MinCovDet / EllipticEnvelope operation is the public
# door's `mcd_public_fit` / `mcd_public_query` over the XDecomp member (providers/python/member_xdecomp_boundary_door.mojo,
# core/xdecomp_member.mojo kind 14: the same bindings/mcd_run.mojo steps over the same kit); `_typed` moved there
# verbatim as `mcd_typed`. Recoverable at the parent of the switch commit.


def mcd_operation(model: PythonObject, operation: Int, args: PythonObject, envelope: Bool,
                  context: PythonObject) raises -> PythonObject:
    var nk = mcd_keys()
    # `envelope`: the model is an EllipticEnvelope, resolved once in mcd_c
    # and passed down (N345; it was asked twice per call).
    var fields = py_fields(model)
    if operation == MCD_OPN_FIT or operation == MCD_OPN_FIT_PREDICT:
        if envelope:
            # RUN checks an exact float's range (mcd_check_contamination); any other object keeps Python's own
            # `0 < c <= 0.5` (an int, a NumPy scalar or a Decimal compares as it did).
            var c = py_item(fields, nk[].k_contamination)
            if py_type(c) is builtin_types()[].t_float:
                mcd_check_contamination(Float64(py=c))
            else:
                var op = native_loaded_module("operator")
                if not (Bool(py=py_call(op.lt, PythonObject(0), c)) and Bool(py=py_call(op.le, c, PythonObject(0.5)))):
                    raise Error("contamination must be in (0, 0.5]")
        return mcd_public_fit(model, args[0], envelope, operation == MCD_OPN_FIT_PREDICT, context)
    # the query: the public door (the fitted check, the route, X, the held state); get_precision takes no X
    return mcd_public_query(model, args[0] if operation != MCD_OPN_GET_PRECISION else PythonObject(None), operation,
                            envelope, context)


def elliptic_score(model: PythonObject, args: PythonObject, envelope: Bool, context: PythonObject) raises -> PythonObject:
    """EllipticEnvelope.score: the native predict, then the (weighted) match
    fraction of the x_metrics accuracy program in the fitted mode, the
    prediction handed straight to it (`accuracy_fraction`)."""
    var nk = mcd_keys()
    var prediction = mcd_public_query(model, args[0], MCD_OPN_PREDICT, envelope, context)
    var n = labels_shape_of(prediction, context)[0]
    var y = args[1]
    var sample_weight = args[2]
    # `len(y)`: the row count from the shape (an Array's slots, a buffer's
    # shape, a list's length).
    var y_shape = labels_shape_of(y, context)
    if len(y_shape) == 0 or y_shape[0] != n:
        raise Error("y and X have different numbers of rows")
    if sample_weight is not None:
        var view = classical_view(sample_weight, context, "sample_weight")
        if Int(py=view.ndim) != 1:
            raise Error("mojolearn: sample_weight must be 1-D, got " + String(Int(py=view.ndim)) + "-D")
        if Int(py=view.shape[0]) != n:
            raise Error("sample_weight and X have different numbers of rows")
    # The accuracy step runs on the estimator's device: the entries its route
    # names (the predict above resolved them; this is a route hit) hold the
    # CPU metrics image when they are the CPU image beside a device set
    # (python/mojolearn/_native_decomp_kit_bridge.py `x_metrics_entries`);
    # the device image's entries hold none and the process's metrics image of
    # the fitted mode runs. No device read, no vendor compare.
    var fields = py_fields(model)
    var mode = py_item(fields, nk[].k_numeric_mode_)
    var metrics = py_get(decomp_entries_routed(model, fields, mode, context), "x_metrics_entries")
    if metrics is not None and py_type(metrics) is py_type(PythonObject("")):
        raise Error(String(py=metrics))
    try:
        # The label steps (encode, union, codes) on the estimator's device too:
        # the CPU label scope of a device="cpu" estimator beside a GPU set,
        # `context` otherwise (labels_scope: one route read, a hit here).
        return PythonObject(classical_accuracy_routed(y, prediction, sample_weight, mode, metrics,
                                                      labels_scope(model, context)))
    except error:
        if String(error).startswith("ZeroDivisionError"):
            raise Error("ZeroDivisionError: Weights sum to zero, can't be normalized")
        raise error^


def mcd_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = c_entry_args(args_ptr, 4, "TypeError: mcd_native_call requires model, operation, arguments and connected context")
        var b = builtin_types()
        if py_type(call[1]) is not b[].t_str or py_type(call[2]) is not b[].t_tuple or py_type(call[3]) is not b[].t_dict:
            raise Error("TypeError: native MinCovDet requires an operation, an argument tuple and its context")
        var context = call[3]
        classical_connect_numpy(context)
        var model = call[0]
        var nk = mcd_keys()
        var operation = py_op_code(nk[].ops, call[1])
        var args = call[2]
        var kind = String("")
        var envelope = decomp_is_a(model, py_item(context, nk[].k_elliptic_envelope_class))
        if envelope:
            kind = "outlier_detector"  # float64 scores for callers outside the package
        # The public method's name comes from the decomposition table, which
        # still reads the name (the decomp family's own conversion owns it).
        var method = decomp_public_method(String(py=call[1]))
        var depth = decomp_public_begin(model, method, args, True, True, context)
        var result = PythonObject(None)
        try:
            if operation >= MCD_OPN_DEVICE_SET:
                # device_set, vendor_used and (lane mode-readback-2)
                # numeric_mode_used are the three highest codes: one compare
                # for every other operation (it was two).
                if operation == MCD_OPN_NUMERIC_MODE_USED:
                    result = decomp_kit_numeric_mode_used(model, context)
                else:
                    result = decomp_kit_device_operation(model, operation == MCD_OPN_DEVICE_SET, args, context)
            elif operation == MCD_OPN_ELLIPTIC_SCORE:
                result = elliptic_score(model, args, envelope, context)
            else:
                result = mcd_operation(model, operation, args, envelope, context)
        finally:
            lifecycle_end(model, method, depth)
        result = decomp_public_finish(model, method, args, result, kind, context)
        return result.steal_data()
    except error:
        # The one ladder (bindings/py_error_raise.mojo) with this door's classes, ZeroDivisionError (elliptic_score's
        # weights) included (prefixes are disjoint, so the order decides no class).
        return native_error_raise(error, _MCD_ERRORS)
