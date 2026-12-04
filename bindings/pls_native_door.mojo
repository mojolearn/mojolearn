# SPDX-License-Identifier: Apache-2.0
# The native owner of python/mojolearn/_expansion_decomp.py's PLS family
# (PLSRegression, PLSCanonical, CCA): fit, fit_transform, transform,
# inverse_transform, predict and score are each one call into pls_c, in
# three parts:
#   UNPACK  bindings/pls_boundary_unpack.mojo: the settings snapshot, the
#           admission of X and the target;
#   RUN     the PLS member (x_decomp/pls_member.mojo) through THE VIEW HOLD
#           (providers/python/member_pls_boundary_door.mojo `pls_member_fit`,
#           `pls_member_query`): the same kit operations of bindings/pls_run
#           .mojo, the GIL released, the same x_decomp entries with the same
#           words in the same order. fit_transform projects the X and Y the
#           fit already holds (one conversion and upload of each);
#   PACK    the fitted fields are views of the held state's blocks; the fit
#           envelope's instance marks (bindings/pls_boundary_pack.mojo).
# This file only sequences them. The x_decomp entries are the ESTIMATOR'S
# (its device route, `decomp_entries_routed`), as is the metrics module of
# `score`: no call here asks which device the process runs on.
#
# The fitted centering state is kept as float32 vectors (`_x_mean`,
# `_x_std`, `_y_mean`, `_y_std`, scikit-learn's names), the values the
# Python shell held as device matrices.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import PyObjectPtr
from bindings.py_balanced import py_type, py_get, py_item
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_error_boundary_pack import classical_python_error
from bindings.parallel_public_result_door import parallel_public_result
from bindings.admitted_input_unpack import admit_f32
from bindings.mcls_cluster_door import mcls_score_r2
from bindings.decomp_kit_native_door import decomp_kit_device_operation, decomp_kit_numeric_mode_used
from bindings.pls_keys_unpack import (
    pls_keys,
    PLS_OPN_FIT,
    PLS_OPN_FIT_TRANSFORM,
    PLS_OPN_SCORE,
    PLS_OPN_PREDICT,
    PLS_OPN_VENDOR_USED,
)
from bindings.py_keys import py_op_code
from bindings.pls_boundary_unpack import PlsPublicUnpacked, pls_public_unpack, pls_check_fitted, pls_score_binding
from bindings.pls_boundary_pack import pls_fit_enter, pls_fit_leave, pls_fit_annotate, pls_fit_mark
from providers.python.member_pls_boundary_door import pls_member_fit, pls_member_query
from bindings.py_c_entry import c_entry_args


def pls_operation(model: PythonObject, operation: Int, args: PythonObject, context: PythonObject,
                  admitted: PlsPublicUnpacked) raises -> PythonObject:
    """One admitted operation over the PLS member with the view hold
    (providers/python/member_pls_boundary_door.mojo, lane typed-core-L2
    wave 4e: the door's own fit, query operands and resident record are
    gone, recoverable at e13dbe5553)."""
    var nk = pls_keys()
    if operation == PLS_OPN_FIT or operation == PLS_OPN_FIT_TRANSFORM:
        # args: (X, y, Y); y wins over Y, as PLSRegression.fit chose (UNPACK took it).
        return pls_member_fit(model, context, admitted.fields, admitted.state, admitted.x, admitted.x_deferred,
                              admitted.y.value(), operation == PLS_OPN_FIT_TRANSFORM)
    if operation == PLS_OPN_SCORE:
        # `RegressorScoreMixin.score`: y as float32 (`as_f32_c(y, ndim=None,
        # name="y")`), the member's predict, then `metrics.r2_score(y, pred,
        # sample_weight=..., numeric_mode=...)`'s R^2 on the SCORE binding
        # (`mcls_score_r2`, as the k-NN, radius, KernelRidge and SVGP scores;
        # lane untangle-bridges-2, 2026-12-02: was the metrics owner's
        # `family_mcls_r2` with the whole metrics binding);
        # args: (X, y, sample_weight); binding selection remains native.
        var binding = pls_score_binding(model, admitted.fields, context)
        var truth = admit_f32(args[1], -1, "y", context, finite=False)
        pls_check_fitted(model, admitted.fields)
        var prediction = pls_member_query(model, PLS_OPN_PREDICT, Python.tuple(args[0]), context, admitted.fields,
                                          admitted.state, admitted.x, admitted.x_deferred)
        var mode = py_get(admitted.fields, nk[].k_numeric_mode)
        var r2 = mcls_score_r2(Python.tuple(binding, truth.array, prediction, args[2], PythonObject("uniform_average"),
                                            PythonObject(True), mode), context)
        _ = truth^
        return r2
    pls_check_fitted(model, admitted.fields)
    return pls_member_query(model, operation, args, context, admitted.fields, admitted.state, admitted.x,
                            admitted.x_deferred)


def pls_public_operation(model: PythonObject, operation: Int, operation_name: PythonObject, args: PythonObject,
                         context: PythonObject) raises -> PythonObject:
    # Own the former _track_fit/_needs_fit/_public_output envelope: UNPACK
    # admits the call, the operation runs, PACK marks the instance.
    var admitted = pls_public_unpack(model, operation, operation_name, args, context)
    var result = PythonObject(None)
    if admitted.fitting:
        var depth = pls_fit_enter(admitted.fields, admitted.state)
        try:
            result = pls_operation(model, operation, args, context, admitted)
        except error:
            pls_fit_annotate(String(error), admitted.name, admitted.x.shape[0], admitted.x.shape[1])
            raise error^
        finally:
            pls_fit_leave(admitted.state, depth)
        pls_fit_mark(admitted.state, admitted.feature_names)
        if operation == PLS_OPN_FIT:
            return result
    else:
        result = pls_operation(model, operation, args, context, admitted)
    _ = admitted^  # the door's pins held X (and the target) through the operation
    return parallel_public_result(result, String(py=operation_name), PythonObject("regressor"), context)


def pls_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = c_entry_args(args_ptr, 4, "TypeError: pls_native_call requires model, operation, arguments and connected context")
        var b = builtin_types()
        if py_type(call[1]) is not b[].t_str or py_type(call[2]) is not b[].t_tuple or py_type(call[3]) is not b[].t_dict:
            raise Error("TypeError: native PLS requires an operation, an argument tuple and its context")
        var context = call[3]
        classical_connect_numpy(context)
        var nk = pls_keys()
        var operation = py_op_code(nk[].ops, call[1])
        if operation >= PLS_OPN_VENDOR_USED:
            # Metadata, no input: the vendor (or, lane mode-readback-2, the
            # tier) of the image the estimator's route names. The two
            # read-backs are the highest codes: one compare, as before.
            if operation == PLS_OPN_VENDOR_USED:
                return decomp_kit_device_operation(call[0], False, call[2], context).steal_data()
            return decomp_kit_numeric_mode_used(call[0], context).steal_data()
        var result = pls_public_operation(call[0], operation, call[1], call[2], context)
        return result.steal_data()
    except error:
        return classical_python_error(error^, args_ptr)
