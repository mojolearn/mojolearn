# SPDX-License-Identifier: Apache-2.0
# SVC `fit`, `decision_function`, `predict`, `predict_proba`,
# `predict_log_proba`, `score`, `coef_` and SVR `fit`, `predict`, `score`,
# `coef_` (python/mojolearn/_svm_impl.py), one native call each. This file
# keeps the public lifecycle (argument admission, the fitted and feature-name
# checks, fit bookkeeping, NumPy views for callers outside the package) and
# the label decode / accuracy / R^2 PACK; every operation's UNPACK -> RUN ->
# PACK is the adapter over the KernelSvm member,
# providers/python/kernel_svm_member_public_door.mojo (lane typed-core-L2,
# wave 5b). The member (svm/kernel_svm_member.mojo) runs the same typed RUN
# this door ran (svm/svc_kernel_fit_run.mojo, svm/svc_kernel_native_run.mojo,
# core/svr_native_api.mojo over core/svc_native_api.mojo's tables) with the
# same words, operands and order, so the bits do not move.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_type, py_get, py_fields, py_item
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.gp_svm_records_door import gpsvm_no_fit_callbacks
from bindings.classical_exceptions_door import classical_require_fitted
from bindings.native_array_view_pack import native_array_ndarray_view
from providers.python.estimator_lifecycle_pyapi_unpack import estimator_outside, estimator_feature_check, estimator_fit_begin, estimator_fit_end, estimator_fit_complete
from providers.python.kernel_svm_member_public_door import (
    ksvm_public_fit, ksvm_public_query, ksvm_public_svr_predict, ksvm_public_coef,
    SVC_QUERY_DECISION, SVC_QUERY_CODES, SVC_QUERY_PROBA, SVC_QUERY_LOG_PROBA,
)
from bindings.svc_kernel_svr_pack import svr_score_unpack, svr_score_pack
from bindings.svc_common_unpack import svc_field
from bindings.svc_common_pack import svc_decode
from bindings.svc_common_door import svc_accuracy_codes
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.operation_names_svc import SVC_OPN_FAMILY_SVC_SVC_COEF, SVC_OPN_FAMILY_SVC_SVC_DECISION, SVC_OPN_FAMILY_SVC_SVC_FIT, SVC_OPN_FAMILY_SVC_SVC_LOG_PROBA, SVC_OPN_FAMILY_SVC_SVC_PREDICT, SVC_OPN_FAMILY_SVC_SVC_PROBA, SVC_OPN_FAMILY_SVC_SVC_SCORE, SVC_OPN_FAMILY_SVC_SVC_VALIDATE, SVC_OPN_FAMILY_SVC_SVR_FIT, SVC_OPN_FAMILY_SVC_SVR_PREDICT, SVC_OPN_FAMILY_SVC_SVR_SCORE, SVC_OPN_FAMILY_SVC_SVR_VALIDATE
from bindings.svm_keys_unpack import svm_keys
from bindings.svc_kernel_params_unpack import _svm_validate

# ---------------------------------------------------------------- the operations
# (lane typed-core-L2, wave 5b: Python out of the core.) Every SVC / SVR
# operation is UNPACK -> the member -> PACK over the KernelSvm member
# (svm/kernel_svm_member.mojo) with THE VIEW HOLD:
# providers/python/kernel_svm_member_public_door.mojo. Deleted from this door
# and its unpack / pack files (recoverable at this commit's parent): `_svc_fit`,
# `_svc_query`, `_svr_fit`, `_svr_predict`, `_linear_coef` and the files
# bindings/svc_kernel_fit_unpack.mojo, svc_kernel_fit_pack.mojo,
# svc_kernel_query_unpack.mojo, svc_kernel_query_pack.mojo,
# svc_kernel_svr_unpack.mojo and the fit / predict half of
# svc_kernel_svr_pack.mojo; the per-operation `svc_connection` (the held
# route has the binding's tables).


def _svr_score(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`SVR.score`: R^2 of the prediction against y."""
    var pred = ksvm_public_svr_predict(model, args, context)
    svr_score_unpack(Int(py=pred.shape[0]), args[2], context)
    # The R^2 sums run on the estimator's device's metrics image (labels_scope).
    return svr_score_pack(pred, args[2], labels_scope(model, context))


# ---------------------------------------------------------------- dispatch


def _svm_lifecycle_admit(model: PythonObject, fields: PythonObject, context: PythonObject) raises:
    """Fit bookkeeping read by the public lifecycle: exact native values,
    and no Python completion callback a native fit could be asked to run."""
    var bt = builtin_types()
    var nk = svm_keys()
    if py_type(py_get(fields, nk[].k__mojolearn_fitting, PythonObject(0))) is not bt[].t_int:
        raise Error("TypeError: SVM fitting depth requires an exact integer")
    var fitted = py_get(fields, nk[].k__mojolearn_fitted, PythonObject(False))
    if py_type(fitted) is not bt[].t_bool and py_type(fitted) is not bt[].t_int:
        raise Error("TypeError: SVM fitted state requires a native boolean or integer")
    # The ancestry scan runs once per class state (bindings/gp_svm_records.mojo).
    gpsvm_no_fit_callbacks(model, fields, "TypeError: SVM fitting cannot invoke Python completion callbacks")


def _svc_method(operation: Int) -> String:
    """The public method a kernel-machine operation serves, for the
    not-fitted text (a static literal; the old door built it per call from
    five suffix tests)."""
    if operation == SVC_OPN_FAMILY_SVC_SVC_DECISION:
        return "decision_function"
    if operation == SVC_OPN_FAMILY_SVC_SVC_LOG_PROBA:
        return "predict_log_proba"
    if operation == SVC_OPN_FAMILY_SVC_SVC_PROBA:
        return "predict_proba"
    if operation == SVC_OPN_FAMILY_SVC_SVC_PREDICT or operation == SVC_OPN_FAMILY_SVC_SVR_PREDICT:
        return "predict"
    if operation == SVC_OPN_FAMILY_SVC_SVC_SCORE or operation == SVC_OPN_FAMILY_SVC_SVR_SCORE:
        return "score"
    return "fit"


def svc_kernel_operation(model: PythonObject, operation: Int, args: PythonObject,
                         context: PythonObject) raises -> PythonObject:
    """The kernel machines' whole public operation: argument admission, the
    fitted and feature-name checks, fit bookkeeping (depth, fitted flag,
    feature names, public class labels), the algorithm through one admitted
    provider, and NumPy results for callers outside the package.
    `operation` is the leaf code of bindings/operation_names_svc.mojo."""
    classical_connect_numpy(context)
    var b = builtin_types()
    if py_type(args) is not b[].t_tuple:
        raise Error("TypeError: SVM public arguments require an exact tuple")
    var fields = py_fields(model)
    var classifier = operation >= SVC_OPN_FAMILY_SVC_SVC_COEF and operation <= SVC_OPN_FAMILY_SVC_SVC_VALIDATE
    if operation == SVC_OPN_FAMILY_SVC_SVC_VALIDATE or operation == SVC_OPN_FAMILY_SVC_SVR_VALIDATE:
        _svm_validate(model, fields, classifier, context)
        return PythonObject(None)
    var fitting = operation == SVC_OPN_FAMILY_SVC_SVC_FIT or operation == SVC_OPN_FAMILY_SVC_SVR_FIT
    var public = (operation == SVC_OPN_FAMILY_SVC_SVC_DECISION or operation == SVC_OPN_FAMILY_SVC_SVC_PREDICT
                  or operation == SVC_OPN_FAMILY_SVC_SVC_PROBA or operation == SVC_OPN_FAMILY_SVC_SVC_LOG_PROBA
                  or operation == SVC_OPN_FAMILY_SVC_SVC_SCORE or operation == SVC_OPN_FAMILY_SVC_SVR_PREDICT
                  or operation == SVC_OPN_FAMILY_SVC_SVR_SCORE)
    if not fitting and not public:
        # coef_ (the native property schema): algorithm only, on the held state.
        return ksvm_public_coef(model, args[0], operation == SVC_OPN_FAMILY_SVC_SVC_COEF, context)
    _svm_lifecycle_admit(model, fields, context)
    var nk = svm_keys()
    var depth = Int(py=py_get(fields, nk[].k__mojolearn_fitting, PythonObject(0)))
    if public:
        classical_require_fitted(model, False, _svc_method(operation), context)
        if depth == 0:
            estimator_feature_check(model, fields, args[1], context)
    # The binding's tables are the estimator's held route (resolved on its first fit or import).
    if fitting:
        var initial_depth = estimator_fit_begin(fields)
        try:
            ksvm_public_fit(model, args, 0 if operation == SVC_OPN_FAMILY_SVC_SVC_FIT else 1, context)
        finally:
            estimator_fit_end(model, initial_depth)
        # TOMBSTONE: MOJOLEARN_CLASSICAL_NATIVE_DISPATCH (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
        estimator_fit_complete(model, args[1], classifier, context)
        return model
    var result = _svc_kernel_operation(model, operation, args, context, fields)
    # TOMBSTONE: MOJOLEARN_CLASSICAL_NATIVE_DISPATCH (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    # predict has one result for every caller (Andrew, 2026-11-22, lane
    # predict-dtype): the kernel's float32 regression values (or the decoded
    # labels) as a NumPy view, with no caller test and no float64 widening
    # pass into a second buffer. The other public results keep the caller test.
    var predicting = operation == SVC_OPN_FAMILY_SVC_SVC_PREDICT or operation == SVC_OPN_FAMILY_SVC_SVR_PREDICT
    if (operation == SVC_OPN_FAMILY_SVC_SVC_SCORE or operation == SVC_OPN_FAMILY_SVC_SVR_SCORE
            or py_get(context, nk[].k_ndarray) is None
            or py_type(result) is not py_item(context, nk[].k_array_class)
            or (not predicting and not estimator_outside())):
        return result
    return native_array_ndarray_view(result, context)


def _svc_kernel_operation(model: PythonObject, operation: Int, args: PythonObject,
                          context: PythonObject, fields: PythonObject) raises -> PythonObject:
    if operation == SVC_OPN_FAMILY_SVC_SVC_DECISION:
        return ksvm_public_query(model, args, SVC_QUERY_DECISION, context)
    if operation == SVC_OPN_FAMILY_SVC_SVC_PREDICT:
        # the predicted codes decoded to the fitted classes
        var nk = svm_keys()
        return svc_decode(model, svc_field(fields, nk[].k_classes_, "classes_"),
                          ksvm_public_query(model, args, SVC_QUERY_CODES, context),
                          labels_scope(model, context))
    if operation == SVC_OPN_FAMILY_SVC_SVC_PROBA:
        return ksvm_public_query(model, args, SVC_QUERY_PROBA, context)
    if operation == SVC_OPN_FAMILY_SVC_SVC_LOG_PROBA:
        return ksvm_public_query(model, args, SVC_QUERY_LOG_PROBA, context)
    if operation == SVC_OPN_FAMILY_SVC_SVC_SCORE:
        # N382: accuracy on codes. y is encoded once against classes_ and
        # compared with the predicted codes in the x_metrics COUNT program
        # (classical_score_from_codes, bindings/classical_labels_door.mojo); the
        # prediction is never decoded to label objects and re-encoded. The
        # same matched count over the same row count: no bit change.
        var codes = ksvm_public_query(model, args, SVC_QUERY_CODES, context)
        var nk = svm_keys()
        return PythonObject(svc_accuracy_codes(args[2], svc_field(fields, nk[].k_classes_, "classes_"), codes,
                                               Int(py=codes.shape[0]), labels_scope(model, context)))
    if operation == SVC_OPN_FAMILY_SVC_SVR_PREDICT:
        return ksvm_public_svr_predict(model, args, context)
    if operation == SVC_OPN_FAMILY_SVC_SVR_SCORE:
        return _svr_score(model, args, context)
    raise Error("RuntimeError: unknown kernel SVM operation " + String(operation))
