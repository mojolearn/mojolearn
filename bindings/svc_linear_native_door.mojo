# SPDX-License-Identifier: Apache-2.0
# LinearSVC `fit`, `predict`, `score` and LinearSVR `fit`, `score`
# (python/mojolearn/svm.py), one native call each: ADAPTER ONLY (lane
# typed-core-L2, wave 4, 2026-12-04: Python out of the core). Each operation is
# UNPACK -> member_call -> PACK over the LinearSvm member
# (core/linear_svm_member.mojo) through providers/python/member_linear_svm_boundary_door.mojo
# (`linear_svm_public_fit`, `linear_svc_public_codes`, `linear_svm_public_scores`):
# the fitted public arrays are views of the member state held by the
# estimator (THE VIEW HOLD). The score metrics are the old door's PACK
# (bindings/svc_linear_boundary_pack.mojo). The old door's own UNPACK, RUN and
# fit PACK (bindings/svc_linear_boundary_unpack.mojo `linear_svc_fit_unpack`,
# `linear_svr_fit_unpack`, `linear_svc_codes_unpack`, `_qn_row_weights`;
# bindings/svc_linear_boundary_pack.mojo `linear_svc_fit_pack`, `linear_svr_fit_pack`;
# `_linear_svc_decided` here) are deleted, recoverable at f2ed0dbf1e: the member
# runs the same driver entries of the estimator's held route with the same
# request words.
from std.python import PythonObject
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.operation_names_svc import (
    SVC_OPN_FAMILY_SVC_LINEAR_SVR_FIT, SVC_OPN_FAMILY_SVC_LINEAR_SVR_SCORE, SVC_OPN_FAMILY_SVC_LINEAR_SVC_FIT,
    SVC_OPN_FAMILY_SVC_LINEAR_SVC_PREDICT, SVC_OPN_FAMILY_SVC_LINEAR_SVC_SCORE,
)
from bindings.py_balanced import py_fields
from bindings.svc_linear_boundary_pack import linear_svc_predict_pack, linear_svc_score_pack, linear_svr_score_pack
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.svc_common_unpack import svc_has
from bindings.svm_keys_unpack import svm_keys
from providers.python.member_linear_svm_boundary_door import (
    linear_svm_public_fit, linear_svc_public_codes, linear_svm_public_scores,
)


def svc_linear_operation(model: PythonObject, operation: Int, args: PythonObject,
                         context: PythonObject) raises -> PythonObject:
    """The linear machines; args[0] is None (the driver is the estimator's
    held route, bindings/linear_svc_boundary_unpack.mojo `linear_svc_route`);
    `operation` is the leaf code of bindings/operation_names_svc.mojo."""
    classical_connect_numpy(context)
    if operation == SVC_OPN_FAMILY_SVC_LINEAR_SVR_FIT:
        linear_svm_public_fit(model, args, True, context)
        return model
    if operation == SVC_OPN_FAMILY_SVC_LINEAR_SVR_SCORE:
        var nk = svm_keys()
        if not svc_has(py_fields(model), nk[].k__w):
            raise Error("mojolearn LinearSVR: call fit before predict")
        var pred = linear_svm_public_scores(model, args[1], 1, True, context)
        return linear_svr_score_pack(pred, args[2], labels_scope(model, context))
    if operation == SVC_OPN_FAMILY_SVC_LINEAR_SVC_FIT:
        linear_svm_public_fit(model, args, False, context)
        return model
    if operation == SVC_OPN_FAMILY_SVC_LINEAR_SVC_PREDICT:
        # One label scope read per operation (the decode).
        var scope = labels_scope(model, context)
        var prediction = linear_svc_public_codes(model, args[1], context)
        return linear_svc_predict_pack(model, prediction, scope)
    if operation == SVC_OPN_FAMILY_SVC_LINEAR_SVC_SCORE:
        var scope = labels_scope(model, context)
        var prediction = linear_svc_public_codes(model, args[1], context)
        return linear_svc_score_pack(model, prediction, args[2], context, scope)
    raise Error("RuntimeError: unknown linear SVM operation " + String(operation))
