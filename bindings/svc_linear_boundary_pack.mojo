# SPDX-License-Identifier: Apache-2.0
"""PACK of LinearSVC `predict`, `score` and LinearSVR `score`
(python/mojolearn/svm.py): the member's class codes become the caller's
labels (the estimator's cached class table) or its accuracy, LinearSVR's
member prediction its R^2, on the door's own metrics bodies. The fitted
fields are views of the member state (providers/python/member_linear_svm_boundary_door.mojo).
"""
from std.python import PythonObject
from bindings.linear_svc_boundary_unpack import LinearSvcPrediction
from bindings.svc_common_pack import svc_decode
from bindings.svc_common_door import svc_r2_sums
from bindings.svc_score_boundary_door import svc_decode_score, svc_accuracy_native
from bindings.svm_keys_unpack import svm_keys


# `linear_svr_fit_pack` and `linear_svc_fit_pack` are deleted (lane typed-core-L2,
# wave 4; recoverable at f2ed0dbf1e): the fitted fields are views of the member
# state (providers/python/member_linear_svm_boundary_door.mojo `_linear_svm_pack_views`).


def linear_svc_predict_pack(model: PythonObject, prediction: LinearSvcPrediction,
                            context: PythonObject) raises -> PythonObject:
    """The predicted class codes as the caller's labels."""
    return svc_decode(model, prediction.classes, prediction.codes, context)


def linear_svc_score_pack(model: PythonObject, prediction: LinearSvcPrediction, truth: PythonObject,
                          context: PythonObject, label_context: PythonObject) raises -> PythonObject:
    """Accuracy of the predicted class codes against `truth`, counted on the
    metrics image of the estimator's device."""
    # `label_context`: the operation's one labels_scope read (the label steps
    # run on the estimator's device); `context` stays the family context its
    # binding route compares.
    var decoded = svc_decode_score(model, prediction.classes, prediction.codes, label_context)
    return PythonObject(svc_accuracy_native(model, truth, decoded, context, label_context))


def linear_svr_score_pack(pred: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    """`linear_model._r2_host`: `1 - SS_res / SS_tot`, 0.0 for a constant y."""
    var sums = svc_r2_sums(pred, y, context)
    var ss_res = Float64(py=sums[0])
    var ss_tot = Float64(py=sums[1])
    if ss_tot != 0.0:
        return PythonObject(1.0 - ss_res / ss_tot)
    return PythonObject(0.0)
