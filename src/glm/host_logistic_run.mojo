# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The explicit host LogisticRegression inference's RUN decisions (lane typed-core-L4 wave 2, 2026-12-04;
docs/plans/TYPED_CORE.md): the operation code, the validation stage count, the fitted-class and native index
refusals, the query plan (QN mode, output layout, log link, argmax, decode), the class-label decode route shared with
the host SVC door, the public method word of a refusal and the identical-mode refusal shared by the host inference
doors. Typed words in, typed words out; the doors (bindings/host_logistic_native_door.mojo,
bindings/host_logistic_query_boundary_pack.mojo, bindings/host_inference_native_unpack.mojo,
bindings/host_svc_native_door.mojo, bindings/host_svr_native_door.mojo) read the fitted words and wrap the outputs.
Every function is the expression the door wrote inline before (no value changes).
"""
from glm.logistic_native_api import QN_NATIVE_BINARY, QN_NATIVE_DECISION, QN_NATIVE_PROBA
from xtrees.host_tree_impl import host_label_codes_in_range, host_label_first_unconverted

comptime HOST_LOGISTIC_OP_OTHER = 0
comptime HOST_LOGISTIC_OP_PREDICT = 1
comptime HOST_LOGISTIC_OP_DECISION = 2
comptime HOST_LOGISTIC_OP_PROBA = 3
comptime HOST_LOGISTIC_OP_LOG_PROBA = 4

#: Label kinds read by UNPACK (`_logistic_label_kind`): object, integer, real.
comptime HOST_LABEL_OBJECT = 0
comptime HOST_LABEL_INTEGER = 1
comptime HOST_LABEL_REAL = 2

#: The class-label decode routes: the selected label references (a list), the per-class conversion to native words,
#: then an int64 or float64 gather of the converted words.
comptime HOST_LABELS_SELECT = 0
comptime HOST_LABELS_CONVERT = 1
comptime HOST_LABELS_I64 = 2
comptime HOST_LABELS_F64 = 3

#: The 32-bit index bound of the native kernels.
comptime _INDEX_BOUND = 2147483647


def host_logistic_op(operation: String) -> Int:
    """The operation code of the door's operation word. Any other word is OTHER: the decision query runs and nothing
    is published (the door's final `else` with neither `predict` nor `decision_function`)."""
    if operation == "host_infer_predict":
        return HOST_LOGISTIC_OP_PREDICT
    if operation == "host_infer_predict_proba":
        return HOST_LOGISTIC_OP_PROBA
    if operation == "host_infer_predict_log_proba":
        return HOST_LOGISTIC_OP_LOG_PROBA
    if operation == "host_infer_decision_function":
        return HOST_LOGISTIC_OP_DECISION
    return HOST_LOGISTIC_OP_OTHER


def host_logistic_targets(count: Int) raises -> Int:
    """The decision columns of `count` fitted classes (one for two classes). Was: door `host_logistic_inference`."""
    if count < 2:
        raise Error("LogisticRegression requires at least two fitted classes")
    return 1 if count == 2 else count


@always_inline
def host_logistic_validation_stages(op: Int, targets: Int) -> Int:
    """How many times the public feature-name validation runs: the old nested public chain (multiclass predict and
    predict_proba called decision_function; predict_log_proba called both)."""
    var checks = 1
    if (op == HOST_LOGISTIC_OP_PREDICT and targets > 1) or op == HOST_LOGISTIC_OP_PROBA:
        checks = 2
    elif op == HOST_LOGISTIC_OP_LOG_PROBA:
        checks = 3
    return checks


def host_logistic_check_dims(features: Int, intercept: Bool, targets: Int, rows: Int, count: Int) raises -> Int:
    """The weight rows (`features + intercept`) after the native index refusal. Was: door `host_logistic_inference`."""
    var dims = features + Int(intercept)
    if targets > _INDEX_BOUND // dims or rows > _INDEX_BOUND // count:
        raise Error("LogisticRegression dimensions exceed native indexing")
    return dims


@fieldwise_init
struct HostLogisticQueryPlan(ImplicitlyCopyable, Movable):
    """One query: the QN mode, its output (rank 1 (rows) or 2 (rows, cols); float32 scores, float64 probabilities, or
    the binary codes written straight into the native index list), the log link after the probabilities, the argmax
    of the scores, whether the scores are the result, and whether the class codes are decoded."""
    var mode: Int
    var rank: Int
    var cols: Int
    var probabilities: Bool
    var log: Bool
    var argmax: Bool
    var publish_scores: Bool
    var decode: Bool


def host_logistic_query_plan(op: Int, targets: Int, count: Int) -> HostLogisticQueryPlan:
    """Was: the door's `if predict and targets == 1 / elif proba or log_proba / else` branches."""
    var decode = op == HOST_LOGISTIC_OP_PREDICT
    if op == HOST_LOGISTIC_OP_PREDICT and targets == 1:
        return HostLogisticQueryPlan(QN_NATIVE_BINARY, 1, 0, False, False, False, False, decode)
    if op == HOST_LOGISTIC_OP_PROBA or op == HOST_LOGISTIC_OP_LOG_PROBA:
        return HostLogisticQueryPlan(QN_NATIVE_PROBA, 2, count, True, op == HOST_LOGISTIC_OP_LOG_PROBA, False, False,
                                     decode)
    return HostLogisticQueryPlan(QN_NATIVE_DECISION, 1 if targets == 1 else 2, targets, False, False,
                                 op == HOST_LOGISTIC_OP_PREDICT, op == HOST_LOGISTIC_OP_DECISION, decode)


@fieldwise_init
struct HostLabelKinds(ImplicitlyCopyable, Movable):
    """Whether every fitted class label is an integer, and whether every one is a number."""
    var integers: Bool
    var numbers: Bool

    @always_inline
    def add(mut self, kind: Int):
        self.integers = self.integers and kind == HOST_LABEL_INTEGER
        self.numbers = self.numbers and kind != HOST_LABEL_OBJECT


def host_label_decode_plan(indices: List[Int], classes: Int, kinds: HostLabelKinds, array_labels: Bool) raises -> Int:
    """SELECT for object labels, CONVERT for number labels, after the class-code range refusal; an ndarray class table
    of numbers keeps the old decode's truth-value refusal. Was: door `_host_logistic_decode`."""
    if not host_label_codes_in_range(indices, classes):
        raise Error("predicted class index exceeds the fitted class table")
    if not kinds.numbers:
        return HOST_LABELS_SELECT
    if array_labels:
        # The established decode's numeric gather tests `not classes`; multi-element ndarrays reject that truth
        # conversion. The refusal is kept without invoking a NumPy or element truth slot.
        raise Error("The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()")
    return HOST_LABELS_CONVERT


def host_label_gather_route(indices: List[Int], converted: List[Bool], kinds: HostLabelKinds) -> Int:
    """The old decode returns an array when every selected label converted (even if an unselected class did not),
    else the label list. Was: door `_host_logistic_decode`."""
    if host_label_first_unconverted(indices, converted) >= 0:
        return HOST_LABELS_SELECT
    return HOST_LABELS_I64 if kinds.integers else HOST_LABELS_F64


def host_infer_method(operation: String) -> String:
    """The public method a refusal names for an explicit host operation word. Was: the identical ladders of
    bindings/host_logistic_query_boundary_pack.mojo and bindings/host_inference_native_unpack.mojo."""
    var method = String("inverse_transform") if operation == "host_infer_inverse_transform" else (
        String("transform") if operation == "host_infer_transform" else String("predict"))
    if operation == "host_infer_decision_function":
        method = "decision_function"
    elif operation == "host_infer_predict_proba":
        method = "predict_proba"
    elif operation == "host_infer_predict_log_proba":
        method = "predict_log_proba"
    elif operation == "host_infer_score_samples":
        method = "score_samples"
    elif operation == "host_infer_score":
        method = "score"
    return method


@always_inline
def host_infer_check_mode(present: Bool, identical: Bool) raises:
    """An explicit host model's `numeric_mode` field, when present, is exactly the string 'identical'. UNPACK reads
    `identical` as `type is str and text == 'identical'` (the text only for a str, as before)."""
    if present and not identical:
        raise Error("explicit host models run identical mode only")
