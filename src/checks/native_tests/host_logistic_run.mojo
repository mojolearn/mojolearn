# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The explicit host LogisticRegression inference's RUN decisions (bindings/host_logistic_run.mojo, lane
typed-core-L4 wave 2): the operation codes, the validation stages, the class and index refusals, the query plans,
the class-label decode routes (shared with the host SVC door), the method words and the identical-mode refusal, with
the doors' words."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from glm.logistic_native_api import QN_NATIVE_BINARY, QN_NATIVE_DECISION, QN_NATIVE_PROBA
from glm.host_logistic_run import (
    host_logistic_op, host_logistic_targets, host_logistic_validation_stages, host_logistic_check_dims,
    host_logistic_query_plan, HostLabelKinds, host_label_decode_plan, host_label_gather_route, host_infer_method,
    host_infer_check_mode, HOST_LOGISTIC_OP_OTHER, HOST_LOGISTIC_OP_PREDICT, HOST_LOGISTIC_OP_DECISION,
    HOST_LOGISTIC_OP_PROBA, HOST_LOGISTIC_OP_LOG_PROBA, HOST_LABEL_OBJECT, HOST_LABEL_INTEGER, HOST_LABEL_REAL,
    HOST_LABELS_SELECT, HOST_LABELS_CONVERT, HOST_LABELS_I64, HOST_LABELS_F64,
)


def test_operations_and_stages() raises:
    require(host_logistic_op("host_infer_predict") == HOST_LOGISTIC_OP_PREDICT
            and host_logistic_op("host_infer_decision_function") == HOST_LOGISTIC_OP_DECISION
            and host_logistic_op("host_infer_predict_proba") == HOST_LOGISTIC_OP_PROBA
            and host_logistic_op("host_infer_predict_log_proba") == HOST_LOGISTIC_OP_LOG_PROBA
            and host_logistic_op("host_infer_score") == HOST_LOGISTIC_OP_OTHER, "host logistic operation codes")
    require(host_logistic_validation_stages(HOST_LOGISTIC_OP_PREDICT, 1) == 1
            and host_logistic_validation_stages(HOST_LOGISTIC_OP_PREDICT, 3) == 2
            and host_logistic_validation_stages(HOST_LOGISTIC_OP_PROBA, 1) == 2
            and host_logistic_validation_stages(HOST_LOGISTIC_OP_LOG_PROBA, 1) == 3
            and host_logistic_validation_stages(HOST_LOGISTIC_OP_DECISION, 3) == 1, "host logistic validation stages")


def test_refusals() raises:
    require(host_logistic_targets(2) == 1 and host_logistic_targets(4) == 4, "host logistic decision columns")
    var refused = False
    try:
        _ = host_logistic_targets(1)
    except error:
        refused = String(error) == "LogisticRegression requires at least two fitted classes"
    require(refused, "host logistic refuses one class")
    require(host_logistic_check_dims(5, True, 3, 10, 3) == 6 and host_logistic_check_dims(5, False, 1, 10, 2) == 5,
            "host logistic weight rows")
    refused = False
    try:
        _ = host_logistic_check_dims(1, True, 2, 1073741824, 2)
    except error:
        refused = String(error) == "LogisticRegression dimensions exceed native indexing"
    require(refused, "host logistic refuses rows past 32-bit indexing")
    host_infer_check_mode(False, False)
    host_infer_check_mode(True, True)
    refused = False
    try:
        host_infer_check_mode(True, False)
    except error:
        refused = String(error) == "explicit host models run identical mode only"
    require(refused, "explicit host models refuse a mode other than identical")


def test_query_plans() raises:
    var binary = host_logistic_query_plan(HOST_LOGISTIC_OP_PREDICT, 1, 2)
    require(binary.mode == QN_NATIVE_BINARY and binary.decode and not binary.argmax, "binary predict plan")
    var multi = host_logistic_query_plan(HOST_LOGISTIC_OP_PREDICT, 3, 3)
    require(multi.mode == QN_NATIVE_DECISION and multi.rank == 2 and multi.cols == 3 and multi.argmax and multi.decode
            and not multi.publish_scores, "multiclass predict plan")
    var proba = host_logistic_query_plan(HOST_LOGISTIC_OP_PROBA, 1, 2)
    require(proba.mode == QN_NATIVE_PROBA and proba.probabilities and proba.cols == 2 and not proba.log
            and not proba.decode, "binary predict_proba plan: (rows, classes)")
    var log_proba = host_logistic_query_plan(HOST_LOGISTIC_OP_LOG_PROBA, 3, 3)
    require(log_proba.mode == QN_NATIVE_PROBA and log_proba.log and log_proba.cols == 3, "predict_log_proba plan")
    var decision = host_logistic_query_plan(HOST_LOGISTIC_OP_DECISION, 1, 2)
    require(decision.mode == QN_NATIVE_DECISION and decision.rank == 1 and decision.publish_scores
            and not decision.argmax, "binary decision_function plan: (rows,)")
    var other = host_logistic_query_plan(HOST_LOGISTIC_OP_OTHER, 3, 3)
    require(other.mode == QN_NATIVE_DECISION and not other.publish_scores and not other.decode and not other.argmax,
            "another operation publishes nothing")


def test_label_decode() raises:
    var indices: List[Int] = [0, 2, 1]
    var ints = HostLabelKinds(True, True)
    ints.add(HOST_LABEL_INTEGER)
    ints.add(HOST_LABEL_INTEGER)
    var reals = HostLabelKinds(True, True)
    reals.add(HOST_LABEL_INTEGER)
    reals.add(HOST_LABEL_REAL)
    var objects = HostLabelKinds(True, True)
    objects.add(HOST_LABEL_REAL)
    objects.add(HOST_LABEL_OBJECT)
    require(ints.integers and ints.numbers and not reals.integers and reals.numbers and not objects.numbers,
            "label kinds fold")
    require(host_label_decode_plan(indices, 3, ints, False) == HOST_LABELS_CONVERT
            and host_label_decode_plan(indices, 3, objects, True) == HOST_LABELS_SELECT, "decode routes")
    var refused = False
    try:
        _ = host_label_decode_plan(indices, 2, ints, False)
    except error:
        refused = String(error) == "predicted class index exceeds the fitted class table"
    require(refused, "a class code past the table is refused")
    refused = False
    try:
        _ = host_label_decode_plan(indices, 3, reals, True)
    except error:
        refused = String(error).startswith("The truth value of an array")
    require(refused, "an ndarray class table of numbers keeps the truth-value refusal")
    var all_fit: List[Bool] = [True, True, True]
    var unselected_fails: List[Bool] = [True, True, True, False]
    var selected_fails: List[Bool] = [True, False, True]
    require(host_label_gather_route(indices, all_fit, ints) == HOST_LABELS_I64
            and host_label_gather_route(indices, all_fit, reals) == HOST_LABELS_F64
            and host_label_gather_route(indices, unselected_fails, ints) == HOST_LABELS_I64
            and host_label_gather_route(indices, selected_fails, ints) == HOST_LABELS_SELECT, "gather routes")


def test_method_words() raises:
    require(host_infer_method("host_infer_predict") == "predict"
            and host_infer_method("host_infer_transform") == "transform"
            and host_infer_method("host_infer_inverse_transform") == "inverse_transform"
            and host_infer_method("host_infer_decision_function") == "decision_function"
            and host_infer_method("host_infer_predict_proba") == "predict_proba"
            and host_infer_method("host_infer_predict_log_proba") == "predict_log_proba"
            and host_infer_method("host_infer_score_samples") == "score_samples"
            and host_infer_method("host_infer_score") == "score", "public method words")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
