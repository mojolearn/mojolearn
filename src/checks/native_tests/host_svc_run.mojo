# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The explicit host SVC's RUN decisions (bindings/host_svc_run.mojo, lane typed-core-L4): the operation codes, the
kernel codes, the index bounds and the epilogue layouts the door calls, with the door's words."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from svm.host_svc_run import (
    host_svc_op, host_svc_probability, host_svc_kernel_code, host_svc_check_machine, host_svc_check_classes,
    host_svc_check_decisions, host_svc_check_pair, host_svc_proba_mode, host_svc_decision_mode, host_svc_predict_mode,
    host_svc_epilogue_plan, host_svr_kernel_code, host_svr_check_machine, host_svr_check_coefficients,
    host_svc_check_coefficients, host_svc_check_support, HOST_SVC_OP_OTHER, HOST_SVC_OP_PREDICT, HOST_SVC_OP_DECISION, HOST_SVC_OP_PROBA,
    HOST_SVC_OP_LOG_PROBA, HOST_SVC_I8, HOST_SVC_F4, HOST_SVC_F8,
)


def _refused_with(prefix: String, words: String) -> Bool:
    return words.startswith(prefix)


def test_operations_and_kernels() raises:
    require(host_svc_op("host_infer_predict") == HOST_SVC_OP_PREDICT
            and host_svc_op("host_infer_decision_function") == HOST_SVC_OP_DECISION
            and host_svc_op("host_infer_predict_proba") == HOST_SVC_OP_PROBA
            and host_svc_op("host_infer_predict_log_proba") == HOST_SVC_OP_LOG_PROBA
            and host_svc_op("host_infer_score") == HOST_SVC_OP_OTHER, "host SVC operation codes")
    require(host_svc_probability(HOST_SVC_OP_PROBA) and host_svc_probability(HOST_SVC_OP_LOG_PROBA)
            and not host_svc_probability(HOST_SVC_OP_PREDICT), "host SVC probability operations")
    require(host_svc_kernel_code("linear") == 0 and host_svc_kernel_code("poly") == 1
            and host_svc_kernel_code("rbf") == 2 and host_svc_kernel_code("sigmoid") == 3
            and host_svc_kernel_code("precomputed") == 4, "host SVC kernel codes")
    var refused = False
    try:
        _ = host_svc_kernel_code("cosine")
    except error:
        refused = String(error) == "SVC kernel name is not recognized"
    require(refused, "host SVC refuses an unknown kernel")


def test_bounds() raises:
    host_svc_check_machine(3, 5, 7)
    host_svc_check_machine(3, 0, 2147483647)
    var refused = False
    try:
        host_svc_check_machine(0, 5, 7)
    except error:
        refused = _refused_with("SVC support dimensions", String(error))
    require(refused, "host SVC refuses zero features")
    refused = False
    try:
        host_svc_check_machine(2, 1073741824, 1)
    except error:
        refused = _refused_with("SVC support dimensions", String(error))
    require(refused, "host SVC refuses a support block past 32-bit indexing")
    host_svc_check_classes(2)
    refused = False
    try:
        host_svc_check_classes(1)
    except error:
        refused = String(error) == "SVC requires at least two fitted classes"
    require(refused, "host SVC refuses one class")
    host_svc_check_decisions(3, 10, 3)
    refused = False
    try:
        host_svc_check_decisions(0, 10, 3)
    except error:
        refused = _refused_with("SVC decision dimensions", String(error))
    require(refused, "host SVC refuses no machine")
    host_svc_check_pair(0, 2, 3)
    refused = False
    try:
        host_svc_check_pair(0, 3, 3)
    except error:
        refused = String(error) == "SVC pair class index exceeds fitted classes"
    require(refused, "host SVC refuses a pair past the classes")


def test_svr_and_coefficients() raises:
    require(host_svr_kernel_code("rbf") == 2 and host_svr_kernel_code("precomputed") == 4, "host SVR kernel codes")
    var refused = False
    try:
        _ = host_svr_kernel_code("cosine")
    except error:
        refused = String(error) == "SVR kernel name is not recognized"
    require(refused, "host SVR refuses an unknown kernel in its own words")
    host_svr_check_machine(3, 0, 2147483647)
    refused = False
    try:
        host_svr_check_machine(2, -1, 1)
    except error:
        refused = _refused_with("SVR support dimensions", String(error))
    require(refused, "host SVR refuses a negative support count")
    host_svr_check_coefficients(3, 4)
    host_svc_check_coefficients(3, 2)
    host_svc_check_support(3, 0)
    refused = False
    try:
        host_svc_check_coefficients(3, 0)
    except error:
        refused = _refused_with("SVC coefficient dimensions", String(error))
    require(refused, "host SVC coef_ refuses no machine")


def test_epilogue_layouts() raises:
    require(host_svc_proba_mode(HOST_SVC_OP_LOG_PROBA) == 4 and host_svc_proba_mode(HOST_SVC_OP_PROBA) == 3,
            "host SVC probability modes")
    require(host_svc_decision_mode(True) == 0 and host_svc_decision_mode(False) == 1, "host SVC decision modes")
    require(host_svc_predict_mode(True) == 5 and host_svc_predict_mode(False) == 2, "host SVC predict modes")
    var codes = host_svc_epilogue_plan(2, 7, 3, 3)
    var binary = host_svc_epilogue_plan(5, 7, 1, 2)
    var margins = host_svc_epilogue_plan(0, 7, 6, 4)
    var scores = host_svc_epilogue_plan(1, 7, 6, 4)
    require(codes.rank == 1 and codes.rows == 7 and codes.dtype == HOST_SVC_I8
            and binary.rank == 1 and binary.dtype == HOST_SVC_I8, "host SVC label code layouts")
    require(margins.rank == 2 and margins.cols == 6 and margins.dtype == HOST_SVC_F4, "host SVC ovo margin layout")
    require(scores.rank == 2 and scores.cols == 4 and scores.dtype == HOST_SVC_F8, "host SVC score layout")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
