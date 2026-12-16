# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The explicit host IsolationForest scoring's RUN decisions (bindings/host_iforest_run.mojo, lane typed-core-L4 wave
2): output codes, routes, the stored-knob resolution and refusals, the index and forest checks, the output layout,
the token replacement, the reported offset_ and the kernel-error words, with the door's words."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from isolation_forest.host_iforest_run import (
    host_iforest_want, host_iforest_check_trees, host_iforest_samples_auto, host_iforest_samples_count,
    host_iforest_samples_fraction, host_iforest_check_depth, host_iforest_features_count, host_iforest_features_fraction,
    host_iforest_contamination_auto, host_iforest_contamination, host_iforest_check_seed, host_iforest_refuse_option,
    host_iforest_route, host_iforest_check_width, host_iforest_check_train_shape, host_iforest_check_dims,
    host_iforest_forest_trees, host_iforest_check_forest_fitted, host_iforest_labels, host_iforest_info_words,
    host_iforest_widen, host_iforest_token_replaced, host_iforest_forest_token_replaced, host_iforest_offset,
    host_iforest_max_samples, host_iforest_kernel_error, HOST_IFOREST_WANT_SCORES, HOST_IFOREST_WANT_DECISION,
    HOST_IFOREST_WANT_LABELS, HOST_IFOREST_ROUTE_TRAIN, HOST_IFOREST_ROUTE_FOREST, HOST_IFOREST_WARM_START,
    HOST_IFOREST_OUTPUT_TYPE,
)


def test_codes_and_routes() raises:
    require(host_iforest_want("host_infer_predict") == HOST_IFOREST_WANT_LABELS
            and host_iforest_want("host_infer_decision_function") == HOST_IFOREST_WANT_DECISION
            and host_iforest_want("host_infer_score_samples") == HOST_IFOREST_WANT_SCORES, "host iforest output codes")
    require(host_iforest_route(True, False) == HOST_IFOREST_ROUTE_TRAIN
            and host_iforest_route(False, True) == HOST_IFOREST_ROUTE_FOREST, "host iforest routes")
    var refused = False
    try:
        _ = host_iforest_route(False, False)
    except error:
        refused = String(error) == "IsolationForest requires fit before scoring"
    require(refused, "host iforest refuses an unfitted model")
    require(host_iforest_labels(HOST_IFOREST_WANT_LABELS) and not host_iforest_labels(HOST_IFOREST_WANT_SCORES),
            "predict writes int32 labels")
    require(host_iforest_info_words(True) == 4 and host_iforest_info_words(False) == 3, "run report words")
    require(host_iforest_widen(HOST_IFOREST_WANT_SCORES, True) and not host_iforest_widen(HOST_IFOREST_WANT_LABELS, True)
            and not host_iforest_widen(HOST_IFOREST_WANT_DECISION, False), "public scores are widened")


def test_knobs() raises:
    host_iforest_check_trees(1)
    var auto = host_iforest_samples_auto(True)
    var count = host_iforest_samples_count(64)
    var fraction = host_iforest_samples_fraction(0.5)
    require(auto.mode == 0 and auto.count == 256 and auto.fraction == 1.0 and count.mode == 1 and count.count == 64
            and fraction.mode == 2 and fraction.count == 256 and fraction.fraction == 0.5, "max_samples knobs")
    var features = host_iforest_features_count(3)
    var share = host_iforest_features_fraction(1.0)
    require(features.mode == 1 and features.count == 3 and share.mode == 0 and share.count == 0
            and share.fraction == 1.0, "max_features knobs")
    host_iforest_check_depth(False, -1)
    host_iforest_contamination_auto(True)
    require(host_iforest_contamination(0.5) == 0.5, "contamination fraction")
    host_iforest_check_seed(4294967295)
    host_iforest_refuse_option(HOST_IFOREST_WARM_START, False)
    var refused = False
    try:
        host_iforest_check_depth(True, -1)
    except error:
        refused = String(error) == "IsolationForest max_depth must be None or positive"
    require(refused, "an explicit max_depth below one is refused")
    refused = False
    try:
        _ = host_iforest_samples_fraction(0.0)
    except error:
        refused = String(error) == "IsolationForest fractional max_samples must be in (0, 1]"
    require(refused, "a zero max_samples fraction is refused")
    refused = False
    try:
        _ = host_iforest_contamination(0.6)
    except error:
        refused = String(error) == "IsolationForest contamination must be auto or in (0, .5]"
    require(refused, "contamination above one half is refused")
    refused = False
    try:
        host_iforest_check_seed(4294967296)
    except error:
        refused = String(error) == "IsolationForest random_state must fit uint32"
    require(refused, "a seed past uint32 is refused")
    refused = False
    try:
        host_iforest_refuse_option(HOST_IFOREST_OUTPUT_TYPE, True)
    except error:
        refused = String(error) == "NotImplementedError: IsolationForest output_type is not supported"
    require(refused, "output_type is refused")


def test_checks_and_reports() raises:
    host_iforest_check_width(4, 4)
    host_iforest_check_train_shape(2, 4, 4)
    host_iforest_check_dims(4, 536870911)
    host_iforest_check_forest_fitted(True, True)
    require(host_iforest_forest_trees(4, 21, 21, 21, 21) == 3, "saved forest tree count")
    var refused = False
    try:
        host_iforest_check_train_shape(1, -1, 4)
    except error:
        refused = String(error) == "IsolationForest fitted sample shape differs from fitted dimensions"
    require(refused, "a 1-D sample block is refused")
    refused = False
    try:
        host_iforest_check_dims(4, 536870912)
    except error:
        refused = String(error) == "IsolationForest fitted dimensions exceed native indexing"
    require(refused, "samples past 32-bit indexing are refused")
    refused = False
    try:
        _ = host_iforest_forest_trees(1, 0, 0, 0, 0)
    except error:
        refused = String(error) == "IsolationForest saved forest arrays do not have matching lengths"
    require(refused, "an empty saved forest is refused")
    require(host_iforest_token_replaced(5, 5, False) and not host_iforest_token_replaced(5, 5, True)
            and not host_iforest_forest_token_replaced(0, 3, False) and host_iforest_forest_token_replaced(4, 3, True),
            "resident token replacement")
    require(host_iforest_offset(-0.1) == Float64(Float32(-0.1)) and host_iforest_max_samples(256.0) == 256,
            "reported offset_ and max_samples_")
    require(host_iforest_kernel_error("X has NaN", "IsolationForest") == "Input X contains NaN or infinity (IsolationForest: X has NaN)"
            and host_iforest_kernel_error("bad", "IsolationForest") == "HostIForestKernelError: bad", "kernel error words")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
