# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Imported tree models and tree explainers at the core's boundary (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_trees_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_trees_suite import (
    check_xgboost_predict, check_lightgbm_multiclass, check_device_cpu_matches, check_construction_refusals,
    check_contributions, check_predict_refusals, check_feature_count, check_close, check_classes_and_names,
    check_lightgbm_linear, check_gbdt_symmetric, check_gbdt_needs_data, check_gbdt_depthwise, check_gbdt_multiclass,
    check_gbdt_adapters, check_gbdt_missing, check_gbdt_refusals_close, check_forest_interactions,
    check_forest_classifier_axis, check_forest_refusals_close, check_imported_background, check_imported_lightgbm,
)


def test_xgboost_predict() raises:
    check_xgboost_predict()


def test_lightgbm_multiclass() raises:
    check_lightgbm_multiclass()


def test_device_cpu_matches() raises:
    check_device_cpu_matches()


def test_construction_refusals() raises:
    check_construction_refusals()


def test_contributions() raises:
    check_contributions()


def test_predict_refusals() raises:
    check_predict_refusals()


def test_feature_count() raises:
    check_feature_count()


def test_close() raises:
    check_close()


def test_classes_and_names() raises:
    check_classes_and_names()


def test_lightgbm_linear() raises:
    check_lightgbm_linear()


def test_gbdt_symmetric() raises:
    check_gbdt_symmetric()


def test_gbdt_needs_data() raises:
    check_gbdt_needs_data()


def test_gbdt_depthwise() raises:
    check_gbdt_depthwise()


def test_gbdt_multiclass() raises:
    check_gbdt_multiclass()


def test_gbdt_adapters() raises:
    check_gbdt_adapters()


def test_gbdt_missing() raises:
    check_gbdt_missing()


def test_gbdt_refusals_close() raises:
    check_gbdt_refusals_close()


def test_forest_interactions() raises:
    check_forest_interactions()


def test_forest_classifier_axis() raises:
    check_forest_classifier_axis()


def test_forest_refusals_close() raises:
    check_forest_refusals_close()


def test_imported_background() raises:
    check_imported_background()


def test_imported_lightgbm() raises:
    check_imported_lightgbm()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
