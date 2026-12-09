# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Score is the metric of the estimator's own predictions (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_score_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_score_suite import (
    check_regressor_score_is_r2, check_classifier_score_is_accuracy, check_score_refusals, check_ridgecv,
)


def test_regressor_score_is_r2() raises:
    check_regressor_score_is_r2()


def test_classifier_score_is_accuracy() raises:
    check_classifier_score_is_accuracy()


def test_score_refusals() raises:
    check_score_refusals()


def test_ridgecv() raises:
    check_ridgecv()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
