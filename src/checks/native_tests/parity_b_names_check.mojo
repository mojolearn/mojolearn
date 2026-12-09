# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""get_feature_names_out (lane checks-b): the standalone wrapper of checks/native_tests/parity_b_names_suite.mojo (its
module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_names_suite import (
    check_one_to_one_names, check_class_prefixed_names, check_polynomial_names, check_selected_names,
    check_spline_names, check_isotonic_name, check_imputer_drops_empty, check_not_fitted,
)


def test_one_to_one_names() raises:
    check_one_to_one_names()


def test_class_prefixed_names() raises:
    check_class_prefixed_names()


def test_polynomial_names() raises:
    check_polynomial_names()


def test_selected_names() raises:
    check_selected_names()


def test_spline_names() raises:
    check_spline_names()


def test_isotonic_name() raises:
    check_isotonic_name()


def test_imputer_drops_empty() raises:
    check_imputer_drops_empty()


def test_not_fitted() raises:
    check_not_fitted()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
