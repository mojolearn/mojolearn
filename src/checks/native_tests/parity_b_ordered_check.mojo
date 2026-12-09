# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""OrderedRMSE and saved scalers at the core's boundary (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_ordered_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_ordered_suite import (
    check_ordered_fit, check_ordered_permutations, check_ordered_options, check_ordered_unsupported,
    check_ordered_weights, check_saved_scaler_default,
)


def test_ordered_fit() raises:
    check_ordered_fit()


def test_ordered_permutations() raises:
    check_ordered_permutations()


def test_ordered_options() raises:
    check_ordered_options()


def test_ordered_unsupported() raises:
    check_ordered_unsupported()


def test_ordered_weights() raises:
    check_ordered_weights()


def test_saved_scaler_default() raises:
    check_saved_scaler_default()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
