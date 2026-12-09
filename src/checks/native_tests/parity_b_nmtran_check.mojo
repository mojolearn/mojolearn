# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""NM-TRAN at the core's boundary (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_nmtran_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_nmtran_suite import (
    check_from_nmtran_values, check_fixed_keyword_refused, check_read_from_a_file, check_lag_time_refused,
    check_same_fit_as_by_hand, check_to_nmtran_before_fit,
)


def test_from_nmtran_values() raises:
    check_from_nmtran_values()


def test_fixed_keyword_refused() raises:
    check_fixed_keyword_refused()


def test_read_from_a_file() raises:
    check_read_from_a_file()


def test_lag_time_refused() raises:
    check_lag_time_refused()


def test_same_fit_as_by_hand() raises:
    check_same_fit_as_by_hand()


def test_to_nmtran_before_fit() raises:
    check_to_nmtran_before_fit()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
