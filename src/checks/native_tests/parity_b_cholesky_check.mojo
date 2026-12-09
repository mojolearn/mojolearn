# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Cholesky at the core's boundary (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_cholesky_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_cholesky_suite import (
    check_failed_factor, check_loaded_solves, check_load_refusals, check_round_trip,
)


def test_failed_factor() raises:
    check_failed_factor()


def test_loaded_solves() raises:
    check_loaded_solves()


def test_load_refusals() raises:
    check_load_refusals()


def test_round_trip() raises:
    check_round_trip()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
