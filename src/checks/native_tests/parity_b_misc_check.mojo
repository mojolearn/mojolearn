# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Splitters, ClassicalMDS and the SGD fit loop at the core's boundary (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_misc_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_misc_suite import (
    check_leave_p_out_order, check_kfold_too_many_splits, check_classical_mds_refusal, check_sgd_fit_loop_after,
    check_sgd_fit_loop_before,
)


def test_leave_p_out_order() raises:
    check_leave_p_out_order()


def test_kfold_too_many_splits() raises:
    check_kfold_too_many_splits()


def test_classical_mds_refusal() raises:
    check_classical_mds_refusal()


def test_sgd_fit_loop_after() raises:
    check_sgd_fit_loop_after()


def test_sgd_fit_loop_before() raises:
    check_sgd_fit_loop_before()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
