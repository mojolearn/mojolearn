# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""SVC multiclass, poly and probability at the core's boundary (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_svc_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_svc_suite import (
    check_ovo_pairs, check_gamma_scale, check_layout, check_linear_coef_shape, check_labels_and_weights,
    check_repeat_and_save_load, check_precomputed_save_load, check_poly_repeat, check_poly_save_load,
    check_random_state_rule, check_probability_save_load,
)


def test_ovo_pairs() raises:
    check_ovo_pairs()


def test_gamma_scale() raises:
    check_gamma_scale()


def test_layout() raises:
    check_layout()


def test_linear_coef_shape() raises:
    check_linear_coef_shape()


def test_labels_and_weights() raises:
    check_labels_and_weights()


def test_repeat_and_save_load() raises:
    check_repeat_and_save_load()


def test_precomputed_save_load() raises:
    check_precomputed_save_load()


def test_poly_repeat() raises:
    check_poly_repeat()


def test_poly_save_load() raises:
    check_poly_save_load()


def test_random_state_rule() raises:
    check_random_state_rule()


def test_probability_save_load() raises:
    check_probability_save_load()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
