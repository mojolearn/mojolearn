# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Nonlinear mixed effects at the core's boundary (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_nlme_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_nlme_suite import (
    check_fit_attributes, check_covariance_forms, check_input_order, check_save_load_predicts, check_predict_rules,
    check_record_refusals, check_refusals_by_name, check_simulate_seed, check_three_compartment,
    check_combined_error_forms, check_gaps2_defaults, check_fixed_theta_counts, check_omega_sigma_fixed,
    check_parameterization, check_gaps2_refusals, check_focei_ignores_saem, check_saem_attributes,
    check_saem_one_eta, check_saem_refusals, check_saem_defaults, check_unknown_method,
)


def test_fit_attributes() raises:
    check_fit_attributes()


def test_covariance_forms() raises:
    check_covariance_forms()


def test_input_order() raises:
    check_input_order()


def test_save_load_predicts() raises:
    check_save_load_predicts()


def test_predict_rules() raises:
    check_predict_rules()


def test_record_refusals() raises:
    check_record_refusals()


def test_refusals_by_name() raises:
    check_refusals_by_name()


def test_simulate_seed() raises:
    check_simulate_seed()


def test_three_compartment() raises:
    check_three_compartment()


def test_combined_error_forms() raises:
    check_combined_error_forms()


def test_gaps2_defaults() raises:
    check_gaps2_defaults()


def test_fixed_theta_counts() raises:
    check_fixed_theta_counts()


def test_omega_sigma_fixed() raises:
    check_omega_sigma_fixed()


def test_parameterization() raises:
    check_parameterization()


def test_gaps2_refusals() raises:
    check_gaps2_refusals()


def test_focei_ignores_saem() raises:
    check_focei_ignores_saem()


def test_saem_attributes() raises:
    check_saem_attributes()


def test_saem_one_eta() raises:
    check_saem_one_eta()


def test_saem_refusals() raises:
    check_saem_refusals()


def test_saem_defaults() raises:
    check_saem_defaults()


def test_unknown_method() raises:
    check_unknown_method()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
