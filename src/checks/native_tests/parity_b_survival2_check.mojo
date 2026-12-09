# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Cox, competing risks, AFT and the random survival forest at the core's boundary (lane checks-b): the standalone
wrapper of checks/native_tests/parity_b_survival2_suite.mojo (its module note names each check, its reference and the
old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_survival2_suite import (
    check_cox_attributes, check_cox_predictions, check_cox_options, check_cox_refusals, check_cox_entry_strata,
    check_cox_devices, check_aj_attributes, check_aj_no_variance, check_aj_refusals, check_cause_specific,
    check_finegray_fit_predict, check_finegray_refusals, check_aft_attributes, check_aft_refusals, check_rsf_shapes,
    check_rsf_params, check_rsf_refit_device, check_rsf_refused_data, check_rsf_refused_settings,
    check_rsf_refit_and_clone,
)


def test_cox_attributes() raises:
    check_cox_attributes()


def test_cox_predictions() raises:
    check_cox_predictions()


def test_cox_options() raises:
    check_cox_options()


def test_cox_refusals() raises:
    check_cox_refusals()


def test_cox_entry_strata() raises:
    check_cox_entry_strata()


def test_cox_devices() raises:
    check_cox_devices()


def test_aj_attributes() raises:
    check_aj_attributes()


def test_aj_no_variance() raises:
    check_aj_no_variance()


def test_aj_refusals() raises:
    check_aj_refusals()


def test_cause_specific() raises:
    check_cause_specific()


def test_finegray_fit_predict() raises:
    check_finegray_fit_predict()


def test_finegray_refusals() raises:
    check_finegray_refusals()


def test_aft_attributes() raises:
    check_aft_attributes()


def test_aft_refusals() raises:
    check_aft_refusals()


def test_rsf_shapes() raises:
    check_rsf_shapes()


def test_rsf_params() raises:
    check_rsf_params()


def test_rsf_refit_device() raises:
    check_rsf_refit_device()


def test_rsf_refused_data() raises:
    check_rsf_refused_data()


def test_rsf_refused_settings() raises:
    check_rsf_refused_settings()


def test_rsf_refit_and_clone() raises:
    check_rsf_refit_and_clone()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
