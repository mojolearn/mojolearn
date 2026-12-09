# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Device rows of the tree ensembles and the time-series estimators at the core's boundary (lane checks-b): the
standalone wrapper of checks/native_tests/parity_b_devices2_suite.mojo (its module note names each check, its reference
and the old tests). A check that needs two devices returns on a CPU column."""
from std.testing import TestSuite
from checks.native_tests.parity_b_devices2_suite import (
    check_ensemble_default_device, check_ensemble_cpu_device, check_member_follows_ensemble, check_gbdt_cpu_device,
    check_later_cpu_device, check_two_devices_same_bits, check_set_params_moves_fit, check_explainer_cpu_model,
    check_arima_cpu, check_autoarima_cpu, check_fitted_on_other_device, check_hw_cpu_device,
    check_hw_default_device, check_hw_explicit_gpu, check_hw_interleave, check_hw_construct_again,
    check_hw_saved_model,
)


def test_ensemble_default_device() raises:
    check_ensemble_default_device()


def test_ensemble_cpu_device() raises:
    check_ensemble_cpu_device()


def test_member_follows_ensemble() raises:
    check_member_follows_ensemble()


def test_gbdt_cpu_device() raises:
    check_gbdt_cpu_device()


def test_later_cpu_device() raises:
    check_later_cpu_device()


def test_two_devices_same_bits() raises:
    check_two_devices_same_bits()


def test_set_params_moves_fit() raises:
    check_set_params_moves_fit()


def test_explainer_cpu_model() raises:
    check_explainer_cpu_model()


def test_arima_cpu() raises:
    check_arima_cpu()


def test_autoarima_cpu() raises:
    check_autoarima_cpu()


def test_fitted_on_other_device() raises:
    check_fitted_on_other_device()


def test_hw_cpu_device() raises:
    check_hw_cpu_device()


def test_hw_default_device() raises:
    check_hw_default_device()


def test_hw_explicit_gpu() raises:
    check_hw_explicit_gpu()


def test_hw_interleave() raises:
    check_hw_interleave()


def test_hw_construct_again() raises:
    check_hw_construct_again()


def test_hw_saved_model() raises:
    check_hw_saved_model()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
