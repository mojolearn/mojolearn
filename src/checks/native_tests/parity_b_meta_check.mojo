# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Meta-estimators and recurrent scores at the core's boundary (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_meta_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_meta_suite import (
    check_recurrent_classifier_score, check_recurrent_regressor_score, check_stacking_fit_transform,
    check_stacking_n_jobs, check_meta_device_default, check_meta_device_words, check_meta_device_cpu,
    check_search_hands_device, check_iterimp_one_step, check_iterimp_transform_repeats, check_iterimp_classifier_step,
)


def test_recurrent_classifier_score() raises:
    check_recurrent_classifier_score()


def test_recurrent_regressor_score() raises:
    check_recurrent_regressor_score()


def test_stacking_fit_transform() raises:
    check_stacking_fit_transform()


def test_stacking_n_jobs() raises:
    check_stacking_n_jobs()


def test_meta_device_default() raises:
    check_meta_device_default()


def test_meta_device_words() raises:
    check_meta_device_words()


def test_meta_device_cpu() raises:
    check_meta_device_cpu()


def test_search_hands_device() raises:
    check_search_hands_device()


def test_iterimp_one_step() raises:
    check_iterimp_one_step()


def test_iterimp_transform_repeats() raises:
    check_iterimp_transform_repeats()


def test_iterimp_classifier_step() raises:
    check_iterimp_classifier_step()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
