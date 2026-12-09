# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Preprocessing, naive Bayes and discriminant behaviours (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_prep_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_prep_suite import (
    check_minmax_inverse_round_trip, check_maxabs_values_and_nan, check_binarizer_threshold, check_normalizer_l2,
    check_polynomial_values, check_variance_threshold, check_select_k_best, check_spline_partition_of_unity,
    check_power_round_trip, check_quantile_unit_interval, check_kbins_uniform_ordinal, check_simple_imputer_mean,
    check_iterative_imputer, check_gaussian_nb, check_categorical_nb_partial, check_scores_are_accuracy,
    check_lda_fit_transform,
)


def test_minmax_inverse_round_trip() raises:
    check_minmax_inverse_round_trip()


def test_maxabs_values_and_nan() raises:
    check_maxabs_values_and_nan()


def test_binarizer_threshold() raises:
    check_binarizer_threshold()


def test_normalizer_l2() raises:
    check_normalizer_l2()


def test_polynomial_values() raises:
    check_polynomial_values()


def test_variance_threshold() raises:
    check_variance_threshold()


def test_select_k_best() raises:
    check_select_k_best()


def test_spline_partition_of_unity() raises:
    check_spline_partition_of_unity()


def test_power_round_trip() raises:
    check_power_round_trip()


def test_quantile_unit_interval() raises:
    check_quantile_unit_interval()


def test_kbins_uniform_ordinal() raises:
    check_kbins_uniform_ordinal()


def test_simple_imputer_mean() raises:
    check_simple_imputer_mean()


def test_iterative_imputer() raises:
    check_iterative_imputer()


def test_gaussian_nb() raises:
    check_gaussian_nb()


def test_categorical_nb_partial() raises:
    check_categorical_nb_partial()


def test_scores_are_accuracy() raises:
    check_scores_are_accuracy()


def test_lda_fit_transform() raises:
    check_lda_fit_transform()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
