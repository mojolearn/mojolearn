# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Preprocessing, encoders, discriminant and naive Bayes refusals at the core's boundary (lane checks-b): the standalone
wrapper of checks/native_tests/parity_b_prep2_suite.mojo (its module note names each check, its reference and the old
tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_prep2_suite import (
    check_label_binarizer, check_label_encoder, check_lda_refusals, check_multilabel_binarizer,
    check_one_hot_refusals, check_ordinal_refusals, check_target_encoder_refusals, check_rfe_fit_transform,
    check_nb_partial_fit_refusals, check_iterative_imputer_refusals, check_kbins_refusals, check_scaler_save_load,
    check_infinity_and_parameters, check_support_unfitted,
)


def test_label_binarizer() raises:
    check_label_binarizer()


def test_label_encoder() raises:
    check_label_encoder()


def test_lda_refusals() raises:
    check_lda_refusals()


def test_multilabel_binarizer() raises:
    check_multilabel_binarizer()


def test_one_hot_refusals() raises:
    check_one_hot_refusals()


def test_ordinal_refusals() raises:
    check_ordinal_refusals()


def test_target_encoder_refusals() raises:
    check_target_encoder_refusals()


def test_rfe_fit_transform() raises:
    check_rfe_fit_transform()


def test_nb_partial_fit_refusals() raises:
    check_nb_partial_fit_refusals()


def test_iterative_imputer_refusals() raises:
    check_iterative_imputer_refusals()


def test_kbins_refusals() raises:
    check_kbins_refusals()


def test_scaler_save_load() raises:
    check_scaler_save_load()


def test_infinity_and_parameters() raises:
    check_infinity_and_parameters()


def test_support_unfitted() raises:
    check_support_unfitted()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
