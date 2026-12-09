# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Neighbors and kernel behaviours (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_neighbors_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_neighbors_suite import (
    check_radius_hand_votes, check_radius_docstring_and_outliers, check_radius_refusals,
    check_nearest_centroid_log_proba, check_nearest_centroid_variance, check_optics_min_samples,
    check_optics_dbscan_refit, check_kernel_ridge_precomputed_multioutput, check_kernel_features_check_ignored_y,
)


def test_radius_hand_votes() raises:
    check_radius_hand_votes()


def test_radius_docstring_and_outliers() raises:
    check_radius_docstring_and_outliers()


def test_radius_refusals() raises:
    check_radius_refusals()


def test_nearest_centroid_log_proba() raises:
    check_nearest_centroid_log_proba()


def test_nearest_centroid_variance() raises:
    check_nearest_centroid_variance()


def test_optics_min_samples() raises:
    check_optics_min_samples()


def test_optics_dbscan_refit() raises:
    check_optics_dbscan_refit()


def test_kernel_ridge_precomputed_multioutput() raises:
    check_kernel_ridge_precomputed_multioutput()


def test_kernel_features_check_ignored_y() raises:
    check_kernel_features_check_ignored_y()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
