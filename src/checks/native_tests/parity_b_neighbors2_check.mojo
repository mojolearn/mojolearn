# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Neighbours, Leiden, sparse twins and saved cluster models at the core's boundary (lane checks-b): the standalone
wrapper of checks/native_tests/parity_b_neighbors2_suite.mojo (its module note names each check, its reference and the
old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_neighbors2_suite import (
    check_leiden_fit_predict, check_leiden_csr_twin, check_centroid_empty_query, check_saved_cluster_model,
    check_sparse_twins, check_radius_returned, check_radius_x_none, check_radius_multi_output,
    check_radius_text_labels, check_radius_fingerprint,
)


def test_leiden_fit_predict() raises:
    check_leiden_fit_predict()


def test_leiden_csr_twin() raises:
    check_leiden_csr_twin()


def test_centroid_empty_query() raises:
    check_centroid_empty_query()


def test_saved_cluster_model() raises:
    check_saved_cluster_model()


def test_sparse_twins() raises:
    check_sparse_twins()


def test_radius_returned() raises:
    check_radius_returned()


def test_radius_x_none() raises:
    check_radius_x_none()


def test_radius_multi_output() raises:
    check_radius_multi_output()


def test_radius_text_labels() raises:
    check_radius_text_labels()


def test_radius_fingerprint() raises:
    check_radius_fingerprint()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
