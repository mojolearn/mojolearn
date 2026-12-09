# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Decomposition, SVM and tree-ensemble behaviours (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_models_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_models_suite import (
    check_pca_refusals, check_truncated_svd_refusals, check_spectral_embedding_size, check_nmf_refusals,
    check_svc_refusals, check_svc_precomputed_is_linear, check_tree_nonfinite_refusals,
)


def test_pca_refusals() raises:
    check_pca_refusals()


def test_truncated_svd_refusals() raises:
    check_truncated_svd_refusals()


def test_spectral_embedding_size() raises:
    check_spectral_embedding_size()


def test_nmf_refusals() raises:
    check_nmf_refusals()


def test_svc_refusals() raises:
    check_svc_refusals()


def test_svc_precomputed_is_linear() raises:
    check_svc_precomputed_is_linear()


def test_tree_nonfinite_refusals() raises:
    check_tree_nonfinite_refusals()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
