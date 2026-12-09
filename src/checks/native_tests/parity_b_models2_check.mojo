# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""NMF, PCA, ANN indexes, IVF extend, KernelRidge, PhenoGraph and random projection at the core's boundary (lane
checks-b): the standalone wrapper of checks/native_tests/parity_b_models2_suite.mojo (its module note names each check,
its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_models2_suite import (
    check_nmf_refused_fit_publishes_nothing, check_nmf_transform_keeps_fit, check_nmf_method_shapes,
    check_nmf_ignored_w_h, check_pca_full_wide_fast, check_ann_search_stable, check_ivf_extend_appends,
    check_ivf_extend_refused_unchanged, check_kernel_ridge_column_target, check_phenograph_graph,
    check_phenograph_labels_and_cut, check_phenograph_leiden_forms, check_phenograph_refusals,
    check_phenograph_non_finite, check_rp_inverse_gaussian, check_rp_inverse_sparse,
)


def test_nmf_refused_fit_publishes_nothing() raises:
    check_nmf_refused_fit_publishes_nothing()


def test_nmf_transform_keeps_fit() raises:
    check_nmf_transform_keeps_fit()


def test_nmf_method_shapes() raises:
    check_nmf_method_shapes()


def test_nmf_ignored_w_h() raises:
    check_nmf_ignored_w_h()


def test_pca_full_wide_fast() raises:
    check_pca_full_wide_fast()


def test_ann_search_stable() raises:
    check_ann_search_stable()


def test_ivf_extend_appends() raises:
    check_ivf_extend_appends()


def test_ivf_extend_refused_unchanged() raises:
    check_ivf_extend_refused_unchanged()


def test_kernel_ridge_column_target() raises:
    check_kernel_ridge_column_target()


def test_phenograph_graph() raises:
    check_phenograph_graph()


def test_phenograph_labels_and_cut() raises:
    check_phenograph_labels_and_cut()


def test_phenograph_leiden_forms() raises:
    check_phenograph_leiden_forms()


def test_phenograph_refusals() raises:
    check_phenograph_refusals()


def test_phenograph_non_finite() raises:
    check_phenograph_non_finite()


def test_rp_inverse_gaussian() raises:
    check_rp_inverse_gaussian()


def test_rp_inverse_sparse() raises:
    check_rp_inverse_sparse()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
