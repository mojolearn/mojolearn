# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Scrublet and the spectral estimators at the core's boundary (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_single_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_single_suite import (
    check_scrublet_shapes, check_scrublet_sim_higher, check_scrublet_csr_twin, check_scrublet_seed,
    check_scrublet_fit_predict, check_scrublet_gene_mask, check_scrublet_mask_refusals, check_embedding_eigen_tol,
    check_embedding_shape_repeat, check_embedding_refusals, check_predict_nearest, check_predict_precomputed,
)


def test_scrublet_shapes() raises:
    check_scrublet_shapes()


def test_scrublet_sim_higher() raises:
    check_scrublet_sim_higher()


def test_scrublet_csr_twin() raises:
    check_scrublet_csr_twin()


def test_scrublet_seed() raises:
    check_scrublet_seed()


def test_scrublet_fit_predict() raises:
    check_scrublet_fit_predict()


def test_scrublet_gene_mask() raises:
    check_scrublet_gene_mask()


def test_scrublet_mask_refusals() raises:
    check_scrublet_mask_refusals()


def test_embedding_eigen_tol() raises:
    check_embedding_eigen_tol()


def test_embedding_shape_repeat() raises:
    check_embedding_shape_repeat()


def test_embedding_refusals() raises:
    check_embedding_refusals()


def test_predict_nearest() raises:
    check_predict_nearest()


def test_predict_precomputed() raises:
    check_predict_precomputed()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
