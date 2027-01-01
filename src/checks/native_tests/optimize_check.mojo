# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The standalone wrapper of optimize/checks/optimize_suite.mojo (lane nf-lpqp).

    pixi run check-native-cpu optimize_check
    pixi run check-native-gpu optimize_check      (a GPU box)
"""
from std.testing import TestSuite
from optimize.checks.optimize_suite import (
    check_qp_doc, check_qp_unconstrained, check_qp_box, check_qp_status_words, check_qp_batch_invariant,
    check_simplex_doc, check_simplex_beale, check_simplex_status_words, check_bland_leaving_tie, check_pdlp_doc,
    check_minimize_rosenbrock, check_minimize_quadratic, check_minimize_slsqp, check_nelder_mead_stable_order,
    check_lbfgs_pair_not_taken,
)
from optimize.checks.optimize_suite import (  # lane w747: linprog's dual simplex and interior-point methods
    check_dual_simplex_doc, check_dual_simplex_beale, check_dual_simplex_status_words, check_ipm_doc,
    check_ipm_status_words, check_milp_two_variables, check_simplex_rules_many_threads,
)
from optimize.checks.methods_suite import (  # lane w787: LSODA, least_squares by LSMR, shgo's triangulated box
    check_lsoda_coefficients, check_plane_step, check_simplicial_complex, check_simplicial_count,
)

# One test per check (lane oracle-2, 2026-12-05): the single test_optimize (all fourteen in one) passed alone and
# crashed the whole run with rc 139 after "optimize checks: PASS"; one test each lets the suite's crash localisation
# (tools/ops/native_testsuite.sh, each test alone with --only) and the run's PASS lines name the check it follows.

def test_qp_doc() raises:
    check_qp_doc()


def test_qp_unconstrained() raises:
    check_qp_unconstrained()


def test_qp_box() raises:
    check_qp_box()


def test_qp_status_words() raises:
    check_qp_status_words()


def test_qp_batch_invariant() raises:
    check_qp_batch_invariant()


def test_simplex_doc() raises:
    check_simplex_doc()


def test_simplex_beale() raises:
    check_simplex_beale()


def test_simplex_status_words() raises:
    check_simplex_status_words()


def test_bland_leaving_tie() raises:
    check_bland_leaving_tie()


def test_simplex_rules_many_threads() raises:
    check_simplex_rules_many_threads()


def test_dual_simplex_doc() raises:
    check_dual_simplex_doc()


def test_dual_simplex_beale() raises:
    check_dual_simplex_beale()


def test_dual_simplex_status_words() raises:
    check_dual_simplex_status_words()


def test_ipm_doc() raises:
    check_ipm_doc()


def test_ipm_status_words() raises:
    check_ipm_status_words()


def test_milp_two_variables() raises:
    check_milp_two_variables()


def test_pdlp_doc() raises:
    check_pdlp_doc()


def test_minimize_rosenbrock() raises:
    check_minimize_rosenbrock()


def test_minimize_quadratic() raises:
    check_minimize_quadratic()


def test_minimize_slsqp() raises:
    check_minimize_slsqp()


def test_nelder_mead_stable_order() raises:
    check_nelder_mead_stable_order()


def test_lbfgs_pair_not_taken() raises:
    check_lbfgs_pair_not_taken()


def test_lsoda_coefficients() raises:
    check_lsoda_coefficients()


def test_plane_step() raises:
    check_plane_step()


def test_simplicial_complex() raises:
    check_simplicial_complex()


def test_simplicial_count() raises:
    check_simplicial_count()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
