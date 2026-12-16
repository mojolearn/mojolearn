# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PCA and TruncatedSVD refusals the old Python tests covered and no current check does (audit parity-tests E, chunk 6,
2026-12-09; from e8b04101e1^ bindings/mojolearn/tests/test_pca_full_surface.py and test_pca_whitening_surface.py).

    wide full, fast      x_decomp/pca_fit_run.mojo `pca_check_shape`: svd_solver='full' on a 3 x 8 matrix outside
                         `identical` (mode 0) is refused with "needs at least as many samples as features and got
                         3 x 8" (the R-SVD needs a tall matrix, DEVIATION 593); in `identical` (mode 1) it is admitted
    component bound      `pca_check_solver_count`: the dense route with n_components 4 > min(3, 8) is refused with
                         "full SVD n_components cannot exceed min(n_samples, n_features)"; 3 is admitted
    TruncatedSVD tol     x_decomp/tsvd_run.mojo `tsvd_tol_refuse`: tol 1e-4 is ARPACK's and refused naming ARPACK;
                         0.0 is admitted
    TruncatedSVD arpack  `tsvd_algorithm_code("arpack")` is -1 (refused by the door with the value's repr); the three
                         admitted words have their codes
    whitening state      decomposition/decomp_host_impl.mojo `pca_whiten_host_run`: a negative singular value is
                         refused with "nonnegative"; an infinite singular value, a NaN component and an infinite mean
                         are refused with "finite"; the refusal comes before any output word is written (the output's
                         guard words are unchanged); the same state with finite values transforms (the control)

The old tests changed the fitted arrays in place through NumPy views; the core owns its fitted state now, so the
whitening refusals are checked on the core's own call with the state words given directly. Every case is an
independent unit across the host cores (`check_cases`).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.hostptr import f32_ptr
from decomposition.decomp_host_impl import pca_whiten_host_run
from x_decomp.pca_fit_run import PCAFitRoute, pca_check_shape, pca_check_solver_count
from x_decomp.tsvd_run import (
    tsvd_tol_refuse, tsvd_algorithm_code, TSVD_ALGO_COVARIANCE_EIGH, TSVD_ALGO_JACOBI, TSVD_ALGO_RANDOMIZED,
)

comptime PARITY_PCA_SHAPE_CASES = 7
comptime PARITY_PCA_WHITEN_CASES = 5
comptime _GUARD = Float32(27182.5)


def _refused_with(problem: Error, text: String, what: String) raises:
    require(text in String(problem), what + ": unexpected refusal: " + String(problem))


def shape_case(unit: Int) raises:
    if unit == 0:
        try:
            pca_check_shape(PCAFitRoute(True, False), 3, 8, 0)
            raise Error("a wide full fit outside identical was admitted")
        except problem:
            _refused_with(problem, "needs at least as many samples as features and got 3 x 8", "wide full, fast")
    elif unit == 1:
        pca_check_shape(PCAFitRoute(True, False), 3, 8, 1)  # identical: the dense route takes the wide matrix
    elif unit == 2:
        try:
            pca_check_solver_count(PCAFitRoute(True, False), 4, 3, 8)
            raise Error("n_components 4 > min(3, 8) was admitted")
        except problem:
            _refused_with(problem, "full SVD n_components cannot exceed min(n_samples, n_features)", "component bound")
    elif unit == 3:
        pca_check_solver_count(PCAFitRoute(True, False), 3, 3, 8)
    elif unit == 4:
        try:
            tsvd_tol_refuse(1e-4)
            raise Error("TruncatedSVD tol 1e-4 was admitted")
        except problem:
            _refused_with(problem, "NotImplementedError: mojolearn TruncatedSVD: tol is ARPACK's convergence tolerance",
                          "TruncatedSVD tol")
    elif unit == 5:
        tsvd_tol_refuse(0.0)
    else:
        require(tsvd_algorithm_code(String("arpack")) == -1, "TruncatedSVD algorithm 'arpack' has a code")
        require(tsvd_algorithm_code(String("randomized")) == TSVD_ALGO_RANDOMIZED, "randomized code")
        require(tsvd_algorithm_code(String("covariance_eigh")) == TSVD_ALGO_COVARIANCE_EIGH, "covariance_eigh code")
        require(tsvd_algorithm_code(String("jacobi")) == TSVD_ALGO_JACOBI, "jacobi code")


def whiten_case(unit: Int) raises:
    # one query row of 2 features, 2 components (the identity), fitted on 8 rows; unit 4 is the finite control
    var x: List[Float32] = [0.5, 0.25]
    var mean: List[Float32] = [0.0, 0.0]
    var components: List[Float32] = [1.0, 0.0, 0.0, 1.0]
    var singular: List[Float32] = [2.0, 1.0]
    var inf = Float32(1.0) / Float32(0.0)
    var expected = String("finite")
    if unit == 0:
        singular[0] = -1.0
        expected = String("nonnegative")
    elif unit == 1:
        singular[0] = inf
    elif unit == 2:
        components[0] = Float32(0.0) / Float32(0.0)
    elif unit == 3:
        mean[0] = inf
    var dst = List[Float32](length=2, fill=_GUARD)
    var refused = False
    try:
        pca_whiten_host_run(Int(x.unsafe_ptr()), Int(mean.unsafe_ptr()), Int(components.unsafe_ptr()),
                            Int(singular.unsafe_ptr()), f32_ptr(Int(dst.unsafe_ptr())), 1, 2, 2, 8, 2, 2, False)
    except problem:
        refused = True
        _refused_with(problem, expected, "whitening state case " + String(unit))
    if unit < 4:
        require(refused, "whitening state case " + String(unit) + " was admitted")
        require(dst[0] == _GUARD and dst[1] == _GUARD, "a refused whitening call wrote its output")
    else:
        require(not refused, "a finite whitening state was refused")
        require(dst[0] != _GUARD and dst[1] != _GUARD, "the finite whitening call wrote no output")
    _ = x
    _ = mean
    _ = components
    _ = singular
    _ = dst


def test_pca_shape_and_solver_refusals() raises:
    check_cases("parity_pca shape", PARITY_PCA_SHAPE_CASES, shape_case)


def test_pca_whitening_state_refusals() raises:
    check_cases("parity_pca whitening", PARITY_PCA_WHITEN_CASES, whiten_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
