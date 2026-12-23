# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The covariance family (lane new-finance, 2026-12-06): EmpiricalCovariance, ShrunkCovariance, LedoitWolf, OAS and
the functions, through their programs (covariance/run.mojo) on the host x_prep transport (covariance/fn_entry.mojo
`cov_fn_plan[False]`), against CLOSED FORMS of scikit-learn's formulas (no expected number comes from Mojolearn):

  data A (4 x 2): rows (2,0), (-2,0), (0,1), (0,-1); data B (16 x 2): data A four times. Both have mean 0 and the
  empirical covariance C = diag(2, 0.5) (divisor n): trace 2.5, mu = 1.25, delta_ = sum C^2 = 4.25.
  * Ledoit-Wolf on B (sklearn `ledoit_wolf_shrinkage`): beta_ = sum |x|^4 = 8*16 + 8*1 = 136,
    beta = (136/16 - 4.25) / (2*16) = 0.1328125, delta = (4.25 - 2*1.25*2.5 + 2*1.25^2) / 2 = 0.5625,
    shrinkage = 17/72, covariance diag(131.25/72, 48.75/72).
  * Ledoit-Wolf on A: beta = (34/4 - 4.25) / 8 = 0.53125, shrinkage = 0.53125 / 0.5625 = 17/18.
  * OAS on B (sklearn `_oas`): alpha = 4.25/4, num = 2.625, den = 17 (1.0625 - 0.78125) = 4.78125, shrinkage 28/51;
    on A den = 5 * 0.28125 < num: shrinkage 1, covariance 1.25 I.
  * the empirical covariance about the mean of data D (rows (1,1), (3,1), (1,3), (3,3); mean (2,2)): I; with
    assume_centered: X'X / 4 = [[5, 4], [4, 5]], location 0.
  * mahalanobis of (2,0) under diag(a, b): 4 / a; score = (-mean distance + log det P - 2 log 2 pi) / 2.
  * error_norm of covariance_ + diag(1, 0) against covariance_: frobenius squared scaled 1/2, spectral squared
    scaled 1/2, frobenius unscaled not squared 1.
  * log_likelihood(I, 2I) = (-4 + log 4 - 2 log 2 pi) / 2.
And what no case of the C functions reaches of the graphical lasso (covariance/glasso_run.mojo): splits that repeat a
row, a fit and a path that go on in a second program, alpha=inf.
The shared bodies (covariance/body.mojo) are checked alone too (lw_lambda, oas_lambda, shrunk_value). Agreement with
scikit-learn on random data: checks/native_tests/oracle_finance.mojo.

    pixi run mojo run -I . checks/native_tests/finance_covariance.mojo
"""
from std.math import inf, log
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from x_prep.prep_classify_prog_run import ClsBorrowed
from covariance.body import lw_lambda, oas_lambda, shrunk_value
from covariance.words import (
    COV_KIND_EMPIRICAL, COV_KIND_SHRUNK, COV_KIND_LEDOIT_WOLF, COV_KIND_OAS, COV_NORM_FROBENIUS, COV_NORM_SPECTRAL,
)
from covariance.run import (
    CovFitted, cov_fit_run, cov_mahalanobis_run, cov_score_run, cov_error_norm_run, cov_shrunk_run, cov_loglik_run,
)
from covariance.fn_entry import cov_fn_plan
from covariance.glasso_run import (
    CovGlassoSearch, GlassoOptions, cov_glasso_cv_run, cov_glasso_fit_run, cov_glasso_given,
)

comptime _LOG_2PI = 1.8378770664093453


def _close(got: Float64, want: Float64, tol: Float64, what: String) raises:
    require(abs(got - want) <= tol * (1.0 + abs(want)), what + ": got " + String(got) + ", want " + String(want))


def _data_a() -> List[Float32]:
    var x: List[Float32] = [2.0, 0.0, -2.0, 0.0, 0.0, 1.0, 0.0, -1.0]
    return x^


def _data_b() -> List[Float32]:
    var x = List[Float32](capacity=32)
    for _ in range(4):  # small-loop(data A four times)
        x.append(2.0)
        x.append(0.0)
        x.append(-2.0)
        x.append(0.0)
        x.append(0.0)
        x.append(1.0)
        x.append(0.0)
        x.append(-1.0)
    return x^


def _fit(x: List[Float32], n: Int, kind: Int, assume_centered: Bool, shrinkage: Float64) raises -> CovFitted:
    var kept = 0
    var fitted = cov_fit_run(cov_fn_plan[False](), ClsBorrowed(Int(x.unsafe_ptr()), n * 2, 0, 0, 0, 0), n, 2, kind,
                             assume_centered, shrinkage, True, -1, kept)
    _ = len(x)
    return fitted^


def _diag(f: CovFitted, a: Float64, b: Float64, what: String) raises:
    _close(Float64(f.covariance[0]), a, 1e-5, what + " covariance_[0,0]")
    _close(Float64(f.covariance[3]), b, 1e-5, what + " covariance_[1,1]")
    require(abs(f.covariance[1]) <= 1e-6 and abs(f.covariance[2]) <= 1e-6, what + ": off-diagonal not 0")


def test_bodies() raises:
    _close(Float64(lw_lambda(2.5, 1.25, 4.25, 136.0, 16.0, 2)), 17.0 / 72.0, 1e-6, "lw_lambda data B")
    _close(Float64(lw_lambda(2.5, 1.25, 4.25, 34.0, 4.0, 2)), 17.0 / 18.0, 1e-6, "lw_lambda data A")
    _close(Float64(lw_lambda(2.0, 2.0, 4.0, 64.0, 4.0, 1)), 0.0, 0.0, "lw_lambda one feature")
    _close(Float64(oas_lambda(1.25, 4.25, 16.0, 2)), 28.0 / 51.0, 1e-6, "oas_lambda data B")
    _close(Float64(oas_lambda(1.25, 4.25, 4.0, 2)), 1.0, 0.0, "oas_lambda data A (capped)")
    _close(Float64(shrunk_value(2.0, True, 0.9, 0.125)), 1.925, 1e-6, "shrunk_value diagonal")
    _close(Float64(shrunk_value(1.0, False, 0.9, 0.125)), 0.9, 1e-6, "shrunk_value off-diagonal")


def test_ledoit_wolf() raises:
    var b = _fit(_data_b(), 16, COV_KIND_LEDOIT_WOLF, False, 0.0)
    _close(b.shrinkage, 17.0 / 72.0, 1e-5, "LedoitWolf B shrinkage_")
    _diag(b, 131.25 / 72.0, 48.75 / 72.0, "LedoitWolf B")
    var a = _fit(_data_a(), 4, COV_KIND_LEDOIT_WOLF, True, 0.0)
    _close(a.shrinkage, 17.0 / 18.0, 1e-5, "LedoitWolf A shrinkage_")
    _diag(a, (2.0 + 21.25) / 18.0, (0.5 + 21.25) / 18.0, "LedoitWolf A")


def test_oas() raises:
    var b = _fit(_data_b(), 16, COV_KIND_OAS, False, 0.0)
    _close(b.shrinkage, 28.0 / 51.0, 1e-5, "OAS B shrinkage_")
    _diag(b, 81.0 / 51.0, 46.5 / 51.0, "OAS B")
    var a = _fit(_data_a(), 4, COV_KIND_OAS, False, 0.0)
    _close(a.shrinkage, 1.0, 0.0, "OAS A shrinkage_ (capped)")
    _diag(a, 1.25, 1.25, "OAS A")


def test_shrunk_and_empirical() raises:
    var s = _fit(_data_b(), 16, COV_KIND_SHRUNK, False, 0.5)
    _diag(s, 1.625, 0.875, "ShrunkCovariance(0.5)")
    var d: List[Float32] = [1.0, 1.0, 3.0, 1.0, 1.0, 3.0, 3.0, 3.0]
    var e = _fit(d, 4, COV_KIND_EMPIRICAL, False, 0.0)
    _close(Float64(e.location[0]), 2.0, 1e-6, "EmpiricalCovariance location_[0]")
    _diag(e, 1.0, 1.0, "EmpiricalCovariance D")
    var c = _fit(d, 4, COV_KIND_EMPIRICAL, True, 0.0)
    _close(Float64(c.location[0]), 0.0, 0.0, "assume_centered location_")
    _close(Float64(c.covariance[0]), 5.0, 1e-6, "assume_centered [0,0]")
    _close(Float64(c.covariance[1]), 4.0, 1e-6, "assume_centered [0,1]")
    _close(Float64(c.precision[0]), 5.0 / 9.0, 1e-5, "assume_centered precision [0,0] (inverse of [[5,4],[4,5]])")
    _close(Float64(c.precision[1]), -4.0 / 9.0, 1e-5, "assume_centered precision [0,1]")


def test_queries() raises:
    var x = _data_b()
    var f = _fit(x, 16, COV_KIND_LEDOIT_WOLF, False, 0.0)
    var a = 131.25 / 72.0
    var b = 48.75 / 72.0
    var plan = cov_fn_plan[False]()
    var dist = List[Float32](length=16, fill=-7.0)
    var kept = 0
    cov_mahalanobis_run(plan, ClsBorrowed(Int(x.unsafe_ptr()), 32, 0, 0, 0, 0), 16, 2, Int(f.location.unsafe_ptr()),
                        Int(f.precision.unsafe_ptr()), Int(dist.unsafe_ptr()), -1, kept)
    _close(Float64(dist[0]), 4.0 / a, 1e-5, "mahalanobis (2,0)")
    _close(Float64(dist[2]), 1.0 / b, 1e-5, "mahalanobis (0,1)")
    var score = cov_score_run(plan, ClsBorrowed(Int(x.unsafe_ptr()), 32, 0, 0, 0, 0), 16, 2,
                              Int(f.location.unsafe_ptr()), Int(f.precision.unsafe_ptr()),
                              Int(f.eigenvalues.unsafe_ptr()), -1, kept)
    var mean_dist = (8.0 * 4.0 / a + 8.0 / b) / 16.0
    _close(score, 0.5 * (-mean_dist - log(a * b) - 2.0 * _LOG_2PI), 1e-5, "score")
    var comp = f.covariance.copy()
    comp[0] += 1.0
    var fro = cov_error_norm_run(plan, Int(comp.unsafe_ptr()), Int(f.covariance.unsafe_ptr()), 2, COV_NORM_FROBENIUS,
                                 True, True)
    _close(fro, 0.5, 1e-5, "error_norm frobenius scaled squared")
    var spec = cov_error_norm_run(plan, Int(comp.unsafe_ptr()), Int(f.covariance.unsafe_ptr()), 2, COV_NORM_SPECTRAL,
                                  True, True)
    _close(spec, 0.5, 1e-5, "error_norm spectral scaled squared")
    var plain = cov_error_norm_run(plan, Int(comp.unsafe_ptr()), Int(f.covariance.unsafe_ptr()), 2,
                                   COV_NORM_FROBENIUS, False, False)
    _close(plain, 1.0, 1e-5, "error_norm frobenius")
    # lane native-fix (2026-12-08): the fit named after the last call reads its covariance by address (freed at its
    # last named use, the third error_norm read freed words: nan at de88929710)
    _ = len(f.covariance)
    _ = len(x)
    _ = len(dist)
    _ = len(comp)


def test_functions() raises:
    var plan = cov_fn_plan[False]()
    var emp: List[Float32] = [2.0, 1.0, 1.0, 0.5]
    var out = List[Float32](length=4, fill=-7.0)
    cov_shrunk_run(plan, Int(emp.unsafe_ptr()), 1, 2, 0.1, Int(out.unsafe_ptr()))
    _close(Float64(out[0]), 1.925, 1e-6, "shrunk_covariance [0,0]")
    _close(Float64(out[1]), 0.9, 1e-6, "shrunk_covariance [0,1]")
    _close(Float64(out[3]), 0.575, 1e-6, "shrunk_covariance [1,1]")
    var eye: List[Float32] = [1.0, 0.0, 0.0, 1.0]
    var two: List[Float32] = [2.0, 0.0, 0.0, 2.0]
    var ll = cov_loglik_run(plan, Int(eye.unsafe_ptr()), Int(two.unsafe_ptr()), 2)
    _close(ll, 0.5 * (-4.0 + log(4.0) - 2.0 * _LOG_2PI), 1e-5, "log_likelihood(I, 2I)")
    _ = len(emp)
    _ = len(out)
    _ = len(eye)
    _ = len(two)


def _glasso_options() -> GlassoOptions:
    """scikit-learn's defaults: tol, enet_tol, eps, max_iter, mode='cd'."""
    return GlassoOptions(1e-4, 1e-4, 2.220446049250313e-16, 100, False)


def test_graphical_lasso_splits_that_repeat_rows() raises:
    """GraphicalLassoCV's splits taken as named (lane w734a). The rows 0 .. 3 are (3,1), (1,3), (-1,-3), (-3,-1), the
    rows 4 .. 7 have covariance [[5, -3], [-3, 5]] and mean 0. Split 0 trains on rows 0 and 3 twice and 1 and 2 once:
    mean 0, covariance [[38, 18], [18, 22]] / 6 = [[19/3, 3], [3, 11/3]]; alpha 4 leaves its diagonal, whose score on rows
    4 .. 7 is (-15/19 - 15/11 + ln(9/209) - 2 ln 2 pi) / 2; alpha 0 its inverse, determinant 128/9: (-68 x 9/128 -
    ln(128/9) - 2 ln 2 pi) / 2. Split 1 has rows 4 .. 7 on both sides: (-2 - ln 25 - 2 ln 2 pi) / 2 at alpha 4 and
    (-2 - ln 16 - 2 ln 2 pi) / 2 at alpha 0."""
    var x: List[Float32] = [3.0, 1.0, 1.0, 3.0, -1.0, -3.0, -3.0, -1.0, 3.0, -1.0, 1.0, -3.0, -1.0, 3.0, -3.0, 1.0]
    var doubled: List[Int64] = [0, 3, 0, 3, 1, 2]
    var last: List[Int64] = [4, 5, 6, 7]
    var doubled_at = Int64(Int(doubled.unsafe_ptr()))
    var last_at = Int64(Int(last.unsafe_ptr()))
    var rows: List[Int64] = [doubled_at, 6, last_at, 4, last_at, 4, last_at, 4]
    var splits = cov_glasso_given(8, 2, MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(rows.unsafe_ptr())),
                                  2)
    _ = len(rows)  # read, with the two row lists, through their addresses above
    _ = len(doubled)
    _ = len(last)
    var alphas: List[Float64] = [4.0]
    var search = CovGlassoSearch()
    var kept = 0
    _ = cov_glasso_cv_run(cov_fn_plan[False](), ClsBorrowed(Int(x.unsafe_ptr()), 16, 0, 0, 0, 0), 8, 2, False, splits,
                          alphas, 1, 1, _glasso_options(), -1, kept, search)
    _ = len(x)
    require(search.rows == 5 and search.cols == 2, "cv_results_: two splits, alpha 4 and alpha 0")
    var two = 2.0 * _LOG_2PI
    _close(search.table[2], 0.5 * (-15.0 / 19.0 - 15.0 / 11.0 + log(9.0 / 209.0) - two), 1e-6, "split 0, alpha 4")
    _close(search.table[3], 0.5 * (-68.0 * 9.0 / 128.0 - log(128.0 / 9.0) - two), 1e-6, "split 0, alpha 0")
    _close(search.table[4], 0.5 * (-2.0 - log(25.0) - two), 1e-6, "split 1, alpha 4")
    _close(search.table[5], 0.5 * (-2.0 - log(16.0) - two), 1e-6, "split 1, alpha 0")


def test_graphical_lasso_goes_on_in_a_second_program() raises:
    """S = [[5, 3], [3, 5]] at alpha 1 takes two sweeps (worked by hand in core/schema/verify_lanes.d/graphical_lasso.json):
    one program of two and two programs of one answer the same words."""
    var s: List[Float32] = [5.0, 3.0, 3.0, 5.0]
    var kept = 0
    var source = ClsBorrowed(Int(s.unsafe_ptr()), 4, 0, 0, 0, 0)
    var plan = cov_fn_plan[False]()
    var whole = cov_glasso_fit_run(plan, source, 2, 2, True, True, 1.0, _glasso_options(), -1, kept)
    var cut = cov_glasso_fit_run(plan, source, 2, 2, True, True, 1.0, _glasso_options(), -1, kept, 1)
    _ = len(s)
    require(whole.n_iter == 2 and cut.n_iter == 2 and whole.passed and cut.passed, "two sweeps, the gap passed")
    require(len(whole.costs) == 4 and len(cut.costs) == 4, "costs_ of both sweeps")
    _close(Float64(cut.costs[1]), 0.1048606, 1e-5, "the first sweep's gap")
    _close(Float64(cut.precision[0]), 5.0 / 21.0, 1e-6, "precision_[0,0]")
    for i in range(4):  # small-loop(four words of each answer)
        require(whole.costs[i] == cut.costs[i] and whole.covariance[i] == cut.covariance[i]
                and whole.precision[i] == cut.precision[i], "word " + String(i) + " of the two forms")


def test_graphical_lasso_path_goes_on_in_further_programs() raises:
    """(lane w742) GraphicalLassoCV's path cut into programs of one sweep answers the words of the path in one program.
    Rows 0 .. 3 have the covariance [[5, 3], [3, 5]] and rows 4 .. 7 diag(5, 5), and each split trains on one half: at
    alpha 1 the first split takes two sweeps (the plain fit's test above) and the second, whose off-diagonal word is
    already 0, one, so the second program sweeps one split of the two; alpha 4 starts from what alpha 1 reached."""
    var x: List[Float32] = [3.0, 1.0, 1.0, 3.0, -1.0, -3.0, -3.0, -1.0, 3.0, 1.0, 1.0, -3.0, -1.0, 3.0, -3.0, -1.0]
    var first: List[Int64] = [0, 1, 2, 3]
    var last: List[Int64] = [4, 5, 6, 7]
    var first_at = Int64(Int(first.unsafe_ptr()))
    var last_at = Int64(Int(last.unsafe_ptr()))
    var rows: List[Int64] = [first_at, 4, last_at, 4, last_at, 4, first_at, 4]
    var splits = cov_glasso_given(8, 2, MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(rows.unsafe_ptr())),
                                  2)
    _ = len(rows)  # read, with the two row lists, through their addresses above
    _ = len(first)
    _ = len(last)
    var alphas: List[Float64] = [1.0, 4.0]
    var plan = cov_fn_plan[False]()
    var source = ClsBorrowed(Int(x.unsafe_ptr()), 16, 0, 0, 0, 0)
    var whole = CovGlassoSearch()
    var cut = CovGlassoSearch()
    var kept = 0
    _ = cov_glasso_cv_run(plan, source, 8, 2, False, splits, alphas, 1, 1, _glasso_options(), -1, kept, whole)
    _ = cov_glasso_cv_run(plan, source, 8, 2, False, splits, alphas, 1, 1, _glasso_options(), -1, kept, cut, 1)
    _ = len(x)
    require(whole.rows == 5 and whole.cols == 3 and cut.rows == 5 and cut.cols == 3, "cv_results_: alphas 4, 1 and 0")
    # split 0 at alpha 1: precision [[5, -2], [-2, 5]] / 21 scored on diag(5, 5): sum(S P) = 50 / 21, determinant 1 / 21
    _close(cut.table[4], 0.5 * (-50.0 / 21.0 - log(21.0) - 2.0 * _LOG_2PI), 1e-5, "split 0, alpha 1")
    for i in range(6):  # small-loop(the two splits' scores of each alpha)
        require(whole.table[3 + i] == cut.table[3 + i], "score " + String(i) + " of the two forms")


def test_graphical_lasso_infinite_alpha() raises:
    """alpha=inf is admitted, as by scikit-learn: every coefficient is 0 and inf x 0 makes the gap and the objective
    NaN, which the second sweep refuses as its "Non SPD result"."""
    var s: List[Float32] = [5.0, 3.0, 3.0, 5.0]
    var kept = 0
    var said = String("")
    try:
        _ = cov_glasso_fit_run(cov_fn_plan[False](), ClsBorrowed(Int(s.unsafe_ptr()), 4, 0, 0, 0, 0), 2, 2, True, True,
                               inf[DType.float64](), _glasso_options(), -1, kept)
    except error:
        said = String(error)
    _ = len(s)
    require("Non SPD result" in said, "alpha=inf: " + said)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
