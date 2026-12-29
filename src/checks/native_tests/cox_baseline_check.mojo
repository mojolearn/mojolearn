# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The bodies of CoxPHFitter's spline and piecewise baselines (survival/cox_baseline.mojo) and the formula of
CoxTimeVaryingFitter (survival/cox_tv_formula.mojo) against answers derived here.

  test_derivatives     the gradient and Hessian of `cb_row_body` against central differences (step 1e-5) of its own
                       log-likelihood and gradient, one row with an event and one censored, entry times, two strata, for a
                       four-knot spline and three intervals: 1e-6 relative
  test_basis           v_2 of the knots 0, 1, 3 at u = 2: (2 - 1)^3 - 2/3 2^3 = -13/3, its slope 3 (1 - 2/3 4) = -5; linear
                       past the last knot: v(5) - 2 v(4) + v(3) = 0
  test_percentiles     the 5th and 95th percentile of 1, 2, 4, 8 are 1 + 0.15 = 1.15 and 4 + 0.85 x 4 = 7.4; at most four
                       events take every row
  test_medians         1, 3, 5 in one stratum and 2, 9 in the other: 3 and 5.5
  test_formula         the covariates of 'x0 * C(x1) + I(x0 ** 2)' with the values 3, 5, 7 of x1
  test_formula_coding  'x0:C(x1)' without x0 keeps every value of x1; 'C(x1) + C(x2) + C(x1):C(x2)' has 2 + 1 + 2 columns
"""
from std.math import log, abs
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from survival.w64 import W_ZERO, f2w, w2f, words_of, ids_of
from survival.cox import tri_count, tri_index
from survival.cox_baseline import (
    cb_row_body, cb_time_body, cb_time_width, cb_basis_body, cb_knot_body, cb_knot_rows, cb_median_body,
    COX_BASELINE_SPLINE, COX_BASELINE_PIECEWISE,
)
from survival.cox_tv_formula import (
    tv_formula_covariates, tv_formula_width, TV_FACTOR_LEVEL, TV_FACTOR_COLUMN, TV_FACTOR_POWER,
)


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def _row(model: Int, i: Int, z: List[Float64], time: List[Float64], k: Int, codes: List[Int32], e: List[Float64],
         w: List[Float64], b: List[Float64]) -> List[Float64]:
    """Row i's words at b (the body writes at its row's place)."""
    var big_p = len(b)
    var width = 1 + big_p + tri_count(big_p)
    var words = List[Float64](length=2 * width, fill=0.0)
    if model == COX_BASELINE_PIECEWISE:
        cb_row_body[COX_BASELINE_PIECEWISE](i, words_of(z), 2, words_of(time), k, ids_of(codes), True, words_of(e), words_of(w),
                                            words_of(b), big_p, width, words_of(words))
    else:
        cb_row_body[COX_BASELINE_SPLINE](i, words_of(z), 2, words_of(time), k, ids_of(codes), True, words_of(e), words_of(w),
                                         words_of(b), big_p, width, words_of(words))
    var row = List[Float64](length=width, fill=0.0)
    for q in range(width):  # small-loop(one row)
        row[q] = words[i * width + q]
    return row^


def _check_model(model: Int, k: Int, knots: List[Float64], phi: List[Float64]) raises:
    var z: List[Float64] = [0.3, -0.7, -1.1, 0.4]
    var t: List[Float64] = [2.5, 6.0]
    var entry: List[Float64] = [0.5, 1.5]
    var e: List[Float64] = [1.0, 0.0]
    var w: List[Float64] = [1.5, 0.75]
    var codes: List[Int32] = [Int32(1), Int32(0)]
    var time = List[Float64](length=2 * cb_time_width(k), fill=0.0)
    for i in range(2):  # small-loop(two rows)
        if model == COX_BASELINE_PIECEWISE:
            cb_time_body[COX_BASELINE_PIECEWISE](i, words_of(t), words_of(entry), True, words_of(knots), k, words_of(time))
        else:
            cb_time_body[COX_BASELINE_SPLINE](i, words_of(t), words_of(entry), True, words_of(knots), k, words_of(time))
    _ = len(t)
    _ = len(entry)
    var b: List[Float64] = [0.2, -0.3, phi[0]]
    for s in range(2):  # small-loop(two strata)
        for j in range(1, k):  # small-loop(the stratum's own parameters)
            b.append(phi[j] + 0.05 * Float64(s))
    var big_p = len(b)
    var h = 1.0e-5
    for i in range(2):  # small-loop(two rows)
        var at = _row(model, i, z, time, k, codes, e, w, b)
        for q in range(big_p):  # small-loop(the parameters)
            var up = b.copy()
            var down = b.copy()
            up[q] += h
            down[q] -= h
            var hi = _row(model, i, z, time, k, codes, e, w, up)
            var lo = _row(model, i, z, time, k, codes, e, w, down)
            require(_near(at[1 + q], (hi[0] - lo[0]) / (2.0 * h), 1.0e-6),
                    "model " + String(model) + " row " + String(i) + " gradient " + String(q))
            for r in range(q + 1):  # small-loop(the parameters)
                require(_near(at[1 + big_p + tri_index(big_p, r, q)], (hi[1 + r] - lo[1 + r]) / (2.0 * h), 1.0e-6),
                        "model " + String(model) + " row " + String(i) + " Hessian " + String(r) + " " + String(q))
    _ = len(knots)


def test_derivatives() raises:
    var knots: List[Float64] = [-1.0, 0.2, 1.0, 1.7]
    var phi: List[Float64] = [-1.0, 1.2, 0.1, -0.05]
    _check_model(COX_BASELINE_SPLINE, 4, knots, phi)
    var breaks: List[Float64] = [1.0, 3.0]
    var rates: List[Float64] = [-1.5, 0.7, 0.4]
    _check_model(COX_BASELINE_PIECEWISE, 3, breaks, rates)


def test_basis() raises:
    var knots: List[Float64] = [0.0, 1.0, 3.0]
    var kw = words_of(knots)
    var value = W_ZERO
    var slope = W_ZERO
    cb_basis_body(2, f2w(2.0), kw, 3, value, slope)
    require(_near(w2f(value), -13.0 / 3.0, 1e-14), "v(2) " + String(w2f(value)))
    require(_near(w2f(slope), -5.0, 1e-14), "v'(2) " + String(w2f(slope)))
    var at = List[Float64]()
    for u in range(3, 6):  # small-loop(three points past the last knot)
        cb_basis_body(2, f2w(Float64(u)), kw, 3, value, slope)
        at.append(w2f(value))
    _ = len(knots)
    require(abs(at[2] - 2.0 * at[1] + at[0]) < 1e-12, "the spline is not linear past its last knot")


def test_percentiles() raises:
    var times: List[Float64] = [1.0, 2.0, 4.0, 8.0]
    var ids: List[Int32] = [Int32(0), Int32(1), Int32(2), Int32(3)]
    var dst = List[Float64](length=4, fill=0.0)
    for j in range(2):  # small-loop(two knots)
        cb_knot_body(j, 2, 4, words_of(times), ids_of(ids), words_of(dst))
    _ = len(times)
    _ = len(ids)
    require(_near(dst[0], log(1.15), 1e-13), "the log of the 5th percentile " + String(dst[0]))
    require(_near(dst[1], log(7.4), 1e-13), "the log of the 95th percentile " + String(dst[1]))
    require(_near(dst[2], 1.15, 1e-14), "the 5th percentile " + String(dst[2]))
    require(_near(dst[3], 7.4, 1e-14), "the 95th percentile " + String(dst[3]))
    require(cb_knot_rows(4, 9) == 9 and cb_knot_rows(5, 9) == 5, "the rows that place the knots")


def test_medians() raises:
    var keys: List[Float64] = [5.0, 1.0, 3.0, 2.0, 9.0]
    var ids: List[Int32] = [Int32(1), Int32(2), Int32(0), Int32(3), Int32(4)]
    var bounds: List[Int32] = [Int32(0), Int32(3), Int32(5)]
    var dst = List[Float64](length=2, fill=0.0)
    for s in range(2):  # small-loop(two strata)
        cb_median_body(s, ids_of(bounds), words_of(keys), ids_of(ids), words_of(dst))
    _ = len(keys)
    _ = len(ids)
    _ = len(bounds)
    require(dst[0] == 3.0 and dst[1] == 5.5, "the medians " + String(dst[0]) + " " + String(dst[1]))


def _bytes(text: String) -> List[UInt8]:
    var raw = text.as_bytes()
    var made = List[UInt8]()
    for k in range(len(raw)):  # small-loop(one formula)
        made.append(raw[k])
    return made^


def _levels() -> List[List[Float64]]:
    var none = List[Float64]()
    var three: List[Float64] = [3.0, 5.0, 7.0]
    var two: List[Float64] = [0.0, 1.0]
    var levels = List[List[Float64]]()
    levels.append(none^)
    levels.append(three^)
    levels.append(two^)
    return levels^


def test_formula() raises:
    var role: List[Int] = [0, 0, 0]
    var levels = _levels()
    var rows = tv_formula_covariates(_bytes("x0 * C(x1) + I(x0 ** 2)"), role, levels)
    # degree 1: x0; C(x1) without its lowest value: 5, 7; x0^2; degree 2: x0 where x1 is 5, x0 where x1 is 7
    var want: List[Float64] = [
        0.0, Float64(TV_FACTOR_COLUMN), 0.0, 0.0,
        1.0, Float64(TV_FACTOR_LEVEL), 1.0, 5.0,
        2.0, Float64(TV_FACTOR_LEVEL), 1.0, 7.0,
        3.0, Float64(TV_FACTOR_POWER), 0.0, 2.0,
        4.0, Float64(TV_FACTOR_COLUMN), 0.0, 0.0,
        4.0, Float64(TV_FACTOR_LEVEL), 1.0, 5.0,
        5.0, Float64(TV_FACTOR_COLUMN), 0.0, 0.0,
        5.0, Float64(TV_FACTOR_LEVEL), 1.0, 7.0,
    ]
    require(len(rows) == len(want), "the factors' count " + String(len(rows)))
    for q in range(len(want)):  # small-loop(the factors' words)
        require(rows[q] == want[q], "factor word " + String(q) + " " + String(rows[q]))


def test_formula_coding() raises:
    var role: List[Int] = [0, 0, 0]
    var levels = _levels()
    require(tv_formula_width(tv_formula_covariates(_bytes("x0:C(x1)"), role, levels)) == 3, "x0:C(x1) alone")
    require(tv_formula_width(tv_formula_covariates(_bytes("x0/C(x1)"), role, levels)) == 3, "x0/C(x1)")
    require(tv_formula_width(tv_formula_covariates(_bytes("C(x1)*C(x2) - 1"), role, levels)) == 5, "C(x1)*C(x2)")
    require(tv_formula_width(tv_formula_covariates(_bytes("(x0 + x1 + x2)**2 - x0:x1"), role, levels)) == 5, "a power")
    require(tv_formula_width(tv_formula_covariates(_bytes(". - x1"), role, levels)) == 2, "every column but one")
    var refused = 0
    var wrong: List[String] = ["x0 +", "(x0", "x0)", "poly(x0, 2)", "x9", "x0 ~ x1", "0"]
    for q in range(len(wrong)):  # small-loop(formulas that are refused)
        try:
            _ = tv_formula_covariates(_bytes(wrong[q]), role, levels)
        except:
            refused += 1
    require(refused == len(wrong), "a formula that cannot be read passed")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
