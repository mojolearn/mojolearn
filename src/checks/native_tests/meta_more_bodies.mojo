# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MORE KINDS' BODIES, ON HAND-WORKED INPUTS (lane w550-a7; ensemble/meta_more_run.mojo, `mquantile` the grid of
model_selection/inspection_run.mojo). Each expected value is worked out by hand below from scikit-learn
1.9.1's / numpy's / scipy's definitions (never by calling the body under test):

  ovo_vote (multiclass.py `_ovr_decision_function`), k = 3, one row: pair codes (0,1)->1, (0,2)->0, (1,2)->1 give one
    vote each to classes 1, 0 and 2; confidences 0.5, -0.25, 1.0 give sums -0.5 + 0.25 = -0.25 (class 0),
    0.5 - 1.0 = -0.5 (class 1), -0.25 + 1.0 = 0.75 (class 2); decision = 1 + s / (3 (|s| + 1)):
    1 - 0.25 / 3.75, 1 - 0.5 / 4.5, 1 + 0.75 / 5.25; its argmax is class 2.
  ovo_binary_codes: decision column 1 of rows [0, -0.2], [0, 0.3] above 0.0 -> codes 0, 1.
  argmax_rows_f64: [1, 3, 3] -> 1 (numpy: the first largest).
  ecoc_nearest (pairwise_distances_argmin): book [[1, -1], [-1, 1]]; row [0.9, -0.8] -> class 0, [-0.1, 0.2] -> 1, the
    tie [0, 0] -> 0.
  linspace (numpy): (0, 1, 5) -> 0, 0.25, 0.5, 0.75, 1; (2, 2, 3) -> 2, 2, 2.
  interp (numpy), xp [0, 1, 2], fp [0, 10, 20]: 0.5 -> 5, -1 -> 0, 3 -> 20, 2 -> 20.
  tuned_objective: two folds over [0, 1] scoring [1, 0] and [0, 3] -> means 0.5, 1.5, best index 1.
  self_select: probabilities [[0.9, 0.1], [0.4, 0.6], [0.5, 0.5]]: threshold 0.55 picks rows 0, 1 (classes 0, 1);
    k_best 1 picks row 0; k_best 5 picks every row.
  threshold_codes: scores 0.2, 0.5, 0.8 at 0.5 (negative 0, positive 1) -> 0, 1, 1 (at the threshold is positive).
  chain_order_valid: [1, 0] is a permutation of two outputs, [0, 0] is not.
  mquantile (scipy mquantiles, alphap = betap = 0.4) of [1, 2, 3, 4]: p = 0 gives aleph 0.4, clipped to k 1, gamma 0:
    x[0] = 1; p = 1 gives aleph 4.6, clipped to k 3, gamma 1: x[3] = 4.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from ensemble.meta_more_run import (
    ovo_vote, ovo_binary_codes, argmax_rows_f64, ecoc_nearest, linspace, interp, tuned_objective, self_select,
    threshold_codes, chain_order_valid, mquantile,
)


def test_ovo_vote() raises:
    var c0: List[Int32] = [1]
    var c1: List[Int32] = [0]
    var c2: List[Int32] = [1]
    var f0: List[Float32] = [0.5]
    var f1: List[Float32] = [-0.25]
    var f2: List[Float32] = [1.0]
    var codes: List[Int] = [Int(c0.unsafe_ptr()), Int(c1.unsafe_ptr()), Int(c2.unsafe_ptr())]
    var confs: List[Int] = [Int(f0.unsafe_ptr()), Int(f1.unsafe_ptr()), Int(f2.unsafe_ptr())]
    var out = List[Float64](length=3, fill=0.0)
    ovo_vote(codes, confs, 1, 3, Int(out.unsafe_ptr()))
    require(out[0] == 1.0 - 0.25 / 3.75, "ovo_vote: class 0 is one vote and -0.25 / 3.75")
    require(out[1] == 1.0 - 0.5 / 4.5, "ovo_vote: class 1 is one vote and -0.5 / 4.5")
    require(out[2] == 1.0 + 0.75 / 5.25, "ovo_vote: class 2 is one vote and 0.75 / 5.25")
    var best = List[Int32](length=1, fill=Int32(-1))
    argmax_rows_f64(Int(out.unsafe_ptr()), 1, 3, Int(best.unsafe_ptr()))
    require(best[0] == 2, "ovo_vote: the argmax is class 2")
    _ = len(c0) + len(c1) + len(c2) + len(f0) + len(f1) + len(f2)


def test_ovo_binary_and_argmax() raises:
    var y: List[Float64] = [0.0, -0.2, 0.0, 0.3]
    var codes = List[Int32](length=2, fill=Int32(-1))
    ovo_binary_codes(Int(y.unsafe_ptr()), 2, 0.0, Int(codes.unsafe_ptr()))
    require(codes[0] == 0 and codes[1] == 1, "ovo_binary_codes: class 1 where its decision is above 0")
    var row: List[Float64] = [1.0, 3.0, 3.0]
    var best = List[Int32](length=1, fill=Int32(-1))
    argmax_rows_f64(Int(row.unsafe_ptr()), 1, 3, Int(best.unsafe_ptr()))
    require(best[0] == 1, "argmax_rows_f64: the first largest")


def test_ecoc_nearest() raises:
    var book: List[Float64] = [1.0, -1.0, -1.0, 1.0]
    var scores: List[Float64] = [0.9, -0.8, -0.1, 0.2, 0.0, 0.0]
    var codes = List[Int32](length=3, fill=Int32(-1))
    ecoc_nearest(Int(scores.unsafe_ptr()), 3, 2, book, 2, Int(codes.unsafe_ptr()))
    require(codes[0] == 0, "ecoc_nearest: [0.9, -0.8] is nearest class 0")
    require(codes[1] == 1, "ecoc_nearest: [-0.1, 0.2] is nearest class 1")
    require(codes[2] == 0, "ecoc_nearest: a tie goes to the first class")


def test_linspace_interp() raises:
    var a = linspace(0.0, 1.0, 5)
    require(len(a) == 5 and a[0] == 0.0 and a[1] == 0.25 and a[2] == 0.5 and a[3] == 0.75 and a[4] == 1.0,
            "linspace(0, 1, 5)")
    var b = linspace(2.0, 2.0, 3)
    require(len(b) == 3 and b[0] == 2.0 and b[1] == 2.0 and b[2] == 2.0, "linspace(2, 2, 3)")
    var xp: List[Float64] = [0.0, 1.0, 2.0]
    var fp: List[Float64] = [0.0, 10.0, 20.0]
    require(interp(0.5, xp, fp) == 5.0, "interp inside")
    require(interp(-1.0, xp, fp) == 0.0, "interp left of the first point")
    require(interp(3.0, xp, fp) == 20.0, "interp right of the last point")
    require(interp(2.0, xp, fp) == 20.0, "interp at the last point")


def test_tuned_objective() raises:
    var decision: List[Float64] = [0.0, 1.0]
    var t0: List[Float64] = [0.0, 1.0]
    var t1: List[Float64] = [0.0, 1.0]
    var s0: List[Float64] = [1.0, 0.0]
    var s1: List[Float64] = [0.0, 3.0]
    var thresholds = List[List[Float64]]()
    thresholds.append(t0^)
    thresholds.append(t1^)
    var scores = List[List[Float64]]()
    scores.append(s0^)
    scores.append(s1^)
    var objective = List[Float64]()
    var best = tuned_objective(decision, thresholds, scores, objective)
    require(best == 1 and objective[0] == 0.5 and objective[1] == 1.5, "tuned_objective: means 0.5, 1.5, best 1")


def test_self_select() raises:
    var proba: List[Float64] = [0.9, 0.1, 0.4, 0.6, 0.5, 0.5]
    var chosen = List[Int]()
    var codes = List[Int32]()
    self_select(Int(proba.unsafe_ptr()), 3, 2, 0, 0.55, 10, chosen, codes)
    require(len(chosen) == 2 and chosen[0] == 0 and chosen[1] == 1 and codes[0] == 0 and codes[1] == 1,
            "self_select threshold 0.55: rows 0 and 1, classes 0 and 1")
    var best = List[Int]()
    var best_codes = List[Int32]()
    self_select(Int(proba.unsafe_ptr()), 3, 2, 1, 0.75, 1, best, best_codes)
    require(len(best) == 1 and best[0] == 0 and best_codes[0] == 0, "self_select k_best 1: row 0")
    var every = List[Int]()
    var every_codes = List[Int32]()
    self_select(Int(proba.unsafe_ptr()), 3, 2, 1, 0.75, 5, every, every_codes)
    require(len(every) == 3, "self_select k_best above the rows: every row")


def test_threshold_and_order() raises:
    var scores: List[Float64] = [0.2, 0.5, 0.8]
    var codes = List[Int32](length=3, fill=Int32(-1))
    threshold_codes(Int(scores.unsafe_ptr()), True, 3, 0.5, 0, 1, Int(codes.unsafe_ptr()))
    require(codes[0] == 0 and codes[1] == 1 and codes[2] == 1, "threshold_codes: at or above the threshold")
    var ok: List[Int] = [1, 0]
    var bad: List[Int] = [0, 0]
    require(chain_order_valid(ok, 2), "chain_order_valid: [1, 0]")
    require(not chain_order_valid(bad, 2), "chain_order_valid: [0, 0] is no permutation")


def test_mquantile() raises:
    var x: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    require(mquantile(x, 0.0) == 1.0, "mquantiles p = 0 is the first value")
    require(mquantile(x, 1.0) == 4.0, "mquantiles p = 1 is the last value")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
