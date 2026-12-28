# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MORE KINDS' BODIES, ON HAND-WORKED INPUTS (lane w550-a7, reworked by audit w550-a7a): the per-row stages'
host column (xtrees/ops_device_elem.mojo `ovo_vote_host`, `ecoc_nearest_host`, `threshold_codes_host`: the one body
per row the device kernels run too), the library's row argmax (xtrees/ops.mojo `argmax_rows`, XT_ARGMAX_ROWS'
host column) and ensemble/meta_more_run.mojo's candidate stages, `mquantile` the grid of
model_selection/inspection_run.mojo. Each expected value is worked out by hand below from scikit-learn 1.9.1's /
numpy's / scipy's definitions (never by calling the body under test):

  ovo vote (multiclass.py `_ovr_decision_function`), k = 3, one row, A TIE OF VOTES: pair codes (0,1)->1, (0,2)->0,
    (1,2)->1 give one vote each to classes 1, 0 and 2; confidences 0.5, -0.25, 1.0: sum[i] -= c, sum[j] += c pair by
    pair gives class 0: -0.5 + 0.25 = -0.25, class 1: 0.5 - 1.0 = -0.5, class 2: -0.25 + 1.0 = 0.75; decision =
    votes + s / (3 (|s| + 1)): 1 - 0.25 / 3.75, 1 - 0.5 / 4.5, 1 + 0.75 / 5.25: the confidences break the tie, the
    argmax is class 2. All confidences 0 with the same codes: every class 1.0 exactly, the argmax the first, class 0.
  argmax (numpy's first largest): [1, 3, 3] -> 1.
  nearest code (pairwise_distances_argmin, euclidean): book [[1, -1], [-1, 1]]; row [0.9, -0.8]: squared distances
    0.01 + 0.04 = 0.05 and 3.61 + 3.24 = 6.85 -> class 0; row [-0.1, 0.2]: to class 0 (-1.1)^2 + (1.2)^2 = 1.21 +
    1.44 = 2.65, to class 1 (0.9)^2 + (-0.8)^2 = 0.81 + 0.64 = 1.45 -> class 1; the tie [0, 0] (2 and 2) -> the
    first, class 0.
  threshold (FixedThresholdClassifier `_threshold_scores_to_class_labels`, threshold 0.5, negative 0, positive 1):
    scores 0.2, 0.5, 0.8 -> 0, 1, 1 (a score AT the threshold is positive); strict (OneVsOne's two-class `Y >
    thresh`): 0, 0, 1.
  linspace (numpy): (0, 1, 5) -> 0, 0.25, 0.5, 0.75, 1; (2, 2, 3) -> 2, 2, 2.
  interp (numpy), xp [0, 1, 2], fp [0, 10, 20]: 0.5 -> 5, -1 -> 0, 3 -> 20, 2 -> 20; fp [0, 10, inf] at the knot 1 -> 10
    (numpy's `dx[j] == x_val` case: no slope, whose inf * 0 would be a NaN). isclose: inf and inf are close.
  tuned_objective: two folds over [0, 1] scoring [1, 0] and [0, 3] -> means 0.5, 1.5, best index 1.
  a self-training round (MH_SELF_ROUND's host body): probabilities [[0.9, 0.1], [0.4, 0.6], [0.5, 0.5]] of rows 0, 2, 3
    of four: threshold 0.55 labels rows 0 and 2 (classes 0, 1); k_best 1 labels row 0; k_best 5 every one; k_best 1 of
    two rows as sure takes the earlier.
  chain_order_valid: [1, 0] is a permutation of two outputs, [0, 0] is not.
  stream_permutation: RandomStream's permutation of 5 holds each of 0 .. 4 once.
  mquantile (scipy mquantiles, alphap = betap = 0.4) of [1, 2, 3, 4]: p = 0 gives aleph 0.4, clipped to k 1, gamma 0:
    x[0] = 1; p = 1 gives aleph 4.6, clipped to k 3, gamma 1: x[3] = 4.
"""
from std.testing import TestSuite
from std.math import inf
from checks.native_tests.testsuite_cases import require
from xtrees.ops_device_elem import ovo_vote_host, ecoc_nearest_host, threshold_codes_host
from xtrees.ops import argmax_rows
from ensemble.meta_more_run import (
    linspace, interp, isclose, tuned_objective, chain_order_valid, mquantile, stream_permutation,
)
from std.memory import bitcast
from model_selection.msel_rows_host import msel_self_round_host_run

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


# (lane w610a) each helper takes its list `mut`: the bodies write the lists through these pointers, and a list lent
# only immutably may have its words read again from what the check read before (test_ovo_vote_tie's second argmax
# into `best`, which already held class 2, read as 2 at f3d45a9a58; AGENTS.md part 6: a pointer from an immutable
# borrow is not mutable). The product is right: scikit-learn's OneVsOneClassifier predicts the first maximum of
# `_ovr_decision_function`, which for a full tie of votes and zero confidences is class 0.


def _p64(mut values: List[Float64]) -> _F64P:
    return _F64P(unsafe_from_address=Int(values.unsafe_ptr()))


def _p32(mut values: List[Float32]) -> _F32P:
    return _F32P(unsafe_from_address=Int(values.unsafe_ptr()))


def _pi(mut values: List[Int32]) -> _I32P:
    return _I32P(unsafe_from_address=Int(values.unsafe_ptr()))


def test_ovo_vote_tie() raises:
    # pair-major: pairs (0,1), (0,2), (1,2), one row each
    var codes: List[Int32] = [1, 0, 1]
    var confs: List[Float32] = [0.5, -0.25, 1.0]
    var out = List[Float64](length=3, fill=0.0)
    ovo_vote_host(_pi(codes), _p32(confs), 1, 3, _p64(out))
    require(out[0] == 1.0 - 0.25 / 3.75, "ovo vote: class 0 is one vote and -0.25 / 3.75")
    require(out[1] == 1.0 - 0.5 / 4.5, "ovo vote: class 1 is one vote and -0.5 / 4.5")
    require(out[2] == 1.0 + 0.75 / 5.25, "ovo vote: class 2 is one vote and 0.75 / 5.25")
    var best = List[Int32](length=1, fill=Int32(-1))
    argmax_rows(_p64(out), 1, 3, _pi(best))
    require(best[0] == 2, "ovo vote: the tied votes go to class 2 by its confidence")
    var zeros: List[Float32] = [0.0, 0.0, 0.0]
    var flat = List[Float64](length=3, fill=-1.0)
    ovo_vote_host(_pi(codes), _p32(zeros), 1, 3, _p64(flat))
    require(flat[0] == 1.0 and flat[1] == 1.0 and flat[2] == 1.0, "ovo vote: a full tie is one vote each")
    # the same destination as the first argmax (it holds class 2): the full tie must overwrite it with class 0
    argmax_rows(_p64(flat), 1, 3, _pi(best))
    require(best[0] == 0, "ovo vote: a full tie goes to the first class, got " + String(best[0]))
    _ = len(codes) + len(confs) + len(zeros) + len(flat) + len(best)


def test_argmax_first() raises:
    var row: List[Float64] = [1.0, 3.0, 3.0]
    var best = List[Int32](length=1, fill=Int32(-1))
    argmax_rows(_p64(row), 1, 3, _pi(best))
    require(best[0] == 1, "argmax: the first largest")
    _ = len(row)


def test_ecoc_nearest() raises:
    var book: List[Float64] = [1.0, -1.0, -1.0, 1.0]
    var scores: List[Float64] = [0.9, -0.8, -0.1, 0.2, 0.0, 0.0]
    var codes = List[Int32](length=3, fill=Int32(-1))
    ecoc_nearest_host(_p64(scores), _p64(book), 3, 2, 2, _pi(codes))
    require(codes[0] == 0, "nearest code: [0.9, -0.8] is nearest class 0")
    require(codes[1] == 1, "nearest code: [-0.1, 0.2] is nearest class 1")
    require(codes[2] == 0, "nearest code: a tie goes to the first class")
    _ = len(book) + len(scores)


def test_threshold_at() raises:
    var scores: List[Float64] = [0.2, 0.5, 0.8]
    var cut: List[Float64] = [0.5]
    var codes = List[Int32](length=3, fill=Int32(-1))
    threshold_codes_host(_p64(scores), 3, 1, 0, _p64(cut), 1, 0, 1, 0, _pi(codes))
    require(codes[0] == 0 and codes[1] == 1 and codes[2] == 1, "threshold: at or above the threshold is positive")
    threshold_codes_host(_p64(scores), 3, 1, 0, _p64(cut), 1, 0, 1, 1, _pi(codes))
    require(codes[0] == 0 and codes[1] == 0 and codes[2] == 1, "threshold strict: only above the threshold")
    # (audit w550-a7a) every threshold in one call, threshold-major, over column 1 of rows of two words: rows
    # [9, 0.2], [9, 0.5], [9, 0.8] against 0.5 give 0, 1, 1 and against 0.8 give 0, 0, 1
    var wide: List[Float64] = [9.0, 0.2, 9.0, 0.5, 9.0, 0.8]
    var cuts: List[Float64] = [0.5, 0.8]
    var both = List[Int32](length=6, fill=Int32(-1))
    threshold_codes_host(_p64(wide), 3, 2, 1, _p64(cuts), 2, 0, 1, 0, _pi(both))
    require(both[0] == 0 and both[1] == 1 and both[2] == 1 and both[3] == 0 and both[4] == 0 and both[5] == 1,
            "threshold: two thresholds over column 1, threshold-major")
    _ = len(scores) + len(cut) + len(wide) + len(cuts)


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
    var fp_inf: List[Float64] = [0.0, 10.0, inf[DType.float64]()]
    require(interp(1.0, xp, fp_inf) == 10.0, "interp at an inner knot reads its value (no slope)")
    require(isclose(inf[DType.float64](), inf[DType.float64]()), "isclose: two equal infinities are close")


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


def _round(mut proba: List[Float64], best_only: Bool, threshold: Float64, k_best: Int, mut marks: List[Int32]) raises -> Int:
    """Round 4 of rows 0, 2, 3 of four (row 1 labelled 7), classes 0 and 1 standing at the codes 5 and 6."""
    var rows: List[Int32] = [0, 2, 3]
    var place: List[Int32] = [5, 6]
    var iters: List[Int32] = [-1, 0, -1, -1]
    marks = [-1, 7, -1, -1]
    var taken = msel_self_round_host_run(Int(proba.unsafe_ptr()), Int(rows.unsafe_ptr()), Int(place.unsafe_ptr()),
                                         Int(marks.unsafe_ptr()), Int(iters.unsafe_ptr()), len(proba) // 2, 2, 4,
                                         best_only, bitcast[DType.uint64](threshold), k_best, 4)
    for r in range(4):  # small-loop(four rows)
        require(iters[r] == (Int32(0) if r == 1 else (Int32(4) if marks[r] >= 0 else Int32(-1))),
                "a self-training round: labeled_iter_ is the round where a label was given")
    _ = len(rows)  # read through their addresses by the call above (the last-use rule)
    _ = len(place)
    _ = len(proba)
    return taken


def test_self_round() raises:
    var proba: List[Float64] = [0.9, 0.1, 0.4, 0.6, 0.5, 0.5]
    var marks = List[Int32]()
    require(_round(proba, False, 0.55, 10, marks) == 2, "a self-training round above 0.55 labels two rows")
    require(marks[0] == 5 and marks[1] == 7 and marks[2] == 6 and marks[3] == -1,
            "a self-training round above 0.55: rows 0 and 2, classes 0 and 1")
    require(_round(proba, True, 0.75, 1, marks) == 1 and marks[0] == 5 and marks[2] == -1,
            "a self-training round of the 1 best: row 0")
    require(_round(proba, True, 0.75, 5, marks) == 3 and marks[3] == 5,
            "a self-training round of more than there are: every row, the first of two equal classes")
    var alike: List[Float64] = [0.2, 0.8, 0.8, 0.2]
    require(_round(alike, True, 0.75, 1, marks) == 1 and marks[0] == 6 and marks[2] == -1,
            "a self-training round of the 1 best of two alike: the earlier row")


def test_order_and_permutation() raises:
    var ok: List[Int] = [1, 0]
    var bad: List[Int] = [0, 0]
    require(chain_order_valid(ok, 2), "chain_order_valid: [1, 0]")
    require(not chain_order_valid(bad, 2), "chain_order_valid: [0, 0] is no permutation")
    var drawn = stream_permutation(UInt64(7), UInt64(1), 5)
    var seen = List[Int](length=5, fill=0)
    for i in range(5):
        var v = Int(drawn[i])
        require(v >= 0 and v < 5, "stream_permutation: every element in [0, 5)")
        seen[v] += 1
    for i in range(5):
        require(seen[i] == 1, "stream_permutation: each element once")


def test_mquantile() raises:
    var x: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    require(mquantile(x, 0.0) == 1.0, "mquantiles p = 0 is the first value")
    require(mquantile(x, 1.0) == 4.0, "mquantiles p = 1 is the last value")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
