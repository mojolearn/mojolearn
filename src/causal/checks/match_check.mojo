# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Propensity-score matching of the causal family (lane nf-causal, 2026-12-01) against hand-worked matches. A suite
module: `run_checks()` runs every case.

Scores [1/4, 1/2, 3/4, 5/8, 1/2, 1/2, 1], treatment [0, 1, 0, 1, 0, 0, 1] (every distance exact):
  with replacement, ratio 1: row 1 -> 4 (rows 4 and 5 at distance 0: THE TIE RULE takes the smaller row), row 3 -> 2
    (rows 2, 4 and 5 all at 1/8), row 6 -> 2; the ATT with y = [0, 3, 1, 4, 2, 2, 5] is (1 + 3 + 4) / 3 = 8/3 with
    standard error sqrt(7) / 3
  without replacement, row order (THE ROUNDS): round 1 row 1 proposes 4, rows 3 and 6 both propose 2 (row 3 nearer
    wins); round 2 row 6 proposes 5: row 1 -> 4, row 3 -> 2, row 6 -> 5
  a caliper of 0.2 (absolute): row 6 (nearest at 1/4) is left unmatched
  ratio 2 with replacement: row 1 -> 4, 5; row 3 -> 2, 4; row 6 -> 2, 4
  shuffle: the same seed gives the same pairs; with replacement the pairs are those of the row order, reordered.
"""
from std.math import sqrt
from checks.native_tests.testsuite_cases import require
from causal.common import F64P, ptr64
from causal.matching import nn_match, score_caliper


def _l(a: Int, b: Int, c: Int) -> List[Int]:
    var v: List[Int] = [a, b, c]
    return v^


def _l2(a: Int, b: Int) -> List[Int]:
    var v: List[Int] = [a, b]
    return v^


def _l6(a: Int, b: Int, c: Int, d: Int, e: Int, f: Int) -> List[Int]:
    var v: List[Int] = [a, b, c, d, e, f]
    return v^


def _same(got: List[Int], var want: List[Int]) -> Bool:
    if len(got) != len(want):
        return False
    for i in range(len(got)):  # small-loop(fixture)
        if got[i] != want[i]:
            return False
    return True


def test_matching_hand_values() raises:
    var s: List[Float64] = [0.25, 0.5, 0.75, 0.625, 0.5, 0.5, 1.0]
    var t: List[Float64] = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    var y: List[Float64] = [0.0, 3.0, 1.0, 4.0, 2.0, 2.0, 5.0]
    var r = nn_match(ptr64(s), ptr64(t), 7, 0.0, False, True, 1, False, UInt64(0), ptr64(y), True, 0.05)
    require(_same(r.treated, _l(1, 3, 6)) and _same(r.control, _l(4, 2, 2)), "with replacement")
    require(abs(r.att.estimate - 8.0 / 3.0) <= 1e-15 and abs(r.att.stderr - sqrt(7.0) / 3.0) <= 1e-14, "ATT")
    var g = nn_match(ptr64(s), ptr64(t), 7, 0.0, False, False, 1, False, UInt64(0), ptr64(y), False, 0.05)
    require(_same(g.treated, _l(1, 3, 6)) and _same(g.control, _l(4, 2, 5)), "without replacement")
    var sd = score_caliper(ptr64(s), 7, 1.0)
    var c = nn_match(ptr64(s), ptr64(t), 7, 0.2 / sd, True, True, 1, False, UInt64(0), ptr64(y), False, 0.05)
    require(c.n_matched == 2 and _same(c.control, _l2(4, 2)), "the caliper leaves row 6 unmatched")
    var k = nn_match(ptr64(s), ptr64(t), 7, 0.0, False, True, 2, False, UInt64(0), ptr64(y), False, 0.05)
    require(_same(k.treated, _l6(1, 1, 3, 3, 6, 6)) and _same(k.control, _l6(4, 5, 2, 4, 2, 4)), "ratio 2")
    var a = nn_match(ptr64(s), ptr64(t), 7, 0.0, False, True, 1, True, UInt64(11), ptr64(y), False, 0.05)
    var b = nn_match(ptr64(s), ptr64(t), 7, 0.0, False, True, 1, True, UInt64(11), ptr64(y), False, 0.05)
    require(_same(a.treated, b.treated.copy()) and _same(a.control, b.control.copy()), "the same seed, the same pairs")
    for i in range(len(a.treated)):  # small-loop(fixture pairs)
        var row = a.treated[i]
        var want = 4 if row == 1 else 2
        require(a.control[i] == want, "a shuffled order keeps each pair with replacement")
    _ = len(s)
    _ = len(t)
    _ = len(y)


def run_checks() raises:
    test_matching_hand_values()
