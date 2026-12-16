# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The meta-learners and the uplift curves of the causal family (lane nf-causal, 2026-12-01) against hand-worked
curves and an exact linear model. A suite module: `run_checks()` runs every case.

Curves, y = [1, 0, 1, 0], uplift = [0.9, 0.5, 0.3, 0.1], treatment = [1, 1, 0, 0]:
  uplift curve x = [0, 1, 2, 3, 4], y = [0, 1, 1, -3/2, 0]; Qini curve y = [0, 1, 1, -1, 0]
  ties (uplift [0.5, 0.5, 0.3, 0.1]): points only at the ends of a tie, x = [0, 2, 3, 4]
  perfect uplift (cr = tn = 1, so the summand is t): scores [3, 1, 0, 2], curve y = [0, 1, 2, 3/2, 0], area 9/2;
  the uplift area 1/2, the baseline 0: uplift_auc_score 1/9
  perfect Qini (negative effect): (0, 0), (1, 1), (4, 0), area 2; the Qini area 1: qini_auc_score 1/2
Meta-learners on x_i = ((3 i) mod 7) / 8 - 3/8, T_i = i mod 2 (40 rows), from exact fitted words (the fits are the
linear family's members, the fn-causal-uplift lane's): S's effect is 1/2; T's and X's 1/2 + x; X's imputed effects
1/2 + x.
"""
from checks.native_tests.testsuite_cases import require
from causal.common import F32P, F64P, ptr32, ptr64
from causal.causal_words import LogitSpec, LinearSpec, REG_OLS
from causal.meta import META_S, META_T, META_X, meta_impute, meta_effect
from causal.uplift import curve, perfect_uplift, perfect_qini, auc, uplift_auc, qini_auc


def _is(got: List[Float64], var want: List[Float64], what: String) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " points")
    for i in range(len(got)):  # small-loop(fixture points)
        require(abs(got[i] - want[i]) <= 1e-15, what + " point " + String(i) + ": " + String(got[i]))


def test_curves_hand_values() raises:
    var y: List[Float64] = [1.0, 0.0, 1.0, 0.0]
    var u: List[Float64] = [0.9, 0.5, 0.3, 0.1]
    var t: List[Float64] = [1.0, 1.0, 0.0, 0.0]
    var c = curve(ptr64(y), ptr64(u), ptr64(t), 4, False)
    var wx: List[Float64] = [0.0, 1.0, 2.0, 3.0, 4.0]
    var wy: List[Float64] = [0.0, 1.0, 1.0, -1.5, 0.0]
    _is(c.x, wx^, "uplift x")
    _is(c.y, wy^, "uplift y")
    var q = curve(ptr64(y), ptr64(u), ptr64(t), 4, True)
    var qy: List[Float64] = [0.0, 1.0, 1.0, -1.0, 0.0]
    _is(q.y, qy^, "qini y")
    var tied: List[Float64] = [0.5, 0.5, 0.3, 0.1]
    var ct = curve(ptr64(y), ptr64(tied), ptr64(t), 4, False)
    var tx: List[Float64] = [0.0, 2.0, 3.0, 4.0]
    _is(ct.x, tx^, "tie points")
    var p = perfect_uplift(ptr64(y), ptr64(t), 4)
    var py: List[Float64] = [0.0, 1.0, 2.0, 1.5, 0.0]
    _is(p.y, py^, "perfect uplift")
    require(auc(p) == 4.5 and auc(c) == 0.5, "areas")
    require(abs(uplift_auc(ptr64(y), ptr64(u), ptr64(t), 4) - 1.0 / 9.0) <= 1e-15, "uplift_auc_score")
    var pq = perfect_qini(ptr64(y), ptr64(t), 4, True)
    var pqx: List[Float64] = [0.0, 1.0, 4.0]
    _is(pq.x, pqx^, "perfect qini x")
    require(qini_auc(ptr64(y), ptr64(u), ptr64(t), 4, True) == 0.5, "qini_auc_score")
    _ = len(y)
    _ = len(u)
    _ = len(t)
    _ = len(tied)


def test_meta_learners_exact_linear() raises:
    """The learners' effects and the X-learner's imputed effects from the exact fitted words (the fits are the linear
    family's members, the fn-causal-uplift lane's): S [2, 1/2, 1]; mu0 = 1 + 2 x, mu1 = 3/2 + 3 x; tau0 = tau1 =
    1/2 + x; g 1/2."""
    var n = 40
    var x = List[Float32](length=n, fill=0.0)
    var t = List[Float64](length=n, fill=0.0)
    var yh = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture)
        var xi = Float64((3 * i) % 7) / 8.0 - 0.375
        x[i] = Float32(xi)
        t[i] = Float64(i % 2)
        yh[i] = 1.0 + 2.0 * xi + (0.5 + xi) * t[i]
    var eff = List[Float64](length=n, fill=0.0)
    var s: List[Float32] = [2.0, 0.5, 1.0]
    meta_effect(META_S, ptr32(s), ptr32(x), 1, n, ptr64(eff))
    for i in range(n):  # small-loop(fixture rows)
        require(eff[i] == 0.5, "S effect " + String(eff[i]))
    var c: List[Float32] = [2.0, 1.0, 3.0, 1.5, 1.0, 0.5, 1.0, 0.5, 0.0, 0.0]
    for kind in range(1, 3):  # small-loop(T, then X)
        meta_effect(kind, ptr32(c), ptr32(x), 1, n, ptr64(eff))
        for i in range(n):  # small-loop(fixture rows)
            require(abs(eff[i] - (0.5 + Float64(x[i]))) <= 1e-6, "learner " + String(kind) + " effect "
                    + String(eff[i]))
    var imputed = List[Float64](length=n, fill=0.0)
    meta_impute(ptr32(x), 1, ptr64(yh), ptr64(t), n, ptr32(c), ptr64(imputed))
    for i in range(n):  # small-loop(fixture rows)
        require(abs(imputed[i] - (0.5 + Float64(x[i]))) <= 1e-6, "imputed effect " + String(i))
    _ = len(x)
    _ = len(t)
    _ = len(yh)
    _ = len(eff)
    _ = len(s)
    _ = len(c)
    _ = len(imputed)


def run_checks() raises:
    test_curves_hand_values()
    test_meta_learners_exact_linear()
