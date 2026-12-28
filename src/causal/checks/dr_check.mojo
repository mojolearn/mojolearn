# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The cross-fitting folds and the doubly robust learner of the causal family (lane nf-causal, 2026-12-01) against
invariants and an exact linear model. A suite module: `run_checks()` runs every case.

Folds: 40 rows, 20 per arm, k = 3: every fold holds 6 or 7 rows of each arm; the same seed gives the same folds;
  the folds are a function of (seed, row) alone.
AIPW on a noiseless linear model: x_i = ((3 i) mod 7) / 8 - 3/8, T_i = i mod 2,
  Y = 1 + 2 x + (1/2 + x) T, given each arm's exact fitted words (the fits are the linear family's members since lane
  cov-nf-c-gpu-causal: they need the estimators image, so the fit itself is the fn-causal-dr lane's): the residual
  terms vanish and the pseudo-outcome is mu1 - mu0 = 1/2 + x: the ATE is 1/2 + mean(x), the ATT 1/2 + mean(x | T = 1).
"""
from checks.native_tests.testsuite_cases import require
from causal.common import F32P, F64P, ptr32, ptr64
from causal.causal_words import LogitSpec, LinearSpec, REG_OLS
from causal.folds import crossfit_folds, iteration_seed
from causal.dr import DrResult, dr_post, dr_finish


def test_folds_balanced() raises:
    var n = 40
    var t = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture)
        t[i] = Float64(i % 2)
    var f = crossfit_folds(ptr64(t), n, 3, UInt64(7))
    var g = crossfit_folds(ptr64(t), n, 3, UInt64(7))
    var counts = List[Int](length=6, fill=0)
    for i in range(n):  # small-loop(fixture)
        require(f[i] >= 0 and f[i] < 3, "fold range")
        require(f[i] == g[i], "the same seed gives the same folds")
        counts[f[i] * 2 + Int(t[i])] += 1
    for c in range(6):  # small-loop(three folds by two arms)
        require(counts[c] == 6 or counts[c] == 7, "fold " + String(c // 2) + " arm " + String(c % 2) + " holds "
                + String(counts[c]))
    _ = len(t)


def test_aipw_exact_linear() raises:
    """THE ESTIMATE from the fitted words of an exact linear model (the fits themselves are the linear family's
    members, checked by that family and by the fn-causal-dr lane): propensity 1/2 (zero words), mu0 = 1 + 2 x,
    mu1 = 3/2 + 3 x in every fold."""
    var n = 40
    var k = 2
    var x = List[Float32](length=n, fill=0.0)
    var t = List[Float64](length=n, fill=0.0)
    var y = List[Float64](length=n, fill=0.0)
    var mean_x = Float64(0.0)
    var mean_x1 = Float64(0.0)
    for i in range(n):  # small-loop(fixture)
        var xi = Float64((3 * i) % 7) / 8.0 - 0.375
        x[i] = Float32(xi)
        t[i] = Float64(i % 2)
        y[i] = 1.0 + 2.0 * xi + (0.5 + xi) * t[i]
        mean_x += xi
        if i % 2 == 1:
            mean_x1 += xi
    mean_x /= Float64(n)
    mean_x1 /= Float64(n // 2)
    var folds = crossfit_folds(ptr64(t), n, k, UInt64(0))
    var coefs = List[Float32](length=3 * k * 2, fill=0.0)
    for f in range(k):  # small-loop(the folds' fitted words)
        coefs[(3 * f + 1) * 2] = 2.0
        coefs[(3 * f + 1) * 2 + 1] = 1.0
        coefs[(3 * f + 2) * 2] = 3.0
        coefs[(3 * f + 2) * 2 + 1] = 1.5
    var r = DrResult(n)
    dr_post(ptr32(x), 1, ptr64(y), ptr64(t), n, folds, k, coefs, True, 1.0e-6, r)
    dr_finish(r, n, 0.05, ptr32(x), 0, LinearSpec(REG_OLS, 0.0, True))
    require(abs(r.ate.estimate - (0.5 + mean_x)) <= 1.0e-6, "ATE " + String(r.ate.estimate))
    require(abs(r.att.estimate - (0.5 + mean_x1)) <= 1.0e-6, "ATT " + String(r.att.estimate))
    for i in range(n):  # small-loop(fixture rows)
        require(r.e[i] == 0.5, "propensity 1/2")
        require(abs(r.phi[i] - (0.5 + Float64(x[i]))) <= 1.0e-6, "pseudo-outcome " + String(i))
    _ = len(x)
    _ = len(t)
    _ = len(y)
    _ = len(coefs)


def test_iterations_mean_and_median() raises:
    """THE ITERATIONS by hand: Y = 0, propensity 1/2, mu0 = 0 and mu1 = 4, 1 and 1 in three iterations. A control's
    pseudo-outcome is mu1, a treated row's mu1 + 2 (0 - mu1) = -mu1: their means are 2 and -2, their medians 1 and -1."""
    var n = 8
    var k = 2
    var x = List[Float32](length=n, fill=0.0)
    var y = List[Float64](length=n, fill=0.0)
    var t = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture)
        t[i] = Float64(i % 2)
    var folds = List[Int]()
    for m in range(3):  # small-loop(the iterations)
        folds.extend(crossfit_folds(ptr64(t), n, k, iteration_seed(UInt64(0), m)))
    var coefs = List[Float32](length=3 * 3 * k * 2, fill=0.0)
    for m in range(3):  # small-loop(the iterations' fitted words)
        for f in range(k):  # small-loop(the folds)
            coefs[(3 * (k * m + f) + 2) * 2 + 1] = Float32(4.0) if m == 0 else Float32(1.0)
    for how in range(2):  # small-loop(the mean, the median)
        var r = DrResult(n)
        dr_post(ptr32(x), 1, ptr64(y), ptr64(t), n, folds, k, coefs, True, 1.0e-6, r, 0, 3, how == 1)
        var want = 2.0 if how == 0 else 1.0
        for i in range(n):  # small-loop(fixture rows)
            require(r.mu1[i] == want and r.mu0[i] == 0.0 and r.e[i] == 0.5, "iterations: the nuisances of row " + String(i))
            require(r.phi[i] == (want if i % 2 == 0 else -want), "iterations: pseudo-outcome " + String(i))
    _ = len(x)
    _ = len(t)
    _ = len(y)
    _ = len(coefs)


def run_checks() raises:
    test_folds_balanced()
    test_aipw_exact_linear()
    test_iterations_mean_and_median()
