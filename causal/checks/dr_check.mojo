# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The cross-fitting folds and the doubly robust learner of the causal family (lane nf-causal, 2026-12-01) against
invariants and an exact linear model. A suite module: `run_checks()` runs every case.

Folds: 40 rows, 20 per arm, k = 3: every fold holds 6 or 7 rows of each arm; the same seed gives the same folds;
  the folds are a function of (seed, row) alone.
AIPW on a noiseless linear model: x_i = ((3 i) mod 7) / 8 - 3/8, T_i = i mod 2,
  Y = 1 + 2 x + (1/2 + x) T. Each arm's least-squares model is exact (to float32 rounding), so the residual terms
  vanish and the pseudo-outcome is mu1 - mu0 = 1/2 + x: the ATE is 1/2 + mean(x), the ATT 1/2 + mean(x | T = 1),
  and the final model recovers slope 1 and intercept 1/2 (to 1e-4).
"""
from checks.native_tests.testsuite_cases import require
from causal.common import F32P, F64P, ptr32, ptr64
from causal.nuisance import LogitSpec, LinearSpec, REG_OLS
from causal.folds import crossfit_folds
from causal.dr import dr_fit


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
    var n = 40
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
    var folds = crossfit_folds(ptr64(t), n, 2, UInt64(0))
    var r = dr_fit(ptr32(x), 1, ptr64(y), ptr64(t), n, folds, 2, LogitSpec(1.0, 1.0e-4, 1000, True),
                   LinearSpec(REG_OLS, 0.0, True), 1.0e-6, ptr32(x), 1, 0.05)
    require(abs(r.ate.estimate - (0.5 + mean_x)) <= 1.0e-4, "ATE " + String(r.ate.estimate))
    require(abs(r.att.estimate - (0.5 + mean_x1)) <= 1.0e-4, "ATT " + String(r.att.estimate))
    require(abs(Float64(r.final[0]) - 1.0) <= 1.0e-4 and abs(Float64(r.final[1]) - 0.5) <= 1.0e-4,
            "final model " + String(r.final[0]) + " " + String(r.final[1]))
    for i in range(n):  # small-loop(fixture rows)
        require(r.e[i] > 0.0 and r.e[i] < 1.0, "propensity in (0, 1)")
        require(abs(r.phi[i] - (0.5 + Float64(x[i]))) <= 1.0e-3, "pseudo-outcome " + String(i))
    _ = len(x)
    _ = len(t)
    _ = len(y)


def run_checks() raises:
    test_folds_balanced()
    test_aipw_exact_linear()
