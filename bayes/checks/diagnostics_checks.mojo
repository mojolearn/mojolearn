# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the convergence diagnostics (lane nf-mcmc, 2026-12-01; bayes/diagnostics.mojo). Suite body only
(`run_checks`); the TestSuite entry is bayes/checks/bayes_check.mojo. Hand-worked values, no external oracle:

    R-hat           two identical chains [0, 1, 2, 3]: identity sqrt(3/4); split sqrt((8/3 / (1/2) + 1) / 2)
    quantile        NumPy's linear rule on [1, 2, 3, 4]: q 0.05 -> 1.15, q 0.5 -> 2.5
    z-scale ties    tied values share one average rank, so one z
    ESS             independent draws (the check's own LCG): bulk ESS within (0.6, 1.4) of the draws; an AR(1)
                    chain with coefficient 0.9: mean ESS below a fifth of the draws (the theory: (1 - 0.9)/(1 + 0.9))
    MCSE            mean = sd / sqrt(ESS mean), as defined
"""
from std.math import sqrt
from checks.native_tests.testsuite_cases import require
from bayes.diagnostics import (
    Series, rhat_method, ess_method, mcse_method, quantile_sorted, z_scale, split_chains, RHAT_IDENTITY, RHAT_SPLIT,
    RHAT_RANK, ESS_BULK, ESS_MEAN, ESS_TAIL, MCSE_MEAN,
)


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


struct _Lcg(Movable):
    """The check's own seeded stream (a 64-bit LCG): the same words on every box."""
    var s: UInt64

    def __init__(out self, seed: UInt64):
        self.s = seed

    def unit(mut self) -> Float64:
        self.s = self.s * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        return (Float64(Int(self.s >> 11)) + 0.5) / 9007199254740992.0


def check_rhat() raises:
    var v: List[Float64] = [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0]
    var x = Series(v^, 2, 4)
    require(_near(rhat_method(x, RHAT_IDENTITY), sqrt(0.75), 1e-14), "rhat identity")
    require(_near(rhat_method(x, RHAT_SPLIT), sqrt((8.0 / 3.0 / 0.5 + 1.0) / 2.0), 1e-14), "rhat split")
    var sp = split_chains(x)
    require(sp.m == 4 and sp.n == 2 and sp.v[0] == 0.0 and sp.v[4] == 2.0 and sp.v[7] == 3.0, "split order")


def check_quantile_and_ranks() raises:
    var s: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    require(_near(quantile_sorted(s, 0.05), 1.15, 1e-14), "quantile 0.05")
    require(quantile_sorted(s, 0.5) == 2.5, "quantile 0.5")
    var t: List[Float64] = [1.0, 1.0, 2.0, 5.0]
    var z = z_scale(Series(t^, 1, 4))
    require(z.v[0] == z.v[1] and z.v[1] < z.v[2] and z.v[2] < z.v[3], "z-scale: ties share a rank")


def check_ess() raises:
    var rng = _Lcg(UInt64(20261201))
    var m = 4
    var n = 1000
    var iid = List[Float64](length=m * n, fill=0.0)
    for i in range(m * n):
        iid[i] = rng.unit()
    var xi = Series(iid^, m, n)
    var bulk = ess_method(xi, ESS_BULK, False)
    require(bulk > 0.6 * Float64(m * n) and bulk < 1.4 * Float64(m * n), "ess bulk of independent draws: "
            + String(bulk))
    var tail = ess_method(xi, ESS_TAIL, False)
    require(tail > 0.5 * Float64(m * n), "ess tail of independent draws: " + String(tail))
    require(rhat_method(xi, RHAT_RANK) < 1.01, "rhat of independent draws")
    var ar = List[Float64](length=m * n, fill=0.0)
    for c in range(m):
        var prev = 0.0
        for i in range(n):
            prev = 0.9 * prev + (rng.unit() - 0.5)
            ar[c * n + i] = prev
    var xa = Series(ar^, m, n)
    var mean_ess = ess_method(xa, ESS_MEAN, False)
    require(mean_ess < Float64(m * n) / 5.0, "ess of an AR(1) chain: " + String(mean_ess))
    var sd = 0.0
    var mu = 0.0
    for i in range(m * n):
        mu += xa.v[i]
    mu /= Float64(m * n)
    for i in range(m * n):
        sd += (xa.v[i] - mu) * (xa.v[i] - mu)
    sd = sqrt(sd / Float64(m * n - 1))
    require(_near(mcse_method(xa, MCSE_MEAN), sd / sqrt(mean_ess), 1e-12), "mcse mean = sd / sqrt(ess mean)")


def run_checks() raises:
    check_rhat()
    check_quantile_and_ranks()
    check_ess()
    print("bayes diagnostics: all checks passed")
