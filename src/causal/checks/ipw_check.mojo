# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The propensity, trimming, overlap and IPW bodies of the causal family (lane nf-causal, 2026-12-01) against
hand-computed values. A suite module: `run_checks()` runs every case; the standalone `main()` is
causal/checks/causal_check_main.mojo.

IPW, y = [1, 2, 3, 5], T = [0, 1, 0, 1], e = 1/2 everywhere (every word exact):
  ATE horvitz_thompson  h = [-2, 4, -6, 10], tau = 3/2, psi = h - tau, sum psi^2 = 147, se = sqrt(147) / 4
  ATE hajek             mu1 = 7/2, mu0 = 2, tau = 3/2, psi = [2, -3, -2, 3], se = sqrt(26) / 4
  ATT horvitz_thompson  h = T Y - w0 Y = [-1, 2, -3, 5], tau = 3/2, psi = 2 (h - tau T) = [-2, 1, -6, 7],
                        se = sqrt(90) / 4
Crump, e = [1/2, 1/2, 1/2, 1/2, 1/100]: g sorted [4, 4, 4, 4, 1/(0.0099)], k* = 4, gamma = 8,
  alpha = 1/2 - sqrt(1/8); all e = 1/2: alpha = 0.
Overlap, T = [0, 1, 0, 1], e = [0.2, 0.3, 0.6, 0.7]: minima [0.2, 0.3], maxima [0.6, 0.7], support [0.3, 0.6],
  two rows outside, the control effective sample size (1.25 + 2.5)^2 / (1.25^2 + 2.5^2) = 1.8.
The fixed fold: 5000 terms summed in chunks of 1024 then the chunk totals equals the same order written out here.
Propensity: one all-zero covariate, 3 treated of 8, no penalty: the fitted probability is 3/8 (to the solver's
  tolerance) on every row.
"""
from std.math import log, sqrt
from checks.native_tests.testsuite_cases import require
from causal.common import F64P, F32P, U8P, ptr64, ptr32, fixed_sum, fixed_prefix, CAUSAL_CHUNK
from causal.causal_words import LogitSpec, EST_ATE, EST_ATT, W_HORVITZ_THOMPSON, W_HAJEK, W_STABILIZED
from causal.propensity import propensity_predict, crump_alpha, trim_mask, overlap
from causal.ipw import ipw


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def test_ipw_hand_values() raises:
    var y: List[Float64] = [1.0, 2.0, 3.0, 5.0]
    var t: List[Float64] = [0.0, 1.0, 0.0, 1.0]
    var e: List[Float64] = [0.5, 0.5, 0.5, 0.5]
    var keep = List[UInt8](length=4, fill=1)
    var kp = U8P(unsafe_from_address=Int(keep.unsafe_ptr()))
    var ht = ipw(ptr64(y), ptr64(t), ptr64(e), kp, False, 4, EST_ATE, W_HORVITZ_THOMPSON, 0.05)
    require(ht.effect.estimate == 1.5, "ATE HT estimate " + String(ht.effect.estimate))
    require(_near(ht.effect.stderr, sqrt(147.0) / 4.0, 1e-15), "ATE HT stderr " + String(ht.effect.stderr))
    var hj = ipw(ptr64(y), ptr64(t), ptr64(e), kp, False, 4, EST_ATE, W_HAJEK, 0.05)
    require(hj.effect.estimate == 1.5 and hj.mu1 == 3.5 and hj.mu0 == 2.0, "ATE Hajek estimate")
    require(_near(hj.effect.stderr, sqrt(26.0) / 4.0, 1e-15), "ATE Hajek stderr " + String(hj.effect.stderr))
    var st = ipw(ptr64(y), ptr64(t), ptr64(e), kp, False, 4, EST_ATE, W_STABILIZED, 0.05)
    require(st.effect.estimate == hj.effect.estimate and st.effect.stderr == hj.effect.stderr,
            "stabilized is the Hajek estimate")
    require(st.weights[0] == 1.0 and st.weights[1] == 1.0, "stabilized weights p / e = (1/2) / (1/2)")
    var att = ipw(ptr64(y), ptr64(t), ptr64(e), kp, False, 4, EST_ATT, W_HORVITZ_THOMPSON, 0.05)
    require(att.effect.estimate == 1.5, "ATT HT estimate " + String(att.effect.estimate))
    require(_near(att.effect.stderr, sqrt(90.0) / 4.0, 1e-15), "ATT HT stderr " + String(att.effect.stderr))
    var z = 1.959963984540054
    require(_near(hj.effect.lower, 1.5 - z * sqrt(26.0) / 4.0, 1e-12), "interval lower")
    # a trimmed row contributes nothing: dropping rows 2 and 3 leaves one row per arm
    keep[2] = 0
    keep[3] = 0
    var tr = ipw(ptr64(y), ptr64(t), ptr64(e), kp, True, 4, EST_ATE, W_HAJEK, 0.05)
    require(tr.effect.estimate == 1.0 and tr.kept == 2 and tr.weights[3] == 0.0, "trimmed rows are left out")
    _ = len(y)
    _ = len(t)
    _ = len(e)
    _ = len(keep)


def test_crump_rule() raises:
    var even: List[Float64] = [0.5, 0.5, 0.5, 0.5]
    require(crump_alpha(ptr64(even), 4) == 0.0, "no trimming when max g <= 2 mean g")
    var e: List[Float64] = [0.5, 0.5, 0.5, 0.5, 0.01]
    var a = crump_alpha(ptr64(e), 5)
    require(_near(a, 0.5 - sqrt(0.125), 1e-15), "alpha " + String(a))
    var mask = List[UInt8](length=5, fill=9)
    var kept = trim_mask(ptr64(e), 5, a, 1.0 - a, U8P(unsafe_from_address=Int(mask.unsafe_ptr())))
    require(kept == 4 and mask[4] == 0 and mask[0] == 1, "the 0.01 row is trimmed")
    # THE TRIM TIE RULE: a score on a band edge is kept
    var edge: List[Float64] = [0.1, 0.9, 0.0999]
    kept = trim_mask(ptr64(edge), 3, 0.1, 0.9, U8P(unsafe_from_address=Int(mask.unsafe_ptr())))
    require(kept == 2 and mask[0] == 1 and mask[1] == 1 and mask[2] == 0, "band edges are inclusive")
    _ = len(even)
    _ = len(e)
    _ = len(edge)
    _ = len(mask)


def test_overlap() raises:
    var t: List[Float64] = [0.0, 1.0, 0.0, 1.0]
    var e: List[Float64] = [0.2, 0.3, 0.6, 0.7]
    var none = List[Float32](length=1, fill=0.0)
    var o = overlap(ptr32(none), 0, ptr64(t), ptr64(e), 4)
    require(o.p_min[0] == 0.2 and o.p_min[1] == 0.3 and o.p_max[0] == 0.6 and o.p_max[1] == 0.7, "arm extremes")
    require(o.support[0] == 0.3 and o.support[1] == 0.6 and o.outside == 2, "common support")
    var w0a = 1.0 / (1.0 - 0.2)
    var w0b = 1.0 / (1.0 - 0.6)
    require(_near(o.ess[0], (w0a + w0b) * (w0a + w0b) / (w0a * w0a + w0b * w0b), 1e-14), "control ESS")
    # one covariate: the treated rows 3 and 5, the control rows 1 and 1: smd = (4 - 1) / sqrt((2 + 0) / 2) = 3
    var x: List[Float32] = [1.0, 3.0, 1.0, 5.0]
    var ox = overlap(ptr32(x), 1, ptr64(t), ptr64(e), 4)
    require(ox.smd[0] == 3.0, "unweighted smd " + String(ox.smd[0]))
    _ = len(t)
    _ = len(e)
    _ = len(none)
    _ = len(x)


def test_fixed_fold_order() raises:
    var n = 5000
    var v = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture)
        v[i] = 1.0 / Float64(i + 3)
    var want = Float64(0.0)
    var c = 0
    while c * CAUSAL_CHUNK < n:  # small-loop(the stated order: chunk sums ascending, then the chunk totals)
        var acc = Float64(0.0)
        for i in range(c * CAUSAL_CHUNK, min(n, (c + 1) * CAUSAL_CHUNK)):  # small-loop(fixture)
            acc += v[i]
        want += acc
        c += 1
    require(fixed_sum(ptr64(v), n) == want, "the fixed fold's order")
    var prefix = List[Float64](length=n, fill=0.0)
    fixed_prefix(ptr64(v), n, ptr64(prefix))
    require(prefix[n - 1] == want, "the prefix ends at the fixed fold's total")
    _ = len(v)
    _ = len(prefix)


def test_propensity_intercept_only() raises:
    """The scores of an intercept-only model: the intercept log(3/5) gives 3/8 on every row (the fit itself is the
    LogisticRegression member's, the fn-causal-ipw lane's)."""
    var n = 8
    var x = List[Float32](length=n, fill=0.0)
    var coef: List[Float32] = [0.0, Float32(log(0.6))]
    var p = List[Float64](length=n, fill=0.0)
    propensity_predict(ptr32(x), ptr32(coef), n, 1, True, 1.0e-3, 1.0 - 1.0e-3, ptr64(p))
    for i in range(n):  # small-loop(fixture rows)
        require(abs(p[i] - 0.375) <= 1.0e-6, "p " + String(p[i]))
    _ = len(x)
    _ = len(coef)
    _ = len(p)


def run_checks() raises:
    test_ipw_hand_values()
    test_crump_rule()
    test_overlap()
    test_fixed_fold_order()
    test_propensity_intercept_only()
