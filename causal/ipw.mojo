# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Inverse probability weighting for the ATE and the ATT (lane nf-causal, 2026-12-01).

Over the kept rows (all rows, or those the trimming rule keeps; m of them, m1 treated), with e the clipped
propensity, T the 0/1 treatment and Y the outcome:

  ATE  w1 = T / e, w0 = (1 - T) / (1 - e).
       horvitz_thompson  tau = sum (w1 Y - w0 Y) / m;                psi = h - tau, h = w1 Y - w0 Y
       hajek             mu1 = sum w1 Y / sum w1, mu0 = sum w0 Y / sum w0, tau = mu1 - mu0;
                         psi = m (w1 (Y - mu1) / sum w1 - w0 (Y - mu0) / sum w0)
       stabilized        the hajek estimate and standard error; the reported weights are p w1 and (1 - p) w0 with
                         p = m1 / m (the normalization cancels p, so the estimate is the hajek one)
  ATT  w1 = T, w0 = (1 - T) e / (1 - e).
       horvitz_thompson  tau = (sum T Y - sum w0 Y) / m1;            psi = (m / m1) (T Y - w0 Y - tau T)
       hajek             mu1 = sum T Y / m1, mu0 = sum w0 Y / sum w0; psi = m (T (Y - mu1) / m1 - w0 (Y - mu0) / sum w0)
       stabilized        the hajek estimate; the reported control weights are w0 (1 - p) / p

  The standard error is sqrt(sum psi^2) / m (the influence-function sandwich with the propensity treated as known,
  as DoWhy and Lunceford and Davidian (2004, Statistics in Medicine 23(19)) section 3 give it), the interval
  tau +- z_{1 - alpha/2} se and the two-sided normal p-value.

Every sum is the fixed fold of causal/common.mojo over the per-row terms, which are computed row by row across the
host cores; every product is pinned. A trimmed row has weight 0 and contributes no term.

No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from causal.common import (
    F64P, U8P, mul, sqrtd, fixed_sum, tasks_for, ptr64, ptri, Inference, inference, nan_word,
)

comptime EST_ATE = 0
comptime EST_ATT = 1
comptime W_HORVITZ_THOMPSON = 0
comptime W_HAJEK = 1
comptime W_STABILIZED = 2


struct IpwResult(Movable):
    """The estimate with its inference, the per-row weights used (0 for a trimmed row), the weighted arm means
    (mu1, mu0) and the kept counts."""
    var effect: Inference
    var weights: List[Float64]
    var mu1: Float64
    var mu0: Float64
    var kept: Int
    var kept_treated: Int

    def __init__(out self, var effect: Inference, var weights: List[Float64], mu1: Float64, mu0: Float64, kept: Int,
                 kept_treated: Int):
        self.effect = effect^
        self.weights = weights^
        self.mu1 = mu1
        self.mu0 = mu0
        self.kept = kept
        self.kept_treated = kept_treated


def ipw(y: F64P, t: F64P, e: F64P, keep: U8P, has_keep: Bool, n: Int, estimand: Int, weighting: Int,
        alpha: Float64) -> IpwResult:
    """The IPW estimate (module docstring) of the n rows; `keep` is read only when `has_keep`."""
    var a1 = List[Float64](length=n, fill=0.0)  # w1
    var a0 = List[Float64](length=n, fill=0.0)  # w0
    var b1 = List[Float64](length=n, fill=0.0)  # w1 Y
    var b0 = List[Float64](length=n, fill=0.0)  # w0 Y
    var kept = List[Float64](length=n, fill=0.0)  # 1 for a kept row
    var kt = List[Float64](length=n, fill=0.0)  # T for a kept row
    var a1p = ptr64(a1)
    var a0p = ptr64(a0)
    var b1p = ptr64(b1)
    var b0p = ptr64(b0)
    var kp = ptr64(kept)
    var ktp = ptr64(kt)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var att = estimand == EST_ATT

    def terms(unit: Int) {imm chunk, imm n, imm y, imm t, imm e, imm keep, imm has_keep, imm att, imm a1p, imm a0p,
                          imm b1p, imm b0p, imm kp, imm ktp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if has_keep and keep[i] == UInt8(0):
                continue
            kp[i] = 1.0
            var ti = t[i]
            ktp[i] = ti
            var ei = e[i]
            var w1 = Float64(0.0)
            var w0 = Float64(0.0)
            if ti == 1.0:
                w1 = 1.0 if att else 1.0 / ei
            else:
                w0 = ei / (1.0 - ei) if att else 1.0 / (1.0 - ei)
            a1p[i] = w1
            a0p[i] = w0
            b1p[i] = mul(w1, y[i])
            b0p[i] = mul(w0, y[i])

    host_parallelize(terms, units)
    var m = fixed_sum(kp, n)
    var m1 = fixed_sum(ktp, n)
    var s1 = fixed_sum(a1p, n)
    var s0 = fixed_sum(a0p, n)
    var y1 = fixed_sum(b1p, n)
    var y0 = fixed_sum(b0p, n)
    var ht = weighting == W_HORVITZ_THOMPSON
    var tau = Float64(0.0)
    var mu1 = y1 / s1
    var mu0 = y0 / s0
    if ht:
        tau = (y1 - y0) / (m1 if att else m)
    else:
        tau = mu1 - mu0
    var psi = List[Float64](length=n, fill=0.0)
    var pp = ptr64(psi)

    def influence(unit: Int) {imm chunk, imm n, imm y, imm a1p, imm a0p, imm b1p, imm b0p, imm kp, imm ktp, imm pp,
                              imm ht, imm att, imm tau, imm mu1, imm mu0, imm s1, imm s0, imm m, imm m1}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if kp[i] == 0.0:
                continue
            var v = Float64(0.0)
            if ht and not att:
                v = (b1p[i] - b0p[i]) - tau
            elif ht:
                v = mul(m / m1, (b1p[i] - b0p[i]) - mul(tau, ktp[i]))
            else:
                var r1 = mul(a1p[i], y[i] - mu1) / s1
                var r0 = mul(a0p[i], y[i] - mu0) / s0
                v = mul(m, r1 - r0)
            pp[i] = mul(v, v)

    host_parallelize(influence, units)
    var se = sqrtd(fixed_sum(pp, n)) / m
    var weights = List[Float64](length=n, fill=0.0)
    var wp = ptr64(weights)
    var stab = weighting == W_STABILIZED
    var share = m1 / m

    def report(unit: Int) {imm chunk, imm n, imm a1p, imm a0p, imm ktp, imm kp, imm wp, imm stab, imm att,
                           imm share}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if kp[i] == 0.0:
                continue
            var w = a1p[i] if ktp[i] == 1.0 else a0p[i]
            if stab:
                if att:
                    if ktp[i] != 1.0:
                        w = mul(w, (1.0 - share) / share)
                else:
                    w = mul(w, share if ktp[i] == 1.0 else 1.0 - share)
            wp[i] = w

    host_parallelize(report, units)
    _ = len(a1)
    _ = len(a0)
    _ = len(b1)
    _ = len(b0)
    _ = len(kept)
    _ = len(kt)
    _ = len(psi)
    return IpwResult(inference(tau, se, alpha), weights^, mu1, mu0, Int(m), Int(m1))
