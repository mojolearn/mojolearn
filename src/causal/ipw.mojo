# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
host cores; every product is pinned. A trimmed row has weight 0 and contributes no term. The row steps and the
statistics are causal/bodies.mojo's, which the device column runs too (host bits unchanged: the same operations in
the same order).

No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from std.memory import bitcast
from causal.common import (
    F64P, U8P, mul, fixed_sum, tasks_for, ptr64, ptri, Inference, inference, nan_word,
)
from core.d64_words import ddiv
from causal.bodies import (
    w64, wu8, sqrt_canon, ipw_terms_row, ipw_stats, ipw_influence_row, ipw_report_row, IS_M, IS_M1, IS_MU1, IS_MU0,
    IS_TAU, IS_SHARE, IS_SE, IS_COUNT,
)
# the estimand and weighting words moved unchanged to causal/causal_words.mojo (lane layer-rest, 2026-12-10)
from causal.causal_words import EST_ATT, W_HORVITZ_THOMPSON, W_STABILIZED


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
    """The IPW estimate (module docstring) of the n rows; `keep` is read only when `has_keep`. Each row's step is a
    body of causal/bodies.mojo, which the device column (causal/device.mojo `op_ipw`) runs too."""
    var terms = List[Float64](length=6 * n, fill=0.0)  # w1, w0, w1 Y, w0 Y, kept, T: six vectors of n words
    var tw = w64(Int(terms.unsafe_ptr()))
    var yw = w64(Int(y))
    var tt = w64(Int(t))
    var ew = w64(Int(e))
    var kw = wu8(Int(keep))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var att = estimand == EST_ATT
    var ht = weighting == W_HORVITZ_THOMPSON

    def rows(unit: Int) {imm chunk, imm n, imm yw, imm tt, imm ew, imm kw, imm has_keep, imm att, imm tw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            ipw_terms_row(i, yw, tt, ew, kw, has_keep, att, n, tw)

    host_parallelize(rows, units)
    var st = List[Float64](length=IS_COUNT, fill=0.0)
    var sw = w64(Int(st.unsafe_ptr()))
    var vec = List[Int](length=6, fill=0)  # the sums' term vectors in IS_* order: kept, T, w1, w0, w1 Y, w0 Y
    vec[0] = 4
    vec[1] = 5
    vec[2] = 0
    vec[3] = 1
    vec[4] = 2
    vec[5] = 3
    for q in range(6):  # driver-loop: over the six sums (each one fixed fold of n words)
        st[q] = fixed_sum(ptr64(terms).unsafe_offset(vec[q] * n), n)
    ipw_stats(sw, att, ht)
    var psi = List[Float64](length=n, fill=0.0)
    var pw = w64(Int(psi.unsafe_ptr()))

    def influence(unit: Int) {imm chunk, imm n, imm yw, imm tw, imm sw, imm att, imm ht, imm pw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            ipw_influence_row(i, yw, tw, n, sw, att, ht, pw)

    host_parallelize(influence, units)
    sw[unsafe_offset=IS_SE] = ddiv(sqrt_canon(bitcast[DType.uint64](fixed_sum(ptr64(psi), n))), sw[unsafe_offset=IS_M])
    var weights = List[Float64](length=n, fill=0.0)
    var ww = w64(Int(weights.unsafe_ptr()))
    var stab = weighting == W_STABILIZED
    var share = sw[unsafe_offset=IS_SHARE]

    def report(unit: Int) {imm chunk, imm n, imm tw, imm share, imm stab, imm att, imm ww}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            ipw_report_row(i, tw, n, share, stab, att, ww)

    host_parallelize(report, units)
    var res = IpwResult(inference(st[IS_TAU], st[IS_SE], alpha), weights^, st[IS_MU1], st[IS_MU0], Int(st[IS_M]),
                        Int(st[IS_M1]))
    _ = len(terms)
    _ = len(psi)
    _ = len(vec)
    _ = len(st)
    return res^
