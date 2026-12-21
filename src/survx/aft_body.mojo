# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE ROW BODY of an accelerated failure time fit (lane cov-nf-b, GPU-gap round, 2026-12-01): row i's weighted
log-likelihood, gradient and packed Hessian terms over binary64 words (core/d64_words.mojo), run by the host column
(survx/aft.mojo `AftSteps`, one row per task unit) and by the device column (survx/survx_device.mojo
`DeviceAftSteps`, one row per thread). It is the float64 body it replaces (survx/aft.mojo `aft_row_body`, `aft_g`,
`mills`, `sigmoid`) statement for statement, so the host column keeps its words and every device column writes
them. The column sums of the rows are the survival family's fixed tree order on both columns
(survival/scan.mojo `fixed_column_sums`, survival/survival_device.mojo `dev_colsum`).

No module state, no GPU import.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dadd, dsub, dmul, ddiv, dexp, dlog, dlt, dgt, dge, deq, dneg,
)
from survival.w64 import WP64
from survival.cox import tri_index
from core.special_d64 import sd_softplus  # lane w530-t1: the one softplus body (survx/dmath.mojo d_softplus deleted)
from core.tails_d64 import d_log_ndtr, d_mills_series, d_normal_sf2  # lane w530-t2: the one tail body


comptime _INV_SQRT_2PI = UInt64(0x3FD9884533D43651)  # 0.3989422804014327
comptime _HALF_LOG_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.9189385332046728
comptime _TAIL_SWITCH = UInt64(0x403E000000000000)  # AFT_TAIL_SWITCH = 30.0

# the model kinds of survx/aft.mojo (AFT_*)
comptime _EXPONENTIAL = 1
comptime _LOGNORMAL = 2
comptime _LOGLOGISTIC = 3


@always_inline
def d_sigmoid(w: D64) -> D64:
    """1 / (1 + e^-w), stable."""
    if dge(w, D64_ZERO):
        return ddiv(D64_ONE, dadd(D64_ONE, dexp(dneg(w))))
    var e = dexp(w)
    return ddiv(e, dadd(D64_ONE, e))


@always_inline
def d_mills(w: D64) -> D64:
    """phi(w) / Q(w), the inverse Mills ratio."""
    if dgt(w, _TAIL_SWITCH):
        return ddiv(w, d_mills_series(w))
    var q: D64
    if dge(w, D64_ZERO):
        q = dmul(D64_HALF, d_normal_sf2(w))
    else:
        q = dsub(D64_ONE, dmul(D64_HALF, d_normal_sf2(dneg(w))))
    return ddiv(dmul(_INV_SQRT_2PI, dexp(dneg(dmul(D64_HALF, dmul(w, w))))), q)


@always_inline
def d_aft_g(kind: Int, w: D64, event: Bool, mut g0: D64, mut g1: D64, mut g2: D64):
    """g, g', g'' of survx/aft.mojo's module docstring THE DERIVATIVES."""
    if kind == _LOGNORMAL:
        if event:
            g0 = dsub(dneg(dmul(D64_HALF, dmul(w, w))), _HALF_LOG_2PI)
            g1 = dneg(w)
            g2 = dneg(D64_ONE)
            return
        var lam = d_mills(w)
        g0 = d_log_ndtr(dneg(w))  # log Q(w)
        g1 = dneg(lam)
        g2 = dneg(dmul(lam, dsub(lam, w)))
        return
    if kind == _LOGLOGISTIC:
        var pr = d_sigmoid(w)
        var sp = sd_softplus(w)
        var pq = dmul(pr, dsub(D64_ONE, pr))
        if event:
            g0 = dsub(w, dmul(D64_TWO, sp))
            g1 = dsub(D64_ONE, dmul(D64_TWO, pr))
            g2 = dneg(dmul(D64_TWO, pq))
            return
        g0 = dneg(sp)
        g1 = dneg(pr)
        g2 = dneg(pq)
        return
    var ew = dexp(w)
    if event:
        g0 = dsub(w, ew)
        g1 = dsub(D64_ONE, ew)
        g2 = dneg(ew)
        return
    g0 = dneg(ew)
    g1 = dneg(ew)
    g2 = dneg(ew)


@always_inline
def aft_row_body(i: Int, kind: Int, z: WP64, p: Int, y: WP64, d: WP64, wt: WP64, b: WP64, big_p: Int, width: Int,
                 dst: WP64):
    """Row i's weighted log-likelihood, gradient and packed Hessian terms at the standardized parameters b (slopes,
    intercept, s), into dst[i * width ..]."""
    var has_scale = kind != _EXPONENTIAL
    var eta = b[p]
    for j in range(p):  # covariates, ascending
        eta = dadd(eta, dmul(z[i * p + j], b[j]))
    var s = b[p + 1] if has_scale else D64_ZERO
    var inv = dexp(dneg(s)) if has_scale else D64_ONE
    var w = dmul(dsub(y[i], eta), inv)
    var ev = not deq(d[i], D64_ZERO)
    var g0 = D64_ZERO
    var g1 = D64_ZERO
    var g2 = D64_ZERO
    d_aft_g(kind, w, ev, g0, g1, g2)
    var wi = wt[i]
    var row = dst + i * width
    var ll = g0
    if ev:
        ll = dsub(ll, dadd(s, y[i]))
    row[0] = dmul(wi, ll)
    var gl = dmul(dneg(g1), inv)
    for j in range(p):  # covariates, ascending
        row[1 + j] = dmul(wi, dmul(gl, z[i * p + j]))
    row[1 + p] = dmul(wi, gl)
    var mix = dadd(dmul(g2, w), g1)
    if has_scale:
        row[2 + p] = dmul(wi, dsub(dneg(dmul(g1, w)), D64_ONE if ev else D64_ZERO))
    var base = 1 + big_p
    var hb = dmul(g2, dmul(inv, inv))
    var hs = dmul(inv, mix)
    for k in range(p + 1):  # location parameters, ascending (the intercept last, x = 1)
        var xk = z[i * p + k] if k < p else D64_ONE
        for l in range(k, p + 1):
            var xl = z[i * p + l] if l < p else D64_ONE
            row[base + tri_index(big_p, k, l)] = dmul(wi, dmul(hb, dmul(xk, xl)))
        if has_scale:
            row[base + tri_index(big_p, k, p + 1)] = dmul(wi, dmul(hs, xk))
    if has_scale:
        row[base + tri_index(big_p, p + 1, p + 1)] = dmul(wi, dmul(w, mix))


# ================================================================ the fit's preparation (one body per pass, both columns)


@always_inline
def aft_standardize_body(i: Int, x: WP64, mean: WP64, std: WP64, z: WP64, p: Int):
    """Row i of (x - mean) / std."""
    for j in range(p):  # covariates
        z[i * p + j] = ddiv(dsub(x[i * p + j], mean[j]), std[j])


@always_inline
def aft_log_body(i: Int, t: WP64, y: WP64):
    """y = log t of row i (each duration positive: the door refuses others)."""
    y[i] = dlog(t[i])


@always_inline
def aft_start_first_body(i: Int, y: WP64, wt: WP64, wk: WP64):
    """The start's first pass: (w y, w) of row i, summed by the fixed tree."""
    wk[2 * i] = dmul(wt[i], y[i])
    wk[2 * i + 1] = wt[i]


@always_inline
def aft_start_mid_body(sums: WP64, st: WP64):
    """st = (ybar, -, total) from the first pass's two sums."""
    st[0] = ddiv(sums[0], sums[1])
    st[2] = sums[1]


@always_inline
def aft_start_second_body(i: Int, y: WP64, wt: WP64, st: WP64, wk: WP64):
    """The start's second pass: w (y - ybar)^2 of row i."""
    var dv = dsub(y[i], st[0])
    wk[i] = dmul(wt[i], dmul(dv, dv))


@always_inline
def aft_start_finish_body(spread: WP64, st: WP64):
    """st[1] = s0 = log of the weighted standard deviation of y (0 when that is 0)."""
    var var_y = ddiv(spread[0], st[2])
    st[1] = dmul(D64_HALF, dlog(var_y)) if dgt(var_y, D64_ZERO) else D64_ZERO
