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
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dadd, dsub, dmul, ddiv, dexp, dlog, dgt, deq, dneg,
)
from survival.w64 import WP64
from survival.cox import tri_index
from core.special_d64 import sd_expit_core, sd_softplus_core  # the one sigmoid (lane w886: its copy here is deleted) and softplus
from core.tails_d64 import d_log_ndtr, d_mills  # the one tail bodies


comptime _HALF_LOG_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.9189385332046728

# the model kinds of survx/aft.mojo (AFT_*)
comptime _EXPONENTIAL = 1
comptime _LOGNORMAL = 2
comptime _LOGLOGISTIC = 3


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
        var pr = sd_expit_core(w)
        var sp = sd_softplus_core(w)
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


@fieldwise_init
struct AftLayout(ImplicitlyCopyable, Movable):
    """The parameters of a fit, in order: the location's p slopes, its intercept (`ic` 1), the ancillary parameter's q
    slopes, its intercept (`sc` 1). `loc` counts the location's, `total` all of them."""
    var p: Int
    var ic: Int
    var q: Int
    var sc: Int
    var loc: Int
    var total: Int

    def plain(self, kind: Int) -> Bool:
        """The two intercepts and no ancillary covariate: `aft_row_body`'s and `aft_read_body`'s first form."""
        return self.ic == 1 and self.q == 0 and self.sc == (0 if kind == _EXPONENTIAL else 1)


@always_inline
def aft_layout(kind: Int, p: Int, q: Int = 0, intercept: Bool = True) -> AftLayout:
    """lifelines' rule: fit_intercept=False leaves the intercept out of the location and of an ancillary parameter
    that has covariates; one without covariates is its intercept. The exponential model has none."""
    var ic = 1 if intercept else 0
    var qs = 0 if kind == _EXPONENTIAL else q
    var sc = 0
    if kind != _EXPONENTIAL and (intercept or qs == 0):
        sc = 1
    return AftLayout(p, ic, qs, sc, p + ic, p + ic + qs + sc)


@always_inline
def aft_row_body[PLAIN: Bool = True](i: Int, kind: Int, z: WP64, p: Int, y: WP64, d: WP64, wt: WP64, b: WP64,
                                     big_p: Int, width: Int, dst: WP64, za: WP64, ic: Int, q: Int, sc: Int):
    """Row i's weighted log-likelihood, gradient and packed Hessian terms at the standardized parameters b (`AftLayout`'s
    order), into dst[i * width ..]. `PLAIN`: the slopes, the intercept and one ancillary intercept s (`za`, `ic`, `q`
    and `sc` are not read); else the log scale of the row is s + za . g, its slopes g after the location's
    parameters, and either intercept may be absent."""
    var has_scale = kind != _EXPONENTIAL
    var loc = p + 1 if PLAIN else p + ic
    var eta = b[unsafe_offset=p] if PLAIN or ic != 0 else D64_ZERO
    for j in range(p):  # covariates, ascending
        eta = dadd(eta, dmul(z[unsafe_offset=i * p + j], b[unsafe_offset=j]))
    var s = b[unsafe_offset=big_p - 1] if has_scale and (PLAIN or sc != 0) else D64_ZERO
    comptime if not PLAIN:
        for k in range(q):  # ancillary covariates, ascending
            s = dadd(s, dmul(za[unsafe_offset=i * q + k], b[unsafe_offset=loc + k]))
    var inv = dexp(dneg(s)) if has_scale else D64_ONE
    var w = dmul(dsub(y[unsafe_offset=i], eta), inv)
    var ev = not deq(d[unsafe_offset=i], D64_ZERO)
    var g0 = D64_ZERO
    var g1 = D64_ZERO
    var g2 = D64_ZERO
    d_aft_g(kind, w, ev, g0, g1, g2)
    var wi = wt[unsafe_offset=i]
    var row = dst.unsafe_offset(i * width)
    var ll = g0
    if ev:
        ll = dsub(ll, dadd(s, y[unsafe_offset=i]))
    row[unsafe_offset=0] = dmul(wi, ll)
    var gl = dmul(dneg(g1), inv)
    for j in range(p):  # covariates, ascending
        row[unsafe_offset=1 + j] = dmul(wi, dmul(gl, z[unsafe_offset=i * p + j]))
    if PLAIN or ic != 0:
        row[unsafe_offset=1 + p] = dmul(wi, gl)
    var mix = dadd(dmul(g2, w), g1)
    var gs = D64_ZERO
    if has_scale:
        gs = dsub(dneg(dmul(g1, w)), D64_ONE if ev else D64_ZERO)
        if PLAIN or sc != 0:
            row[unsafe_offset=big_p] = dmul(wi, gs)
    var base = 1 + big_p
    var hb = dmul(g2, dmul(inv, inv))
    var hs = dmul(inv, mix)
    for k in range(loc):  # location parameters, ascending (the intercept last, x = 1)
        var xk = z[unsafe_offset=i * p + k] if k < p else D64_ONE
        for l in range(k, loc):
            var xl = z[unsafe_offset=i * p + l] if l < p else D64_ONE
            row[unsafe_offset=base + tri_index(big_p, k, l)] = dmul(wi, dmul(hb, dmul(xk, xl)))
        if has_scale and (PLAIN or sc != 0):
            row[unsafe_offset=base + tri_index(big_p, k, big_p - 1)] = dmul(wi, dmul(hs, xk))
        comptime if not PLAIN:
            for a in range(q):  # ancillary covariates, ascending
                row[unsafe_offset=base + tri_index(big_p, k, loc + a)] = dmul(
                    wi, dmul(hs, dmul(xk, za[unsafe_offset=i * q + a])))
    var ha = dmul(w, mix)
    if has_scale and (PLAIN or sc != 0):
        row[unsafe_offset=base + tri_index(big_p, big_p - 1, big_p - 1)] = dmul(wi, ha)
    comptime if not PLAIN:
        for a in range(q):  # ancillary covariates, ascending
            var va = za[unsafe_offset=i * q + a]
            row[unsafe_offset=1 + loc + a] = dmul(wi, dmul(gs, va))
            for e in range(a, q):
                row[unsafe_offset=base + tri_index(big_p, loc + a, loc + e)] = dmul(
                    wi, dmul(ha, dmul(va, za[unsafe_offset=i * q + e])))
            if sc != 0:
                row[unsafe_offset=base + tri_index(big_p, loc + a, big_p - 1)] = dmul(wi, dmul(ha, va))


# ================================================================ the fit's preparation (one body per pass, both columns)


@always_inline
def aft_standardize_body(i: Int, x: WP64, mean: WP64, std: WP64, z: WP64, p: Int):
    """Row i of (x - mean) / std."""
    for j in range(p):  # covariates
        z[unsafe_offset=i * p + j] = ddiv(dsub(x[unsafe_offset=i * p + j], mean[unsafe_offset=j]), std[unsafe_offset=j])


@always_inline
def aft_uncentred_body(j: Int, mean: WP64, std: WP64):
    """Covariate j of a parameter without an intercept is scaled, never centred (there is no intercept to take the
    centring back), and a constant one, which is then an intercept of its own, keeps its values."""
    mean[unsafe_offset=j] = D64_ZERO
    if not dgt(std[unsafe_offset=j], D64_ZERO):
        std[unsafe_offset=j] = D64_ONE


@always_inline
def aft_log_body(i: Int, t: WP64, y: WP64):
    """y = log t of row i (each duration positive: the door refuses others)."""
    y[unsafe_offset=i] = dlog(t[unsafe_offset=i])


@always_inline
def aft_start_first_body(i: Int, y: WP64, wt: WP64, wk: WP64):
    """The start's first pass: (w y, w) of row i, summed by the fixed tree."""
    wk[unsafe_offset=2 * i] = dmul(wt[unsafe_offset=i], y[unsafe_offset=i])
    wk[unsafe_offset=2 * i + 1] = wt[unsafe_offset=i]


@always_inline
def aft_start_mid_body(sums: WP64, st: WP64, intercept: Bool):
    """st = (ybar, -, total) from the first pass's two sums; without an intercept the start is 0, not ybar, and the
    spread is taken about it."""
    st[unsafe_offset=0] = ddiv(sums[unsafe_offset=0], sums[unsafe_offset=1])
    st[unsafe_offset=2] = sums[unsafe_offset=1]
    if not intercept:
        st[unsafe_offset=0] = D64_ZERO


@always_inline
def aft_start_second_body(i: Int, y: WP64, wt: WP64, st: WP64, wk: WP64):
    """The start's second pass: w (y - ybar)^2 of row i."""
    var dv = dsub(y[unsafe_offset=i], st[unsafe_offset=0])
    wk[unsafe_offset=i] = dmul(wt[unsafe_offset=i], dmul(dv, dv))


@always_inline
def aft_start_finish_body(spread: WP64, st: WP64):
    """st[1] = s0 = log of the weighted standard deviation of y (0 when that is 0)."""
    var var_y = ddiv(spread[unsafe_offset=0], st[unsafe_offset=2])
    st[unsafe_offset=1] = dmul(D64_HALF, dlog(var_y)) if dgt(var_y, D64_ZERO) else D64_ZERO
