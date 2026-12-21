# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Univariate feature scores and their p-values, in the prep lane's program
model (x_prep/common.mojo).

Reference: scikit-learn 1.9 `sklearn/feature_selection/_univariate_selection.py`
(`f_oneway` / `f_classif`, `chi2`, `r_regression` / `f_regression` with
force_finite). The p-values are scipy's `fdtrc` and `chdtrc`, here the
one tail body of the tree (core/tails_d64.mojo: the public `special.fdtrc` /
`gammaincc`) in binary64 words, rounded once to float32 (lanes w530-t1 / w530-t2). The ANOVA sums are the two-pass
spelling (within-class squares about each class mean, between-class squares
of the means), not the reference's sum-of-squares-minus-square-of-sums,
which cancels catastrophically in float32. A score the reference returns as
NaN comes out NaN (the one canonical quiet NaN word, never a vendor's 0/0)
and an infinite one +inf, as the reference: f_classif of a constant feature
(or of a single class) is NaN with p-value NaN, of a feature constant within
every class but not across them +inf with p-value 0; chi2 of an all-zero
feature is NaN with p-value NaN. f_regression / r_regression apply the
reference's force_finite values (0 and p-value 1 for NaN, float32 max and
p-value 0 for an infinite F) only when asked.

The ANOVA, Pearson and chi-square cell math is written once below (`anova_between`, `anova_f`, `pearson_take`,
`pearson_r`, `chi2_cell`, lane w530-t14) and is also the math of the public scipy.stats.f_oneway, pearsonr and
chi2_contingency (x_prep/stats_measures.mojo): one body each.
"""
from std.memory import bitcast
from x_prep.common import FP, IP, p, ld, st, canonical_nan, RUN, run_block
from checks.numerics import ftz
from x_prep.prims import add, acc_add, sub, mul, div
from core.tails_d64 import d_gammaincc_f32, d_fdtrc_f32

comptime F32_MAX = Float32(3.4028235e38)


@always_inline
def pos_inf() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


# TOMBSTONE-NOTE (lane w530-t1, 2026-12-20; the body named by lane w530-t2): `lgammaf` (a forward to
# core/special_scalar.mojo), `_betacf`, `betainc` and `gammaincc` (Numerical Recipes' float32 incomplete beta and gamma)
# are deleted: the p-values below and the callers that imported them (x_prep/scorecard.mojo,
# x_neighbors/spatial_autocorr.mojo) call the tree's ONE incomplete beta and gamma in float64, core/tails_d64.mojo
# (`d_fdtrc_f32`, `d_gammaincc_f32`: the public `special.fdtrc` / `gammaincc` bodies, rounded once to float32: once per
# feature, so the tail digits a float32 continued fraction lost come back); mcrisk/copula.mojo's per-element Student
# CDF calls the one float32 incomplete beta, core/special_scalar.mojo `special_betainc` (this file's `betainc`, moved
# there). Bits change for every F and chi-square p-value, on every column together. Code recoverable at c031103f36.


@always_inline
def f_sf(dfn: Float32, dfd: Float32, fv: Float32) -> Float32:
    """scipy.special.fdtrc: P(F > fv), core/tails_d64.mojo `d_fdtrc_f32` (the complement formed directly; 1 for
    fv <= 0, as before)."""
    if fv <= Float32(0):
        return Float32(1)
    return d_fdtrc_f32(dfn, dfd, fv)


# ---------------------------------------------------------------- THE ONE BODIES (lane w530-t14, 2026-12-22)
# The one-way ANOVA, the Pearson correlation and the chi-square cell are written once here and called by the
# feature-selection units below (f_classif, f_regression / r_regression, chi2) and by the public statistics functions
# of x_prep/stats_measures.mojo (scipy.stats.f_oneway, pearsonr, chi2_contingency): the same operations in the same
# order, so the units below compile to the instructions they had (their words are unchanged).


@always_inline
def anova_between(f: FP, cnt: Int, cstep: Int, mean: Int, mstep: Int, K: Int, n: Int) -> Float32:
    """The between-group sum of squares of K groups: group k's count at f[cnt + k cstep] and mean at
    f[mean + k mstep], n samples in all; the grand mean as the count-weighted means over n (f_classif's spelling)."""
    var tot = Float32(0)
    for k in range(K):  # small-loop(the groups)
        tot = add(tot, mul(ld(f, cnt + k * cstep), ld(f, mean + k * mstep)))
    var gm = div(tot, Float32(n))
    var ssb = Float32(0)
    for k in range(K):  # small-loop(the groups)
        var e = sub(ld(f, mean + k * mstep), gm)
        ssb = add(ssb, mul(ld(f, cnt + k * cstep), mul(e, e)))
    return ssb


@always_inline
def anova_f(ssb: Float32, ssw: Float32, K: Int, n: Int) -> Float32:
    """The one-way ANOVA F of K groups of n samples in all from the between and within sums of squares: NaN (the one
    quiet NaN word) for fewer than two groups or no spread at all, +inf for groups constant within but not across."""
    if K < 2:
        return canonical_nan()
    if ssw > Float32(0):
        return div(div(ssb, Float32(K - 1)), div(ssw, Float32(n - K)))
    if ssb > Float32(0):
        return pos_inf()
    return canonical_nan()


@always_inline
def pearson_take(x: Float32, y: Float32, mx: Float32, my: Float32, mut sxy: Float32, mut sxx: Float32,
                 mut syy: Float32):
    """One sample (x, y, already flushed) of the Pearson cross sums about the means mx, my, folded in."""
    var ex = sub(x, mx)
    var ey = sub(y, my)
    sxy = acc_add(sxy, mul(ex, ey))
    sxx = acc_add(sxx, mul(ex, ex))
    syy = acc_add(syy, mul(ey, ey))


@always_inline
def pearson_r(sxy: Float32, sxx: Float32, syy: Float32) -> Float32:
    """Pearson's r from the centred cross sums (both spreads positive: the caller tests them)."""
    return div(sxy, mul(sqrtf_(sxx), sqrtf_(syy)))


@always_inline
def chi2_cell(obs: Float32, ex: Float32) -> Float32:
    """One cell of Pearson's chi-square, (obs - ex)^2 / ex (ex > 0: the caller tests it)."""
    var e = sub(obs, ex)
    return div(mul(e, e), ex)


def f_classif_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, Y, K, CNT, MEAN, SCORES, PV]; t = feature. One-way ANOVA
    F over the class codes Y (CNT, MEAN from the class_stats unit)."""
    var n = p(q, 1)
    var d = p(q, 2)
    var K = p(q, 4)
    var c = t
    var ssb = anova_between(f, p(q, 5), 1, p(q, 6) + c, d, K, n)
    var ssw = Float32(0)
    var X = p(q, 0)
    var Y = p(q, 3)
    var M = p(q, 6)
    var full = n - n % RUN
    for i0 in range(0, full, RUN):
        var by = run_block[RUN](f, Y + i0, 1)
        var bx = run_block[RUN](f, X + i0 * d + c, d)
        comptime for u in range(RUN):
            var e = sub(ftz(bx[u]), ld(f, M + Int(ftz(by[u])) * d + c))
            ssw = add(ssw, mul(e, e))
    for i in range(full, n):
        var k = Int(ld(f, Y + i))
        var e = sub(ld(f, X + i * d + c), ld(f, M + k * d + c))
        ssw = add(ssw, mul(e, e))
    var score = anova_f(ssb, ssw, K, n)
    var pv = canonical_nan()
    if K >= 2:
        if ssw > Float32(0):
            pv = f_sf(Float32(K - 1), Float32(n - K), score)
        elif ssb > Float32(0):
            pv = Float32(0)
    st(f, p(q, 7) + c, score)
    st(f, p(q, 8) + c, pv)


def f_regression_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, Y, CENTER, SCORES, PV, CORR, FORCE_FINITE]; t = feature.
    Pearson r of column t with Y (centred unless CENTER == 0), then F = r^2 /
    (1 - r^2) * dof, dof = n - 2 (n - 1 uncentred). At the edges, with
    FORCE_FINITE != 0: r = 0, F = 0, p = 1 for a constant column or target,
    F = float32 max, p = 0 for |r| = 1; with FORCE_FINITE == 0 the
    reference's raw values: r, F and p NaN, and F = +inf, p = 0."""
    var n = p(q, 1)
    var d = p(q, 2)
    var c = t
    var mx = Float32(0)
    var my = Float32(0)
    var X = p(q, 0)
    var Y = p(q, 3)
    var full = n - n % RUN
    if p(q, 4) != 0:
        var sx = Float32(0)
        var sy = Float32(0)
        for i0 in range(0, full, RUN):
            var bx = run_block[RUN](f, X + i0 * d + c, d)
            var by = run_block[RUN](f, Y + i0, 1)
            comptime for u in range(RUN):
                sx = acc_add(sx, ftz(bx[u]))
                sy = acc_add(sy, ftz(by[u]))
        for i in range(full, n):
            sx = acc_add(sx, ld(f, X + i * d + c))
            sy = acc_add(sy, ld(f, Y + i))
        mx = div(sx, Float32(n))
        my = div(sy, Float32(n))
    var sxy = Float32(0)
    var sxx = Float32(0)
    var syy = Float32(0)
    for i0 in range(0, full, RUN):
        var bx = run_block[RUN](f, X + i0 * d + c, d)
        var by = run_block[RUN](f, Y + i0, 1)
        comptime for u in range(RUN):
            pearson_take(ftz(bx[u]), ftz(by[u]), mx, my, sxy, sxx, syy)
    for i in range(full, n):
        pearson_take(ld(f, X + i * d + c), ld(f, Y + i), mx, my, sxy, sxx, syy)
    var dof = Float32(n - 2) if p(q, 4) != 0 else Float32(n - 1)
    var ff = p(q, 8) != 0
    var score = Float32(0) if ff else canonical_nan()
    var pv = Float32(1) if ff else canonical_nan()
    var r = Float32(0) if ff else canonical_nan()
    if sxx > Float32(0) and syy > Float32(0):
        r = pearson_r(sxy, sxx, syy)
        var r2 = mul(r, r)
        if r2 >= Float32(1):
            score = F32_MAX if ff else pos_inf()
            pv = Float32(0)
        else:
            score = mul(div(r2, sub(Float32(1), r2)), dof)
            pv = f_sf(Float32(1), dof, score)
    st(f, p(q, 5) + c, score)
    st(f, p(q, 6) + c, pv)
    if p(q, 7) >= 0:
        st(f, p(q, 7) + c, r)


@always_inline
def sqrtf_(x: Float32) -> Float32:
    from x_prep.prims import sqrtf
    return sqrtf(x)


def chi2_unit(t: Int, f: FP, q: IP):
    """q = [OBS, K, d, CNT, n, SCORES, PV]; t = feature. OBS = the class-by-
    feature sums (class_stats SUM); expected = class share * feature total;
    chi2 = sum_k (obs - exp)^2 / exp, p = Q((K - 1) / 2, chi2 / 2); an
    all-zero feature (every expected count 0) is NaN with p-value NaN, as the
    reference's 0 / 0."""
    var K = p(q, 1)
    var d = p(q, 2)
    var c = t
    var total = Float32(0)
    for k in range(K):
        total = add(total, ld(f, p(q, 0) + k * d + c))
    var chi = Float32(0)
    for k in range(K):
        var ex = mul(div(ld(f, p(q, 3) + k), Float32(p(q, 4))), total)
        if ex > Float32(0):
            chi = add(chi, chi2_cell(ld(f, p(q, 0) + k * d + c), ex))
    if not total > Float32(0):
        st(f, p(q, 5) + c, canonical_nan())
        st(f, p(q, 6) + c, canonical_nan())
        return
    st(f, p(q, 5) + c, chi)
    st(f, p(q, 6) + c, d_gammaincc_f32(mul(Float32(0.5), Float32(K - 1)), mul(Float32(0.5), chi)))
