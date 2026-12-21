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


def f_classif_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, Y, K, CNT, MEAN, SCORES, PV]; t = feature. One-way ANOVA
    F over the class codes Y (CNT, MEAN from the class_stats unit)."""
    var n = p(q, 1)
    var d = p(q, 2)
    var K = p(q, 4)
    var c = t
    var tot = Float32(0)
    for k in range(K):
        tot = add(tot, mul(ld(f, p(q, 5) + k), ld(f, p(q, 6) + k * d + c)))
    var gm = div(tot, Float32(n))
    var ssb = Float32(0)
    for k in range(K):
        var e = sub(ld(f, p(q, 6) + k * d + c), gm)
        ssb = add(ssb, mul(ld(f, p(q, 5) + k), mul(e, e)))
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
    var dfb = Float32(K - 1)
    var dfw = Float32(n - K)
    var score = canonical_nan()
    var pv = canonical_nan()
    if K < 2:
        pass
    elif ssw > Float32(0):
        score = div(div(ssb, dfb), div(ssw, dfw))
        pv = f_sf(dfb, dfw, score)
    elif ssb > Float32(0):
        score = pos_inf()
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
            var ex = sub(ftz(bx[u]), mx)
            var ey = sub(ftz(by[u]), my)
            sxy = acc_add(sxy, mul(ex, ey))
            sxx = acc_add(sxx, mul(ex, ex))
            syy = acc_add(syy, mul(ey, ey))
    for i in range(full, n):
        var ex = sub(ld(f, X + i * d + c), mx)
        var ey = sub(ld(f, Y + i), my)
        sxy = acc_add(sxy, mul(ex, ey))
        sxx = acc_add(sxx, mul(ex, ex))
        syy = acc_add(syy, mul(ey, ey))
    var dof = Float32(n - 2) if p(q, 4) != 0 else Float32(n - 1)
    var ff = p(q, 8) != 0
    var score = Float32(0) if ff else canonical_nan()
    var pv = Float32(1) if ff else canonical_nan()
    var r = Float32(0) if ff else canonical_nan()
    if sxx > Float32(0) and syy > Float32(0):
        r = div(sxy, mul(sqrtf_(sxx), sqrtf_(syy)))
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
            var e = sub(ld(f, p(q, 0) + k * d + c), ex)
            chi = add(chi, div(mul(e, e), ex))
    if not total > Float32(0):
        st(f, p(q, 5) + c, canonical_nan())
        st(f, p(q, 6) + c, canonical_nan())
        return
    st(f, p(q, 5) + c, chi)
    st(f, p(q, 6) + c, d_gammaincc_f32(mul(Float32(0.5), Float32(K - 1)), mul(Float32(0.5), chi)))
