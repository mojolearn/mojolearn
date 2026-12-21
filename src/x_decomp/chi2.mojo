# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The chi-squared CDF and quantile of MinCovDet, and LDA's host bound terms, in Mojo (lane py-runtime-b,
2026-10-05): `_expansion_decomp._chi2_cdf` and `_chi2_quantile`, parameter math only (dof and a probability, no
data).

ONE BODY (lane w530-t2, 2026-12-20; task T2 of the expose list). The CDF and the quantile are the tree's one tail
body, core/tails_d64.mojo (`d_chdtr`, `d_chdtri`, `d_gammaincinv`: the public `special.chdtr` / `chdtri`, every
statistics test): this file's own series, continued fraction and 80 bisections, with a float32 prefactor through the
cells, are deleted, and so is x_decomp/chi2_dev.mojo, which ran the same prefactor through 1 x 1 device launches
(three per bisection step, each read home). Both columns now evaluate these scalars once per fit on the host, in
binary64 words: no data, no loop over rows, the same words on every column. The quantile is rounded once to float32,
as before; the consistency factor takes sklearn's chi2.ppf(alpha, p) as the lower inverse directly (no 1 - alpha
formed). BITS CHANGE (every column together): MinCovDet's consistency factor and threshold move by the old
prefactor's float32 rounding.
"""
from core.d64_words import dw, dv
from core.tails_d64 import d_chdtr, d_chdtri, d_gammaincinv
from x_decomp.cells import F32Ptr, ew_cell

comptime _OP_ADD = 0
comptime _OP_SUB = 1
comptime _OP_MUL = 2
comptime _OP_MAX = 30
comptime _OP_EXP = 9
comptime _OP_LOGS = 10


def chi2_cdf(dof: Float64, m: Float64) -> Float64:
    """P(chi2_dof <= m): core/tails_d64.mojo `d_chdtr` (0 for m <= 0)."""
    if m <= 0.0:
        return 0.0
    return dv(d_chdtr(dw(dof), dw(m)))


def chi2_quantile(dof: Float64, upper: Float64) -> Float64:
    """The point m with P(chi2_dof > m) = upper (core/tails_d64.mojo `d_chdtri`), rounded once to float32."""
    return Float64(Float32(dv(d_chdtri(dw(dof), dw(upper)))))


def consistency_factor(p: Float64, alpha: Float64) raises -> Float64:
    """sklearn `_robust_covariance.py::_consistency_factor` (Pison 2002):
    alpha / chi2.cdf(chi2.ppf(alpha, p), p + 2), rounded once to float32; chi2.ppf(alpha, p) = 2 P^-1(p / 2, alpha)."""
    var q = 2.0 * dv(d_gammaincinv(dw(0.5 * p), dw(alpha)))
    var c = chi2_cdf(p + 2.0, q)
    if not (c > 0.0):
        raise Error("x_decomp: chi2 consistency factor: the cdf is 0")
    return Float64(Float32(alpha / c))


def lda_bound_host(px: F32Ptr, pd: F32Ptr, pc: F32Ptr, po: F32Ptr, n: Int, kk: Int, vv: Int, floor: Float32):
    """The bound's term matrix x * (lse_t + max) per (i, w) (see below)."""
    var z = Float32(0)
    for c in range(n * vv):  # host column only (registered in the host binding)
        var i = c // vv
        var w = c - i * vv
        var mx = Float32(0)
        for t in range(kk):
            var term = ew_cell(_OP_ADD, ew_cell(_OP_ADD, z, pd.unsafe_load(i * kk + t), z, z), pc.unsafe_load(t * vv + w), z, z)
            mx = term if t == 0 else ew_cell(_OP_MAX, mx, term, z, z)
        var acc = Float32(0)
        for t in range(kk):
            var term = ew_cell(_OP_ADD, ew_cell(_OP_ADD, z, pd.unsafe_load(i * kk + t), z, z), pc.unsafe_load(t * vv + w), z, z)
            acc = ew_cell(_OP_ADD, acc, ew_cell(_OP_EXP, ew_cell(_OP_SUB, term, mx, z, z), z, z, z), z, z)
        var lse = ew_cell(_OP_ADD, ew_cell(_OP_LOGS, acc, z, z, floor), mx, z, z)
        po.unsafe_store(c, ew_cell(_OP_MUL, px.unsafe_load(c), lse, z, z))


def consistency_factor_run(p: Float64, num: Float64, dn: Float64) raises -> Float64:
    """`consistency_factor_py`'s typed body: the den check, then
    `consistency_factor(p, num / den)`."""
    if not (dn > 0.0):
        raise Error("x_decomp: chi2 consistency factor: den must be > 0")
    return consistency_factor(p, num / dn)


def lda_bound_host_run(
    px: F32Ptr, pd: F32Ptr, pc: F32Ptr, po: F32Ptr, n: Int, kk: Int, vv: Int, f: Float64
) raises -> Int:
    """`lda_bound_host_py`'s typed body: the shape check, the term matrix,
    the term count n * v."""
    if n < 0 or kk < 1 or vv < 0 or n * vv > 2147483647:
        raise Error("x_decomp: lda_bound shape out of range")
    var floor = Float32(f)
    lda_bound_host(px, pd, pc, po, n, kk, vv, floor)
    return n * vv
