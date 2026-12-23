# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RECURRENCES ON COMPLEX TRIANGULAR MATRICES (lane w746, 2026-12-23): what the matrix functions and the matrix
equations of scipy.linalg do between the complex Schur form (decomposition/schur_order_cells.mojo) and the products that
go back, float32, one matrix at a time, the same functions on the host's cores and on the GPU (run by
decomposition/tri_wave_run.mojo). Searched before adding: no body in src/ solved a triangular recurrence of two factors
(cholesky/trsm_cell.mojo solves one real factor against a right-hand side).

  TW_SQRT       R upper triangular with R R = T (Bjorck and Hammarling): R_ii the principal root of T_ii, R_ij = (T_ij -
                sum_{i<k<j} R_ik R_kj) / (R_ii + R_jj)
  TW_SIGN       S = sign(T) (Higham, Functions of Matrices, algorithm 5.5): S_ii in {-1, 0, 1}; equal signs give S_ij =
                - sum S_ik S_kj / (2 S_ii) (from S S = I), other pairs Parlett's formula; two zeros take S S S = S, whose
                products V = S S are kept beside S
  TW_PARLETT    F = f(T) from its diagonal by Parlett's formula, F T = T F: F_ij = (T_ij (F_ii - F_jj) + sum_{i<k<j}
                (F_ik T_kj - T_ik F_kj)) / (T_ii - T_jj), not divided when the difference is 0 (SciPy's _funm_loops)
  TW_LOG        (I + x_p X) Y_p = X for the TW_NODES nodes of a quadrature: log(I + X) = sum_p w_p Y_p is the diagonal
                Pade approximant of the logarithm (Higham, (11.18))
  TW_SYLVESTER  A Y + Y B = C, A and B upper triangular, Y over C

THE WAVES. An entry reads entries nearer the diagonal only (TW_SYLVESTER: below it and left of it), so all entries at
one distance d from the start are independent: a wave. The waves are one chain, each wave is as many units as it has
entries. Every sum is taken in one fixed order (k ascending), so the words do not depend on how a wave is split.

Matrices are row-major, real and imaginary parts apart (the form of the kits' products). No launch, no allocation and no
state in this file."""
from checks.numerics import identical_log
from astro.math import as_atan2
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_add, tf_sub, tf_mul, tf_fma, tf_div, tf_sqrt, tf_ldexp
from decomposition.eig_general_cells import CF, ge_hypot, _abs1, _ge_cdiv, _ge_mulsub, _ge_pivot

comptime TW_SQRT = 0
comptime TW_SIGN = 1
comptime TW_PARLETT = 2
comptime TW_LOG = 3
comptime TW_SYLVESTER = 4

#: The logarithm's quadrature: 8 Gauss-Legendre points on [0, 1], taken once ||X||_1 <= TW_LOG_THETA. The error of the
#: approximant at a real x = -0.7, its worst place, is 2 pi q^17 with q = (1 - sqrt 0.3) / (1 + sqrt 0.3) = 0.2922: 5e-9,
#: a tenth of float32's rounding.
comptime TW_NODES = 8
comptime TW_LOG_THETA = Float32(0.7)
#: Square roots before the approximant: ||T^(1/2^s) - I|| falls by half a root once the eigenvalues are near 1, and the
#: smallest float32 is e^-87: 24 roots bring any eigenvalue there; the rest is room for a matrix far from normal
comptime TW_LOG_ROOTS = 100


def tw_nodes() -> List[Float32]:
    """The points x_p, then the weights w_p, of Gauss-Legendre quadrature on [0, 1]: (1 -+ t) / 2 and w / 2 of the 8
    point rule on [-1, 1] (Abramowitz and Stegun, table 25.4). Once per call."""
    var words: List[Float32] = [
        0.019855071751231884, 0.10166676129318664, 0.2372337950418355, 0.4082826787521751,
        0.5917173212478249, 0.7627662049581645, 0.8983332387068134, 0.9801449282487681,
        0.050614268145188130, 0.11119051722668724, 0.15685332293894364, 0.18134189168918100,
        0.18134189168918100, 0.15685332293894364, 0.11119051722668724, 0.050614268145188130,
    ]
    return words^


@always_inline
def tw_waves[KIND: Int](m: Int, n: Int) -> Int:
    comptime if KIND == TW_SYLVESTER:
        return m + n - 1
    else:
        return n


@always_inline
def tw_units[KIND: Int](d: Int, m: Int, n: Int) -> Int:
    """The entries of wave d."""
    comptime if KIND == TW_SYLVESTER:
        return min(d, m - 1) - max(0, d - (n - 1)) + 1
    elif KIND == TW_LOG:
        return TW_NODES * (n - d)
    else:
        return n - d


@always_inline
def _cl(re: F32Ptr, im: F32Ptr, at: Int) -> CF:
    return CF(re.unsafe_load(at), im.unsafe_load(at))


@always_inline
def _cs(re: F32Ptr, im: F32Ptr, at: Int, z: CF):
    re.unsafe_store(at, z[0])
    im.unsafe_store(at, z[1])


@always_inline
def _cneg(z: CF) -> CF:
    return CF(-z[0], -z[1])


@always_inline
def _cadd(a: CF, b: CF) -> CF:
    return CF(tf_add(a[0], b[0]), tf_add(a[1], b[1]))


@always_inline
def _csub(a: CF, b: CF) -> CF:
    return CF(tf_sub(a[0], b[0]), tf_sub(a[1], b[1]))


@always_inline
def tw_csqrt(z: CF) -> CF:
    """The principal square root (real part >= 0; i sqrt|z| for a negative real z). An exact zero part stays zero."""
    var r = ge_hypot(z[0], z[1])
    if r == Float32(0.0):
        return CF(Float32(0.0), Float32(0.0))
    var half = Float32(0.5)
    if z[0] >= Float32(0.0):
        var a = tf_sqrt(tf_add(tf_mul(half, r), tf_mul(half, z[0])))
        return CF(a, tf_div(tf_mul(half, z[1]), a))
    var b = tf_sqrt(tf_sub(tf_mul(half, r), tf_mul(half, z[0])))
    var a = tf_div(tf_mul(half, abs(z[1])), b)
    return CF(a, -b if z[1] < Float32(0.0) else b)


@always_inline
def tw_clog(z: CF) -> CF:
    """The principal logarithm (imaginary part in (-pi, pi]; pi for a negative real z) of a z that is not 0."""
    return CF(identical_log(ge_hypot(z[0], z[1])), as_atan2(z[1], z[0]))


@always_inline
def _tw_parlett(ar: F32Ptr, ai: F32Ptr, cr: F32Ptr, ci: F32Ptr, n: Int, i: Int, j: Int) -> CF:
    """Parlett's formula at (i, j) for F in c and T in a."""
    var s = _ge_mulsub(CF(Float32(0.0), Float32(0.0)), _cl(ar, ai, i * n + j),
                       _csub(_cl(cr, ci, j * n + j), _cl(cr, ci, i * n + i)))
    for k in range(i + 1, j):
        s = _ge_mulsub(s, _cneg(_cl(cr, ci, i * n + k)), _cl(ar, ai, k * n + j))
        s = _ge_mulsub(s, _cl(ar, ai, i * n + k), _cl(cr, ci, k * n + j))
    var den = _csub(_cl(ar, ai, i * n + i), _cl(ar, ai, j * n + j))
    if _abs1(den) == Float32(0.0):
        return s
    return _ge_cdiv(s, den)


@always_inline
def tw_unit[KIND: Int](t: Int, d: Int, m: Int, n: Int, ar: F32Ptr, ai: F32Ptr, br: F32Ptr, bi: F32Ptr, cr: F32Ptr,
                       ci: F32Ptr, flag: I32Ptr, smin: Float32):
    """Entry t of wave d (module note). a: T (TW_LOG: X; TW_SYLVESTER: A, m x m); b: TW_SIGN's V, TW_LOG's points
    (br), TW_SYLVESTER's B (n x n), else unread; c: the answer (TW_LOG: TW_NODES matrices one after another; TW_SIGN and
    TW_PARLETT: its diagonal is given). smin: TW_SQRT, what counts as a zero numerator; TW_SYLVESTER, the smallest
    divisor. flag[i] = 1 where row i met a zero divisor: one entry of a row per wave, so no two units write one word."""
    comptime if KIND == TW_SYLVESTER:
        var p = max(0, d - (n - 1)) + t
        var i = m - 1 - p
        var j = d - p
        var s = _cl(cr, ci, i * n + j)
        for k in range(i + 1, m):
            s = _ge_mulsub(s, _cl(ar, ai, i * m + k), _cl(cr, ci, k * n + j))
        for k in range(j):
            s = _ge_mulsub(s, _cl(cr, ci, i * n + k), _cl(br, bi, k * n + j))
        var den = _cadd(_cl(ar, ai, i * m + i), _cl(br, bi, j * n + j))
        if _abs1(den) < smin:
            flag.unsafe_store(i, Int32(1))
        _cs(cr, ci, i * n + j, _ge_cdiv(s, _ge_pivot(den, smin)))
    elif KIND == TW_LOG:
        var units = n - d
        var p = t // units
        var i = t - p * units
        var j = i + d
        var x = br.unsafe_load(p)
        var at = p * n * n
        var s = _cl(ar, ai, i * n + j)
        for k in range(i + 1, j + 1):
            var l = _cl(ar, ai, i * n + k)
            s = _ge_mulsub(s, CF(tf_mul(x, l[0]), tf_mul(x, l[1])), _cl(cr, ci, at + k * n + j))
        var own = _cl(ar, ai, i * n + i)
        var den = CF(tf_fma(x, own[0], Float32(1.0)), tf_mul(x, own[1]))
        _cs(cr, ci, at + i * n + j, _ge_cdiv(s, den))
    elif KIND == TW_SQRT:
        var i = t
        var j = t + d
        if d == 0:
            _cs(cr, ci, i * n + i, tw_csqrt(_cl(ar, ai, i * n + i)))
            return
        var s = _cl(ar, ai, i * n + j)
        for k in range(i + 1, j):
            s = _ge_mulsub(s, _cl(cr, ci, i * n + k), _cl(cr, ci, k * n + j))
        var den = _cadd(_cl(cr, ci, i * n + i), _cl(cr, ci, j * n + j))
        if _abs1(den) == Float32(0.0):
            # two zero eigenvalues: 0 when the row and column allow it, else there is no square root
            if _abs1(s) > smin:
                flag.unsafe_store(i, Int32(1))
            _cs(cr, ci, i * n + j, CF(Float32(0.0), Float32(0.0)))
            return
        _cs(cr, ci, i * n + j, _ge_cdiv(s, den))
    elif KIND == TW_PARLETT:
        if d > 0:
            _cs(cr, ci, t * n + t + d, _tw_parlett(ar, ai, cr, ci, n, t, t + d))
    else:
        var i = t
        var j = t + d
        var at = i * n + j
        if d > 0:
            var si = cr.unsafe_load(i * n + i)
            var sj = cr.unsafe_load(j * n + j)
            if si != sj:
                _cs(cr, ci, at, _tw_parlett(ar, ai, cr, ci, n, i, j))
            elif si != Float32(0.0):
                var s = CF(Float32(0.0), Float32(0.0))
                for k in range(i + 1, j):
                    s = _ge_mulsub(s, _cl(cr, ci, i * n + k), _cl(cr, ci, k * n + j))
                var half = tf_mul(Float32(0.5), si)
                _cs(cr, ci, at, CF(tf_mul(half, s[0]), tf_mul(half, s[1])))
            else:
                var s = CF(Float32(0.0), Float32(0.0))
                for k in range(i + 1, j):
                    s = _ge_mulsub(s, _cneg(_cl(cr, ci, i * n + k)), _cl(br, bi, k * n + j))
                _cs(cr, ci, at, s)
        var v = CF(Float32(0.0), Float32(0.0))
        for k in range(i, j + 1):
            v = _ge_mulsub(v, _cneg(_cl(cr, ci, i * n + k)), _cl(cr, ci, k * n + j))
        _cs(br, bi, at, v)


@always_inline
def tw_spread_unit(j: Int, n: Int, tr: F32Ptr, ti: F32Ptr, gaps: F32Ptr, sums: F32Ptr):
    """Column j of T: the smallest distance of T_jj from an eigenvalue before it (column 0: |T_00|, where SciPy's
    recurrence starts), and the sum of the moduli above the diagonal."""
    var own = _cl(tr, ti, j * n + j)
    var gap = ge_hypot(own[0], own[1])
    var s = Float32(0.0)
    for i in range(j):
        var z = _cl(tr, ti, i * n + j)
        s = tf_add(s, ge_hypot(z[0], z[1]))
        var d = _csub(own, _cl(tr, ti, i * n + i))
        var size = ge_hypot(d[0], d[1])
        gap = size if i == 0 else min(gap, size)
    gaps.unsafe_store(j, gap)
    sums.unsafe_store(j, s)


# ---------------------------------------------------------------- the logarithm's other steps


@always_inline
def tl_start_unit(i: Int, n: Int, tr: F32Ptr, ti: F32Ptr, xr: F32Ptr, xi: F32Ptr, lr: F32Ptr, li: F32Ptr):
    """Eigenvalue i: x = t - 1 (taken through the roots without cancellation by `tl_root_unit`) and log t."""
    var z = _cl(tr, ti, i * n + i)
    _cs(xr, xi, i, CF(tf_sub(z[0], Float32(1.0)), z[1]))
    _cs(lr, li, i, tw_clog(z))


@always_inline
def tl_norm_unit(j: Int, n: Int, rr: F32Ptr, ri: F32Ptr, xr: F32Ptr, xi: F32Ptr) -> Float32:
    """Column j's absolute sum of R - I, each modulus taken as |re| + |im| (never below it)."""
    var s = _abs1(_cl(xr, xi, j))
    for i in range(j):
        s = tf_add(s, _abs1(_cl(rr, ri, i * n + j)))
    return s


@always_inline
def tl_root_unit(i: Int, n: Int, rr: F32Ptr, ri: F32Ptr, xr: F32Ptr, xi: F32Ptr):
    """sqrt(a) - 1 = (a - 1) / (sqrt(a) + 1), R the new root."""
    var z = _cl(rr, ri, i * n + i)
    _cs(xr, xi, i, _ge_cdiv(_cl(xr, xi, i), CF(tf_add(z[0], Float32(1.0)), z[1])))


@always_inline
def tl_place_unit(i: Int, n: Int, rr: F32Ptr, ri: F32Ptr, xr: F32Ptr, xi: F32Ptr):
    """R's diagonal becomes R - I's."""
    _cs(rr, ri, i * n + i, _cl(xr, xi, i))


@always_inline
def tl_fold_unit(t: Int, n: Int, roots: Int, w: F32Ptr, yr: F32Ptr, yi: F32Ptr, lr: F32Ptr, li: F32Ptr, cr: F32Ptr,
                 ci: F32Ptr):
    """Word t of the logarithm: 2^roots sum_p w_p Y_p above the diagonal (p ascending), log t_ii on it."""
    var i = t // n
    var j = t - i * n
    if j < i:
        _cs(cr, ci, t, CF(Float32(0.0), Float32(0.0)))
        return
    if j == i:
        _cs(cr, ci, t, _cl(lr, li, i))
        return
    var re = Float32(0.0)
    var im = Float32(0.0)
    for p in range(TW_NODES):
        re = tf_fma(w.unsafe_load(p), yr.unsafe_load(p * n * n + t), re)
        im = tf_fma(w.unsafe_load(p), yi.unsafe_load(p * n * n + t), im)
    _cs(cr, ci, t, CF(tf_ldexp(re, roots), tf_ldexp(im, roots)))
