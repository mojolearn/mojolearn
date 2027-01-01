# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISCRETE PROLATE SPHEROIDAL (SLEPIAN) SEQUENCES over float64 words, one body for the host cores and every GPU
kernel (lane new-signal, 2026-12-06): scipy.signal.windows.dpss(M, NW, Kmax=None, sym=True, norm=None,
return_ratios=False), statement for statement where SciPy states it, and the multitaper estimators' tapers
(signal/multitaper.mojo). Every value is a float64 WORD (core/d64_words.mojo: the native double on the host, soft
binary64 in an Apple kernel; the same IEEE word for add, sub, mul, div, sqrt), so the host column and every device
column make the same words.

THE PROBLEM (SciPy's, after Percival and Walden 1993, p. 379). With M points (M + 1 for sym=False: SciPy's `_extend`,
the last point dropped at the end) and W = NW / M, the Slepian sequences are the eigenvectors of the symmetric
tridiagonal matrix
    d_t     = ((M - 1 - 2 t) / 2)^2 cos(2 pi W),   t = 0 .. M - 1   (`dpss_diag`)
    e_t     = t (M - t) / 2,                       t = 1 .. M - 1   (the off-diagonal between t - 1 and t)
taken for its Kmax LARGEST eigenvalues, the k-th taper (k = 0 the most concentrated) the eigenvector of the
(M - 1 - k)-th smallest eigenvalue.

THE SOLVER (SciPy calls LAPACK's stebz + stein through linalg.eigh_tridiagonal(select='i')): the library's float64
tridiagonal eigensolver, core/tridiag64.mojo, the one body linalg.eigh_tridiagonal / eigvalsh_tridiagonal run on
float64 input (lane w530-t8, 2026-12-20: these were this file's own `dpss_sturm`, `dpss_eig_unit` and
`dpss_vec_unit`, moved there statement for statement and read from arrays, so the tapers keep their words). FLOAT64:
the float32 bisection of the decompositions (x_decomp/eigh_tridiag_cells.mojo, the float32 body of the same
operation) cannot give the float64 concentration ratios that decide `low_bias` (ratios > 0.9) and the adaptive
weights. The design's T is written once into two arrays (`dpss_de_unit`, one unit per point), then:
  * EIGENVALUE (`dpss_eig_unit`, one unit per taper, independent): core/tridiag64.mojo `t64_eig_unit`, bisection on
    the Sturm count from the Gershgorin interval (that module's note), index M - 1 - k.
  * EIGENVECTOR (`dpss_vec_unit`, one unit per taper): core/tridiag64.mojo `t64_inverse_iteration` from the ramp
    b_t = 1 + t / M (dgttrf once, three dgtts2 solves, each followed by the l2 normalisation). The eigenvalues of this
    matrix are simple and separated by O(M), so each taper is its own vector (no cluster) and three steps reach it to
    the last bits.
  * SIGNS (SciPy's convention, Percival and Walden p. 379): an even taper (k = 0, 2, ...) with a negative sum (added
    ascending) is negated; an odd taper is negated when its first point with w_t^2 > max(1e-7, 1 / M) is negative.
  * RATIOS (`return_ratios`, the concentration of each taper in [-W, W], SciPy's autocorrelation form, Percival and
    Walden p. 390): r_xx(l) = sum_t w_t w_{t+l} (t ascending; SciPy takes it by FFT: the same sum, its own rounding),
    ratio = sum_l r_xx(l) r(l) (l ascending) with r(0) = 2 W, r(l) = 4 W sinc(2 W l). Computed on the l2-normalised
    tapers of the extended length, before any norm, as SciPy.
  * NORM (`norm`): 2 keeps the unit l2 tapers; 'approximate' and 'subsample' divide every taper by the largest value
    of all of them (a max: exact in any order) and, for an even (extended) M, multiply by M^2 / (M^2 + NW)
    ('approximate') or M / sum_k Re(...) ('subsample': SciPy's rfft of taper 0 with its shift, written as the real
    sum sum_t w_t cos(pi k (M - 1 - 2 t) / M), k = 0 .. M/2, the k >= 1 terms doubled; the angle through the FFT
    family's twiddle rule `dcos_sin`, so no reduction error).
  * sym=False drops the last point of every taper (`_truncate`).
Nothing here allocates, launches or reads Python; each unit writes only its own words.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dadd, dmul, ddiv, dlt, dgt, dneg, dfrom_int, dmax,
)
from core.d64_math import D64_PI, dsinpi, dcospi
from core.tridiag64 import T64_WS_PER_POINT, t64_eig_unit, t64_inverse_iteration
from signal.design_words import DW, dcos_sin

#: scipy.signal.windows.dpss's `norm`
comptime DPSS_NORM_L2 = 2
comptime DPSS_NORM_APPROXIMATE = 0
comptime DPSS_NORM_SUBSAMPLE = 1

#: the words of one taper's inverse-iteration workspace, per point (core/tridiag64.mojo: dd, du, dl, du2, pivot,
#: vector)
comptime DPSS_WS_PER_POINT = T64_WS_PER_POINT

comptime _THRESH_MIN = UInt64(0x3E7AD7F29ABCAF48)  # 1e-7
comptime _FOUR = UInt64(0x4010000000000000)  # 4.0


@always_inline
def dpss_extended(m: Int, sym: Bool) -> Int:
    """SciPy's `_extend`: the length the tapers are computed at (m + 1 for sym=False)."""
    var extended = m if sym else m + 1
    return extended


@always_inline
def dpss_w(nw: D64, m_ext: Int) -> D64:
    """W = NW / M (M the extended length)."""
    return ddiv(nw, dfrom_int(m_ext))


@always_inline
def dpss_diag(t: Int, m_ext: Int, cosw: D64) -> D64:
    """d_t = ((M - 1 - 2 t) / 2)^2 cos(2 pi W): the half-integer exact, its square, then the product."""
    var h = dmul(dfrom_int(m_ext - 1 - 2 * t), D64_HALF)
    return dmul(dmul(h, h), cosw)


@always_inline
def dpss_off(t: Int, m_ext: Int) -> D64:
    """e_t = t (M - t) / 2 (an integer product, exact below 2^53; the halving exact)."""
    return dmul(dfrom_int(t * (m_ext - t)), D64_HALF)


@always_inline
def dpss_cosw(nw: D64, m_ext: Int) -> D64:
    """cos(2 pi W) through cos(pi x) at x = 2 W (core/d64_math.mojo `dcospi`: exact reduction)."""
    return dcospi(dmul(D64_TWO, dpss_w(nw, m_ext)))


def dpss_de_unit(t: Int, m_ext: Int, cosw: D64, d: DW, e: DW):
    """Point t of the design's T as arrays (core/tridiag64.mojo's form): d[t] = d_t, e[t] = T[t, t + 1] = e_{t+1} (0
    at the last point)."""
    d[unsafe_offset=t] = dpss_diag(t, m_ext, cosw)
    e[unsafe_offset=t] = dpss_off(t + 1, m_ext) if t + 1 < m_ext else D64_ZERO


@always_inline
def dpss_eig_unit(k: Int, m_ext: Int, d: DW, e: DW) -> D64:
    """The eigenvalue of taper k: the (M - 1 - k)-th smallest, by core/tridiag64.mojo's bisection (module note)."""
    return t64_eig_unit(d, e, m_ext, m_ext - 1 - k)


def dpss_vec_unit(k: Int, m_ext: Int, d: DW, e: DW, lam: D64, ws: DW, dst: DW):
    """Taper k into dst[k m_ext ..] (unit l2, SciPy's sign): core/tridiag64.mojo's inverse iteration at `lam` (module
    note; the taper alone, no cluster), then SciPy's sign. `ws` is this taper's DPSS_WS_PER_POINT x m_ext words."""
    var n = m_ext
    var row = dst.unsafe_offset(k * n)
    t64_inverse_iteration(d, e, n, lam, ws, row, 1, 0)
    if n == 1:
        return
    # SciPy's sign convention (module note)
    var flip = False
    if k % 2 == 0:
        var s = D64_ZERO
        for t in range(n):  # the sum, ascending
            s = dadd(s, row[unsafe_offset=t])
        flip = dlt(s, D64_ZERO)
    else:
        var inv_n = ddiv(D64_ONE, dfrom_int(n))
        var thresh = dmax(_THRESH_MIN, inv_n)
        for t in range(n):  # the first point above the threshold
            if dgt(dmul(row[unsafe_offset=t], row[unsafe_offset=t]), thresh):
                flip = dlt(row[unsafe_offset=t], D64_ZERO)
                break
    if flip:
        for t in range(n):  # the taper's words
            row[unsafe_offset=t] = dneg(row[unsafe_offset=t])


@always_inline
def dpss_lag_unit(k: Int, lag: Int, m_ext: Int, tapers: DW) -> D64:
    """r_xx(lag) of taper k: sum_t w_t w_{t+lag}, t ascending."""
    var row = tapers.unsafe_offset(k * m_ext)
    var acc = D64_ZERO
    for t in range(m_ext - lag):  # the products, ascending
        acc = dadd(acc, dmul(row[unsafe_offset=t], row[unsafe_offset=t + lag]))
    return acc


def dpss_ratio_unit(k: Int, m_ext: Int, nw: D64, lags: DW) -> D64:
    """The concentration ratio of taper k: sum_l r_xx(l) r(l), l ascending, r(0) = 2 W, r(l) = 4 W sinc(2 W l)
    (numpy's sinc: sin(pi x) / (pi x) at x = 2 W l)."""
    var w = dpss_w(nw, m_ext)
    var w2 = dmul(D64_TWO, w)
    var w4 = dmul(_FOUR, w)
    var row = lags.unsafe_offset(k * m_ext)
    var acc = dmul(row[unsafe_offset=0], w2)
    for l in range(1, m_ext):  # the lags, ascending
        var x = dmul(w2, dfrom_int(l))
        var r = dmul(w4, ddiv(dsinpi(x), dmul(D64_PI, x)))
        acc = dadd(acc, dmul(row[unsafe_offset=l], r))
    return acc


def dpss_max_unit(tapers: DW, kmax: Int, m_ext: Int) -> D64:
    """The largest word of every taper (windows.max(): exact in any order)."""
    var best = tapers[unsafe_offset=0]
    for i in range(1, kmax * m_ext):  # every word
        if dgt(tapers[unsafe_offset=i], best):
            best = tapers[unsafe_offset=i]
    return best


@always_inline
def dpss_subsample_term(k: Int, m_ext: Int, tapers: DW, gmax: D64) -> D64:
    """Term k of the 'subsample' correction's sum (module note): sum_t (w_t / max) cos(pi k (M - 1 - 2 t) / M),
    doubled for k >= 1; the angle 2 pi a / (2 M) with a = k (M - 1 - 2 t) mod 2 M."""
    var period = 2 * m_ext
    var acc = D64_ZERO
    for t in range(m_ext):  # the points of taper 0, ascending
        var a = (k * (m_ext - 1 - 2 * t)) % period
        if a < 0:
            a += period
        var c = dcos_sin(a, period).re
        acc = dadd(acc, dmul(ddiv(tapers[unsafe_offset=t], gmax), c))
    return dmul(D64_TWO, acc) if k >= 1 else acc


def dpss_correction(norm: Int, m_ext: Int, nw: D64, terms: DW) -> D64:
    """The norm's factor: 1 for an odd M; 'approximate' M^2 / (M^2 + NW); 'subsample' M / (the terms' sum,
    k ascending: k = 0 .. M / 2 in `terms`)."""
    if m_ext % 2 == 1:
        return D64_ONE
    var mm = dfrom_int(m_ext * m_ext)
    if norm == DPSS_NORM_APPROXIMATE:
        return ddiv(mm, dadd(mm, nw))
    var s = D64_ZERO
    for k in range(m_ext // 2 + 1):  # the terms, ascending
        s = dadd(s, terms[unsafe_offset=k])
    return ddiv(dfrom_int(m_ext), s)


@always_inline
def dpss_out_unit(e: Int, length: Int, m_ext: Int, tapers: DW, norm: Int, gmax: D64, corr: D64) -> D64:
    """Output word e = k length + t (t < length: sym=False drops the last point): the l2 taper (norm 2) or
    (w / max) x correction."""
    var k = e // length
    var t = e - k * length
    var v = tapers[unsafe_offset=k * m_ext + t]
    if norm == DPSS_NORM_L2:
        return v
    return dmul(ddiv(v, gmax), corr)
