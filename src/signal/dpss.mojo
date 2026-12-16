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

THE SOLVER (SciPy calls LAPACK's stebz + stein through linalg.eigh_tridiagonal(select='i'); written here, ONE
PRECISION: x_decomp/eigh_tridiag_cells.mojo is the float32 bisection of the decompositions and cannot give the
float64 concentration ratios that decide `low_bias` (ratios > 0.9) and the adaptive weights; a float64 solver in
the design family's words is the design family's precision. DOUBT recorded in the lane RESULT for the one-body audit):
  * EIGENVALUE (`dpss_eig_unit`, one unit per taper, independent): bisection on the Sturm count
      q_0 = d_0 - x;  q_i = (d_i - x) - e_i^2 / q_{i-1}  (|q| < pivmin -> -pivmin, LAPACK dlaebz's rule),
    count = the number of negative q (eigenvalues below x), started from the Gershgorin interval, halved until the
    interval is at most 2 eps max(|lo|, |hi|) + pivmin wide or the midpoint equals an end (at most DPSS_BISECT_MAX
    halvings). Every decision is a comparison of float64 words: the same on every column.
  * EIGENVECTOR (`dpss_vec_unit`, one unit per taper): inverse iteration. T - lambda I is factored ONCE by the
    tridiagonal LU with partial pivoting (LAPACK dgttrf, statement for statement; a pivot smaller than
    eps (|lambda| + max e) is replaced by that size with its sign, LAPACK dlagtf's perturbation), then
    DPSS_INVERSE_STEPS solves (dgtts2) from the fixed start b_t = 1 + t / M (a ramp, so the antisymmetric tapers have
    a component in it; a constant start is orthogonal to them), each followed by the l2 normalisation (the squares
    added ascending, one sqrt, one division per word). The eigenvalues of this matrix are simple and separated by
    O(M), so three steps reach the vector to the last bits.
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
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dadd, dsub, dmul, ddiv, dsqrt, dlt, dle, dgt, dge, deq, dneg, dabs,
    dfrom_int, dmax,
)
from core.d64_math import D64_PI, dsinpi, dcospi
from signal.design_words import DW, dcos_sin

#: scipy.signal.windows.dpss's `norm`
comptime DPSS_NORM_L2 = 2
comptime DPSS_NORM_APPROXIMATE = 0
comptime DPSS_NORM_SUBSAMPLE = 1

#: the halvings of one bisection at most (the interval of a float64 eigenvalue closes in about 60)
comptime DPSS_BISECT_MAX = 400
#: inverse-iteration solves per taper (module note)
comptime DPSS_INVERSE_STEPS = 3
#: the words of one taper's inverse-iteration workspace, per point: dd, du, dl, du2, pivot, vector
comptime DPSS_WS_PER_POINT = 6

comptime _EPS = UInt64(0x3CB0000000000000)  # 2^-52
comptime _SAFMIN = UInt64(0x0010000000000000)  # 2^-1022
comptime _THRESH_MIN = UInt64(0x3E7AD7F29ABCAF48)  # 1e-7
comptime _FOUR = UInt64(0x4010000000000000)  # 4.0


@always_inline
def dpss_extended(m: Int, sym: Bool) -> Int:
    """SciPy's `_extend`: the length the tapers are computed at (m + 1 for sym=False)."""
    return m if sym else m + 1


@always_inline
def dpss_ws_words(m_ext: Int, kmax: Int) -> Int:
    """The workspace of a design: per taper DPSS_WS_PER_POINT x m_ext words, then the lags (kmax x m_ext)."""
    return kmax * m_ext * (DPSS_WS_PER_POINT + 1)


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


def _pivmin(m_ext: Int) -> D64:
    """LAPACK's pivmin: safmin x max(1, max e_t^2). max e_t at t = M / 2."""
    var e = dpss_off(m_ext // 2, m_ext) if m_ext > 1 else D64_ZERO
    return dmul(_SAFMIN, dmax(D64_ONE, dmul(e, e)))


def dpss_sturm(x: D64, m_ext: Int, cosw: D64, pivmin: D64) -> Int:
    """The number of eigenvalues below x (module note: the Sturm count). Serial by nature: q_i reads q_{i-1}."""
    var count = 0
    var q = dsub(dpss_diag(0, m_ext, cosw), x)
    if dlt(dabs(q), pivmin):
        q = dneg(pivmin)
    if dlt(q, D64_ZERO):
        count += 1
    for i in range(1, m_ext):  # the recurrence over the points (serial by nature)
        var e = dpss_off(i, m_ext)
        q = dsub(dsub(dpss_diag(i, m_ext, cosw), x), ddiv(dmul(e, e), q))
        if dlt(dabs(q), pivmin):
            q = dneg(pivmin)
        if dlt(q, D64_ZERO):
            count += 1
    return count


def dpss_eig_unit(k: Int, m_ext: Int, cosw: D64) -> D64:
    """The eigenvalue of taper k: the (M - 1 - k)-th smallest, by bisection (module note)."""
    var j = m_ext - 1 - k
    var pivmin = _pivmin(m_ext)
    # Gershgorin: every eigenvalue lies in [min_t (d_t - |e_t| - |e_{t+1}|), max_t (d_t + |e_t| + |e_{t+1}|)]
    var lo = D64_ZERO
    var hi = D64_ZERO
    for t in range(m_ext):  # the rows' discs, ascending
        var r = D64_ZERO
        if t > 0:
            r = dadd(r, dpss_off(t, m_ext))
        if t + 1 < m_ext:
            r = dadd(r, dpss_off(t + 1, m_ext))
        var dt = dpss_diag(t, m_ext, cosw)
        var a = dsub(dt, r)
        var b = dadd(dt, r)
        if t == 0 or dlt(a, lo):
            lo = a
        if t == 0 or dgt(b, hi):
            hi = b
    # widen by one pivmin and one ulp-scale step so the ends are strict
    var pad = dadd(dmul(_EPS, dmax(dabs(lo), dabs(hi))), pivmin)
    lo = dsub(lo, pad)
    hi = dadd(hi, pad)
    for _ in range(DPSS_BISECT_MAX):  # the halvings (bounded; stops on the width test below)
        var width = dsub(hi, lo)
        var tol = dadd(dmul(dmul(D64_TWO, _EPS), dmax(dabs(lo), dabs(hi))), pivmin)
        if dle(width, tol):
            break
        var mid = dmul(dadd(lo, hi), D64_HALF)
        if deq(mid, lo) or deq(mid, hi):
            break
        if dpss_sturm(mid, m_ext, cosw, pivmin) > j:
            hi = mid
        else:
            lo = mid
    return dmul(dadd(lo, hi), D64_HALF)


def dpss_vec_unit(k: Int, m_ext: Int, cosw: D64, lam: D64, ws: DW, dst: DW):
    """Taper k into dst[k m_ext ..] (unit l2, SciPy's sign): inverse iteration at `lam` (module note). `ws` is this
    taper's DPSS_WS_PER_POINT x m_ext words."""
    var n = m_ext
    var row = dst + k * n
    if n == 1:
        row[0] = D64_ONE
        return
    var dd = ws
    var du = ws + n
    var dl = ws + 2 * n
    var du2 = ws + 3 * n
    var piv = ws + 4 * n
    var b = ws + 5 * n
    var emax = dpss_off(n // 2, n)
    var tiny = dmul(_EPS, dadd(dabs(lam), emax))
    for t in range(n):  # the matrix T - lam I (dgttrf's d, du, dl)
        dd[t] = dsub(dpss_diag(t, n, cosw), lam)
        du[t] = dpss_off(t + 1, n) if t + 1 < n else D64_ZERO
        dl[t] = du[t]
        du2[t] = D64_ZERO
        piv[t] = D64_ZERO
    # dgttrf: the LU with partial pivoting (serial by nature: row i + 1 reads row i's elimination)
    for i in range(n - 1):  # the elimination over the rows
        if dge(dabs(dd[i]), dabs(dl[i])):
            if not deq(dd[i], D64_ZERO):
                var fact = ddiv(dl[i], dd[i])
                dl[i] = fact
                dd[i + 1] = dsub(dd[i + 1], dmul(fact, du[i]))
        else:
            var fact = ddiv(dd[i], dl[i])
            dd[i] = dl[i]
            dl[i] = fact
            var temp = du[i]
            du[i] = dd[i + 1]
            dd[i + 1] = dsub(temp, dmul(fact, dd[i + 1]))
            if i + 2 < n:
                du2[i] = du[i + 1]
                du[i + 1] = dneg(dmul(fact, du[i + 1]))
            piv[i] = D64_ONE
    for i in range(n):  # dlagtf's perturbation of a pivot smaller than `tiny`
        if dlt(dabs(dd[i]), tiny):
            dd[i] = dneg(tiny) if dlt(dd[i], D64_ZERO) else tiny
    var inv_n = ddiv(D64_ONE, dfrom_int(n))
    for t in range(n):  # the start b_t = 1 + t / M
        b[t] = dadd(D64_ONE, dmul(dfrom_int(t), inv_n))
    for _ in range(DPSS_INVERSE_STEPS):  # the inverse-iteration steps (fixed count)
        # dgtts2, forward: L
        for i in range(n - 1):  # the rows, ascending (serial by nature)
            if deq(piv[i], D64_ZERO):
                b[i + 1] = dsub(b[i + 1], dmul(dl[i], b[i]))
            else:
                var temp = b[i]
                b[i] = b[i + 1]
                b[i + 1] = dsub(temp, dmul(dl[i], b[i]))
        # back: U (diagonal dd, super du, second super du2)
        b[n - 1] = ddiv(b[n - 1], dd[n - 1])
        b[n - 2] = ddiv(dsub(b[n - 2], dmul(du[n - 2], b[n - 1])), dd[n - 2])
        var i = n - 3
        while i >= 0:  # the rows, descending (serial by nature)
            b[i] = ddiv(dsub(dsub(b[i], dmul(du[i], b[i + 1])), dmul(du2[i], b[i + 2])), dd[i])
            i -= 1
        var ss = D64_ZERO
        for t in range(n):  # the squares, ascending
            ss = dadd(ss, dmul(b[t], b[t]))
        var nrm = dsqrt(ss)
        for t in range(n):  # the l2 normalisation
            b[t] = ddiv(b[t], nrm)
    # SciPy's sign convention (module note)
    var flip = False
    if k % 2 == 0:
        var s = D64_ZERO
        for t in range(n):  # the sum, ascending
            s = dadd(s, b[t])
        flip = dlt(s, D64_ZERO)
    else:
        var thresh = dmax(_THRESH_MIN, inv_n)
        for t in range(n):  # the first point above the threshold
            if dgt(dmul(b[t], b[t]), thresh):
                flip = dlt(b[t], D64_ZERO)
                break
    for t in range(n):  # the taper's words
        row[t] = dneg(b[t]) if flip else b[t]


@always_inline
def dpss_lag_unit(k: Int, lag: Int, m_ext: Int, tapers: DW) -> D64:
    """r_xx(lag) of taper k: sum_t w_t w_{t+lag}, t ascending."""
    var row = tapers + k * m_ext
    var acc = D64_ZERO
    for t in range(m_ext - lag):  # the products, ascending
        acc = dadd(acc, dmul(row[t], row[t + lag]))
    return acc


def dpss_ratio_unit(k: Int, m_ext: Int, nw: D64, lags: DW) -> D64:
    """The concentration ratio of taper k: sum_l r_xx(l) r(l), l ascending, r(0) = 2 W, r(l) = 4 W sinc(2 W l)
    (numpy's sinc: sin(pi x) / (pi x) at x = 2 W l)."""
    var w = dpss_w(nw, m_ext)
    var w2 = dmul(D64_TWO, w)
    var w4 = dmul(_FOUR, w)
    var row = lags + k * m_ext
    var acc = dmul(row[0], w2)
    for l in range(1, m_ext):  # the lags, ascending
        var x = dmul(w2, dfrom_int(l))
        var r = dmul(w4, ddiv(dsinpi(x), dmul(D64_PI, x)))
        acc = dadd(acc, dmul(row[l], r))
    return acc


def dpss_max_unit(tapers: DW, kmax: Int, m_ext: Int) -> D64:
    """The largest word of every taper (windows.max(): exact in any order)."""
    var best = tapers[0]
    for i in range(1, kmax * m_ext):  # every word
        if dgt(tapers[i], best):
            best = tapers[i]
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
        acc = dadd(acc, dmul(ddiv(tapers[t], gmax), c))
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
        s = dadd(s, terms[k])
    return ddiv(dfrom_int(m_ext), s)


@always_inline
def dpss_out_unit(e: Int, length: Int, m_ext: Int, tapers: DW, norm: Int, gmax: D64, corr: D64) -> D64:
    """Output word e = k length + t (t < length: sym=False drops the last point): the l2 taper (norm 2) or
    (w / max) x correction."""
    var k = e // length
    var t = e - k * length
    var v = tapers[k * m_ext + t]
    if norm == DPSS_NORM_L2:
        return v
    return dmul(ddiv(v, gmax), corr)
