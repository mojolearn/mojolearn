# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE DISTRIBUTIONS OF MATRICES (lane w765b, 2026-12-23): scipy.stats `matrix_normal`, `wishart`, `invwishart`,
`ortho_group`, `special_ortho_group`, `unitary_group` and `random_correlation`, in the prep lane's program model
(x_prep/common.mojo). x_prep/stats_matrices_entry.mojo stages them. Their op words are further rows of the summary statistics'
kind of the stage table (x_prep/stats_summary.mojo, x_prep/stage_split.mojo): no kind is added.

ONE BODY EACH (what these units stand on, and never copy): the factor of a covariance, the normal draws and the uniform
(x_prep/stats_vectors.mojo), log Gamma and digamma (core/special_d64.mojo), the inverse incomplete gamma (core/tails_d64.mojo).

THE DRAWS. A Wishart matrix is C A (C A)', C the scale's factor and A Bartlett's triangle: normal draws below a diagonal of
chi draws; an inverse one is C A^-1 (C A^-1)' with the diagonal's degrees of freedom the other way round. A matrix of an
orthogonal or unitary group is the factor Q of a matrix of normal draws whose R has a positive diagonal, by Gram and
Schmidt's sweep made twice (once leaves the rounding error of the columns' closeness, twice does not); its determinant's
sign, which special_ortho_group's first row is multiplied by, is that of an elimination with the largest pivot of each
column. A matrix with given eigenvalues is turned to a unit diagonal by Davies and Higham's rotations.

Every product is pinned (`dmul`), or fused by name in the step of a factor or a substitution (cholesky/trsm_cell.mojo); a NaN
answer is the one quiet NaN word. No state, no allocation, no launch.
"""
from x_prep.common import FP, IP, p, st
from x_prep.stats_measures import _get_d, _put_d
from x_prep.stats_vectors import sh_uniform
from core.prep_stage_words import SZ_BASE
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog, dlt, dgt, deq, dneg, dabs,
    dfrom_int, disnan, dmax, dw,
)
from cholesky.trsm_cell import trsm_term_d64
from core.special_d64 import sd_digamma, sd_gammaln, sd_ndtri
from core.tails_d64 import d_gammaincinv

comptime SZ_LOWER = SZ_BASE + 0
comptime SZ_NORMAL_LOG = SZ_BASE + 1
comptime SZ_CONST = SZ_BASE + 2
comptime SZ_WISHART_LOG = SZ_BASE + 3
comptime SZ_PRODUCT = SZ_BASE + 4
comptime SZ_BARTLETT = SZ_BASE + 5
comptime SZ_RIGHT_SOLVE = SZ_BASE + 6
comptime SZ_MOMENT = SZ_BASE + 7
comptime SZ_NORMALIZE = SZ_BASE + 8
comptime SZ_PROJECT = SZ_BASE + 9
comptime SZ_PIVOT = SZ_BASE + 10
comptime SZ_ELIMINATE = SZ_BASE + 11
comptime SZ_GROUP = SZ_BASE + 12
comptime SZ_SCALE = SZ_BASE + 13
comptime SZ_CORRELATION = SZ_BASE + 14
comptime SZ_NORMAL_ENTROPY = SZ_BASE + 15
comptime SZ_STUDENT_LOG = SZ_BASE + 16
comptime SZ_STUDENT_CONST = SZ_BASE + 17
#: the density of a larger matrix in stages of its own (audit w1092b)
comptime SZ_ACROSS = SZ_BASE + 18
comptime SZ_POINT = SZ_BASE + 19
comptime SZ_LOG_SUM = SZ_BASE + 20
comptime SZ_N = 21

#: THE MOMENTS of SZ_MOMENT: of the Wishart matrix, then of the inverse one
comptime SZM_MEAN = 0
comptime SZM_MODE = 1
comptime SZM_VAR = 2
comptime SZM_INVERSE = 3

comptime _LOG_2PI = dw(1.8378770664093454)
comptime _LOG_PI = dw(1.1447298858494002)
comptime _LOG_2 = dw(0.6931471805599453)


def sz_lower_unit(t: Int, f: FP, q: IP):
    """q = [L, n]; t = i n + j. The upper triangle of a factor made 0 (`_factored` leaves the matrix there)."""
    var n = p(q, 1)
    if t % n > t // n:
        _put_d(f, p(q, 0) + 2 * t, D64_ZERO)


# ---------------------------------------------------------------- matrix_normal


@always_inline
def _whitened(t: Int, f: FP, q: IP, z: Int) -> D64:
    """ROWS^-1 (X - M) COLUMNS^-T of point t (q's first six words are sz_normal_log_unit's), by substitution, in the m n words at z; the
    sum of its squares."""
    var m = p(q, 2)
    var n = p(q, 3)
    for i in range(m):  # the rows
        for j in range(n):  # the columns
            var at = i * n + j
            var r = dsub(_get_d(f, p(q, 0) + 2 * (t * m * n + at)), _get_d(f, p(q, 1) + 2 * at))
            for u in range(i):  # the rows before
                r = trsm_term_d64(_get_d(f, p(q, 4) + 2 * (i * m + u)), _get_d(f, z + 2 * (u * n + j)), r)
            _put_d(f, z + 2 * at, ddiv(r, _get_d(f, p(q, 4) + 2 * (i * m + i))))
    var s = D64_ZERO
    for i in range(m):  # the rows
        for j in range(n):  # the columns
            var r = _get_d(f, z + 2 * (i * n + j))
            for u in range(j):  # the columns before
                r = trsm_term_d64(_get_d(f, p(q, 5) + 2 * (j * n + u)), _get_d(f, z + 2 * (i * n + u)), r)
            r = ddiv(r, _get_d(f, p(q, 5) + 2 * (j * n + j)))
            _put_d(f, z + 2 * (i * n + j), r)
            s = dadd(s, dmul(r, r))
    return s


def sz_student_log_unit(t: Int, f: FP, q: IP):
    """q = [X, MEAN, m, n, ROWS, COLUMNS, CONST, DF, ROOM, LOG, OUT]; t = point. The log density (or, LOG 0, the density) of the matrix t
    law: CONST less (df + m + n - 1) / 2 times the log determinant of I + Z' Z or I + Z Z', the smaller one, Z the whitened
    matrix. ROOM: m n + min(m, n)^2 words a point."""
    var m = p(q, 2)
    var n = p(q, 3)
    var k = min(m, n)
    var z = p(q, 8) + 2 * t * (m * n + k * k)
    _ = _whitened(t, f, q, z)
    var g = z + 2 * m * n
    var along = 1 if m <= n else n  # (the step between the elements of a row of Z, or of a column)
    var across = n if m <= n else 1
    var logdet = D64_ZERO
    for j in range(k):  # the columns of the factor
        for i in range(j, k):  # the rows from the diagonal down
            var r = D64_ONE if i == j else D64_ZERO
            for u in range(max(m, n)):  # the inner dimension
                r = dadd(r, dmul(_get_d(f, z + 2 * (i * across + u * along)), _get_d(f, z + 2 * (j * across + u * along))))
            for u in range(j):  # the columns before
                r = trsm_term_d64(_get_d(f, g + 2 * (i * k + u)), _get_d(f, g + 2 * (j * k + u)), r)
            if i == j:
                r = dsqrt(r)
                logdet = dadd(logdet, dlog(r))
            else:
                r = ddiv(r, _get_d(f, g + 2 * (j * k + j)))
            _put_d(f, g + 2 * (i * k + j), r)
    # (logdet is half the log determinant)
    var s = dsub(_get_d(f, p(q, 6)), dmul(dadd(_get_d(f, p(q, 7)), dfrom_int(m + n - 1)), logdet))
    _put_d(f, p(q, 10) + 2 * t, s if p(q, 9) != 0 else dexp(s))


def sz_student_const_unit(t: Int, f: FP, q: IP):
    """q = [m, n, DF, DET_ROWS, DET_COLUMNS, OUT]; t = 0. The part of the matrix t law's log density the point does not enter: the
    multivariate log Gamma of dimension n at (df + m + n - 1) / 2 less that at (df + n - 1) / 2, log pi m n / 2 and the spreads'."""
    var m = p(q, 0)
    var n = p(q, 1)
    var df = _get_d(f, p(q, 2))
    var r = D64_ZERO
    for i in range(n):  # the columns
        r = dadd(r, sd_gammaln(dmul(D64_HALF, dadd(df, dfrom_int(m + n - 1 - i)))))
        r = dsub(r, sd_gammaln(dmul(D64_HALF, dadd(df, dfrom_int(n - 1 - i)))))
    var rest = dadd(dmul(dfrom_int(m * n), _LOG_PI), dmul(dfrom_int(n), _get_d(f, p(q, 3))))
    rest = dadd(rest, dmul(dfrom_int(m), _get_d(f, p(q, 4))))
    _put_d(f, p(q, 5), dsub(r, dmul(D64_HALF, rest)))


def sz_normal_log_unit(t: Int, f: FP, q: IP):
    """q = [X, MEAN, m, n, ROWS, COLUMNS, DET_ROWS, DET_COLUMNS, ROOM, LOG, OUT]; t = point. The log density (or, LOG 0, the
    density) of the m x n matrix, from the squares of `_whitened` in the point's m n words."""
    var m = p(q, 2)
    var n = p(q, 3)
    var s = _whitened(t, f, q, p(q, 8) + 2 * t * m * n)
    s = dadd(s, dadd(dmul(dfrom_int(n), _get_d(f, p(q, 6))), dmul(dfrom_int(m), _get_d(f, p(q, 7)))))
    s = dneg(dmul(D64_HALF, dadd(s, dmul(dfrom_int(m * n), _LOG_2PI))))
    _put_d(f, p(q, 10) + 2 * t, s if p(q, 9) != 0 else dexp(s))


def sz_normal_entropy_unit(t: Int, f: FP, q: IP):
    """q = [m, n, DET_ROWS, DET_COLUMNS, OUT]; t = 0."""
    var m = dfrom_int(p(q, 0))
    var n = dfrom_int(p(q, 1))
    var s = dmul(dmul(m, n), dadd(D64_ONE, _LOG_2PI))
    s = dadd(s, dadd(dmul(n, _get_d(f, p(q, 2))), dmul(m, _get_d(f, p(q, 3)))))
    _put_d(f, p(q, 4), dmul(D64_HALF, s))


# ---------------------------------------------------------------- wishart, invwishart


def sz_const_unit(t: Int, f: FP, q: IP):
    """q = [INVERSE, DF, d, DET, OUT, ENTROPY]; t = 0. The part of the log density the point does not enter, or (ENTROPY) the
    differential entropy; DET the scale's log determinant."""
    var d = p(q, 2)
    var df = _get_d(f, p(q, 1))
    var dim = dfrom_int(d)
    var logdet = _get_d(f, p(q, 3))
    var gammas = dmul(ddiv(dfrom_int(d * (d - 1)), dfrom_int(4)), _LOG_PI)  # the multivariate log Gamma(df / 2)
    var psis = D64_ZERO
    for i in range(d):  # the dimensions
        var a = dmul(D64_HALF, dsub(df, dfrom_int(i)))
        gammas = dadd(gammas, sd_gammaln(a))
        if p(q, 5) != 0:
            psis = dadd(psis, sd_digamma(a))
    var half = dmul(D64_HALF, dmul(df, dim))
    var r: D64
    if p(q, 5) != 0:
        var side = dmul(D64_HALF, dadd(dim, D64_ONE))
        if p(q, 0) != 0:
            # -E log pdf = df d / 2 log 2 + log Gamma_d(df / 2) - df / 2 log det S + (df + d + 1) / 2 E log det X + E tr(S X^-1) / 2.
            # X^-1 is Wishart(S^-1), so the last is df d / 2, and E log det X = log det S - d log 2 - the digammas' sum: log 2
            # is taken d (df - (df + d + 1)) / 2 = -d (d + 1) / 2 times. (SciPy 1.18.1 takes it -(d + 1) / 2 times, which is right
            # in one dimension only)
            r = dadd(dadd(gammas, half), dmul(side, dsub(logdet, dmul(dim, _LOG_2))))
            r = dsub(r, dmul(dmul(D64_HALF, dadd(dadd(df, dim), D64_ONE)), psis))
        else:
            r = dadd(dadd(gammas, half), dmul(side, dadd(logdet, dmul(dim, _LOG_2))))
            r = dsub(r, dmul(dmul(D64_HALF, dsub(dsub(df, dim), D64_ONE)), psis))
    else:
        var scale = dmul(dmul(D64_HALF, df), logdet)
        r = dneg(dadd(dmul(half, _LOG_2), gammas))
        r = dadd(r, scale) if p(q, 0) != 0 else dsub(r, scale)
    _put_d(f, p(q, 4), r)


@always_inline
def _point(f: FP, q: IP, t: Int, i: Int, j: Int) -> D64:
    """Element (i, j) of point t (q's first four words): a whole matrix, the points along the last axis (FORM 2), a diagonal
    (1) or a number times the identity (0)."""
    if p(q, 1) == 2:
        return _get_d(f, p(q, 0) + 2 * ((i * p(q, 2) + j) * p(q, 3) + t))
    if i != j:
        return D64_ZERO
    return _get_d(f, p(q, 0) + 2 * i * p(q, 1))


def sz_wishart_log_unit(t: Int, f: FP, q: IP):
    """q = [X, FORM, d, POINTS, C, INVERSE, CONST, DF, ROOM, LOG, OUT, FLAG]; t = point. The log density (or, LOG 0, the
    density) of the matrix x: its factor K, its log determinant, and the trace of S^-1 x as the squares of C^-1 K, or of S x^-1
    as those of K^-1 C, in the point's 2 d^2 words of ROOM. FLAG 1 where x is not positive definite."""
    var d = p(q, 2)
    var k = p(q, 8) + 4 * t * d * d
    var z = k + 2 * d * d
    var sound = True
    var logdet = D64_ZERO
    for j in range(d):  # the columns of the factor
        var r = _point(f, q, t, j, j)
        for u in range(j):  # the columns before
            var e = _get_d(f, k + 2 * (j * d + u))
            r = trsm_term_d64(e, e, r)
        if not dgt(r, D64_ZERO):
            sound = False
            break
        r = dsqrt(r)
        logdet = dadd(logdet, dlog(r))
        _put_d(f, k + 2 * (j * d + j), r)
        for i in range(j + 1, d):  # the rows below
            var e = _point(f, q, t, i, j)
            for u in range(j):  # the columns before
                e = trsm_term_d64(_get_d(f, k + 2 * (i * d + u)), _get_d(f, k + 2 * (j * d + u)), e)
            _put_d(f, k + 2 * (i * d + j), ddiv(e, r))
    st(f, p(q, 11) + t, Float32(0) if sound else Float32(1))
    var out_ = D64_NAN
    if sound:
        var inverse = p(q, 5) != 0
        var a = k if inverse else p(q, 4)
        var b = p(q, 4) if inverse else k
        var s = D64_ZERO
        for c in range(d):  # the columns of the triangle solved for
            for i in range(c, d):  # the rows from the diagonal down
                var r = _get_d(f, b + 2 * (i * d + c))
                for u in range(c, i):  # the rows before
                    r = trsm_term_d64(_get_d(f, a + 2 * (i * d + u)), _get_d(f, z + 2 * (u * d + c)), r)
                r = ddiv(r, _get_d(f, a + 2 * (i * d + i)))
                _put_d(f, z + 2 * (i * d + c), r)
                s = dadd(s, dmul(r, r))
        # (logdet is half the log determinant)
        var df = _get_d(f, p(q, 7))
        var side = dfrom_int(d + 1)
        var power = dneg(dadd(df, side)) if inverse else dsub(df, side)
        out_ = dadd(_get_d(f, p(q, 6)), dsub(dmul(power, logdet), dmul(D64_HALF, s)))
        if p(q, 9) == 0:
            out_ = dexp(out_)
    _put_d(f, p(q, 10) + 2 * t, out_)


# A DENSITY IN STAGES (audit w1092b; x_prep/stats_matrices_entry.mojo stages it): the units above are one unit a point, whose
# products grow as the cube of the dimension. Of a larger matrix the factor is the covariances' own two stages a column, every
# column solved for is one unit (x_prep/stats_vectors.mojo `sh_square_unit`, the columns as its points), and these put the
# matrices in its order and the terms together.


def sz_across_unit(t: Int, f: FP, q: IP):
    """q = [SRC, m, n, LESS, LOWER, OUT]; t = j m + i. OUT (n x m) is SRC (m x n) turned about its diagonal, less the matrix LESS
    (-1: none); LOWER: SRC is a lower triangle, whatever stands above its diagonal."""
    var m = p(q, 1)
    var j = t // m
    var i = t - j * m
    var at = 2 * (i * p(q, 2) + j)
    var r = D64_ZERO
    if p(q, 4) == 0 or j <= i:
        r = _get_d(f, p(q, 0) + at)
        if p(q, 3) != -1:
            r = dsub(r, _get_d(f, p(q, 3) + at))
    _put_d(f, p(q, 5) + 2 * t, r)


def sz_point_unit(t: Int, f: FP, q: IP):
    """q = [X, FORM, d, POINTS, WHICH, OUT]; t = i d + j. Point WHICH of `sz_wishart_log_unit`'s X as a matrix."""
    var d = p(q, 2)
    _put_d(f, p(q, 5) + 2 * t, _point(f, q, p(q, 4), t // d, t - t // d * d))


def sz_log_sum_unit(t: Int, f: FP, q: IP):
    """q = [SQUARES, c, BASE, ELEMENTS, LOGDET, POWER, LOG, OUT, FLAG]; t = 0. The log density (or, LOG 0, the density): BASE, plus
    the log determinant at LOGDET times the number at POWER (-1: neither), less half the sum of the c numbers at SQUARES. ELEMENTS
    not 0: BASE holds the normal law's entropy of so many elements, and stands for what is left of its negative without
    their halves. FLAG (-1: none): 1 where the determinant is that of no positive definite matrix."""
    var r = _get_d(f, p(q, 2))
    if p(q, 3) != 0:
        r = dsub(dmul(D64_HALF, dfrom_int(p(q, 3))), r)
    if p(q, 4) != -1:
        var logdet = _get_d(f, p(q, 4))
        r = dadd(r, dmul(logdet, _get_d(f, p(q, 5))))
        if p(q, 8) != -1:
            st(f, p(q, 8), Float32(1) if disnan(logdet) else Float32(0))
    var s = D64_ZERO
    for u in range(p(q, 1)):  # the columns solved for
        s = dadd(s, _get_d(f, p(q, 0) + 2 * u))
    r = dsub(r, dmul(D64_HALF, s))
    _put_d(f, p(q, 7), r if p(q, 6) != 0 else dexp(r))


def sz_moment_unit(t: Int, f: FP, q: IP):
    """q = [S, d, WHICH, DF, OUT]; t = i d + j. The mean, mode or element-wise variance of the matrix (SZM_*)."""
    var d = p(q, 1)
    var i = t // d
    var j = t - i * d
    var which = p(q, 2)
    var df = _get_d(f, p(q, 3))
    var s = _get_d(f, p(q, 0) + 2 * t)
    var past = dsub(df, dfrom_int(d + 1))
    var r: D64
    if which == SZM_MEAN:
        r = dmul(df, s)
    elif which == SZM_MODE:
        r = dmul(past, s)
    elif which == SZM_INVERSE + SZM_MEAN:
        r = ddiv(s, past)
    elif which == SZM_INVERSE + SZM_MODE:
        r = ddiv(s, dadd(df, dfrom_int(d + 1)))
    else:
        var both = dmul(_get_d(f, p(q, 0) + 2 * (i * d + i)), _get_d(f, p(q, 0) + 2 * (j * d + j)))
        if which == SZM_VAR:
            r = dmul(df, dadd(dmul(s, s), both))
        else:
            var free = dsub(df, dfrom_int(d))
            r = dadd(dmul(dadd(free, D64_ONE), dmul(s, s)), dmul(past, both))
            r = ddiv(r, dmul(dmul(free, dmul(past, past)), dsub(past, D64_TWO)))
    _put_d(f, p(q, 4) + 2 * t, r)


def sz_bartlett_unit(t: Int, f: FP, q: IP):
    """q = [d, DF, INVERSE, SEED, OUT]; t = (s d + i) d + j. Element (i, j) of sample s's triangle: a normal draw below the
    diagonal, on it the root of a chi-square draw of df - i degrees of freedom (INVERSE: of df - d + 1 + i)."""
    var d = p(q, 0)
    var s = t // (d * d)
    var e = t - s * d * d
    var i = e // d
    var j = e - i * d
    var r = D64_ZERO
    if j < i:
        r = sd_ndtri(sh_uniform(_get_d(f, p(q, 3)), s, e))
    elif j == i:
        var free = dadd(_get_d(f, p(q, 1)), dfrom_int(i + 1 - d if p(q, 2) != 0 else -i))
        r = dsqrt(dmul(D64_TWO, d_gammaincinv(dmul(D64_HALF, free), sh_uniform(_get_d(f, p(q, 3)), s, e))))
    _put_d(f, p(q, 4) + 2 * t, r)


def sz_right_solve_unit(t: Int, f: FP, q: IP):
    """q = [C, A, d, OUT]; t = s d + i. Row i of C A^-1, A sample s's lower triangle, from the last column back."""
    var d = p(q, 2)
    var s = t // d
    var i = t - s * d
    var a = p(q, 1) + 2 * s * d * d
    var y = p(q, 3) + 2 * t * d
    for back in range(d):  # the columns
        var j = d - 1 - back
        var r = _get_d(f, p(q, 0) + 2 * (i * d + j))
        for u in range(j + 1, d):  # the columns after
            r = trsm_term_d64(_get_d(f, a + 2 * (u * d + j)), _get_d(f, y + 2 * u), r)
        _put_d(f, y + 2 * j, ddiv(r, _get_d(f, a + 2 * (j * d + j))))


def sz_product_unit(t: Int, f: FP, q: IP):
    """q = [A, As, Ai, Au, B, Bs, Bu, Bj, k, ADD, ADDED, r, c, OUT]; t = (s r + i) c + j. Element (i, j) of sample s of the
    product of A (its element (i, u) at As s + Ai i + Au u) and B ((u, j) at Bs s + Bu u + Bj j), u < k, plus (ADDED) that of
    the r x c matrix ADD."""
    var r = p(q, 11)
    var c = p(q, 12)
    var s = t // (r * c)
    var e = t - s * r * c
    var i = e // c
    var j = e - i * c
    var a = p(q, 0) + 2 * (p(q, 1) * s + p(q, 2) * i)
    var b = p(q, 4) + 2 * (p(q, 5) * s + p(q, 7) * j)
    var v = D64_ZERO
    for u in range(p(q, 8)):  # the inner dimension
        v = dadd(v, dmul(_get_d(f, a + 2 * p(q, 3) * u), _get_d(f, b + 2 * p(q, 6) * u)))
    if p(q, 10) != 0:
        v = dadd(v, _get_d(f, p(q, 9) + 2 * e))
    _put_d(f, p(q, 13) + 2 * t, v)


# ---------------------------------------------------------------- the groups


def sz_normalize_unit(t: Int, f: FP, q: IP):
    """q = [A, STRIDE, n, W, k]; t = sample, its n x n matrix at A + STRIDE t (binary64 words), of W words an element (2: real
    and imaginary part). Column k over its length."""
    var a = p(q, 0) + 2 * p(q, 1) * t
    var row = 2 * p(q, 2) * p(q, 3)
    var at = a + 2 * p(q, 4) * p(q, 3)
    var s = D64_ZERO
    for i in range(p(q, 2)):  # the rows
        for w in range(p(q, 3)):  # small-loop(the parts)
            var v = _get_d(f, at + row * i + 2 * w)
            s = dadd(s, dmul(v, v))
    s = dsqrt(s)
    for i in range(p(q, 2)):  # the rows
        for w in range(p(q, 3)):  # small-loop(the parts)
            var g = at + row * i + 2 * w
            _put_d(f, g, ddiv(_get_d(f, g), s))


def sz_project_unit(t: Int, f: FP, q: IP):
    """q = [A, STRIDE, n, W, k]; t = s (n - 1 - k) + r, the column j = k + 1 + r of sample s: less its part along column k,
    which has length 1."""
    var n = p(q, 2)
    var left = n - 1 - p(q, 4)
    var s = t // left
    var a = p(q, 0) + 2 * p(q, 1) * s
    var row = 2 * n * p(q, 3)
    var x = a + 2 * p(q, 4) * p(q, 3)
    var y = a + 2 * (p(q, 4) + 1 + t - s * left) * p(q, 3)
    var re = D64_ZERO
    var im = D64_ZERO
    for i in range(n):  # the rows
        var xr = _get_d(f, x + row * i)
        var yr = _get_d(f, y + row * i)
        re = dadd(re, dmul(xr, yr))
        if p(q, 3) == 2:
            var xi = _get_d(f, x + row * i + 2)
            var yi = _get_d(f, y + row * i + 2)
            re = dadd(re, dmul(xi, yi))
            im = dadd(im, dsub(dmul(xr, yi), dmul(xi, yr)))
    for i in range(n):  # the rows
        var xr = _get_d(f, x + row * i)
        var yr = dsub(_get_d(f, y + row * i), dmul(xr, re))
        if p(q, 3) == 2:
            var xi = _get_d(f, x + row * i + 2)
            yr = dadd(yr, dmul(xi, im))
            _put_d(f, y + row * i + 2, dsub(_get_d(f, y + row * i + 2), dadd(dmul(xr, im), dmul(xi, re))))
        _put_d(f, y + row * i, yr)


def sz_pivot_unit(t: Int, f: FP, q: IP):
    """q = [A, n, k, SIGN]; t = sample, its n x n matrix at A + n^2 t. The row of column k's largest element brought to row k,
    and the sign of the determinant so far."""
    var n = p(q, 1)
    var k = p(q, 2)
    var a = p(q, 0) + 2 * t * n * n
    var best = k
    var most = dabs(_get_d(f, a + 2 * (k * n + k)))
    for i in range(k + 1, n):  # the rows below
        var v = dabs(_get_d(f, a + 2 * (i * n + k)))
        if dgt(v, most):
            most = v
            best = i
    var sign = D64_ONE if k == 0 else _get_d(f, p(q, 3) + 2 * t)
    if best != k:
        sign = dneg(sign)
        for j in range(k, n):  # the columns left
            var held = _get_d(f, a + 2 * (k * n + j))
            _put_d(f, a + 2 * (k * n + j), _get_d(f, a + 2 * (best * n + j)))
            _put_d(f, a + 2 * (best * n + j), held)
    if dlt(_get_d(f, a + 2 * (k * n + k)), D64_ZERO):
        sign = dneg(sign)
    _put_d(f, p(q, 3) + 2 * t, sign)


def sz_eliminate_unit(t: Int, f: FP, q: IP):
    """q = [A, n, k]; t = s (n - 1 - k) + r. Row k + 1 + r of sample s less its multiple of row k."""
    var n = p(q, 1)
    var k = p(q, 2)
    var left = n - 1 - k
    var s = t // left
    var a = p(q, 0) + 2 * s * n * n
    var i = k + 1 + t - s * left
    var m = ddiv(_get_d(f, a + 2 * (i * n + k)), _get_d(f, a + 2 * (k * n + k)))
    for j in range(k + 1, n):  # the columns left
        var g = a + 2 * (i * n + j)
        _put_d(f, g, dsub(_get_d(f, g), dmul(m, _get_d(f, a + 2 * (k * n + j)))))


def sz_group_unit(t: Int, f: FP, q: IP):
    """q = [A, STRIDE, WORDS, FIRST, SIGN, OUT]; t = s WORDS + e. The samples' matrices, WORDS binary64 words each, side by
    side; the first FIRST words of each (0: none) times its SIGN."""
    var s = t // p(q, 2)
    var e = t - s * p(q, 2)
    var v = _get_d(f, p(q, 0) + 2 * (p(q, 1) * s + e))
    if e < p(q, 3):
        v = dmul(v, _get_d(f, p(q, 4) + 2 * s))
    _put_d(f, p(q, 5) + 2 * t, v)


def sz_scale_unit(t: Int, f: FP, q: IP):
    """q = [A, n, BY, OUT]; t = i n + j. Column j of the matrix times BY[j]."""
    _put_d(f, p(q, 3) + 2 * t, dmul(_get_d(f, p(q, 0) + 2 * t), _get_d(f, p(q, 2) + 2 * (t % p(q, 1)))))


@always_inline
def _turn(f: FP, x: Int, y: Int, step: Int, n: Int, c: D64, s: D64):
    """(x, y) made (c x - s y, s x + c y) over n elements `step` words apart."""
    for k in range(n):  # small-loop(the matrix's dimension)
        var a = _get_d(f, x + step * k)
        var b = _get_d(f, y + step * k)
        _put_d(f, x + step * k, dsub(dmul(c, a), dmul(s, b)))
        _put_d(f, y + step * k, dadd(dmul(s, a), dmul(c, b)))


def sz_correlation_unit(t: Int, f: FP, q: IP):
    """q = [M, n, FAR]; t = 0. The symmetric matrix of trace n at M turned, by n - 1 rotations each of which makes one diagonal
    element 1, to a unit diagonal (Davies and Higham 2000); FAR the largest distance of a diagonal element from 1."""
    var n = p(q, 1)
    var m = p(q, 0)
    for i in range(n - 1):  # the diagonal
        var aii = _get_d(f, m + 2 * (i * n + i))
        if deq(aii, D64_ONE):
            continue
        var above = dgt(aii, D64_ONE)
        var j = i + 1
        while j < n - 1:  # small-loop(the elements after it)
            var other = _get_d(f, m + 2 * (j * n + j))
            if (above and dlt(other, D64_ONE)) or (not above and dgt(other, D64_ONE)):
                break
            j += 1
        var aij = _get_d(f, m + 2 * (i * n + j))
        var left = dsub(_get_d(f, m + 2 * (j * n + j)), D64_ONE)
        var c = D64_ZERO
        var s = D64_ONE
        if not deq(left, D64_ZERO):
            var root = dsqrt(dmax(dsub(dmul(aij, aij), dmul(dsub(aii, D64_ONE), left)), D64_ZERO))
            # (the root of the larger magnitude: no cancellation)
            var tan = ddiv(dsub(aij, root) if dlt(aij, D64_ZERO) else dadd(aij, root), left)
            c = ddiv(D64_ONE, dsqrt(dadd(D64_ONE, dmul(tan, tan))))
            if not deq(c, D64_ZERO):
                s = dmul(c, tan)
        _turn(f, m + 2 * i * n, m + 2 * j * n, 2, n, c, s)
        _turn(f, m + 2 * i, m + 2 * j, 2 * n, n, c, s)
    var far = D64_ZERO
    for i in range(n):  # the diagonal
        far = dmax(far, dabs(dsub(_get_d(f, m + 2 * (i * n + i)), D64_ONE)))
    _put_d(f, p(q, 2), far)


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_sz_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SZ_LOWER:
        sz_lower_unit(t, f, q)
    elif OP == SZ_NORMAL_LOG:
        sz_normal_log_unit(t, f, q)
    elif OP == SZ_CONST:
        sz_const_unit(t, f, q)
    elif OP == SZ_WISHART_LOG:
        sz_wishart_log_unit(t, f, q)
    elif OP == SZ_PRODUCT:
        sz_product_unit(t, f, q)
    elif OP == SZ_BARTLETT:
        sz_bartlett_unit(t, f, q)
    elif OP == SZ_RIGHT_SOLVE:
        sz_right_solve_unit(t, f, q)
    elif OP == SZ_MOMENT:
        sz_moment_unit(t, f, q)
    elif OP == SZ_NORMALIZE:
        sz_normalize_unit(t, f, q)
    elif OP == SZ_PROJECT:
        sz_project_unit(t, f, q)
    elif OP == SZ_PIVOT:
        sz_pivot_unit(t, f, q)
    elif OP == SZ_ELIMINATE:
        sz_eliminate_unit(t, f, q)
    elif OP == SZ_GROUP:
        sz_group_unit(t, f, q)
    elif OP == SZ_SCALE:
        sz_scale_unit(t, f, q)
    elif OP == SZ_CORRELATION:
        sz_correlation_unit(t, f, q)
    elif OP == SZ_NORMAL_ENTROPY:
        sz_normal_entropy_unit(t, f, q)
    elif OP == SZ_STUDENT_LOG:
        sz_student_log_unit(t, f, q)
    elif OP == SZ_STUDENT_CONST:
        sz_student_const_unit(t, f, q)
    elif OP == SZ_ACROSS:
        sz_across_unit(t, f, q)
    elif OP == SZ_POINT:
        sz_point_unit(t, f, q)
    elif OP == SZ_LOG_SUM:
        sz_log_sum_unit(t, f, q)
