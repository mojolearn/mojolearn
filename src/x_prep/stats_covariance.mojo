# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A COVARIANCE GIVEN BY A FACTOR (lane w805, 2026-12-23): the units of scipy.stats.Covariance (from_diagonal, from_precision,
from_cholesky, from_eigendecomposition; SciPy 1.18.1's scipy/stats/_covariance.py) and of multivariate_normal with one. A point
is whitened and colorized by the factor given; no matrix is taken apart again.

THE PARTS (the one array the object holds, (3 n + 5, 1, n) float64: three axes, which no other covariance has):
  rows 0 .. n - 1    W: whiten(x) is x W; where the form is CV_CHOLESKY it is the y with y C = x
  rows n .. 2n - 1   C: colorize(x) is x C; where the form is CV_PRECISION it is the y with y W = x
  rows 2n .. 3n - 1  N: x N is 0 for a point of the distribution's support
  rows 3n .. 3n + 3  four numbers one after another (`cv_words_unit`): the form, the pseudo-determinant's logarithm, the rank,
                     how long x N may be; the rest 0
  row 3n + 4         the diagonal or the eigenvalues, 0 in the other forms
  n rows more        the covariance, where from_precision was given it
  diagonal d:   W = diag(1 / sqrt d), C = diag(sqrt d), N = diag(d <= 0)     (0 for 1 / sqrt d where d <= 0)
  precision P:  W = L, L L' = P, lower
  Cholesky L:   C = L'
  V, w:         W = V diag(1 / sqrt w), C = diag(sqrt w) V', N = V diag(w <= 0)

Every product of a point is formed in the order of the dimensions, one thread an element; a substitution one thread a point.
Units of the x_prep programs, float64 words, one body for the CPU and the GPU; no state."""
from core.d64_words import (
    D64_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dgt, dlog, dlt, dmax, dmul, dneg, dsqrt,
    dsub, dw,
)
from cholesky.trsm_cell import trsm_term_d64
from x_prep.common import FP, IP, p
from x_prep.stats_measures import _get_d, _put_d

comptime CV_DIAGONAL = 0
comptime CV_PRECISION = 1
comptime CV_CHOLESKY = 2
comptime CV_EIGEN = 3
comptime CV_FORMS = 4
#: the parts' rows past the three matrices
comptime CV_ROWS = 5
#: the numbers of rows 3n .. (their words), and the row of the values
comptime CV_FORM = 0
comptime CV_LOG_PDET = 1
comptime CV_RANK = 2
comptime CV_WITHIN = 3
comptime CV_VALUES = 4

#: the units, in the order of the op words (x_prep/stats_vectors.mojo SH_COVARIANCE + ..): the parts of each form, then
comptime CVU_WORDS = CV_FORMS
comptime CVU_PRODUCT = CV_FORMS + 1
comptime CVU_SOLVE = CV_FORMS + 2
comptime CVU_SQUARE = CV_FORMS + 3
comptime CVU_GRAM = CV_FORMS + 4
comptime CVU_IDENTITY = CV_FORMS + 5
comptime CVU_MOVE = CV_FORMS + 6
comptime CVU_COUNT = CV_FORMS + 7

#: SciPy's `_eigvalsh_to_eps` times 1000: 1e9 float64 epsilons of the largest eigenvalue
comptime _SUPPORT = dw(2.220446049250313e-07)


@always_inline
def _root_inverse(v: UInt64) -> UInt64:
    """1 / sqrt(v), 0 where v is not above 0."""
    return ddiv(D64_ONE, dsqrt(v)) if dgt(v, D64_ZERO) else D64_ZERO


@always_inline
def cv_part_unit[FORM: Int](t: Int, f: FP, q: IP):
    """q = [A, V, n, OUT]; t = an element of the three n x n matrices of the parts. A: the diagonal or the eigenvalues (n words),
    the precision's lower factor or the Cholesky factor (n x n); V the eigenvectors by columns (CV_EIGEN)."""
    var n = p(q, 2)
    var which = t // (n * n)
    var i = (t - which * n * n) // n
    var j = t - which * n * n - i * n
    var r = D64_ZERO
    comptime if FORM == CV_DIAGONAL:
        if i == j:
            var d = _get_d(f, p(q, 0) + 2 * i)
            if which == 0:
                r = _root_inverse(d)
            elif which == 1:
                r = dsqrt(d)
            else:
                r = D64_ZERO if dgt(d, D64_ZERO) else D64_ONE
    elif FORM == CV_PRECISION:
        if which == 0 and j <= i:
            r = _get_d(f, p(q, 0) + 2 * (i * n + j))
    elif FORM == CV_CHOLESKY:
        if which == 1:
            r = _get_d(f, p(q, 0) + 2 * (j * n + i))
    else:
        var w = _get_d(f, p(q, 0) + 2 * (i if which == 1 else j))
        if which == 0:
            r = dmul(_get_d(f, p(q, 1) + 2 * (i * n + j)), _root_inverse(w))
        elif which == 1:
            r = dmul(_get_d(f, p(q, 1) + 2 * (j * n + i)), dsqrt(w))
        elif not dgt(w, D64_ZERO):
            r = _get_d(f, p(q, 1) + 2 * (i * n + j))
    _put_d(f, p(q, 3) + 2 * t, r)


def cv_words_unit(t: Int, f: FP, q: IP):
    """q = [A, FORM, n, OUT]; t = 0. The parts' rows from 3 n on, at OUT."""
    var n = p(q, 2)
    var form = p(q, 1)
    var by_values = form == CV_DIAGONAL or form == CV_EIGEN
    var step = 2 if by_values else 2 * (n + 1)
    var log_det = D64_ZERO
    var rank = 0
    var most = D64_ZERO
    for i in range(n):  # the dimensions
        var v = _get_d(f, p(q, 0) + step * i)
        most = dmax(most, dabs(v))
        if not by_values or dgt(v, D64_ZERO):
            log_det = dadd(log_det, dlog(v))
            rank += 1
    if form == CV_PRECISION:
        log_det = dneg(dmul(D64_TWO, log_det))
    elif form == CV_CHOLESKY:
        log_det = dmul(D64_TWO, log_det)
    for k in range(CV_VALUES * n):  # the rows
        _put_d(f, p(q, 3) + 2 * k, D64_ZERO)
    for i in range(n):  # the dimensions
        _put_d(f, p(q, 3) + 2 * (CV_VALUES * n + i), _get_d(f, p(q, 0) + step * i) if by_values else D64_ZERO)
    _put_d(f, p(q, 3) + 2 * CV_FORM, dfrom_int(form))
    _put_d(f, p(q, 3) + 2 * CV_LOG_PDET, log_det)
    _put_d(f, p(q, 3) + 2 * CV_RANK, dfrom_int(rank))
    _put_d(f, p(q, 3) + 2 * CV_WITHIN, dmul(_SUPPORT, most) if form == CV_EIGEN else D64_ZERO)


def cv_product_unit(t: Int, f: FP, q: IP):
    """q = [X, STRIDE, MEAN, M, n, OUT, ALONE]; t = point n + j. The sum over i of (x_i - mean_i) M_ij, the point's coordinates
    STRIDE numbers apart from the next point's; MEAN -1: none; ALONE: M is diagonal, the one term i = j."""
    var n = p(q, 4)
    var s = t // n
    var j = t - s * n
    var r = D64_ZERO
    var alone = p(q, 6) != 0
    for i in range(j if alone else 0, j + 1 if alone else n):  # the dimensions
        var x = _get_d(f, p(q, 0) + 2 * (s * p(q, 1) + i))
        if p(q, 2) >= 0:
            x = dsub(x, _get_d(f, p(q, 2) + 2 * i))
        r = dadd(r, dmul(x, _get_d(f, p(q, 3) + 2 * (i * n + j))))
    _put_d(f, p(q, 5) + 2 * t, r)


def cv_solve_unit(t: Int, f: FP, q: IP):
    """q = [X, STRIDE, MEAN, M, n, OUT, UPPER]; t = point. The y with y M = x - mean, by substitution: M upper triangular from the
    first coordinate on, lower from the last."""
    var n = p(q, 4)
    var y = p(q, 5) + 2 * t * n
    var upper = p(q, 6) != 0
    for k in range(n):  # the dimensions
        var j = k if upper else n - 1 - k
        var r = _get_d(f, p(q, 0) + 2 * (t * p(q, 1) + j))
        if p(q, 2) >= 0:
            r = dsub(r, _get_d(f, p(q, 2) + 2 * j))
        for u in range(k):  # the coordinates found
            var i = u if upper else n - 1 - u
            r = trsm_term_d64(_get_d(f, p(q, 3) + 2 * (i * n + j)), _get_d(f, y + 2 * i), r)
        _put_d(f, y + 2 * j, ddiv(r, _get_d(f, p(q, 3) + 2 * (j * n + j))))


def cv_square_unit(t: Int, f: FP, q: IP):
    """q = [Y, OFF, n, WITHIN, OUT, SINGULAR]; t = point. The squared length of the whitened point at Y; SINGULAR: infinite where
    the point's part at OFF, its product with N, is not 0 and not shorter than the number at WITHIN."""
    var n = p(q, 2)
    var s = D64_ZERO
    var off = D64_ZERO
    for j in range(n):  # the dimensions
        var y = _get_d(f, p(q, 0) + 2 * (t * n + j))
        s = dadd(s, dmul(y, y))
        if p(q, 5) != 0:
            var z = _get_d(f, p(q, 1) + 2 * (t * n + j))
            off = dadd(off, dmul(z, z))
    if not deq(off, D64_ZERO) and not dlt(dsqrt(off), _get_d(f, p(q, 3))):
        s = D64_INF
    _put_d(f, p(q, 4) + 2 * t, s)


def cv_gram_unit(t: Int, f: FP, q: IP):
    """q = [C, SIGNED, n, OUT, N, VALUES]; t = i n + j. The sum over k of C_ki C_kj; SIGNED (the eigenvalues at VALUES, and N the
    vectors of those not above 0): of such a one, N_ik w_k N_jk."""
    var n = p(q, 2)
    var i = t // n
    var j = t - i * n
    var r = D64_ZERO
    for k in range(n):  # the dimensions
        if p(q, 1) != 0:
            var w = _get_d(f, p(q, 5) + 2 * k)
            if not dgt(w, D64_ZERO):
                var scaled = dmul(_get_d(f, p(q, 4) + 2 * (i * n + k)), w)
                r = dadd(r, dmul(scaled, _get_d(f, p(q, 4) + 2 * (j * n + k))))
                continue
        r = dadd(r, dmul(_get_d(f, p(q, 0) + 2 * (k * n + i)), _get_d(f, p(q, 0) + 2 * (k * n + j))))
    _put_d(f, p(q, 3) + 2 * t, r)


def cv_identity_unit(t: Int, f: FP, q: IP):
    """q = [n, OUT]; t = i n + j. The identity."""
    _put_d(f, p(q, 1) + 2 * t, D64_ONE if t % (p(q, 0) + 1) == 0 else D64_ZERO)


def cv_move_unit(t: Int, f: FP, q: IP):
    """q = [Y, MEAN, n, OUT]; t = point n + j. The point plus the mean."""
    _put_d(f, p(q, 3) + 2 * t, dadd(_get_d(f, p(q, 1) + 2 * (t % p(q, 2))), _get_d(f, p(q, 0) + 2 * t)))


def run_covariance_unit[UNIT: Int](t: Int, f: FP, q: IP):
    comptime if UNIT < CV_FORMS:
        cv_part_unit[UNIT](t, f, q)
    elif UNIT == CVU_WORDS:
        cv_words_unit(t, f, q)
    elif UNIT == CVU_PRODUCT:
        cv_product_unit(t, f, q)
    elif UNIT == CVU_SOLVE:
        cv_solve_unit(t, f, q)
    elif UNIT == CVU_SQUARE:
        cv_square_unit(t, f, q)
    elif UNIT == CVU_GRAM:
        cv_gram_unit(t, f, q)
    elif UNIT == CVU_IDENTITY:
        cv_identity_unit(t, f, q)
    else:
        cv_move_unit(t, f, q)
