# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The covariance family's x_prep UNITS (lane new-finance, 2026-12-06): x_prep ops 142-147 (covariance/words.mojo),
in the prep lane's one-source program model (x_prep/common.mojo): a unit is a plain function of (t, f, q), the SAME
function on the host column (x_prep/host/program.mojo, units across the host's cores) and on every device
(x_prep/device.mojo, one thread per unit). The shrinkage arithmetic is covariance/body.mojo's, shared with the
discriminant analysis unit (naive_bayes/da.mojo `da_shrink_unit`).

The programs that stage these units (covariance/run.mojo) also stage the family's existing units, unchanged: the
statistics of one class (op 16 `class_stats_unit`, every row class 0) for location_, the class covariance (op 40
`qda_cov_unit`, divisor n) for the empirical covariance, the column sums of squares (op 71 `sqsum_cols_unit`), the
weighted sum of matrices (op 82 `da_pool_unit`: a copy, a difference), the symmetric eigendecomposition (op 18:
the round-robin Jacobi on every column in `identical`) and its pseudo-inverse (op 83 `sym_fn_unit`, mode 0: scipy's
`pinvh` with a float32 cutoff).

THE FOLD ORDER (identical): every sum over rows is cut into blocks of COV_BLOCK_ROWS rows, each block folded on its
own thread rows ascending (COV_BLOCK_SUM), then the blocks ascending (COV_SHRINK, COV_LOGLIK); every sum over
columns ascending. The cut depends on nothing but the row count and the constant, so the host column and every
vendor fold the same words in the same order. A NaN in X is refused before any program runs by the functions (their schema's
finite test) and after the run by the estimators, whose answer tells it (the member's `_x_refuse`): no answer holds it.
"""
from std.memory import bitcast
from x_prep.common import FP, IP, p, ld, st
from x_prep.prims import add, sub, mul, div, logf, sqrtf
from covariance.body import cov_row_fourth, lw_lambda, oas_lambda, shrunk_value, gauss_loglik
from neighbors.impl.distance.detail.distance_cells import mahalanobis_sq_rows  # lane w530-t3: the one distance body
from covariance.words import (
    COV_ROWS_FOURTH, COV_ROWS_MAHALANOBIS, COV_KIND_SHRUNK, COV_KIND_LEDOIT_WOLF, COV_KIND_OAS,
    COV_NORM_SPECTRAL,
)

#: COV_ROWS mode 2: the row sums of the elementwise product of two d x d matrices (log_likelihood's
#: sum(emp_cov * precision)).
comptime COV_ROWS_PRODUCT = 2


@always_inline
def _neg_inf() -> Float32:
    return bitcast[DType.float32](UInt32(0xFF800000))


@always_inline
def cov_mahalanobis_row(f: FP, row: Int, d: Int, mean: Int, prec: Int) -> Float32:
    """One row's squared Mahalanobis distance (x - m)' P (x - m), scikit-learn's
    `sum(dot(X - location_, precision) * (X - location_), 1)`: the one pairwise distance body
    (neighbors/impl/distance/detail/distance_cells.mojo `mahalanobis_sq_rows`, lane w530-t3; the public
    `spatial.distance.cdist(metric='mahalanobis')` runs it too), whose statements are the ones this unit spelled:
    for each column a (ascending) the inner product of the centred row with column a of P (b ascending), times
    the centred x_a, summed a ascending, every product pinned and rounded before its add."""
    return mahalanobis_sq_rows(f, row, f, mean, d, f, prec)


def cov_rows_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, MEAN, P, MODE, OUT]; t = row i. MODE COV_ROWS_FOURTH: OUT[i] = (|x_i - m|^2)^2 (Ledoit-Wolf's
    beta_ term, covariance/body.mojo `cov_row_fourth`); COV_ROWS_MAHALANOBIS: OUT[i] = (x_i - m)' P (x_i - m);
    COV_ROWS_PRODUCT: OUT[i] = sum_b X[i, b] P[i, b] (X and P two d x d matrices, b ascending)."""
    var d = p(q, 2)
    var row = p(q, 0) + t * d
    var mode = p(q, 5)
    var v = Float32(0)
    if mode == COV_ROWS_FOURTH:
        v = cov_row_fourth[False](f, row, d, p(q, 3), 0)
    elif mode == COV_ROWS_MAHALANOBIS:
        v = cov_mahalanobis_row(f, row, d, p(q, 3), p(q, 4))
    else:
        var other = p(q, 4) + t * d
        for b in range(d):
            v = add(v, mul(ld(f, row + b), ld(f, other + b)))
    st(f, p(q, 6) + t, v)


def cov_block_sum_unit(t: Int, f: FP, q: IP):
    """q = [V, count, rows, PART]; t = block b: PART[b] = V[b rows] + ... + V[min(count, (b + 1) rows) - 1],
    ascending from +0."""
    var count = p(q, 1)
    var rows = p(q, 2)
    var lo = t * rows
    var hi = lo + rows
    if hi > count:
        hi = count
    var s = Float32(0)
    for i in range(lo, hi):
        s = add(s, ld(f, p(q, 0) + i))
    st(f, p(q, 3) + t, s)


@always_inline
def _fold(f: FP, at: Int, count: Int) -> Float32:
    """count words from `at`, ascending from +0."""
    var s = Float32(0)
    for i in range(count):
        s = add(s, ld(f, at + i))
    return s


def cov_shrink_unit(t: Int, f: FP, q: IP):
    """q = [COV, d, n, PART, nb, ROWSQ, KIND, SHR, INFO]; t = matrix m of a batch (COV + m d^2). INFO[4m ..] =
    [lambda, mu, 1 - lambda, lambda mu] of scikit-learn's estimator `KIND`: the empirical covariance (lambda 0),
    `shrunk_covariance` (lambda = the arena scalar SHR), Ledoit-Wolf (`ledoit_wolf_shrinkage`: beta_ the fold of
    the nb block sums PART, delta_ the fold of the d column sums of squares ROWSQ, n the row count) or OAS (`_oas`:
    delta_ likewise). mu = trace / d, the trace folded down the diagonal."""
    var d = p(q, 1)
    var C = p(q, 0) + t * d * d
    var kind = p(q, 6)
    var tr = Float32(0)
    for a in range(d):
        tr = add(tr, ld(f, C + a * d + a))
    var mu = div(tr, Float32(d))
    var lam = Float32(0)
    if kind == COV_KIND_SHRUNK:
        lam = ld(f, p(q, 7))
    elif kind == COV_KIND_LEDOIT_WOLF:
        lam = lw_lambda(tr, mu, _fold(f, p(q, 5), d), _fold(f, p(q, 3), p(q, 4)), Float32(p(q, 2)), d)
    elif kind == COV_KIND_OAS:
        lam = oas_lambda(mu, _fold(f, p(q, 5), d), Float32(p(q, 2)), d)
    var info = p(q, 8) + 4 * t
    st(f, info, lam)
    st(f, info + 1, mu)
    st(f, info + 2, sub(Float32(1), lam))
    st(f, info + 3, mul(lam, mu))


def cov_shrink_apply_unit(t: Int, f: FP, q: IP):
    """q = [COV, d, INFO, OUT]; t = (m d + a) d + b: OUT[t] = (1 - lambda_m) COV[t], plus lambda_m mu_m when a == b
    (covariance/body.mojo `shrunk_value`, INFO as `cov_shrink_unit` writes it)."""
    var d = p(q, 1)
    var dd = d * d
    var m = t // dd
    var e = t - m * dd
    var info = p(q, 2) + 4 * m
    st(f, p(q, 3) + t, shrunk_value(ld(f, p(q, 0) + t), (e // d) == (e % d), ld(f, info + 2), ld(f, info + 3)))


def cov_loglik_unit(t: Int, f: FP, q: IP):
    """q = [PART, nb, DIV, d, E, EMODE, OUT]; t = 0. scikit-learn's `log_likelihood(emp_cov, precision)`:

        ( - sum(emp_cov * precision) + fast_logdet(precision) - d log(2 pi) ) / 2

    with sum(emp_cov * precision) = (the fold of the nb block sums PART) / DIV: the mean of the rows' squared
    Mahalanobis distances (DIV = the row count: an estimator's `score`, whose emp_cov is the test rows' covariance
    about location_), or the sum of the elementwise products itself (DIV = 1: the `log_likelihood` function).
    fast_logdet (numpy's slogdet: -inf unless the sign is positive) from the d eigenvalues E: EMODE 0, E are the
    COVARIANCE's (descending) and the precision is its `pinvh` (sym_fn_unit mode 0's cutoff d eps32 |E[0]|: a
    dropped eigenvalue makes the precision singular, -inf); EMODE 1, E are the precision's own. An odd count of
    negative eigenvalues, or a zero one, gives -inf. OUT = [log-likelihood, logdet(precision)]."""
    var d = p(q, 3)
    var term = div(_fold(f, p(q, 0), p(q, 1)), Float32(p(q, 2)))
    var E = p(q, 4)
    var emode = p(q, 5)
    var cut = Float32(0)
    if emode == 0:
        cut = mul(mul(Float32(d), Float32(1.1920929e-07)), abs(ld(f, E)))
    var logdet = Float32(0)
    var negatives = 0
    var singular = False
    for r in range(d):
        var e = ld(f, E + r)
        var m = abs(e)
        if m <= cut or e == Float32(0):
            singular = True
        else:
            if e < Float32(0):
                negatives += 1
            if emode == 0:
                logdet = sub(logdet, logf(m))
            else:
                logdet = add(logdet, logf(m))
    if singular or (negatives % 2) == 1:
        logdet = _neg_inf()
    var ll = _neg_inf()
    if not singular and (negatives % 2) == 0:
        ll = gauss_loglik(logdet, term, d)
    st(f, p(q, 6), ll)
    st(f, p(q, 6) + 1, logdet)


def cov_error_unit(t: Int, f: FP, q: IP):
    """q = [V, d, NORM, SCALING, SQUARED, OUT]; t = 0. scikit-learn's `error_norm`: with E = comp_cov -
    covariance_, the squared norm is sum(E^2) ('frobenius': V the d column sums of squares of E, folded
    ascending) or max(svdvals(E' E)) = the largest e_r^2 over E's eigenvalues ('spectral': V those d eigenvalues;
    E is symmetric); divided by d when SCALING; its square root unless SQUARED. OUT[0] = the value."""
    var d = p(q, 1)
    var v = Float32(0)
    if p(q, 2) == COV_NORM_SPECTRAL:
        for r in range(d):
            var e = ld(f, p(q, 0) + r)
            var e2 = mul(e, e)
            if e2 > v:
                v = e2
    else:
        v = _fold(f, p(q, 0), d)
    if p(q, 3) != 0:
        v = div(v, Float32(d))
    if p(q, 4) == 0:
        v = sqrtf(v)
    st(f, p(q, 5), v)
