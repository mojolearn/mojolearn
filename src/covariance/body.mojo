# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SHRINKAGE ARITHMETIC, written once (lane new-finance, 2026-12-06; AGENTS.md "One body per operation").

Two callers compute a shrunk covariance:
  * LinearDiscriminantAnalysis / QuadraticDiscriminantAnalysis with `shrinkage` (naive_bayes/da.mojo
    `da_shrink_unit`: per class, on rows standardised by the class's population variance, scikit-learn's
    `_cov(X, shrinkage)`);
  * the covariance estimators and functions (covariance/units.mojo: EmpiricalCovariance, ShrunkCovariance,
    LedoitWolf, OAS, `shrunk_covariance`, `ledoit_wolf`, `ledoit_wolf_shrinkage`, `oas`), on the rows as given
    (centred on `location_`, or not at all with `assume_centered`).
Both call the bodies below; they differ only in WHICH rows they read (a class's, standardised, or all of them) and
in how the sum over rows is folded (the discriminant unit folds its class's rows in one ascending chain, the
covariance units fold blocks of rows on separate threads then the blocks ascending). Nothing here launches,
allocates or reads Python: each body inlines into the unit that calls it, on the host column and on every device.

Reference: scikit-learn 1.x `sklearn/covariance/_shrunk_covariance.py` (`shrunk_covariance`,
`ledoit_wolf_shrinkage`, `_oas`), float32 here as every x_prep unit (x_prep/common.mojo).

Every operand goes through the x_prep primitives (`add`, `sub`, `mul`, `div`: flushed, products rounded before the
add), so a body gives the same words on every column.
"""
from x_prep.common import FP, ld
from x_prep.prims import add, sub, mul, div, sqrtf

#: log(2 pi), float32 (scikit-learn's `log_likelihood`: - p log(2 pi) / 2)
comptime COV_LOG_2PI = Float32(1.8378770664093453)


@always_inline
def gauss_loglik(logdet: Float32, term: Float32, d: Int) -> Float32:
    """scikit-learn's `log_likelihood(emp_cov, precision)`: (- sum(emp_cov * precision) + log det(precision)
    - d log(2 pi)) / 2, `term` the sum. ONE body: covariance/units.mojo `cov_loglik_unit` (log_likelihood and every
    estimator's score) and the graphical lasso's held-out score (covariance/glasso_body.mojo)."""
    return mul(Float32(0.5), sub(sub(logdet, term), mul(Float32(d), COV_LOG_2PI)))


@always_inline
def zero_to_one_std(var_: Float32) -> Float32:
    """StandardScaler's scale_ from a population variance (a zero std is one)."""
    var s = sqrtf(var_)
    if s == Float32(0):
        return Float32(1)
    return s


@always_inline
def cov_row_fourth[STANDARDIZE: Bool](f: FP, row: Int, d: Int, mean: Int, var_: Int) -> Float32:
    """One row's term of Ledoit-Wolf's beta_: (sum_a z_a^2)^2 with z_a = x_a - mean_a, divided by the column's
    standard deviation when STANDARDIZE (the discriminant 'auto' shrinkage). `row`, `mean`, `var_` are arena
    offsets; columns ascending. This is the row form of scikit-learn's `beta_ = sum((X**2).T @ X**2)`:
    sum_ab x_a^2 x_b^2 = (sum_a x_a^2)^2."""
    var r2 = Float32(0)
    for a in range(d):
        var z = sub(ld(f, row + a), ld(f, mean + a))
        comptime if STANDARDIZE:
            z = div(z, zero_to_one_std(ld(f, var_ + a)))
        r2 = add(r2, mul(z, z))
    return mul(r2, r2)


@always_inline
def lw_lambda(tr: Float32, mu: Float32, delta_: Float32, beta_: Float32, n: Float32, d: Int) -> Float32:
    """scikit-learn's `ledoit_wolf_shrinkage` from its sums: with C the empirical covariance (divisor n),
    tr = trace C, mu = tr / d, delta_ = sum_ab C_ab^2, beta_ = sum_i |z_i|^4:

        beta  = (beta_ / n - delta_) / (d n)
        delta = (delta_ - 2 mu tr + d mu^2) / d
        lambda = min(beta, delta) / delta        (0 when that beta is 0, when delta is 0, or when d == 1)

    (scikit-learn returns 0 for one feature, where the shrunk and the empirical covariance are equal.)"""
    if d <= 1:
        return Float32(0)
    var beta = div(sub(div(beta_, n), delta_), mul(Float32(d), n))
    var delta = div(add(sub(delta_, mul(mul(Float32(2), mu), tr)), mul(Float32(d), mul(mu, mu))), Float32(d))
    if delta < beta:
        beta = delta
    if beta != Float32(0) and delta != Float32(0):
        return div(beta, delta)
    return Float32(0)


@always_inline
def oas_lambda(mu: Float32, delta_: Float32, n: Float32, d: Int) -> Float32:
    """scikit-learn's `_oas` shrinkage (the corrected form of scikit-learn >= 1.3, Chen et al. 2010 eq. 23 without
    the 2 / p factor): alpha = mean(C^2) = delta_ / d^2, mu = trace C / d,

        num = alpha + mu^2,   den = (n + 1) (alpha - mu^2 / d),   lambda = 1 if den == 0 else min(num / den, 1)

    and 0 for one feature (scikit-learn's `_oas` answers (mean(X^2), 0.0) there; the shrunk covariance is the same
    for any lambda)."""
    if d <= 1:
        return Float32(0)
    var dd = Float32(d)
    var alpha = div(div(delta_, dd), dd)
    var mu2 = mul(mu, mu)
    var num = add(alpha, mu2)
    var den = mul(add(n, Float32(1)), sub(alpha, div(mu2, dd)))
    if den == Float32(0):
        return Float32(1)
    var lam = div(num, den)
    if lam > Float32(1):
        return Float32(1)
    return lam


@always_inline
def shrunk_value(c: Float32, diagonal: Bool, keep: Float32, shift: Float32) -> Float32:
    """One entry of `shrunk_covariance`: (1 - lambda) C_ab, plus lambda mu on the diagonal (keep = 1 - lambda,
    shift = lambda mu, computed once per matrix by the caller)."""
    var v = mul(keep, c)
    if diagonal:
        v = add(v, shift)
    return v
