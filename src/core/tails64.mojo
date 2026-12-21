# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE FLOAT64 TAIL HOME of the tree (lane stats-kit-2, 2026-11-29; the gamma tail and log Gamma are lane
survival-2's survival/tails.mojo, moved here whole so survival, the statistics functions and rank_genes_groups
read one copy).

A p-value is evaluated here, on the host, in float64, ONCE PER TESTED COLUMN, as the documented final small step
of a test: the statistic (rank sums, t, z, degrees of freedom, the exact null counts) comes from the device or host
column's identical kernels, and these functions turn it into the probability SciPy, statsmodels, lifelines and
Scanpy return in float64 (a float32 p-value underflows to 0 below about 1e-45; marker tests routinely produce far
smaller ones). The work is O(number of columns), never over rows, and it is the same host code whatever device ran
the statistic, so every vendor returns the same float64 words.

    upper_gamma_q(a, x)        Q(a, x) = Gamma(a, x) / Gamma(a)
    chi2_sf(stat, dof)         P(chi2_dof > stat) = Q(dof / 2, stat / 2)
    normal_sf2(z)              P(|N(0, 1)| > |z|) = Q(1 / 2, z^2 / 2)
    betainc(a, b, x, y)        I_x(a, b), y = 1 - x given exactly by the caller
    student_sf2(dof, t)        P(|T_dof| > |t|) = I_{dof / (dof + t^2)}(dof / 2, 1 / 2)
    tail_p(x, two, alt)        a one- or two-sided p-value of a symmetric statistic from its two-sided tail
    normal_p, student_p        the same for the normal and Student statistics
    ratio_p(num, total)        an exact null distribution's count ratio, clipped to 1
    student_ppf(q, dof)        the inverse of Student's CDF (confidence intervals)
    log1p64, expm1_64          log(1 + x) and exp(x) - 1 without cancellation (Sidak, Holm-Sidak)
    tanh64                     cephes tanh in binary64 (the float64 sequence bodies, the recipe's data generator)

Q is the power series of P for x < a + 1 (then Q = 1 - P) and the modified Lentz continued fraction otherwise
(Numerical Recipes 6.2); I_x is NR 6.4's continued fraction (`betacf`) on the side of the mean that converges, the
other side by the symmetry I_x(a, b) = 1 - I_y(b, a) with the caller's exact y; each stopped at relative step 1e-16
or its term bound. Lane w530-t1 (2026-12-20): log Gamma, Q, I_x, its inverse, log1p and expm1 are the ONE float64
bodies of core/special_d64.mojo (the public `special` functions' and every family's), called here on the double's
word (a bitcast each way, free); log Gamma there is the shift to 15 and Stirling's series (core/d64_math.mojo
`dlgamma`), the front factor of I_x carrying about 1e-16 * a log a absolute error. Products pinned, logarithms,
exponentials and powers the portable seams, square roots and quotients IEEE (correctly rounded): the same words on
every host and device. The loops are over series terms of one scalar, never over data. No module state.
"""
from std.math import sqrt, fma, tanh
from std.memory import bitcast
from checks.numerics import identical_mul64, identical_exp64
from checks.mode_policy import ROW_VENDOR_MATH
from core.d64_words import dw, dv
from core.special_d64 import (
    sd_gammaln, sd_gamma_q_core, sd_betainc_core, sd_betaincinv_core, sd_log1p, sd_expm1,
)

#: The alternatives, as the statistics units and doors spell them (x_prep/stats_tests.mojo ST_ALT_* are these).
comptime TAIL_TWO_SIDED = 0
comptime TAIL_LESS = 1
comptime TAIL_GREATER = 2


@always_inline
def _mul(a: Float64, b: Float64) -> Float64:
    return identical_mul64(a, b)


@always_inline
def _quiet_nan() -> Float64:
    return bitcast[DType.float64](UInt64(0x7FF8000000000000))


@always_inline
def inf64() -> Float64:
    """+infinity."""
    return bitcast[DType.float64](UInt64(0x7FF0000000000000))


@always_inline
def nan64() -> Float64:
    """The one quiet NaN word every tail returns for an undefined p-value."""
    return _quiet_nan()


@always_inline
def is_nan64(x: Float64) -> Bool:
    return x != x


def log_gamma(a: Float64) -> Float64:
    """log Gamma(a) for a > 0: core/special_d64.mojo `sd_gammaln` (lane w530-t1: the one float64 log-gamma of the
    product, `special.gammaln`'s; was Lanczos g = 7 here and in two word-for-word copies, survx/dmath.mojo and
    pharmadev/be_tails.mojo: bits change on every column together)."""
    return dv(sd_gammaln(dw(a)))


def upper_gamma_q(a: Float64, x: Float64) -> Float64:
    """Q(a, x) for a > 0, x >= 0: core/special_d64.mojo `sd_gamma_q_core` (lane w530-t1: the one body of
    `special.gammaincc`, the chi-square tails and survx; NR's series and continued fraction statement for statement,
    its log-gamma the one float64 log-gamma: bits change)."""
    return dv(sd_gamma_q_core(dw(a), dw(x)))


def chi2_sf(stat: Float64, dof: Int) -> Float64:
    """P(chi2_dof > stat); 1 for a statistic that is not positive (or NaN)."""
    if not (stat > 0.0) or dof < 1:
        return 1.0
    return upper_gamma_q(0.5 * Float64(dof), 0.5 * stat)


def normal_sf2(z: Float64) -> Float64:
    """P(|N(0, 1)| > |z|)."""
    var x = _mul(z, z)
    if not (x > 0.0):
        return 1.0
    if x == inf64():
        # lane stats-kit-2: an infinite z has tail 0 (Q's front would be inf - inf)
        return 0.0
    return upper_gamma_q(0.5, 0.5 * x)


def betainc(a: Float64, b: Float64, x: Float64, y: Float64) -> Float64:
    """The regularized incomplete beta I_x(a, b) for a, b > 0, 0 <= x <= 1, with y = 1 - x formed exactly by the
    caller (so a tail near x = 1 keeps its digits): core/special_d64.mojo `sd_betainc_core` (lane w530-t1: the one
    body of `special.betainc`, the statistics tests, bioequivalence and the float32 families; NR's continued fraction
    statement for statement, its log-gamma terms now the product's one float64 log-gamma: bits change)."""
    return dv(sd_betainc_core(dw(a), dw(b), dw(x), dw(y)))


def student_sf2(dof: Float64, t: Float64) -> Float64:
    """P(|T| > |t|) for Student's T with `dof` > 0 degrees of freedom: I_{dof / (dof + t^2)}(dof / 2, 1 / 2), the
    complement t^2 / (dof + t^2) formed directly. NaN for NaN or dof <= 0; 0 at an infinite t."""
    if is_nan64(t) or is_nan64(dof) or not (dof > 0.0):
        return nan64()
    var t2 = _mul(t, t)
    if t2 == inf64():
        return 0.0
    var den = dof + t2
    return betainc(0.5 * dof, 0.5, dof / den, t2 / den)


@always_inline
def _half_sf(x: Float64, two: Float64) -> Float64:
    """P(X > x) of a symmetric distribution from `two` = P(|X| > |x|)."""
    var h = 0.5 * two
    if x >= 0.0:
        return h
    return 1.0 - h


def tail_p(x: Float64, two: Float64, alt: Int) -> Float64:
    """The p-value of statistic x under the alternative from its two-sided tail `two`, clipped to [0, 1] (SciPy's
    `_get_pvalue`: 'less' the CDF, 'greater' the survival function, 'two-sided' twice the survival of |x|)."""
    if is_nan64(two) or is_nan64(x):
        return nan64()
    var pv = two
    if alt == TAIL_GREATER:
        pv = _half_sf(x, two)
    elif alt == TAIL_LESS:
        pv = _half_sf(-x, two)
    if pv > 1.0:
        pv = 1.0
    if pv < 0.0:
        pv = 0.0
    return pv


def normal_p(z: Float64, alt: Int) -> Float64:
    """The normal approximation's p-value of z (NaN for NaN, 0 or 1 at an infinite z)."""
    if is_nan64(z):
        return nan64()
    return tail_p(z, normal_sf2(z), alt)


def student_p(t: Float64, dof: Float64, alt: Int) -> Float64:
    """Student's p-value of t with `dof` degrees of freedom (NaN for NaN or dof <= 0)."""
    var two = student_sf2(dof, t)
    if is_nan64(two):
        return nan64()
    return tail_p(t, two, alt)


def ratio_p(num: Int, total: Int) -> Float64:
    """An exact null distribution's p-value: the count `num` (the two-sided doubling included) over the `total`
    arrangements, each 64-bit integer rounded once to float64, one IEEE quotient, clipped to 1."""
    if total <= 0:
        return nan64()
    var pv = Float64(num) / Float64(total)
    return pv if pv < 1.0 else 1.0


def log1p64(x: Float64) -> Float64:
    """log(1 + x) for x > -1: core/special_d64.mojo `sd_log1p` (lane w530-t1: the one body, `special.log1p`'s;
    Goldberg's form unchanged, +inf now gives +inf where the old form gave NaN)."""
    return dv(sd_log1p(dw(x)))


def expm1_64(x: Float64) -> Float64:
    """exp(x) - 1: core/special_d64.mojo `sd_expm1` (lane w530-t1: the one body, `special.expm1`'s; Kahan's form
    unchanged, an overflowing exp now gives +inf where the old form gave NaN)."""
    return dv(sd_expm1(dw(x)))


def tanh64(x: Float64) -> Float64:
    """tanh in binary64, the same word on every column (cephes `tanh.c`): |x| < 0.625 the rational form
    x + x z P(z) / Q(z), z = x^2; else 1 - 2 / (exp(2|x|) + 1) with the sign of x; +-1 past MAXLOG / 2. FAST is the
    stdlib's tanh.

    Moved here word for word from sequence/seq_wide.mojo (lane mathlint, 2026-12-09) so the recipe's data generator
    (recipe/recipe_data.mojo `_gen_sequence`) reads the same owned tanh as the float64 sequence bodies instead of the
    machine's libm; seq_wide's device bodies call this one copy (a plain scalar function: no host state)."""
    comptime if ROW_VENDOR_MATH:
        return tanh(x)
    if x != x:
        return x
    var z = x if x >= 0.0 else -x
    if z > 354.891356446692:
        return 1.0 if x > 0.0 else -1.0
    if z >= 0.625:
        var s = identical_exp64(z + z)
        var y = 1.0 - 2.0 / (s + 1.0)
        return y if x > 0.0 else -y
    if x == 0.0:
        return x
    var zz = identical_mul64(x, x)
    var p = fma(fma(-9.64399179425052238628e-1, zz, -9.92877231001918586564e1), zz, -1.61468768441708447952e3)
    var q = fma(fma(zz + 1.12811678491632931402e2, zz, 2.23548839060100448583e3), zz, 4.84406305325125486048e3)
    return fma(x, identical_mul64(zz, p / q), x)


def _inv_betainc(p: Float64, a: Float64, b: Float64) -> Float64:
    """x with I_x(a, b) = p: core/special_d64.mojo `sd_betaincinv_core` (lane w530-t1: the one body of the inverse
    incomplete beta, `special.betaincinv`'s and pharmadev's; Halley steps to 1e-14 x, was 1e-8 x: bits change)."""
    return dv(sd_betaincinv_core(dw(p), dw(a), dw(b)))


def student_ppf(q: Float64, dof: Float64) -> Float64:
    """The q-quantile of Student's T with `dof` degrees of freedom (SciPy's `stdtrit(dof, q)`): -inf at q = 0, +inf
    at q = 1, NaN for NaN, q outside [0, 1] or dof <= 0. The upper tail 2 (1 - q) = I_x(dof / 2, 1 / 2) is inverted
    for x, then t = sqrt(dof (1 - x) / x)."""
    if is_nan64(q) or is_nan64(dof) or not (dof > 0.0) or q < 0.0 or q > 1.0:
        return nan64()
    if q == 0.5:
        return 0.0
    if q == 0.0:
        return -(inf64())
    if q == 1.0:
        return inf64()
    var upper = q > 0.5
    var tail = 2.0 * (1.0 - q) if upper else 2.0 * q
    var x = _inv_betainc(tail, 0.5 * dof, 0.5)
    var t = sqrt(_mul(dof, 1.0 - x) / x)
    return t if upper else -t
