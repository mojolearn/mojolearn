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

ONE BODY (lane w530-t2, 2026-12-20). The tails above are THE ONE BODY of core/tails_d64.mojo (the incomplete gamma
and beta functions over binary64 words, which the public `special` / `stats.<distribution>` functions, the device
kernels and every family that computes a tail call): each function here is that body on the bitcast word (a bitcast
is free), so a statistics test's p-value and the public `special.stdtr` / `chdtrc` of the same arguments are the same
words, on the host and in every kernel. The copies this file and pharmadev, survx, x_prep, pmx, x_decomp and mcrisk
held are deleted. Bits change (every column together): the prefixes x^a e^-x / Gamma(a) and x^a y^b / B(a, b) take
their Stirling forms for shapes of 10 and more (no cancellation of two large logs: relative 1e-15 where the old
front lost about 1e-15 * a log a), a power is exp(p log x) over words, and a NaN z is NaN, not 1, in `normal_sf2`.
The loops are over series terms of one scalar, never over data. No module state.
"""
from std.math import fma, tanh
from std.memory import bitcast
from checks.numerics import identical_mul64, identical_exp64
from core.special_d64 import sd_gammaln, sd_log1p, sd_expm1  # lane w530-t1: log Gamma, log1p and expm1, the special functions' one bodies
from checks.mode_policy import ROW_VENDOR_MATH
from core.d64_words import dw, dv
from core.tails_d64 import (
    d_upper_gamma_q, d_chi2_sf, d_normal_sf2, d_betainc, d_student_sf2, d_tail_p, d_normal_p,
    d_student_p, d_stdtrit,
)

#: The alternatives, as the statistics units and doors spell them (x_prep/stats_tests.mojo ST_ALT_* are these).
comptime TAIL_TWO_SIDED = 0
comptime TAIL_LESS = 1
comptime TAIL_GREATER = 2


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


@always_inline
def log_gamma(a: Float64) -> Float64:
    """log Gamma(a) for a > 0: core/special_d64.mojo `sd_gammaln` (lane w530-t1: the one log-gamma, the shift to 15
    and Stirling's series)."""
    return dv(sd_gammaln(dw(a)))


@always_inline
def upper_gamma_q(a: Float64, x: Float64) -> Float64:
    """Q(a, x) for a > 0, x >= 0: core/tails_d64.mojo `d_upper_gamma_q`."""
    return dv(d_upper_gamma_q(dw(a), dw(x)))


@always_inline
def chi2_sf(stat: Float64, dof: Int) -> Float64:
    """P(chi2_dof > stat); 1 for a statistic that is not positive (or NaN): core/tails_d64.mojo `d_chi2_sf`."""
    return dv(d_chi2_sf(dw(stat), dw(Float64(dof))))


@always_inline
def normal_sf2(z: Float64) -> Float64:
    """P(|N(0, 1)| > |z|): core/tails_d64.mojo `d_normal_sf2`."""
    return dv(d_normal_sf2(dw(z)))


@always_inline
def betainc(a: Float64, b: Float64, x: Float64, y: Float64) -> Float64:
    """The regularized incomplete beta I_x(a, b) for a, b > 0, 0 <= x <= 1, with y = 1 - x formed exactly by the
    caller: core/tails_d64.mojo `d_betainc`."""
    return dv(d_betainc(dw(a), dw(b), dw(x), dw(y)))


@always_inline
def student_sf2(dof: Float64, t: Float64) -> Float64:
    """P(|T| > |t|) for Student's T with `dof` > 0 degrees of freedom: core/tails_d64.mojo `d_student_sf2`."""
    return dv(d_student_sf2(dw(dof), dw(t)))


@always_inline
def tail_p(x: Float64, two: Float64, alt: Int) -> Float64:
    """The p-value of statistic x under the alternative from its two-sided tail `two`, clipped to [0, 1]:
    core/tails_d64.mojo `d_tail_p`."""
    return dv(d_tail_p(dw(x), dw(two), alt))


@always_inline
def normal_p(z: Float64, alt: Int) -> Float64:
    """The normal approximation's p-value of z: core/tails_d64.mojo `d_normal_p`."""
    return dv(d_normal_p(dw(z), alt))


@always_inline
def student_p(t: Float64, dof: Float64, alt: Int) -> Float64:
    """Student's p-value of t with `dof` degrees of freedom: core/tails_d64.mojo `d_student_p`."""
    return dv(d_student_p(dw(t), dw(dof), alt))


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


@always_inline
def student_ppf(q: Float64, dof: Float64) -> Float64:
    """The q-quantile of Student's T with `dof` degrees of freedom (SciPy's `stdtrit(dof, q)`): -inf at q = 0, +inf
    at q = 1, NaN for NaN, q outside [0, 1] or dof <= 0: core/tails_d64.mojo `d_stdtrit`."""
    return dv(d_stdtrit(dw(dof), dw(q)))
