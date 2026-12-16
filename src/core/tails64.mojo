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
or its term bound. log Gamma is Lanczos (g = 7, nine coefficients, Godfrey's set), relative error about 1e-15, so
the front factor of I_x carries about 1e-15 * a log a absolute error (relative 1e-10 at a = 5e4, about 1e5 degrees
of freedom). Products through `identical_mul64`, logarithms, exponentials and powers through the portable
`identical_log64` / `identical_exp64` / `identical_pow64`, square roots and quotients IEEE (correctly rounded): the
same words on every host. The loops are over series terms of one scalar, never over data. No module state.
"""
from std.math import sqrt, fma, tanh
from std.memory import bitcast
from checks.numerics import identical_mul64, identical_exp64, identical_log64, identical_pow64
from checks.mode_policy import ROW_VENDOR_MATH

#: The alternatives, as the statistics units and doors spell them (x_prep/stats_tests.mojo ST_ALT_* are these).
comptime TAIL_TWO_SIDED = 0
comptime TAIL_LESS = 1
comptime TAIL_GREATER = 2

comptime _EPS = 1.0e-16
comptime _TINY = 1.0e-300
comptime _TERMS = 1000
#: NR's beta continued fraction needs O(sqrt(max(a, b))) terms; this bound covers a = 1e7 (2e7 degrees of freedom)
comptime _BETA_TERMS = 20000
comptime _LOG_SQRT_2PI = 0.91893853320467274178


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
    """log Gamma(a) for a > 0 (Lanczos, g = 7)."""
    var c: List[Float64] = [
        0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
        12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
    ]
    var x = a - 1.0
    var s = c[0]
    for k in range(1, 9):  # small-loop(the nine Lanczos coefficients)
        s += c[k] / (x + Float64(k))
    var t = x + 7.5
    return _LOG_SQRT_2PI + _mul(x + 0.5, identical_log64(t)) - t + identical_log64(s)


def upper_gamma_q(a: Float64, x: Float64) -> Float64:
    """Q(a, x) for a > 0, x >= 0."""
    if not (x > 0.0):
        return 1.0
    var front = _mul(a, identical_log64(x)) - x - log_gamma(a)
    if x < a + 1.0:
        # P by its series; Q = 1 - P
        var term = 1.0 / a
        var total = term
        var ap = a
        for _ in range(_TERMS):  # small-loop(series terms of one scalar)
            ap += 1.0
            term = _mul(term, x / ap)
            total += term
            if abs(term) < _mul(abs(total), _EPS):
                break
        var p = _mul(total, identical_exp64(front))
        return 1.0 - p if p < 1.0 else 0.0
    # Q by its continued fraction (modified Lentz)
    var b = x + 1.0 - a
    var c = 1.0 / _TINY
    var d = 1.0 / b
    var h = d
    for i in range(1, _TERMS + 1):  # small-loop(continued-fraction terms of one scalar)
        var an = -_mul(Float64(i), Float64(i) - a)
        b += 2.0
        d = _mul(an, d) + b
        if abs(d) < _TINY:
            d = _TINY
        c = b + an / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        var delta = _mul(d, c)
        h = _mul(h, delta)
        if abs(delta - 1.0) < _EPS:
            break
    return _mul(identical_exp64(front), h)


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


def _betacf(a: Float64, b: Float64, x: Float64) -> Float64:
    """NR 6.4 `betacf`: the continued fraction of I_x(a, b) (modified Lentz)."""
    var qab = a + b
    var qap = a + 1.0
    var qam = a - 1.0
    var c = 1.0
    var d = 1.0 - _mul(qab, x) / qap
    if abs(d) < _TINY:
        d = _TINY
    d = 1.0 / d
    var h = d
    for m in range(1, _BETA_TERMS + 1):  # small-loop(continued-fraction terms of one scalar)
        var fm = Float64(m)
        var m2 = 2.0 * fm
        var aa = _mul(_mul(fm, b - fm), x) / _mul(qam + m2, a + m2)
        d = 1.0 + _mul(aa, d)
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        h = _mul(h, _mul(d, c))
        aa = -_mul(_mul(a + fm, qab + fm), x) / _mul(a + m2, qap + m2)
        d = 1.0 + _mul(aa, d)
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        var delta = _mul(d, c)
        h = _mul(h, delta)
        if abs(delta - 1.0) < _EPS:
            break
    return h


def _beta_front(a: Float64, b: Float64, x: Float64, y: Float64) -> Float64:
    """x^a y^b / B(a, b)."""
    var lbt = (log_gamma(a + b) - log_gamma(a) - log_gamma(b)) + (_mul(a, identical_log64(x))
                                                                  + _mul(b, identical_log64(y)))
    return identical_exp64(lbt)


def betainc(a: Float64, b: Float64, x: Float64, y: Float64) -> Float64:
    """The regularized incomplete beta I_x(a, b) for a, b > 0, 0 <= x <= 1, with y = 1 - x formed exactly by the
    caller (so a tail near x = 1 keeps its digits)."""
    if not (x > 0.0):
        return 0.0
    if not (y > 0.0):
        return 1.0
    var bt = _beta_front(a, b, x, y)
    if x < (a + 1.0) / (a + b + 2.0):
        return _mul(bt, _betacf(a, b, x)) / a
    return 1.0 - _mul(bt, _betacf(b, a, y)) / b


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
    """log(1 + x) for x > -1 (Goldberg: log(u) x / (u - 1), u = 1 + x rounded, exact where u == 1)."""
    var u = 1.0 + x
    if u == 1.0:
        return x
    return _mul(identical_log64(u), x / (u - 1.0))


def expm1_64(x: Float64) -> Float64:
    """exp(x) - 1 (Kahan: (u - 1) x / log(u), u = exp(x), exact where u == 1)."""
    var u = identical_exp64(x)
    if u == 1.0:
        return x
    var um = u - 1.0
    if um == -1.0:
        return -1.0
    return _mul(um, x / identical_log64(u))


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
    """x with I_x(a, b) = p (NR 3rd ed. 6.4 `invbetai`: the starting value, then at most ten Halley steps of the
    float64 `betainc`)."""
    if not (p > 0.0):
        return 0.0
    if not (p < 1.0):
        return 1.0
    var a1 = a - 1.0
    var b1 = b - 1.0
    var x: Float64
    if a >= 1.0 and b >= 1.0:
        var pp = p if p < 0.5 else 1.0 - p
        var t = sqrt(-2.0 * identical_log64(pp))
        x = (2.30753 + _mul(t, 0.27061)) / (1.0 + _mul(t, 0.99229 + _mul(t, 0.04481))) - t
        if p < 0.5:
            x = -x
        var al = (_mul(x, x) - 3.0) / 6.0
        var h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0))
        var w = _mul(x, sqrt(al + h)) / h - _mul(1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0),
                                                   al + 5.0 / 6.0 - 2.0 / (3.0 * h))
        x = a / (a + _mul(b, identical_exp64(2.0 * w)))
    else:
        var lna = identical_log64(a / (a + b))
        var lnb = identical_log64(b / (a + b))
        var t = identical_exp64(_mul(a, lna)) / a
        var u = identical_exp64(_mul(b, lnb)) / b
        var w = t + u
        if p < t / w:
            x = identical_pow64(_mul(_mul(a, w), p), 1.0 / a)
        else:
            x = 1.0 - identical_pow64(_mul(_mul(b, w), 1.0 - p), 1.0 / b)
    var afac = log_gamma(a + b) - log_gamma(a) - log_gamma(b)
    for j in range(10):  # small-loop(Halley steps of one scalar, NR's bound)
        if x == 0.0 or x == 1.0:
            return x
        var err = betainc(a, b, x, 1.0 - x) - p
        var t = identical_exp64(_mul(a1, identical_log64(x)) + _mul(b1, identical_log64(1.0 - x)) + afac)
        var u = err / t
        var corr = _mul(u, a1 / x - b1 / (1.0 - x))
        # lane w102-census-rest (2026-12-14, census cpc1-0022 LINE :357, fused 1/0, the student_ppf allow entry): the
        # half is exact (or, for a subnormal corr, below ulp(1)/2), so the word is the same fused or not; pinned so
        # the census needs no allow entry. Bits unchanged.
        var step = u / (1.0 - _mul(0.5, corr if corr < 1.0 else 1.0))
        x -= step
        if x <= 0.0:
            x = 0.5 * (x + step)
        if x >= 1.0:
            x = 0.5 * (x + step + 1.0)
        if abs(step) < _mul(1.0e-8, x) and j > 0:
            break
    return x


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
