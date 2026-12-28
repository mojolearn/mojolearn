# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DISTRIBUTION FUNCTIONS UNDER THEIR SPECIAL-FUNCTION NAMES, THE BOX-COX MAPS AND A FEW NUMBERS over binary64 words (lane
w766, 2026-12-23), one body each for the host loop and every kernel.

  bdtr, nbdtr, pdtr and their complements and inverses   the incomplete beta and gamma functions of core/tails_d64.mojo,
                   called with the arguments scipy.special documents; nothing is computed twice here
  kolmogorov       the alternating series from 1 on, its theta transform below; smirnov the Birnbaum-Tingey sum, each term
                   in logarithms (above 128 samples in logarithms no larger than n d); kolmogi and smirnovi halve the interval to float64's resolution
                   (one body: x_prep's Kolmogorov-Smirnov tests take `sx_kolmogorov` and `smirnov_sum[True]`)
  owens_t          the integral of exp(-h^2 (1 + x^2) / 2) / (1 + x^2) over [0, a] for a <= 1 by Gauss-Legendre panels of 16
                   nodes, each at most 3 / h long; a > 1 by T(h, a) = (Q(h) + Q(a h)) / 2 - Q(h) Q(a h) - T(a h, 1 / a)
  boxcox and its kin   through expm1 and log1p, so nothing is lost beside lambda = 0
  zetac            zeta(x, 2) above 1, where zeta(x) - 1 would lose its digits
  wrightomega      omega + log(omega) = x by the third-order step of Fritsch, Shafer and Crowley (1973)
  lambertw         SciPy's starts (the branch point's series, a rational fit, the logarithms) and Halley's steps to tol
  bernoulli, euler   from zeta(k) and the Dirichlet beta function; an Euler number, a whole one, is exact below 2^53

THE CAPS: smirnov's sum one term a sample, 10^6 (NaN past it); the halvings 200; Halley's steps 100, NaN where they have
not converged, as SciPy; the products of bernoulli and euler end where they are infinite (some 260 terms). No state, no
allocation, no launch."""
from std.memory import bitcast
from core.atan_d64 import datan_pos
from core.d64_math import D64_PI
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfloor, dfma,
    dfrom_int, dge, dgt, disnan, dle, dlog, dlt, dmax, dmin, dmul, dneg, dpow, dsqrt, dsub, dto_int,
)
from core.special_d64 import (
    sd_expm1, sd_log1p, sd_log1p_core, sd_ndtr, sd_ndtr_held, sd_zeta, sd_zeta_riemann, _sd_is_inf, _sd_is_integer,
)
from core.tails_d64 import (
    _d_stirling_tail, d_beta_side, d_betaincinv, d_betainccinv, d_gamma_side, d_gammainccinv,
)
from core.z64_words import Z64, z_div as _div, z_exp as _exp, z_log as _log, z_mul as _mul, z_size as _size

comptime Pair = Z64

comptime _0_01 = bitcast[DType.uint64](Float64(0.01))
comptime _0_8 = bitcast[DType.uint64](Float64(0.8))
comptime _0_3 = bitcast[DType.uint64](Float64(0.3))
comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _THREE_QUARTERS = bitcast[DType.uint64](Float64(0.75))
comptime _1_5 = bitcast[DType.uint64](Float64(1.5))
comptime _2_5 = bitcast[DType.uint64](Float64(2.5))
comptime _0_2 = bitcast[DType.uint64](Float64(0.2))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _NINE = bitcast[DType.uint64](Float64(9.0))
comptime _TWENTY = bitcast[DType.uint64](Float64(20.0))
comptime _50 = bitcast[DType.uint64](Float64(50.0))
comptime _MILLION = bitcast[DType.uint64](Float64(1.0e6))
comptime _1E20 = bitcast[DType.uint64](Float64(1.0e20))
comptime _TWO_THIRDS = bitcast[DType.uint64](Float64(2.0 / 3.0))
comptime _THIRD = bitcast[DType.uint64](Float64(1.0 / 3.0))
comptime _TWO_PI = bitcast[DType.uint64](Float64(6.283185307179586))
comptime _INV_TWO_PI = bitcast[DType.uint64](Float64(0.15915494309189535))
comptime _TWO_OVER_PI = bitcast[DType.uint64](Float64(0.6366197723675814))
comptime _SQRT_TWO_PI = bitcast[DType.uint64](Float64(2.5066282746310002))
#: -pi^2 / 8
comptime _THETA = bitcast[DType.uint64](Float64(-1.2337005501361697))
comptime _LOG_MAX = bitcast[DType.uint64](Float64(709.78))
#: lambda below which a Box-Cox map is its limit, and the square of what a product adds to 1
comptime _NO_LAMBDA = bitcast[DType.uint64](Float64(1.0e-19))
comptime _1EM17 = bitcast[DType.uint64](Float64(1.0e-17))
comptime _1EM154 = bitcast[DType.uint64](Float64(1.0e-154))
comptime _2_53 = UInt64(0x4340000000000000)
#: e, what the word above leaves of it, and 1 / e
comptime _E = bitcast[DType.uint64](Float64(2.718281828459045))
comptime _E_LOW = bitcast[DType.uint64](Float64(1.4456468917292502e-16))
comptime _INV_E = bitcast[DType.uint64](Float64(0.36787944117144233))
#: the rational fit of W_0 near 0 (Lambert's series, of order (2, 2)): 1 + 1.9 z + 17/60 z^2 over 1 + 2.9 z + 101/60 z^2
comptime _1_9 = bitcast[DType.uint64](Float64(1.9))
comptime _2_9 = bitcast[DType.uint64](Float64(2.9))
comptime _17_60 = bitcast[DType.uint64](Float64(17.0 / 60.0))
comptime _101_60 = bitcast[DType.uint64](Float64(101.0 / 60.0))
#: the nodes above the middle of the 16-point Gauss-Legendre rule on [-1, 1] and their weights (A&S table 25.4)
comptime _X0 = bitcast[DType.uint64](Float64(0.09501250983763744))
comptime _X1 = bitcast[DType.uint64](Float64(0.2816035507792589))
comptime _X2 = bitcast[DType.uint64](Float64(0.45801677765722737))
comptime _X3 = bitcast[DType.uint64](Float64(0.6178762444026438))
comptime _X4 = bitcast[DType.uint64](Float64(0.755404408355003))
comptime _X5 = bitcast[DType.uint64](Float64(0.8656312023878318))
comptime _X6 = bitcast[DType.uint64](Float64(0.9445750230732326))
comptime _X7 = bitcast[DType.uint64](Float64(0.9894009349916499))
comptime _W0 = bitcast[DType.uint64](Float64(0.1894506104550685))
comptime _W1 = bitcast[DType.uint64](Float64(0.18260341504492358))
comptime _W2 = bitcast[DType.uint64](Float64(0.16915651939500254))
comptime _W3 = bitcast[DType.uint64](Float64(0.14959598881657674))
comptime _W4 = bitcast[DType.uint64](Float64(0.12462897125553388))
comptime _W5 = bitcast[DType.uint64](Float64(0.09515851168249279))
comptime _W6 = bitcast[DType.uint64](Float64(0.062253523938647894))
comptime _W7 = bitcast[DType.uint64](Float64(0.027152459411754095))


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


# ---------------------------------------------------------------- the discrete distributions


@always_inline
def _no_probability(p: D64) -> Bool:
    return disnan(p) or dlt(p, D64_ZERO) or dgt(p, D64_ONE)


def sx_bdtr(k_in: D64, n_in: D64, p: D64, upper: D64) -> D64:
    """The binomial distribution's sum of the terms 0 .. floor(k) of n trials, or of the terms above (`upper` not 0). NaN for
    n < floor(k), p outside [0, 1], k < 0 (the upper sum is 1 there) and NaN."""
    if disnan(k_in) or disnan(n_in) or _sd_is_inf(k_in) or _sd_is_inf(n_in) or _no_probability(p):
        return D64_NAN
    var above = not deq(upper, D64_ZERO)
    var k = dfloor(k_in)
    var n = dfloor(n_in)
    if dlt(n, k):
        return D64_NAN
    if dlt(k, D64_ZERO):
        return D64_ONE if above else D64_NAN
    if deq(k, n):
        return D64_ZERO if above else D64_ONE
    var rest = dsub(n, k)
    if deq(k, D64_ZERO):
        var level = dmul(rest, sd_log1p(dneg(p)))
        return dneg(sd_expm1(level)) if above else dexp(level)
    var q = dsub(D64_ONE, p)
    # (`d_betainc` above, `d_betaincc` else: the one arm of the two)
    return d_beta_side(dadd(k, D64_ONE), rest, p, q, not above)


def sx_bdtri(k_in: D64, n_in: D64, y: D64) -> D64:
    """The probability p at which the binomial sum of the terms 0 .. floor(k) of n trials is y."""
    if disnan(k_in) or disnan(n_in) or _sd_is_inf(k_in) or _sd_is_inf(n_in) or _no_probability(y):
        return D64_NAN
    var k = dfloor(k_in)
    var n = dfloor(n_in)
    if dlt(k, D64_ZERO) or dle(n, k):
        return D64_NAN
    var rest = dsub(n, k)
    if deq(k, D64_ZERO):
        return dneg(sd_expm1(ddiv(dlog(y), rest)))
    return d_betainccinv(dadd(k, D64_ONE), rest, y)


def sx_nbdtr(k_in: D64, n_in: D64, p: D64, upper: D64) -> D64:
    """The negative binomial distribution's sum of the terms 0 .. floor(k): the probability of at most k failures before the
    n-th success; `upper` not 0: of more."""
    if disnan(k_in) or disnan(n_in) or _sd_is_inf(k_in) or _sd_is_inf(n_in) or _no_probability(p):
        return D64_NAN
    var k = dfloor(k_in)
    var n = dfloor(n_in)
    if dlt(k, D64_ZERO) or not dgt(n, D64_ZERO):
        return D64_NAN
    var q = dsub(D64_ONE, p)
    return d_beta_side(n, dadd(k, D64_ONE), p, q, not deq(upper, D64_ZERO))


def sx_nbdtri(k_in: D64, n_in: D64, y: D64) -> D64:
    """The probability p at which `sx_nbdtr` is y."""
    if disnan(k_in) or disnan(n_in) or _sd_is_inf(k_in) or _sd_is_inf(n_in) or _no_probability(y):
        return D64_NAN
    var k = dfloor(k_in)
    var n = dfloor(n_in)
    if dlt(k, D64_ZERO) or not dgt(n, D64_ZERO):
        return D64_NAN
    return d_betaincinv(n, dadd(k, D64_ONE), y)


def sx_pdtr(k_in: D64, m: D64, upper: D64) -> D64:
    """The Poisson distribution's sum of the terms 0 .. floor(k) at the mean m, or of the terms above (`upper` not 0)."""
    if disnan(k_in) or disnan(m) or dlt(k_in, D64_ZERO) or dlt(m, D64_ZERO):
        return D64_NAN
    var above = not deq(upper, D64_ZERO)
    if deq(m, D64_ZERO) or k_in == D64_INF:
        return D64_ZERO if above else D64_ONE
    var shape = dadd(dfloor(k_in), D64_ONE)
    return d_gamma_side(shape, m, not above)


def sx_pdtri(k: D64, y: D64) -> D64:
    """The mean m at which `sx_pdtr` is y, 0 <= y < 1."""
    if disnan(k) or dlt(k, D64_ZERO) or _no_probability(y) or deq(y, D64_ONE):
        return D64_NAN
    return d_gammainccinv(dadd(dfloor(k), D64_ONE), y)


# ---------------------------------------------------------------- Kolmogorov and Smirnov


@always_inline
def _kolmogorov_below(x: D64, square: D64) -> D64:
    """The limit law's lower tail at 0 < x <= 1 (`square` x^2), by the theta transform: every term positive."""
    var total = D64_ZERO
    var e = ddiv(_THETA, square)
    for k in range(1, 6):  # small-loop(the series: its fifth term is below exp(-90))
        var odd = 2 * k - 1
        total = dadd(total, dexp(dmul(dfrom_int(odd * odd), e)))
    return ddiv(dmul(_SQRT_TWO_PI, total), x)


def sx_kolmogorov(x: D64) -> D64:
    """2 sum_k (-1)^(k-1) exp(-2 k^2 x^2), the limit law's upper tail; 1 for x <= 0. Below 1 one less its theta transform."""
    if disnan(x):
        return D64_NAN
    if not dgt(x, D64_ZERO):
        return D64_ONE
    var square = dmul(x, x)
    if dlt(x, D64_ONE):
        return dmax(D64_ZERO, dsub(D64_ONE, _kolmogorov_below(x, square)))
    var total = D64_ZERO
    for k in range(1, 6):  # small-loop(the series: its fifth term is below exp(-50))
        var term = dexp(dmul(dfrom_int(-2 * k * k), square))
        total = dadd(total, term) if (k & 1) != 0 else dsub(total, term)
    return dmin(D64_ONE, dmul(D64_TWO, total))


def sx_kolmogi(p: D64) -> D64:
    """The x at which `sx_kolmogorov` is p: +inf at 0, 0 at 1, NaN outside [0, 1]."""
    if _no_probability(p):
        return D64_NAN
    if deq(p, D64_ZERO):
        return D64_INF
    if deq(p, D64_ONE):
        return D64_ZERO
    # above 1/2 the lower tail is held against 1 - p, which is exact: the upper one there is 1 less it, and near 1 has lost the
    # digits that tell the places apart (the upper tail is 0.27 at 1, so the place is below 1)
    var low_side = dgt(p, D64_HALF)
    var rest = dsub(D64_ONE, p)
    var lo = D64_ZERO
    var hi = D64_ONE if low_side else _TWENTY
    for _ in range(200):  # small-loop(the halvings: some sixty)
        var middle = dmul(D64_HALF, dadd(lo, hi))
        if dle(middle, lo) or dge(middle, hi):
            break
        if (dlt(_kolmogorov_below(middle, dmul(middle, middle)), rest) if low_side else dgt(sx_kolmogorov(middle), p)):
            lo = middle
        else:
            hi = middle
    return dmul(D64_HALF, dadd(lo, hi))


# SMIRNOV'S SUM HAS TWO FORMS, one chosen once a call by n (lane w841). Up to _SMIRNOV_FEW samples a term is the exponential of log C(n, j),
# added up term by term, and two powers' logarithms: numbers of up to 0.7 n, whose rounding grows as n^(3/2): 13 digits at n = 128,
# but 12 at 1000, 9 at 10^5 and 7 at 10^6. Above it (`_smirnov_many`) a term is the binomial probability of j at j / n by Stirling's series
# times e^(j log(1 + n x / j) + (n - j) log(1 - n x / (n - j))): the largest number in an exponent is n x, so a term errs by some
# 3e-16 n x at most, and the sum holds 12 digits at least wherever the answer is above 1e-10, n up to 10^6 (n x is then below 3400), and 13
# at n = 10^5, d = 0.003 (n x = 300). Past 10^6 the
# callers take SciPy's route, an expansion in the place of the sum (SMIRNOV_MAX_COMPUTE_N of cephes' kolmogorov.c;
# core/contin_laws_integral.mojo `_smirnov_long`, one order further than SciPy's); below it SciPy sums too, each binomial coefficient
# held as a fraction and an exponent.
comptime _SMIRNOV_FEW = 128
#: the terms at either end whose Stirling series would not be the logarithm of a factorial to rounding
comptime _SMIRNOV_EDGE = 10


@always_inline
def _smirnov_part[SLOPE: Bool](term: D64, up: D64, down: D64, x: D64, reach: D64) -> D64:
    """A term j >= 1 of Smirnov's sum, or minus its slope in x (SLOPE): the term times n x / (up down) + 1 / up - 1 / x, up = x + j / n,
    down = 1 - up, reach = n x: (n - j) / down - (j - 1) / up without their difference."""
    comptime if SLOPE:
        return dmul(term, dsub(ddiv(dadd(D64_ONE, ddiv(reach, down)), up), ddiv(D64_ONE, x)))
    else:
        return term


def _smirnov_many[ONE_PEAK: Bool, SLOPE: Bool](n: Int, x: D64) -> D64:
    """`smirnov_sum` for n above _SMIRNOV_FEW: the first and the last nine terms by their few factors, the others by Stirling's series."""
    var count = dfrom_int(n)
    var reach = dmul(count, x)
    var own = dlog(x)
    var fall = sd_log1p_core(dneg(x))
    var total = dmul(count, dexp(dmul(dfrom_int(n - 1), fall))) if SLOPE else dexp(dmul(count, fall))  # j = 0
    var last = total
    var past = dto_int(dfloor(reach))  # the terms with n - j > n x: j < n - past
    var level = D64_ZERO  # log C(n, j)
    for j in range(1, min(_SMIRNOV_EDGE, n - past)):  # small-loop(nine terms)
        var at = dfrom_int(j)
        level = dadd(level, dlog(ddiv(dfrom_int(n - j + 1), at)))
        var up = ddiv(dadd(at, reach), count)
        var e = dadd(dadd(level, own), dmul(dfrom_int(j - 1), dlog(up)))
        var term = dexp(dadd(e, dmul(dfrom_int(n - j), sd_log1p_core(dneg(up)))))
        total = dadd(total, _smirnov_part[SLOPE](term, up, dsub(D64_ONE, up), x, reach))
        last = term
    # x sqrt(n / (2 pi)) e^delta(n), once
    var front = dmul(dmul(x, dsqrt(dmul(count, _INV_TWO_PI))), dexp(_d_stirling_tail(count)))
    for j in range(_SMIRNOV_EDGE, min(n - _SMIRNOV_EDGE + 1, n - past)):  # small-loop(one term a sample: at most 10^6)
        var at = dfrom_int(j)
        var rest = dfrom_int(n - j)
        var up = ddiv(dadd(at, reach), count)
        var e = dadd(dmul(at, sd_log1p_core(ddiv(reach, at))), dmul(rest, sd_log1p_core(dneg(ddiv(reach, rest)))))
        e = dsub(e, dadd(_d_stirling_tail(at), _d_stirling_tail(rest)))
        var term = ddiv(dmul(front, dexp(e)), dmul(up, dsqrt(dmul(at, rest))))
        total = dadd(total, _smirnov_part[SLOPE](term, up, ddiv(dsub(rest, reach), count), x, reach))
        comptime if ONE_PEAK:
            if dlt(term, last) and dle(dmul(term, rest), dmul(_1EM17, total)):
                return dmin(D64_ONE, total)
            last = term
    # the last ones, k = n - j below ten and above n x: C(n, k) x (1 + x - k / n)^(n - k - 1) (k / n - x)^k
    level = D64_ZERO
    for k in range(1, _SMIRNOV_EDGE if past < _SMIRNOV_EDGE - 1 else 1):  # small-loop(nine terms, none for n x >= 9)
        level = dadd(level, dlog(ddiv(dfrom_int(n - k + 1), dfrom_int(k))))
        if k > past:
            var down = ddiv(dsub(dfrom_int(k), reach), count)
            var e = dadd(dadd(level, own), dmul(dfrom_int(n - k - 1), sd_log1p_core(dneg(down))))
            var term = dexp(dadd(e, dmul(dfrom_int(k), dlog(down))))
            total = dadd(total, _smirnov_part[SLOPE](term, dsub(D64_ONE, down), down, x, reach))
    return total if SLOPE else dmin(D64_ONE, total)


def smirnov_sum[ONE_PEAK: Bool = False, SLOPE: Bool = False](n: Int, x: D64) -> D64:
    """x sum_j C(n, j) (x + j / n)^(j - 1) (1 - x - j / n)^(n - j) over j <= n (1 - x), 0 < x < 1, or minus its slope in x (SLOPE).
    ONE_PEAK: the caller knows that the terms rise once and fall (the Kolmogorov-Smirnov tests' region, x_prep/scorecard.mojo): the
    sum ends where they fall and all that are left could not add 1e-17 of it."""
    if n > _SMIRNOV_FEW:
        return _smirnov_many[ONE_PEAK, SLOPE](n, x)
    var count = dfrom_int(n)
    var reach = dmul(count, x)
    var level = D64_ZERO  # log C(n, j)
    var fall = sd_log1p_core(dneg(x))
    var total = dmul(count, dexp(dmul(dfrom_int(n - 1), fall))) if SLOPE else dexp(dmul(count, fall))  # j = 0
    var own = dlog(x)
    var last = total
    for j in range(1, n + 1):  # small-loop(one term a sample: at most _SMIRNOV_FEW)
        var at = dfrom_int(j)
        level = dadd(level, dlog(ddiv(dfrom_int(n - j + 1), at)))
        var up = dadd(x, ddiv(at, count))
        var down = dsub(D64_ONE, up)
        if not dgt(down, D64_ZERO):
            break
        var e = dadd(dadd(level, own), dmul(dfrom_int(j - 1), dlog(up)))
        var term = dexp(dadd(e, dmul(dfrom_int(n - j), dlog(down))))
        total = dadd(total, _smirnov_part[SLOPE](term, up, down, x, reach))
        comptime if ONE_PEAK:
            if dlt(term, last) and dle(dmul(term, dfrom_int(n - j)), dmul(_1EM17, total)):
                break
            last = term
    return total if SLOPE else dmin(D64_ONE, total)


@always_inline
def _is_sample_size(n: D64) -> Bool:
    return _sd_is_integer(n) and dgt(n, D64_ZERO) and dle(n, _MILLION)


def sx_smirnov(n: D64, d: D64) -> D64:
    """The probability that the largest one-sided distance of n samples' distribution function is d or more, 0 <= d <= 1. NaN
    for an n that is no whole number in [1, 10^6] and outside the interval."""
    if not _is_sample_size(n) or _no_probability(d):
        return D64_NAN
    if deq(d, D64_ZERO):
        return D64_ONE
    if deq(d, D64_ONE):
        return D64_ZERO
    return smirnov_sum(dto_int(n), d)


def sx_smirnovi(n: D64, p: D64) -> D64:
    """The d at which `sx_smirnov` is p."""
    if not _is_sample_size(n) or _no_probability(p):
        return D64_NAN
    if deq(p, D64_ZERO):
        return D64_ONE
    if deq(p, D64_ONE):
        return D64_ZERO
    var size = dto_int(n)
    var lo = D64_ZERO
    var hi = D64_ONE
    for _ in range(200):  # small-loop(the halvings: some sixty)
        var middle = dmul(D64_HALF, dadd(lo, hi))
        if dle(middle, lo) or dge(middle, hi):
            break
        if dgt(smirnov_sum(size, middle), p):
            lo = middle
        else:
            hi = middle
    return dmul(D64_HALF, dadd(lo, hi))


# ---------------------------------------------------------------- Owen's T


@always_inline
def gl16_at(k: Int, mut x: D64, mut w: D64):
    """Node k of 0 .. 7 above the middle of the 16-point Gauss-Legendre rule into x, and its weight into w.

    TWO WORDS, NOT A TWO-WORD VECTOR (lane w952, 2026-12-26; AGENTS.md part 6). This was `gl16_node(k) -> Pair`: one of eight
    constant vectors chosen by the caller's loop variable. Not a repair of the Metal linker's
    memory: of the eleven distribution kernels that each took it past 4 GiB alone (2026-12-26), ten did not hold this function. The
    compares are the ones the vector form made, in their order."""
    if k < 4:
        if k == 0:
            x = _X0
            w = _W0
            return
        if k == 1:
            x = _X1
            w = _W1
            return
        if k == 2:
            x = _X2
            w = _W2
            return
        x = _X3
        w = _W3
        return
    if k == 4:
        x = _X4
        w = _W4
        return
    if k == 5:
        x = _X5
        w = _W5
        return
    if k == 6:
        x = _X6
        w = _W6
        return
    x = _X7
    w = _W7


def _owen_inside(h: D64, a: D64) -> D64:
    """T(h, a) for a finite h > 0 and 0 < a <= 1."""
    # past x = 9 / h the integrand is below exp(-40) of its value at 0
    var end = dmin(a, ddiv(_NINE, h))
    var panels = max(1, dto_int(dfloor(ddiv(dmul(end, h), _THREE))) + 1)
    var half = ddiv(dmul(D64_HALF, end), dfrom_int(panels))
    var hh = dneg(dmul(D64_HALF, dmul(h, h)))
    var total = D64_ZERO
    for i in range(panels):  # small-loop(at most four panels)
        var middle = dmul(half, dfrom_int(2 * i + 1))
        for k in range(8):  # small-loop(the rule's pairs of nodes)
            var gx = D64_ZERO
            var gw = D64_ZERO
            gl16_at(k, gx, gw)
            var off = dmul(half, gx)
            var one = dadd(middle, off)
            var two = dsub(middle, off)
            var oo = dmul(one, one)
            var tt = dmul(two, two)
            var sum = dadd(ddiv(dexp(dmul(hh, oo)), dadd(D64_ONE, oo)), ddiv(dexp(dmul(hh, tt)), dadd(D64_ONE, tt)))
            total = dadd(total, dmul(gw, sum))
    return dmul(dmul(dmul(half, total), dexp(hh)), _INV_TWO_PI)


def sx_owens_t(h_in: D64, a_in: D64) -> D64:
    """Owen's T(h, a) = 1 / (2 pi) int_0^a exp(-h^2 (1 + x^2) / 2) / (1 + x^2) dx, even in h and odd in a."""
    if disnan(h_in) or disnan(a_in):
        return D64_NAN
    var h = dabs(h_in)
    var a = dabs(a_in)
    var negative = dlt(a_in, D64_ZERO)
    if deq(a, D64_ZERO) or _sd_is_inf(h):
        return D64_ZERO
    if deq(h, D64_ZERO):
        return _signed(dmul(_INV_TWO_PI, datan_pos(a)), negative)
    if dle(a, D64_ONE):
        return _signed(_owen_inside(h, a), negative)
    var q = sd_ndtr_held(dneg(h))  # (h is the caller's, and T(h, a) is q / 2 at a large a: with its last places)
    if _sd_is_inf(a):
        return _signed(dmul(D64_HALF, q), negative)
    var ah = dmul(a, h)
    if _sd_is_inf(ah):
        return _signed(dmul(D64_HALF, q), negative)
    var qa = sd_ndtr(dneg(ah))  # (plain: a h is a rounded product)
    var value = dsub(dmul(D64_HALF, dadd(q, qa)), dmul(q, qa))
    return _signed(dsub(value, _owen_inside(ah, ddiv(D64_ONE, a))), negative)


# ---------------------------------------------------------------- the Box-Cox maps


def _box_cox(level: D64, lam: D64) -> D64:
    """(exp(lam level) - 1) / lam, level = log x or log(1 + x)."""
    if dlt(dabs(lam), _NO_LAMBDA):
        return level
    var e = dmul(lam, level)
    if dlt(e, _LOG_MAX):
        return ddiv(sd_expm1(e), lam)
    # the quotient may be finite where exp(e) is not
    return dsub(_signed(dexp(dsub(e, dlog(dabs(lam)))), dlt(lam, D64_ZERO)), ddiv(D64_ONE, lam))


def sx_boxcox(x: D64, lam: D64, form: D64) -> D64:
    """Form 0 the Box-Cox transform of x, 1 of 1 + x, 2 the inverse of the first and 3 of the second, at a real lambda. NaN
    where a logarithm's argument is below 0."""
    if disnan(x) or disnan(lam):
        return D64_NAN
    if deq(form, D64_ZERO):
        return D64_NAN if dlt(x, D64_ZERO) else _box_cox(dlog(x), lam)
    if deq(form, D64_ONE):
        return D64_NAN if dlt(x, dneg(D64_ONE)) else _box_cox(sd_log1p(x), lam)
    var one_less = deq(form, _THREE)
    if deq(lam, D64_ZERO):
        return sd_expm1(x) if one_less else dexp(x)
    var product = dmul(lam, x)
    if one_less and dlt(dabs(product), _1EM154):
        return x
    var level = ddiv(sd_log1p(product), lam)
    return sd_expm1(level) if one_less else dexp(level)


# ---------------------------------------------------------------- zeta - 1, omega, W


def sx_zetac(x: D64) -> D64:
    """zeta(x) - 1: +inf at 1, 0 at +inf, NaN at -inf and for NaN."""
    if dgt(x, D64_ONE):
        return D64_ZERO if x == D64_INF else sd_zeta(x, D64_TWO)
    return dsub(sd_zeta_riemann(x), D64_ONE)


def sx_wrightomega(x: D64) -> D64:
    """The w > 0 with w + log(w) = x: 0 at -inf, +inf at +inf."""
    if disnan(x):
        return D64_NAN
    if _sd_is_inf(x):
        return D64_INF if dgt(x, D64_ZERO) else D64_ZERO
    if dlt(x, dneg(_50)):
        return dexp(x)
    if dgt(x, _1E20):
        return x
    var w: D64
    if dlt(x, dneg(D64_TWO)):
        w = dexp(x)
    elif dlt(x, D64_ONE):
        w = dexp(dmul(_TWO_THIRDS, dsub(x, D64_ONE)))
    else:
        w = dadd(dsub(x, dlog(x)), ddiv(dlog(x), x))
    for _ in range(3):  # small-loop(the steps: each takes the digits to the fourth power)
        var r = dsub(dsub(x, w), dlog(w))
        var next = dadd(w, D64_ONE)
        var twice = dmul(dmul(D64_TWO, next), dadd(next, dmul(_TWO_THIRDS, r)))
        w = dmul(w, dadd(D64_ONE, dmul(ddiv(r, next), ddiv(dsub(twice, r), dsub(twice, dmul(D64_TWO, r))))))
    return w


def sx_lambertw(re: D64, im: D64, k_in: D64, tol: D64) -> Pair:
    """W_k(z), the solution w of w exp(w) = z on branch k (the whole part of `k_in`), of a complex z: Halley's steps until one
    is within tol of the value. At z = 0 0 on branch 0, -inf on the others; NaN where 100 steps do not converge."""
    if disnan(re) or disnan(im) or disnan(k_in) or _sd_is_inf(k_in):
        return Pair(D64_NAN, D64_NAN)
    var k = dfloor(k_in) if not dlt(k_in, D64_ZERO) else dneg(dfloor(dneg(k_in)))
    var principal = deq(k, D64_ZERO)
    if _sd_is_inf(re) or _sd_is_inf(im):
        if re == D64_NEG_INF:
            return Pair(D64_INF, dadd(dmul(_TWO_PI, k), D64_PI))
        return Pair(D64_INF, dmul(_TWO_PI, k))
    if deq(re, D64_ZERO) and deq(im, D64_ZERO):
        return Pair(D64_ZERO, D64_ZERO) if principal else Pair(D64_NEG_INF, D64_ZERO)
    var z = Pair(re, im)
    var w: Pair
    var lower = deq(k, dneg(D64_ONE))
    # e z + 1, its real part in one rounding: it is what is left of z beside the branch point -1 / e
    var gap = Pair(dadd(dfma(_E, re, D64_ONE), dmul(_E_LOW, re)), dmul(_E, im))
    if principal and dlt(_size(Pair(dadd(re, _INV_E), im)), _0_3):
        # -1 + p - p^2 / 3, p = sqrt(2 (e z + 1))
        var square = Pair(dmul(D64_TWO, gap[0]), dmul(D64_TWO, gap[1]))
        var size = _size(square)
        var p_re = dsqrt(dmul(D64_HALF, dmax(D64_ZERO, dadd(size, square[0]))))
        # (left of the branch point the cut's side is the sign of the imaginary part, a zero's too)
        var p_im = _signed(dsqrt(dmul(D64_HALF, dmax(D64_ZERO, dsub(size, square[0])))), (im >> UInt64(63)) != UInt64(0))
        var p = Pair(p_re, p_im)
        if deq(size, D64_ZERO):
            return Pair(dneg(D64_ONE), D64_ZERO)
        w = Pair(dsub(dadd(dneg(D64_ONE), p[0]), dmul(_THIRD, square[0])), dsub(p[1], dmul(_THIRD, square[1])))
    elif (principal and dlt(dneg(D64_ONE), re) and dlt(re, _1_5) and dlt(dabs(im), D64_ONE)
            and dlt(dsub(dneg(dmul(_2_5, dabs(im))), _0_2), re)):
        var zz = _mul(z, z)
        var top = Pair(dadd(dadd(D64_ONE, dmul(_1_9, re)), dmul(_17_60, zz[0])), dadd(dmul(_1_9, im), dmul(_17_60, zz[1])))
        var under = Pair(
            dadd(dadd(D64_ONE, dmul(_2_9, re)), dmul(_101_60, zz[0])), dadd(dmul(_2_9, im), dmul(_101_60, zz[1])))
        w = _div(_mul(z, top), under)
    elif lower and deq(im, D64_ZERO) and dlt(re, D64_ZERO) and dle(dneg(re), _INV_E):
        if dlt(gap[0], _QUARTER):
            # beside the branch point the other root: -1 - p - p^2 / 3
            if not dgt(gap[0], D64_ZERO):
                return Pair(dneg(D64_ONE), D64_ZERO)
            var square = dmul(D64_TWO, gap[0])
            w = Pair(dsub(dsub(dneg(D64_ONE), dsqrt(square)), dmul(_THIRD, square)), D64_ZERO)
        else:
            var level = dlog(dneg(re))
            w = Pair(dsub(level, dlog(dneg(level))), D64_ZERO)
    else:
        w = _log(z)
        w = Pair(w[0], dadd(w[1], dmul(_TWO_PI, k)))
        if dgt(_size(w), _0_3):
            var more = _log(w)
            w = Pair(dsub(w[0], more[0]), dsub(w[1], more[1]))
    # Halley, on whichever of w exp(w) - z and w - z exp(-w) keeps its exponential small
    var grows = not dlt(w[0], D64_ZERO)
    for _ in range(100):  # small-loop(Halley's steps of one scalar: some four)
        var next: Pair
        var one = Pair(dadd(w[0], D64_ONE), w[1])
        var two = Pair(dadd(w[0], D64_TWO), w[1])
        if grows:
            var back = _mul(z, _exp(Pair(dneg(w[0]), dneg(w[1]))))
            var f = Pair(dsub(w[0], back[0]), dsub(w[1], back[1]))
            var bend = _div(_mul(two, f), Pair(dmul(D64_TWO, one[0]), dmul(D64_TWO, one[1])))
            next = _div(f, Pair(dsub(one[0], bend[0]), dsub(one[1], bend[1])))
        else:
            var e = _exp(w)
            var f = _mul(w, e)
            f = Pair(dsub(f[0], z[0]), dsub(f[1], z[1]))
            var bend = _div(_mul(two, f), Pair(dmul(D64_TWO, one[0]), dmul(D64_TWO, one[1])))
            var slope = _mul(e, one)
            next = _div(f, Pair(dsub(slope[0], bend[0]), dsub(slope[1], bend[1])))
        if deq(one[0], D64_ZERO) and deq(one[1], D64_ZERO):
            return w
        w = Pair(dsub(w[0], next[0]), dsub(w[1], next[1]))
        if dle(_size(next), dmul(tol, _size(w))):
            return w
    return Pair(D64_NAN, D64_NAN)


# ---------------------------------------------------------------- the Bernoulli and Euler numbers


def sx_bernoulli(i: Int) -> D64:
    """B_i with B_1 = -1/2: 2 (-1)^(i/2 + 1) i! zeta(i) / (2 pi)^i for an even i >= 2."""
    if i == 0:
        return D64_ONE
    if i == 1:
        return dneg(D64_HALF)
    if (i & 1) != 0:
        return D64_ZERO
    var value = dmul(D64_TWO, sd_zeta_riemann(dfrom_int(i)))
    for j in range(1, i + 1):  # small-loop(the factors: it ends where the product is infinite)
        value = dmul(value, dmul(dfrom_int(j), _INV_TWO_PI))
        if _sd_is_inf(value):
            break
    return _signed(value, (i & 2) == 0)


def sx_euler(i: Int) -> D64:
    """E_i: 2 (-1)^(i/2) i! (2 / pi)^(i + 1) beta(i + 1) for an even i, beta(s) = 4^-s (zeta(s, 1/4) - zeta(s, 3/4)); whole, so
    exact below 2^53."""
    if i == 0:
        return D64_ONE
    if (i & 1) != 0:
        return D64_ZERO
    var s = dfrom_int(i + 1)
    var value = dsub(sd_zeta(s, _QUARTER), sd_zeta(s, _THREE_QUARTERS))
    value = dmul(dmul(value, dpow(_FOUR, dneg(s))), dmul(D64_TWO, _TWO_OVER_PI))
    if deq(value, D64_ZERO) or disnan(value) or _sd_is_inf(value):
        value = dmul(D64_TWO, _TWO_OVER_PI)  # 4^s has left float64's range, where beta is 1
    for j in range(1, i + 1):  # small-loop(the factors: it ends where the product is infinite)
        value = dmul(value, dmul(dfrom_int(j), _TWO_OVER_PI))
        if _sd_is_inf(value):
            break
    if dlt(value, _2_53):
        value = dfloor(dadd(value, D64_HALF))
    return _signed(value, (i & 2) != 0)
