# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GAMMA FUNCTION AND WHAT IS MADE OF IT, over binary64 words (lane w744, 2026-12-23): gamma, 1/gamma, beta and its
logarithm, the rising factorial, the binomial coefficient, the factorials and the multivariate log-gamma, one body each
for the host loop and every kernel (core/special_elem_eval.mojo calls them; AGENTS.md "One body per operation").

THE METHOD. x = 1 + n + mu, mu in [-1/2, 1/2]: 1/Gamma(1 + mu) is the power series core/d64_math.mojo `drgamma1p`, and
the |n| factors between are multiplied (or divided) in one fixed order. No logarithm and no exponential, so the error is
half a unit in the last place a factor, and at a whole number mu = 0, the series is exactly 1 and Gamma(n + 1) = n! is
the product 1 2 ... n: exact to 22!, as the factorial and the binomial need it. Past the float64 range of Gamma the
logarithm takes over: `dlgamma` and core/tails_d64.mojo `d_log_gamma_ratio`, which has no cancellation at a large shape.

THE EDGES are SciPy 1.18's (scipy/special/_basic.py for comb, perm and the factorials; the documented limits of gamma,
gammasgn and binom; the xsf sources are not in the installed package, so the remaining edges are the limits of the
published definitions): each function's docstring.

THE CAPS. Every loop is over the factors of one scalar and bounded: Gamma at 191 factors, a rising factorial at 4000 steps
(its product leaves float64's range within some 350, where the loop ends), a binomial coefficient at 514, the exact counts
where int64 is passed, a multifactorial where its product is infinite (171 factors at most), multigammaln at its dimension
(refused above 10^6). No state, no allocation, no launch.
"""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, D64_SIGN, dadd, dsub, dmul, ddiv, dexp,
    dlog, dfma, dpow, disnan, dlt, dle, dgt, dge, deq, dneg, dabs, dmax, dmin, dfloor, dfrom_int, dto_int,
)
from core.d64_math import D64_PI, drgamma1p, dsinpi
from core.special_d64 import sd_gammaln, sd_gammaln_pub, sd_lgamma1p, sd_log1p_core, _sd_is_integer, _sd_is_inf
from core.tails_d64 import d_log_gamma_ratio

#: Gamma overflows float64 above this (171.6243769563027)
comptime _GAMMA_MAX = bitcast[DType.uint64](Float64(171.6243769563027))
#: below it |Gamma| is under the smallest subnormal, and above _RGAMMA_MAX so is 1/Gamma
comptime _GAMMA_MIN = bitcast[DType.uint64](Float64(-190.0))
comptime _RGAMMA_MAX = bitcast[DType.uint64](Float64(180.0))
#: arguments up to here keep every product of gammas inside float64
comptime _DIRECT_MAX = bitcast[DType.uint64](Float64(170.0))
comptime _BIG = bitcast[DType.uint64](Float64(1.0e150))
comptime _1E8 = bitcast[DType.uint64](Float64(1.0e8))
comptime _TEN = bitcast[DType.uint64](Float64(10.0))
comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _LOG_PI = bitcast[DType.uint64](Float64(1.1447298858494002))
#: a rising factorial's steps before its terms have passed float64's range (a guard: see `sx_poch`)
comptime _POCH_STEPS = 4000
#: what an exact count answers instead of a number: an argument that is no whole number, or a count above the largest
#: int64 (or an argument above 2^53, which a float64 need not hold)
comptime SX_NOT_WHOLE = UInt64(1)
comptime SX_TOO_LARGE = UInt64(2)
comptime _I64_MAX = UInt64(0x7FFFFFFFFFFFFFFF)
comptime _2_53 = UInt64(0x4340000000000000)
#: C(n, k) with k <= n / 2 is above the largest float64 for every k past 514
comptime _BINOM_STEPS = 514


@always_inline
def sx_is_odd(x: D64) -> Bool:
    """x a whole number and odd (a float64 past 2^53 is even)."""
    return _sd_is_integer(x) and not _sd_is_integer(dmul(x, D64_HALF))


@always_inline
def _is_pole(x: D64) -> Bool:
    """x = 0, -1, -2, ...: a pole of Gamma."""
    return dle(x, D64_ZERO) and _sd_is_integer(x)


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


@always_inline
def _gamma_negative(x: D64) -> Bool:
    """Gamma(x) < 0 for a finite x that is no pole: x < 0 with an odd floor."""
    return dlt(x, D64_ZERO) and sx_is_odd(dfloor(x))


def _gamma_split(x: D64) -> SIMD[DType.uint64, 2]:
    """(mu, 1/Gamma(1 + mu)) of a finite |x| <= 200: mu = x - 1 - n, n = floor(x - 1/2) (`_gamma_steps`)."""
    var mu = dsub(x, dadd(dfloor(dsub(x, D64_HALF)), D64_ONE))
    var parts = drgamma1p(mu)
    return SIMD[DType.uint64, 2](mu, dadd(parts[0], dmul(mu, parts[1])))


@always_inline
def _gamma_steps(x: D64) -> Int:
    """n of x = 1 + n + mu."""
    return dto_int(dfloor(dsub(x, D64_HALF)))


def _gamma_direct(x: D64) -> D64:
    """Gamma(x) for a finite x in [_GAMMA_MIN, _GAMMA_MAX] that is no pole."""
    var s = _gamma_split(x)
    var n = _gamma_steps(x)
    var r = ddiv(D64_ONE, s[1])
    if n >= 0:
        for j in range(1, n + 1):  # small-loop(the factors 1 + mu .. n + mu of one scalar: at most 171)
            r = dmul(r, dadd(s[0], dfrom_int(j)))
        return r
    var p = D64_ONE
    for j in range(-n):  # small-loop(the factors mu, mu - 1, .. of one scalar: at most 191)
        p = dmul(p, dsub(s[0], dfrom_int(j)))
        if dgt(dabs(p), _BIG):
            r = ddiv(r, p)
            p = D64_ONE
    return ddiv(r, p)


def _rgamma_direct(x: D64) -> D64:
    """1 / Gamma(x) for a finite x in [_GAMMA_MIN, _RGAMMA_MAX]; 0 at a pole (a factor mu = 0)."""
    var s = _gamma_split(x)
    var n = _gamma_steps(x)
    var r = s[1]
    if n < 0:
        for j in range(-n):  # small-loop(the factors mu, mu - 1, .. of one scalar: at most 191)
            r = dmul(r, dsub(s[0], dfrom_int(j)))
        return r
    var p = D64_ONE
    for j in range(1, n + 1):  # small-loop(the factors 1 + mu .. n + mu of one scalar: at most 180)
        p = dmul(p, dadd(s[0], dfrom_int(j)))
        if dgt(p, _BIG):
            r = ddiv(r, p)
            p = D64_ONE
    return ddiv(r, p)


def sx_gamma(x: D64) -> D64:
    """Gamma(x): +inf at +0 and -inf at -0 (the side the pole is approached from), NaN at the negative integers, at -inf
    and for NaN, +inf above 171.62; the sign of Gamma kept where a negative x underflows."""
    if disnan(x) or x == D64_NEG_INF:
        return D64_NAN
    if deq(x, D64_ZERO):
        return D64_NEG_INF if (x & D64_SIGN) != 0 else D64_INF
    if dgt(x, _GAMMA_MAX):
        return D64_INF
    if _is_pole(x):
        return D64_NAN
    if dlt(x, _GAMMA_MIN):
        return _signed(D64_ZERO, _gamma_negative(x))
    return _gamma_direct(x)


def sx_rgamma(x: D64) -> D64:
    """1 / Gamma(x), entire: 0 at 0, -1, -2, ... and at +inf; NaN at -inf and for NaN."""
    if disnan(x) or x == D64_NEG_INF:
        return D64_NAN
    if deq(x, D64_ZERO):
        return x  # 1 / Gamma(x) is x + ... there: the zero keeps its sign, as in SciPy
    if _is_pole(x) or dgt(x, _RGAMMA_MAX):
        return D64_ZERO
    if dlt(x, _GAMMA_MIN):
        return _signed(D64_INF, _gamma_negative(x))
    return _rgamma_direct(x)


def sx_loggamma(x: D64) -> D64:
    """log Gamma(x) for a real x: `sd_gammaln_pub` for x >= 0, NaN below (the branch cut), as SciPy's real `loggamma`."""
    if dlt(x, D64_ZERO):
        return D64_NAN
    return sd_gammaln_pub(x)


def sx_gammasgn(x: D64) -> D64:
    """The sign of Gamma(x): 1 above 0, the sign of the zero at +-0, -1 between the poles where floor(x) is odd, NaN at the
    negative integers, at -inf and for NaN."""
    if disnan(x) or x == D64_NEG_INF:
        return D64_NAN
    if deq(x, D64_ZERO):
        return _signed(D64_ONE, (x & D64_SIGN) != 0)
    if _is_pole(x):
        return D64_NAN
    return _signed(D64_ONE, _gamma_negative(x))


# ---------------------------------------------------------------- beta


def _log_beta_pos(a: D64, b: D64) -> D64:
    """log B(a, b) for finite a, b > 0: log Gamma(b) - log(Gamma(a + b) / Gamma(a)), a the larger."""
    var hi = dmax(a, b)
    var lo = dmin(a, b)
    return dsub(sd_gammaln(lo), d_log_gamma_ratio(hi, lo))


@always_inline
def _beta_is_direct(a: D64, b: D64) -> Bool:
    return dle(dabs(a), _DIRECT_MAX) and dle(dabs(b), _DIRECT_MAX) and dle(dabs(dadd(a, b)), _DIRECT_MAX)


def _beta_direct(a: D64, b: D64) -> D64:
    """Gamma(a) Gamma(b) / Gamma(a + b), no argument a pole: the factor whose product with 1/Gamma(a + b) is nearer 1
    first, so no partial product leaves float64's range before the result does."""
    var ga = _gamma_direct(a)
    var gb = _gamma_direct(b)
    var r = _rgamma_direct(dadd(a, b))
    var pa = dmul(ga, r)
    var pb = dmul(gb, r)
    if dgt(dabs(dsub(dabs(pa), D64_ONE)), dabs(dsub(dabs(pb), D64_ONE))):
        return dmul(pb, ga)
    return dmul(pa, gb)


def _beta_value(a: D64, b: D64, logarithm: Bool) -> D64:
    """B(a, b), or log|B(a, b)|, for finite arguments that are no poles of Gamma."""
    if _beta_is_direct(a, b):
        if logarithm:
            var mu = dsub(a, D64_ONE)
            var nu = dsub(b, D64_ONE)
            var both = dadd(mu, nu)
            if dle(dmax(dabs(both), dmax(dabs(mu), dabs(nu))), D64_HALF):
                # beside a = b = 1, where B is 1 and its logarithm next to 0 (lane w869: betaln(1, 1.0000001) held ten digits of
                # B - 1): Gamma(a + b) = (1 + mu + nu) Gamma(1 + mu + nu), each logarithm with the digits of its small argument
                return dsub(dsub(dadd(sd_lgamma1p(mu), sd_lgamma1p(nu)), sd_lgamma1p(both)), sd_log1p_core(both))
        var direct = _beta_direct(a, b)
        return dlog(dabs(direct)) if logarithm else direct
    var value: D64
    if dgt(a, D64_ZERO) and dgt(b, D64_ZERO):
        value = _log_beta_pos(a, b)
        return value if logarithm else dexp(value)
    var c = dadd(a, b)
    if _is_pole(c):
        return D64_NEG_INF if logarithm else D64_ZERO
    var hi = dmax(a, b)
    var lo = dmin(a, b)
    if dge(c, _TEN):
        # hi large, lo < 0: log(Gamma(hi) / Gamma(hi + lo)) without the two large logarithms
        value = dadd(sd_gammaln(lo), d_log_gamma_ratio(c, dneg(lo)))
    else:
        value = dsub(dadd(sd_gammaln(a), sd_gammaln(b)), sd_gammaln(c))
    if logarithm:
        return value
    return _signed(dexp(value), (_gamma_negative(a) != _gamma_negative(b)) != _gamma_negative(c))


def sx_beta(a_in: D64, b_in: D64, logarithm: Bool) -> D64:
    """B(a, b) = Gamma(a) Gamma(b) / Gamma(a + b), or log|B|. At a whole number a <= 0: (-1)^b B(1 - a - b, b) for a whole
    number b > 0 with a + b <= 0 (the limit Cephes takes), else +inf; the same with a and b exchanged. 0 (log: -inf) when
    one argument is +inf and the other positive; NaN for another infinity and for NaN."""
    if disnan(a_in) or disnan(b_in):
        return D64_NAN
    if _sd_is_inf(a_in) or _sd_is_inf(b_in):
        if dgt(a_in, D64_ZERO) and dgt(b_in, D64_ZERO):
            return D64_NEG_INF if logarithm else D64_ZERO
        return D64_NAN
    var a = a_in
    var b = b_in
    var negative = False
    if _is_pole(a) or _is_pole(b):
        if not _is_pole(a):
            a = b_in
            b = a_in
        if not dgt(b, D64_ZERO) or not _sd_is_integer(b) or dgt(dadd(a, b), D64_ZERO):
            return D64_INF
        a = dsub(dsub(D64_ONE, a), b)
        negative = sx_is_odd(b)
    var value = _beta_value(a, b, logarithm)
    return value if logarithm else _signed(value, negative)


# ---------------------------------------------------------------- the rising factorial, the binomial coefficient


def _gamma_ratio(a: D64, am: D64, m: D64) -> D64:
    """Gamma(am) / Gamma(a), am = a + m, |m| < 1 (or what is left of a longer step), neither a pole."""
    if dle(dabs(a), _DIRECT_MAX) and dle(dabs(am), _DIRECT_MAX):
        return dmul(_gamma_direct(am), _rgamma_direct(a))
    if dge(a, _TEN) and dge(am, _TEN):
        if dgt(m, D64_ZERO):
            return dexp(d_log_gamma_ratio(a, m))
        return dexp(dneg(d_log_gamma_ratio(am, dneg(m))))
    return _signed(dexp(dsub(sd_gammaln(am), sd_gammaln(a))), _gamma_negative(a) != _gamma_negative(am))


def sx_poch(a: D64, m_in: D64) -> D64:
    """(a)_m = Gamma(a + m) / Gamma(a): the unit steps of m multiplied (or divided) out, last factor first, then the
    ratio of what is left (Cephes' scheme). +inf where only a + m is a pole of Gamma, 0 where only a is; NaN for NaN. A
    long product leaves float64's range within a few hundred steps, where the loop ends: the rest of the step gives the
    pole or the sign."""
    if disnan(a) or disnan(m_in) or _sd_is_inf(a):
        return D64_NAN
    if _sd_is_inf(m_in):
        return D64_INF if dgt(m_in, D64_ZERO) and dgt(a, D64_ZERO) else D64_NAN
    var m = m_in
    var am = dadd(a, m)  # formed once a step: the factor of this one and the pole test of the next
    var r = D64_ONE
    for _ in range(_POCH_STEPS):  # small-loop(the unit steps of one scalar)
        if dge(m, D64_ONE):
            if deq(am, D64_ONE):
                break
            m = dsub(m, D64_ONE)
            am = dadd(a, m)
            r = dmul(r, am)
        elif dle(m, dneg(D64_ONE)):
            if deq(am, D64_ZERO):
                break
            r = ddiv(r, am)
            m = dadd(m, D64_ONE)
            am = dadd(a, m)
        else:
            break
        if _sd_is_inf(r) or deq(r, D64_ZERO):
            break
    if deq(m, D64_ZERO):
        return r
    # what is left of the step decides the poles and the sign, also where the product has left float64's range
    var from_pole = _is_pole(a)
    var to_pole = _is_pole(am)
    if to_pole and not from_pole:
        return D64_INF
    if from_pole and not to_pole:
        return D64_ZERO
    if _sd_is_inf(r) or deq(r, D64_ZERO):
        return _signed(r, _gamma_negative(a) != _gamma_negative(am))
    return dmul(r, _gamma_ratio(a, am, m))


def _binom_product(n: D64, steps: Int) -> D64:
    """C(n, k) for a whole number 0 <= k = steps: c <- c f / i, f = n - (k - i), i = 1 .. k, taken as q f + r f / i with
    c = q i + r. Each factor is one difference with a whole number, so a tiny n keeps its digits (the last factor is n
    itself). For a whole number n every partial result is a binomial coefficient, so each quotient is whole and the
    answer is exact while it is below 2^53; and no product leaves float64's range before the result does."""
    var c = D64_ONE
    for i in range(1, steps + 1):  # small-loop(the factors of one scalar: at most 514)
        var at = dfrom_int(i)
        var f = dsub(n, dfrom_int(steps - i))
        var q = dfloor(ddiv(c, at))
        var r = dfma(dneg(q), at, c)
        c = dadd(dmul(q, f), ddiv(dmul(r, f), at))
        if _sd_is_inf(c):
            break
    return c


def sx_binom(n: D64, k: D64) -> D64:
    """The binomial coefficient of two reals, 1 / ((n + 1) B(1 + n - k, 1 + k)) (SciPy's `binom`): the product above for a
    whole number k, the beta function otherwise; NaN where n is a negative integer or an argument is infinite or NaN."""
    if disnan(n) or disnan(k) or _sd_is_inf(n) or _sd_is_inf(k):
        return D64_NAN
    var n_whole = _sd_is_integer(n)
    if n_whole and dlt(n, D64_ZERO):
        return D64_NAN
    if _sd_is_integer(k):
        var steps = k
        if n_whole and dgt(k, dmul(n, D64_HALF)):
            steps = dsub(n, k)
        if dlt(steps, D64_ZERO):
            return D64_ZERO
        if dle(steps, dfrom_int(_BINOM_STEPS)):
            return _binom_product(n, dto_int(steps))
        if n_whole:
            return D64_INF
    if dgt(k, dmul(_1E8, dabs(n))):
        # k far past n: the leading terms of Gamma(1 + n) sin(pi (k - n)) Gamma(k - n) / (pi Gamma(1 + k)), whose two
        # large gammas would cancel
        var g = sx_gamma(dadd(D64_ONE, n))
        var lead = dadd(ddiv(g, k), ddiv(ddiv(dmul(g, n), dmul(D64_TWO, k)), k))
        lead = ddiv(lead, dmul(D64_PI, dpow(k, n)))
        var whole = dfloor(k)
        return _signed(dmul(lead, dsinpi(dsub(dsub(k, whole), n))), sx_is_odd(whole))
    var shape = sx_beta(dsub(dadd(D64_ONE, n), k), dadd(D64_ONE, k), False)
    return ddiv(D64_ONE, dmul(dadd(n, D64_ONE), shape))


def sx_comb(n: D64, k: D64, repetition: D64) -> D64:
    """The number of combinations of n things taken k at a time (SciPy's `comb`): 0 for n < 0, k < 0 or k > n, else
    `sx_binom`; with `repetition` (1) C(n + k - 1, k), 1 at k = 0. NaN for NaN."""
    if disnan(n) or disnan(k):
        return D64_NAN
    if dlt(n, D64_ZERO) or dlt(k, D64_ZERO):
        return D64_ZERO
    if deq(repetition, D64_ZERO):
        return D64_ZERO if dgt(k, n) else sx_binom(n, k)
    if deq(k, D64_ZERO):
        return D64_ONE
    return sx_binom(dsub(dadd(n, k), D64_ONE), k)


def sx_perm(n: D64, k: D64) -> D64:
    """The number of k-permutations of n things (SciPy's `perm`): (n - k + 1)_k, 0 for n < 0, k < 0 or k > n; NaN for
    NaN."""
    if disnan(n) or disnan(k):
        return D64_NAN
    if dlt(n, D64_ZERO) or dlt(k, D64_ZERO) or dgt(k, n):
        return D64_ZERO
    return sx_poch(dadd(dsub(n, k), D64_ONE), k)


# ---------------------------------------------------------------- the factorials and the multivariate log-gamma


def _gamma1p(x: D64) -> D64:
    """Gamma(x + 1), NaN at every pole (SciPy's `_gamma1p`)."""
    var y = dadd(x, D64_ONE)
    return D64_NAN if _is_pole(y) else sx_gamma(y)


def sx_factorialk(n: D64, k: D64, extended: D64) -> D64:
    """The multifactorial of step k > 0 (SciPy's `factorialk`; k = 1 `factorial`, k = 2 `factorial2`). extend='zero'
    (`extended` 0): 0 for n < 0; k = 1 Gamma(n + 1); another k the product n (n - k) (n - 2 k) ... of its positive terms,
    n and k whole (NaN for a fractional n). extend='complex' (1): k^((n - 1) / k) Gamma(n / k + 1) / Gamma(1 / k + 1), the
    continuation with f(1) = 1; NaN at its poles. NaN for NaN."""
    if disnan(n):
        return D64_NAN
    if not deq(extended, D64_ZERO):
        if deq(k, D64_ONE):
            return _gamma1p(n)
        var scale = dmul(dpow(k, ddiv(dsub(n, D64_ONE), k)), sx_rgamma(dadd(ddiv(D64_ONE, k), D64_ONE)))
        return dmul(scale, _gamma1p(ddiv(n, k)))
    if dlt(n, D64_ZERO):
        return D64_ZERO
    if deq(k, D64_ONE):
        return _gamma1p(n)
    if not _sd_is_integer(n):
        return D64_NAN
    var r = D64_ONE
    var at = n
    while dgt(at, D64_ZERO) and not _sd_is_inf(r):  # small-loop(at most 171 factors before the product is infinite)
        r = dmul(r, at)
        at = dsub(at, k)
    return r


# ---------------------------------------------------------------- the counts in whole numbers (exact=True)
# (the count as an int64 word, what is wrong). Every partial result is a whole number no larger than the answer, so a
# product past int64 on the way means an answer past it, and the loops end within some sixty steps.


@always_inline
def _count(value: UInt64) -> SIMD[DType.uint64, 2]:
    return SIMD[DType.uint64, 2](value, UInt64(0))


@always_inline
def _no_count(why: UInt64) -> SIMD[DType.uint64, 2]:
    return SIMD[DType.uint64, 2](UInt64(0), why)


def sx_comb_exact(n: D64, k: D64, repetition: D64) -> SIMD[DType.uint64, 2]:
    """`sx_comb` in whole numbers: C(n, k) by c <- c f / i, f = n - k + i, each quotient whole."""
    if not _sd_is_integer(n) or not _sd_is_integer(k):
        return _no_count(SX_NOT_WHOLE)
    if dlt(n, D64_ZERO) or dlt(k, D64_ZERO):
        return _count(0)
    var top = n
    if not deq(repetition, D64_ZERO):
        if deq(k, D64_ZERO):
            return _count(1)
        top = dsub(dadd(n, k), D64_ONE)
    if dgt(k, top):
        return _count(0)
    if dgt(top, _2_53):
        return _no_count(SX_TOO_LARGE)
    var total = UInt64(dto_int(top))
    var taken = UInt64(dto_int(k))
    if total - taken < taken:
        taken = total - taken
    var c = UInt64(1)
    for i in range(1, Int(taken) + 1):  # small-loop(the factors of one scalar: under seventy before int64 is passed)
        var at = UInt64(i)
        var f = total - taken + at
        var q = c // at
        var rest = ((c - q * at) * f) // at
        if q > (_I64_MAX - rest) // f:
            return _no_count(SX_TOO_LARGE)
        c = q * f + rest
    return _count(c)


def sx_perm_exact(n: D64, k: D64) -> SIMD[DType.uint64, 2]:
    """`sx_perm` in whole numbers: n (n - 1) ... (n - k + 1)."""
    if not _sd_is_integer(n) or not _sd_is_integer(k):
        return _no_count(SX_NOT_WHOLE)
    if dlt(n, D64_ZERO) or dlt(k, D64_ZERO) or dgt(k, n):
        return _count(0)
    if dgt(n, _2_53):
        return _no_count(SX_TOO_LARGE)
    var f = UInt64(dto_int(n))
    var c = UInt64(1)
    for _ in range(dto_int(k)):  # small-loop(the factors of one scalar: at most 21 before int64 is passed)
        if c > _I64_MAX // f:
            return _no_count(SX_TOO_LARGE)
        c = c * f
        f -= UInt64(1)
    return _count(c)


def sx_factorialk_exact(n: D64, k: D64) -> SIMD[DType.uint64, 2]:
    """`sx_factorialk` in whole numbers (extend='zero'): n (n - k) (n - 2 k) ... over its positive terms; k is a positive
    whole number below 2^53 (the entry's check)."""
    if not _sd_is_integer(n):
        return _no_count(SX_NOT_WHOLE)
    if dlt(n, D64_ZERO):
        return _count(0)
    if dgt(n, _2_53):
        return _no_count(SX_TOO_LARGE)
    var step = UInt64(dto_int(k))
    var f = UInt64(dto_int(n))
    var c = UInt64(1)
    while f > UInt64(0):  # small-loop(the factors of one scalar: at most 21 before int64 is passed)
        if c > _I64_MAX // f:
            return _no_count(SX_TOO_LARGE)
        c = c * f
        f = f - step if f > step else UInt64(0)
    return _count(c)


@always_inline
def sx_multigammaln_refuses(a: D64, d: D64) -> Bool:
    """SciPy refuses the call for an a that is not above (d - 1) / 2 (a NaN passes, as there)."""
    return dle(a, dmul(D64_HALF, dsub(d, D64_ONE)))


def sx_multigammaln_lead(d: D64) -> D64:
    """d (d - 1) / 4 log(pi), `sx_multigammaln`'s term without a: the entry forms it once a call."""
    return dmul(dmul(dmul(d, dsub(d, D64_ONE)), _QUARTER), _LOG_PI)


def sx_multigammaln(a: D64, d: D64, lead: D64) -> D64:
    """log Gamma_d(a) = `lead` (`sx_multigammaln_lead`) + sum_{j = 1 .. d} log Gamma(a - (j - 1) / 2), j ascending. The entry
    has refused a d that is no positive whole number and refuses the call for an a <= (d - 1) / 2."""
    if disnan(a):
        return D64_NAN
    var total = lead
    for j in range(dto_int(d)):  # small-loop(the dimension of one matrix)
        total = dadd(total, sd_gammaln(dsub(a, dmul(D64_HALF, dfrom_int(j)))))
    return total
