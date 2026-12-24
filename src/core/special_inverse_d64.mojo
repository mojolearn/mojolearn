# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTION FUNCTIONS' INVERSES IN A PARAMETER, THE NONCENTRAL DISTRIBUTIONS UNDER SCIPY.SPECIAL'S NAMES, AND THE REST OF
THAT MODULE'S SMALL FUNCTIONS over binary64 words (lane w792, 2026-12-23), one body each for the host loop and every kernel. The
tails are core/tails_d64.mojo's and core/contin_d64.mojo's; nothing here is a second one.

  sx_beta_parameter    bdtrik, bdtrin, btdtria, btdtrib, fdtridfd, nbdtrik, nbdtrin, stdtridf: each asks for the parameter at which
                       an incomplete beta function has a given value
  sx_gamma_parameter   gdtrib, pdtrik, chdtriv, the same of the incomplete gamma function
  sx_noncentral        chndtr, ncfdtr, nctdtr and each one's inverses in its argument and its parameters
  sx_normal_parameter  nrdtrimn, nrdtrisd and ndtri_exp
  sx_gamma_scale       gdtria and gdtrix, by the quantile
  sx_tukey_lambda, sx_dirichlet, sx_wright_bessel   tklmbda, diric, wright_bessel and log_wright_bessel

THE SEARCH (`_search`): the function is monotone in the parameter; the bracket is opened from 1 (or 0, on the whole line) by a
factor of 16 and halved to float64's resolution, some seventy values of the tail. Where the value asked for is beyond what any
parameter gives, the end of the range is answered (0, or +-inf), as cdflib answers its bound. A tail is known to some units in the
last place, so a parameter it hardly depends on is found to that over its slope.
THE CAPS: the bracket at 10^-100 and 10^15; the Wright series 10^6 terms (NaN past them). No state, no allocation, no launch."""
from std.memory import bitcast
from core.contin_d64 import cont_ok, cont_tail, CONT_NCF, CONT_NCT, CONT_NCX2
from core.d64_math import D64_PI
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfloor, dfrom_int,
    dge, dgt, disnan, dle, dlog, dlt, dmul, dneg, dsqrt, dsub,
)
from core.special_d64 import sd_digamma, sd_expit, sd_expm1, sd_gammaln, sd_ndtri, _sd_is_inf, _sd_is_integer
from core.special_elem_d64 import sx_sincos
from core.special_gamma_d64 import sx_is_odd
from core.tails_d64 import d_betainc, d_gammainc, d_gammaincc, d_gammaincinv, d_log_ndtr

comptime _SIXTEEN = bitcast[DType.uint64](Float64(16.0))
comptime _LEAST = bitcast[DType.uint64](Float64(1.0e-100))
comptime _MOST = bitcast[DType.uint64](Float64(1.0e15))
#: the degrees of freedom at which the direction of a tail in them is read
comptime _TOP_DEGREES = bitcast[DType.uint64](Float64(1.0e6))
comptime _FIVE = bitcast[DType.uint64](Float64(5.0))
comptime _HUNDREDTH = bitcast[DType.uint64](Float64(0.01))
comptime _HALF_LOG_TWO_PI = bitcast[DType.uint64](Float64(0.9189385332046728))
comptime _1EM7 = bitcast[DType.uint64](Float64(1.0e-7))

#: the unknowns of `sx_beta_parameter`
comptime IB_BDTRIK = 0
comptime IB_BDTRIN = 1
comptime IB_BTDTRIA = 2
comptime IB_BTDTRIB = 3
comptime IB_FDTRIDFD = 4
comptime IB_NBDTRIK = 5
comptime IB_NBDTRIN = 6
comptime IB_STDTRIDF = 7
#: of `sx_gamma_parameter`, after them
comptime IB_GDTRIB = 8
comptime IB_PDTRIK = 9
comptime IB_CHDTRIV = 10
#: of the three noncentral distributions: the function itself, its argument, its parameters in order
comptime IB_CHNDTR = 11
comptime IB_CHNDTRIX = 12
comptime IB_CHNDTRIDF = 13
comptime IB_CHNDTRINC = 14
comptime IB_NCTDTR = 15
comptime IB_NCTDTRIT = 16
comptime IB_NCTDTRIDF = 17
comptime IB_NCTDTRINC = 18
comptime IB_NCFDTR = 19
comptime IB_NCFDTRI = 20
comptime IB_NCFDTRIDFN = 21
comptime IB_NCFDTRIDFD = 22
comptime IB_NCFDTRINC = 23


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


@always_inline
def _no_probability(p: D64) -> Bool:
    """Outside [0, 1], or NaN."""
    return not dge(p, D64_ZERO) or not dle(p, D64_ONE)


@always_inline
def _positive(x: D64) -> Bool:
    """A finite number above 0."""
    return dgt(x, D64_ZERO) and dlt(x, D64_INF)


@always_inline
def _over(part: D64, rest: D64) -> SIMD[DType.uint64, 2]:
    """(part, rest) over their sum."""
    var sum = dadd(part, rest)
    return SIMD[DType.uint64, 2](ddiv(part, sum), ddiv(rest, sum))


def _tail_at(kind: Int, t: D64, v: D64, w: D64) -> D64:
    """The monotone function of the unknown t that `kind` names; v and w what is known, as `sx_parameter` puts them."""
    if kind <= IB_STDTRIDF:
        var a = t
        var b = v
        var x = w
        var y = dsub(D64_ONE, w)
        if kind == IB_BDTRIK:  # t = k + 1 of n = v trials: I_(1 - p)(n - k, k + 1)
            a = dadd(dsub(v, t), D64_ONE)
            b = t
            x = y
            y = w
        elif kind == IB_BDTRIN:  # t = n - k, v = k
            b = dadd(v, D64_ONE)
            x = y
            y = w
        elif kind == IB_BTDTRIB or kind == IB_NBDTRIK:
            a = v
            b = t
        elif kind == IB_NBDTRIN:
            b = dadd(v, D64_ONE)
        elif kind == IB_FDTRIDFD:  # v = dfn, w the ratio
            var share = _over(dmul(v, w), t)
            a = dmul(D64_HALF, v)
            b = dmul(D64_HALF, t)
            x = share[0]
            y = share[1]
        elif kind == IB_STDTRIDF:  # both tails at w = t
            var share = _over(t, dmul(w, w))
            a = dmul(D64_HALF, t)
            b = D64_HALF
            x = share[0]
            y = share[1]
        if not dgt(a, D64_ZERO):  # (k = n: the whole mass)
            return D64_ONE
        return d_betainc(a, b, x, y)
    if kind == IB_PDTRIK:
        return d_gammaincc(t, w)
    if kind == IB_CHDTRIV:
        return d_gammainc(dmul(D64_HALF, t), dmul(D64_HALF, w))
    return d_gammainc(t, w)


@always_inline
def _noncentral_at[DIST: Int](place: Int, t: D64, x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """P(X <= x) of the noncentral distribution DIST with t in the `place` of the argument (0) or of a parameter (1 .. 3)."""
    return cont_tail[DIST, False](
        t if place == 0 else x, t if place == 1 else s1, t if place == 2 else s2, t if place == 3 else s3)


@always_inline
def _at[DIST: Int](kind: Int, t: D64, u: D64, v: D64, w: D64, x: D64) -> D64:
    """What `_search` evaluates: `_tail_at` (DIST -1), or a noncentral distribution. (Plain words, no struct: AGENTS.md part 6, a
    called function of an NVIDIA kernel reads no field through a reference.)"""
    comptime if DIST < 0:
        return _tail_at(kind, t, v, w)
    else:
        return _noncentral_at[DIST](kind, t, x, u, v, w)


def _search[DIST: Int](kind: Int, u: D64, v: D64, w: D64, x: D64, target: D64, rising: Bool, line: Bool, start: D64,
                       top: D64) -> D64:
    """The t at which `_at` is `target`: t above 0, or anywhere on the `line`; not below `start` where that is not 0, nor above
    `top` where that is finite (the module note, THE SEARCH)."""
    var lo = start if not deq(start, D64_ZERO) else (D64_ZERO if line else D64_ONE)
    var hi = lo
    var here = _at[DIST](kind, lo, u, v, w, x)
    if disnan(here):
        return D64_NAN
    var up = dlt(here, target) == rising  # the answer is above lo
    if deq(here, target):
        return lo
    if up:
        var step = D64_ONE
        while True:  # small-loop(the bracket's openings: at most some thirty)
            hi = dadd(lo, step) if line else dmul(hi, _SIXTEEN)
            step = dmul(step, _SIXTEEN)
            var ends = not dlt(hi, top)
            if ends:
                hi = top
            if dgt(hi, _MOST):
                return D64_INF
            if dlt(_at[DIST](kind, hi, u, v, w, x), target) != rising:
                break
            if ends:
                return top
            if not line:
                lo = hi
    else:
        if not deq(start, D64_ZERO):
            return start
        var step = D64_ONE
        while True:  # small-loop(the bracket's openings: at most ninety)
            lo = dsub(hi, step) if line else ddiv(lo, _SIXTEEN)
            step = dmul(step, _SIXTEEN)
            if line and dlt(lo, dneg(_MOST)):
                return D64_NEG_INF
            if not line and dlt(lo, _LEAST):
                return D64_ZERO
            if dlt(_at[DIST](kind, lo, u, v, w, x), target) != rising:
                if not line:
                    hi = lo
                continue
            break
    for _ in range(120):  # small-loop(the halvings: some sixty)
        var middle = dmul(D64_HALF, dadd(lo, hi))
        if dle(middle, lo) or dge(middle, hi):
            break
        if dlt(_at[DIST](kind, middle, u, v, w, x), target) == rising:
            lo = middle
        else:
            hi = middle
    return dmul(D64_HALF, dadd(lo, hi))


def sx_parameter(kind: Int, a: D64, b: D64, c: D64) -> D64:
    """The inverse `kind` (IB_BDTRIK .. IB_CHDTRIV) of its operands in SciPy's order; NaN outside the domain and for NaN."""
    if disnan(a) or disnan(b) or disnan(c):
        return D64_NAN
    var p = b
    var v = a
    var w = c
    if kind == IB_BDTRIK or kind == IB_BTDTRIA or kind == IB_NBDTRIK:
        p = a
        v = b
    elif kind == IB_STDTRIDF or kind == IB_PDTRIK or kind == IB_CHDTRIV:
        p = a
        w = b
    elif kind == IB_GDTRIB:
        w = dmul(a, c)
    if _no_probability(p):
        return D64_NAN
    var start = D64_ZERO
    var top = D64_INF
    var rising = False
    if kind == IB_STDTRIDF:
        if _sd_is_inf(w):
            return D64_NAN
        # both tails together: they fall as df rises, and are 1 at t = 0 for every df
        var right = dgt(w, D64_ZERO)
        var one = dsub(D64_ONE, p) if right else p
        if deq(w, D64_ZERO) or dgt(one, D64_HALF):
            return D64_NAN
        p = dmul(D64_TWO, one)
    elif kind <= IB_NBDTRIN and kind != IB_FDTRIDFD:
        if _no_probability(w) or dlt(v, D64_ZERO) or _sd_is_inf(v):
            return D64_NAN
        if (kind == IB_BTDTRIA or kind == IB_BTDTRIB or kind == IB_NBDTRIK or kind == IB_BDTRIK) and deq(v, D64_ZERO):
            return D64_NAN
        rising = kind == IB_BDTRIK or kind == IB_BTDTRIB or kind == IB_NBDTRIK
        if kind == IB_BDTRIK or kind == IB_NBDTRIK:  # the unknown is k + 1
            start = D64_ONE
        if kind == IB_BDTRIK:
            top = dadd(v, D64_ONE)
    elif not _positive(w) or (kind == IB_FDTRIDFD and not _positive(v)):
        return D64_NAN
    elif kind == IB_PDTRIK:
        rising = True
        start = D64_ONE
    if kind == IB_FDTRIDFD:  # P(F <= x) rises with dfd for a ratio above some 1 and falls below it: seen from its ends
        rising = dgt(_tail_at(kind, _MOST, v, w), _tail_at(kind, _HUNDREDTH, v, w))
    var t = _search[-1](kind, D64_ZERO, v, w, D64_ZERO, p, rising, False, start, top)
    if kind == IB_BDTRIN:
        return dadd(t, v)
    return dsub(t, D64_ONE) if deq(start, D64_ONE) else t


def sx_noncentral[DIST: Int](place: Int, x: D64, s1: D64, s2: D64, s3: D64, p: D64) -> D64:
    """P(X <= x) of the noncentral chi-square (df, nc), t (df, nc) or F (dfn, dfd, nc) distribution (`place` -1); or the argument
    (0) or the parameter (1 .. 3) at which it is p, whose own word is not read."""
    comptime LAST = 3 if DIST == CONT_NCF else 2
    if disnan(x) or disnan(s1) or disnan(s2) or disnan(s3) or disnan(p):
        return D64_NAN
    var one = D64_ONE if place == 1 else s1
    var two = D64_ONE if place == 2 else s2
    var three = D64_ONE if place == 3 else s3
    if not cont_ok[DIST](one, two, three) or _sd_is_inf(one) or _sd_is_inf(two) or _sd_is_inf(three):
        return D64_NAN
    if place < 0:
        return cont_tail[DIST, False](x, s1, s2, s3)
    if _no_probability(p):
        return D64_NAN
    var line = DIST == CONT_NCT and (place == 0 or place == LAST)
    if place > 0 and (_sd_is_inf(x) or (DIST != CONT_NCT and not dgt(x, D64_ZERO))):
        return D64_NAN
    if place == 0 and deq(p, D64_ONE):
        return D64_INF
    if place == 0 and deq(p, D64_ZERO):
        return D64_NEG_INF if line else D64_ZERO
    # rising in the argument, falling in the noncentrality; in a number of degrees as its ends say
    var rising = place == 0
    if place > 0 and place < LAST:
        rising = dgt(_at[DIST](place, _TOP_DEGREES, s1, s2, s3, x), _at[DIST](place, _HUNDREDTH, s1, s2, s3, x))
    return _search[DIST](place, s1, s2, s3, x, p, rising, line, D64_ZERO, D64_INF)


def sx_normal_parameter(which: Int, a: D64, b: D64, c: D64) -> D64:
    """nrdtrimn(p, std, x) (`which` 0), nrdtrisd(mn, p, x) (1), or ndtri_exp(y) (2): the x with log_ndtr(x) = y."""
    if which == 0:
        if disnan(b) or disnan(c) or _no_probability(a) or not dgt(b, D64_ZERO):
            return D64_NAN
        return dsub(c, dmul(b, sd_ndtri(a)))
    if which == 1:
        if disnan(a) or disnan(c) or _no_probability(b):
            return D64_NAN
        return ddiv(dsub(c, a), sd_ndtri(b))
    if disnan(a) or dgt(a, D64_ZERO):
        return D64_NAN
    if deq(a, D64_ZERO):
        return D64_INF
    if a == D64_NEG_INF:
        return a
    if dgt(a, dneg(_HUNDREDTH)):
        return dneg(sd_ndtri(dneg(sd_expm1(a))))
    if dgt(a, dneg(_FIVE)):
        return sd_ndtri(dexp(a))
    var x = dneg(dsqrt(dmul(dneg(D64_TWO), a)))
    for _ in range(40):  # small-loop(Newton's steps on a concave function: some five)
        var level = d_log_ndtr(x)
        var slope = dexp(dsub(dsub(dneg(dmul(D64_HALF, dmul(x, x))), _HALF_LOG_TWO_PI), level))
        var step = ddiv(dsub(level, a), slope)
        x = dsub(x, step)
        if dle(dabs(step), dmul(dabs(x), UInt64(0x3CB0000000000000))):
            break
    return x


def sx_gamma_scale(a: D64, b: D64, c: D64, of_scale: Bool) -> D64:
    """gdtria(p, b, x) (`of_scale`), the rate, or gdtrix(a, b, p), the argument, of a gamma distribution of shape b."""
    var p = a if of_scale else c
    var other = c if of_scale else a
    if disnan(other) or not dgt(other, D64_ZERO):
        return D64_NAN
    return ddiv(d_gammaincinv(b, p), other)


# ---------------------------------------------------------------- Tukey's lambda, Dirichlet's kernel


def _tukey_quantile(p: D64, q: D64, lam: D64) -> D64:
    """(p^lam - q^lam) / lam, q = 1 - p."""
    return ddiv(dsub(sd_expm1(dmul(lam, dlog(p))), sd_expm1(dmul(lam, dlog(q)))), lam)


def sx_tukey_lambda(x: D64, lam: D64) -> D64:
    """The distribution function of Tukey's lambda distribution: the p with (p^lam - (1 - p)^lam) / lam = x; the logistic function at
    lam = 0; 0 and 1 past +-1 / lam for lam > 0."""
    if disnan(x) or disnan(lam) or _sd_is_inf(lam):
        return D64_NAN
    if deq(lam, D64_ZERO):
        return sd_expit(x)
    if dgt(lam, D64_ZERO) and dge(dabs(x), ddiv(D64_ONE, lam)):
        return D64_ONE if dgt(x, D64_ZERO) else D64_ZERO
    if _sd_is_inf(x):
        return D64_ONE if dgt(x, D64_ZERO) else D64_ZERO
    if deq(x, D64_ZERO):
        return D64_HALF
    # the tail beyond |x|, halved in its logarithm and then in itself
    var target = dneg(dabs(x))
    var lo = D64_ZERO
    var hi = D64_HALF
    var low = bitcast[DType.uint64](Float64(-745.0))
    var high = bitcast[DType.uint64](Float64(-0.6931471805599453))
    for _ in range(14):  # small-loop(the halvings of the logarithm)
        var middle = dmul(D64_HALF, dadd(low, high))
        var p = dexp(middle)
        if dlt(_tukey_quantile(p, dsub(D64_ONE, p), lam), target):
            low = middle
            lo = p
        else:
            high = middle
            hi = p
    for _ in range(70):  # small-loop(the halvings of the tail)
        var middle = dmul(D64_HALF, dadd(lo, hi))
        if dle(middle, lo) or dge(middle, hi):
            break
        if dlt(_tukey_quantile(middle, dsub(D64_ONE, middle), lam), target):
            lo = middle
        else:
            hi = middle
    var tail = dmul(D64_HALF, dadd(lo, hi))
    return dsub(D64_ONE, tail) if dgt(x, D64_ZERO) else tail


def sx_dirichlet(x: D64, n: D64) -> D64:
    """sin(n x / 2) / (n sin(x / 2)) of a whole n > 0 (NaN for another); +-1 at the whole turns, and within 1e-7 of them."""
    if disnan(x) or disnan(n) or _sd_is_inf(x) or not dgt(n, D64_ZERO) or not _sd_is_integer(n):
        return D64_NAN
    var half = dmul(D64_HALF, x)
    var under = sx_sincos(half)[0]
    if dlt(dabs(under), _1EM7):
        var turns = dfloor(dadd(ddiv(half, D64_PI), D64_HALF))
        return _signed(D64_ONE, sx_is_odd(turns) and not sx_is_odd(n))
    return ddiv(sx_sincos(dmul(n, half))[0], dmul(n, under))


# ---------------------------------------------------------------- Wright's Bessel function


@always_inline
def _wright_level(k: D64, a: D64, b: D64, level: D64) -> D64:
    """log of term k: k log x - log k! - log Gamma(a k + b); -inf where that Gamma is infinite."""
    var at = dadd(dmul(a, k), b)
    if not dgt(at, D64_ZERO):
        return D64_NEG_INF
    return dsub(dsub(dmul(k, level), sd_gammaln(dadd(k, D64_ONE))), sd_gammaln(at))


def sx_wright_bessel(a: D64, b: D64, x: D64, logarithm: D64) -> D64:
    """Phi(a, b; x) = sum_k x^k / (k! Gamma(a k + b)) of a, b, x >= 0 (NaN for others), or its logarithm (`logarithm` not 0): every
    term is positive, so the sum is taken from its largest one outward, each term by its logarithm."""
    if disnan(a) or disnan(b) or disnan(x) or dlt(a, D64_ZERO) or dlt(b, D64_ZERO) or dlt(x, D64_ZERO):
        return D64_NAN
    if _sd_is_inf(a) or _sd_is_inf(b) or _sd_is_inf(x):
        return D64_NAN
    var want = not deq(logarithm, D64_ZERO)
    if deq(x, D64_ZERO):
        var level = dneg(sd_gammaln(b)) if dgt(b, D64_ZERO) else D64_NEG_INF
        return level if want else dexp(level)
    var level = dlog(x)
    # the terms grow while log x > psi(k + 1) + a psi(a k + b)
    var lo = D64_ZERO
    var hi = D64_ONE
    for _ in range(60):  # small-loop(the doublings)
        if dlt(level, dadd(sd_digamma(dadd(hi, D64_ONE)), dmul(a, sd_digamma(dadd(dmul(a, hi), b)))) if dgt(
                dadd(dmul(a, hi), b), D64_ZERO) else D64_NEG_INF):
            break
        if deq(a, D64_ZERO) and deq(b, D64_ZERO):
            return D64_NEG_INF if want else D64_ZERO
        lo = hi
        hi = dmul(D64_TWO, hi)
    for _ in range(60):  # small-loop(the halvings, to a whole number)
        if dle(dsub(hi, lo), D64_ONE):
            break
        var middle = dfloor(dmul(D64_HALF, dadd(lo, hi)))
        if dlt(level, dadd(sd_digamma(dadd(middle, D64_ONE)), dmul(a, sd_digamma(dadd(dmul(a, middle), b))))):
            hi = middle
        else:
            lo = middle
    var peak = hi
    var top = _wright_level(peak, a, b, level)
    var total = D64_ONE
    var settled = False
    for i in range(1, 1000000):  # small-loop(the terms above the largest: some six of its root)
        var part = dexp(dsub(_wright_level(dadd(peak, dfrom_int(i)), a, b, level), top))
        total = dadd(total, part)
        if dlt(part, dmul(total, UInt64(0x3C80000000000000))):
            settled = True
            break
    if not settled:
        return D64_NAN
    for i in range(1, 1000000):  # small-loop(those below it)
        var k = dsub(peak, dfrom_int(i))
        if dlt(k, D64_ZERO):
            break
        var part = dexp(dsub(_wright_level(k, a, b, level), top))
        total = dadd(total, part)
        if dlt(part, dmul(total, UInt64(0x3C80000000000000))):
            break
    if want:
        return dadd(top, dlog(total))
    var half = dexp(dmul(D64_HALF, top))
    return dmul(dmul(total, half), half)
