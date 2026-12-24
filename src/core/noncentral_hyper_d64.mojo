# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NONCENTRAL HYPERGEOMETRIC LAWS over binary64 words (lane w803, 2026-12-23): Fisher's, whose mass at k is proportional to
C(n, k) C(M - n, N - k) w^k (scipy.stats.nchypergeom_fisher; the conditional estimate and interval of
contingency.odds_ratio), and Wallenius', the law of N biased draws one after another (nchypergeom_wallenius).

FISHER'S SUMS go from the mode outwards by the exact ratio of two neighbouring masses, a falling term below 1e-17 of the sum
the last: some twelve deviations a side, whatever the support's length. A tail starts at its own first mass, whose ratio to
the mode's is formed from the logarithms of gamma, so a small one keeps its digits.

WALLENIUS' MASS is C(m1, x) C(m2, N - x) times the integral over t in (0, 1) of (1 - t^(w / D))^x (1 - t^(1 / D))^(N - x), D = w (m1 - x) +
(m2 - N + x) (Wallenius 1963; Fog 2008). With s = -log t the integrand is e^-s (1 - e^(-w s / D))^x (1 - e^(-s / D))^(N - x), one peak
in log s, analytic for |Im log s| < pi / 2: the trapezoid rule in log s from the peak outwards, its step a sixth of the
peak's width (at most 1 / 8), until a term is below 1e-17 of the sum.

No state, no allocation, no launch.
"""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dexp, dlog, dsqrt, dneg,
    dabs, deq, dgt, dlt, dfrom_int, dfloor, dmax, dmin,
)
from core.special_d64 import sd_expm1, sd_gammaln
from core.tails_d64 import _q

#: a term below it (relative) and falling ends a sum
comptime _E_17 = bitcast[DType.uint64](Float64(1.0e-17))
comptime _LN2 = bitcast[DType.uint64](Float64(0.6931471805599453))
#: the bracket's doublings and the bisections of one scalar's solution
comptime _DOUBLINGS = 64
comptime _STEPS = 200
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _EIGHTH = bitcast[DType.uint64](Float64(0.125))
comptime _E_15 = bitcast[DType.uint64](Float64(1.0e-15))


@always_inline
def nch_lower(total: D64, good: D64, drawn: D64) -> D64:
    return dmax(D64_ZERO, dsub(drawn, dsub(total, good)))


@always_inline
def nch_upper(good: D64, drawn: D64) -> D64:
    return dmin(good, drawn)


@always_inline
def _log_choose(n: D64, k: D64) -> D64:
    return dsub(sd_gammaln(dadd(n, D64_ONE)), dadd(sd_gammaln(dadd(k, D64_ONE)), sd_gammaln(dadd(dsub(n, k), D64_ONE))))


@always_inline
def _fisher_ratio(k: D64, total: D64, good: D64, drawn: D64, w: D64) -> D64:
    """P(k + 1) / P(k)."""
    var top = dmul(dmul(dsub(good, k), dsub(drawn, k)), w)
    var low = dmul(dadd(k, D64_ONE), dadd(dadd(dsub(dsub(total, good), drawn), k), D64_ONE))
    return ddiv(top, low)


@always_inline
def _fisher_mode(total: D64, good: D64, drawn: D64, w: D64) -> D64:
    """The largest k with P(k) >= P(k - 1): the smaller root of (w - 1) k^2 - ((n + N + 2) w + M - n - N) k + (n + 1) (N + 1) w, over
    1 + w."""
    var one = ddiv(D64_ONE, dadd(D64_ONE, w))
    var share = dmul(w, one)
    var a = dsub(share, one)
    var b = dadd(dmul(dadd(dadd(good, drawn), D64_TWO), share), dmul(dsub(dsub(total, good), drawn), one))
    var c = dmul(dmul(dadd(good, D64_ONE), dadd(drawn, D64_ONE)), share)
    var root = dsqrt(dmax(D64_ZERO, dsub(dmul(b, b), dmul(_FOUR, dmul(a, c)))))
    var k = dfloor(ddiv(dmul(D64_TWO, c), dadd(b, root)))
    return dmin(nch_upper(good, drawn), dmax(nch_lower(total, good, drawn), k))


def fisher_moments(total: D64, good: D64, drawn: D64, w: D64) -> SIMD[DType.uint64, 4]:
    """The sum of the masses over the mode's, the mode, and the mean and variance."""
    var mode = _fisher_mode(total, good, drawn, w)
    var lo = nch_lower(total, good, drawn)
    var hi = nch_upper(good, drawn)
    var s = D64_ONE
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    for side in range(2):  # small-loop(up from the mode, then down)
        var k = mode
        var term = D64_ONE
        while True:  # small-loop(the masses of one scalar's sum)
            if side == 0:
                if not dlt(k, hi):
                    break
                term = dmul(term, _fisher_ratio(k, total, good, drawn, w))
                k = dadd(k, D64_ONE)
            else:
                if not dgt(k, lo):
                    break
                k = dsub(k, D64_ONE)
                term = ddiv(term, _fisher_ratio(k, total, good, drawn, w))
            var gap = dsub(k, mode)
            var square = dmul(dmul(gap, gap), term)
            s = dadd(s, term)
            s1 = dadd(s1, dmul(gap, term))
            s2 = dadd(s2, square)
            if not dgt(square, dmul(_E_17, dadd(s, s2))):
                break
    var off = ddiv(s1, s)
    return SIMD[DType.uint64, 4](s, mode, dadd(mode, off), dmax(D64_ZERO, dsub(ddiv(s2, s), dmul(off, off))))


def fisher_central(total: D64, good: D64, drawn: D64, w: D64, order: Int) -> D64:
    """The central moment of order 3 or 4."""
    var m = fisher_moments(total, good, drawn, w)
    var lo = nch_lower(total, good, drawn)
    var hi = nch_upper(good, drawn)
    var acc = D64_ZERO
    for side in range(2):  # small-loop(up from the mode, then down)
        var k = m[1]
        var term = D64_ONE
        var first = side == 0
        while True:  # small-loop(the masses of one scalar's moment)
            if first or not deq(k, m[1]):
                var gap = dsub(k, m[2])
                var square = dmul(gap, gap)
                acc = dadd(acc, dmul(term, dmul(square, gap if order == 3 else square)))
            if not dgt(term, dmul(_E_17, _E_17)):
                break
            if side == 0:
                if not dlt(k, hi):
                    break
                term = dmul(term, _fisher_ratio(k, total, good, drawn, w))
                k = dadd(k, D64_ONE)
            else:
                if not dgt(k, lo):
                    break
                k = dsub(k, D64_ONE)
                term = ddiv(term, _fisher_ratio(k, total, good, drawn, w))
    return ddiv(acc, m[0])


def fisher_logpmf(k: D64, total: D64, good: D64, drawn: D64, w: D64) -> D64:
    """log P(k), k in the support."""
    var m = fisher_moments(total, good, drawn, w)
    return dsub(_fisher_log_share(k, m[1], total, good, drawn, w), dlog(m[0]))


@always_inline
def _fisher_log_share(k: D64, mode: D64, total: D64, good: D64, drawn: D64, w: D64) -> D64:
    """log(P(k) / P(mode))."""
    if deq(k, mode):
        return D64_ZERO
    var rest = dsub(total, good)
    var one = dsub(_log_choose(good, k), _log_choose(good, mode))
    var two = dsub(_log_choose(rest, dsub(drawn, k)), _log_choose(rest, dsub(drawn, mode)))
    return dadd(dadd(one, two), dmul(dsub(k, mode), dlog(w)))


def fisher_tail(k: D64, total: D64, good: D64, drawn: D64, w: D64, upper: Bool) -> D64:
    """P(X > k) (`upper`) or P(X <= k), k an integer: the side of k away from the mode is summed, the other is its complement."""
    var lo = nch_lower(total, good, drawn)
    var hi = nch_upper(good, drawn)
    if dlt(k, lo):
        return D64_ONE if upper else D64_ZERO
    if not dlt(k, hi):
        return D64_ZERO if upper else D64_ONE
    var m = fisher_moments(total, good, drawn, w)
    var above = not dlt(k, m[1])
    var i = dadd(k, D64_ONE) if above else k
    var term = dexp(_fisher_log_share(i, m[1], total, good, drawn, w))
    var acc = term
    while True:  # small-loop(the masses of one scalar's tail)
        if above:
            if not dlt(i, hi):
                break
            term = dmul(term, _fisher_ratio(i, total, good, drawn, w))
            i = dadd(i, D64_ONE)
        else:
            if not dgt(i, lo):
                break
            i = dsub(i, D64_ONE)
            term = ddiv(term, _fisher_ratio(i, total, good, drawn, w))
        acc = dadd(acc, term)
        if not dgt(term, dmul(_E_17, acc)):
            break
    var side = dmin(D64_ONE, ddiv(acc, m[0]))
    return side if above == upper else dsub(D64_ONE, side)


def fisher_solve(goal: D64, k: D64, total: D64, good: D64, drawn: D64, which: Int) -> D64:
    """The w at which the mean is `goal` (`which` 0), P(X > k) is `goal` (1) or P(X <= k) is `goal` (2), over log w: each is monotone;
    the bracket grows from w = 1 by doubling steps, then halves until it is rounding wide."""
    var lo = D64_NEG_INF
    var hi = D64_INF
    var at = D64_ZERO
    var step = _LN2
    for i in range(_DOUBLINGS + _STEPS):  # small-loop(the solution of one scalar)
        var w = dexp(at)
        var value: D64
        if which == 0:
            value = fisher_moments(total, good, drawn, w)[2]
        else:
            value = fisher_tail(k, total, good, drawn, w, which == 1)
        if deq(value, goal):
            return w
        if dlt(value, goal) != (which == 2):
            lo = at
        else:
            hi = at
        if deq(hi, D64_INF) or deq(lo, D64_NEG_INF):
            if i > _DOUBLINGS:
                break
            at = dadd(at, step) if deq(hi, D64_INF) else dsub(at, step)
            step = dmul(D64_TWO, step)
            continue
        at = dmul(D64_HALF, dadd(lo, hi))
        if not (dgt(at, lo) and dlt(at, hi)) or not dgt(dsub(hi, lo), dmul(_E_15, dmax(D64_ONE, dabs(at)))):
            break
    return dexp(at)


# ================================================================ Wallenius


def wallenius_logpmf(x: D64, total: D64, m1: D64, drawn: D64, w: D64) -> D64:
    """log P(x), x in the support."""
    var m2 = dsub(total, m1)
    var y = dsub(drawn, x)
    var choose = dadd(_log_choose(m1, x), _log_choose(m2, y))
    var d = dadd(dmul(w, dsub(m1, x)), dsub(m2, y))
    if not dgt(d, D64_ZERO):
        return D64_ZERO  # every ball is drawn: one table only
    var a = ddiv(w, d)
    var b = ddiv(D64_ONE, d)
    # the peak of g(u) = u - s + x log(1 - e^(-a s)) + y log(1 - e^(-b s)), s = e^u: g' = 1 - s + x h(a s) + y h(b s), h(z) = z / (e^z - 1),
    # falls from 1 + x + y to -inf
    var lo = dneg(dfrom_int(50))
    var hi = dlog(dadd(drawn, D64_TWO))
    for _ in range(80):  # small-loop(the bisection of one scalar)
        var mid = dmul(D64_HALF, dadd(lo, hi))
        if dgt(_wallenius_slope(mid, x, y, a, b), D64_ZERO):
            lo = mid
        else:
            hi = mid
    var peak = dmul(D64_HALF, dadd(lo, hi))
    var h = _q(1, 1000)
    var bend = ddiv(dsub(_wallenius_slope(dsub(peak, h), x, y, a, b), _wallenius_slope(dadd(peak, h), x, y, a, b)), dmul(D64_TWO, h))
    var step = dmin(_EIGHTH, ddiv(D64_ONE, dmul(dfrom_int(6), dsqrt(dmax(bend, _EIGHTH)))))
    var top = _wallenius_exponent(peak, x, y, a, b)
    var s = D64_ONE
    for side in range(2):  # small-loop(up from the peak, then down)
        for j in range(1, 4000):  # small-loop(the rule's nodes: until a term is lost)
            var off = dmul(step, dfrom_int(j))
            var u = dadd(peak, off) if side == 0 else dsub(peak, off)
            var term = dexp(dsub(_wallenius_exponent(u, x, y, a, b), top))
            s = dadd(s, term)
            if not dgt(term, dmul(_E_17, s)):
                break
    return dadd(choose, dadd(top, dlog(dmul(step, s))))


@always_inline
def _wallenius_exponent(u: D64, x: D64, y: D64, a: D64, b: D64) -> D64:
    var s = dexp(u)
    var g = dsub(u, s)
    if dgt(x, D64_ZERO):
        g = dadd(g, dmul(x, dlog(dneg(sd_expm1(dneg(dmul(a, s)))))))
    if dgt(y, D64_ZERO):
        g = dadd(g, dmul(y, dlog(dneg(sd_expm1(dneg(dmul(b, s)))))))
    return g


@always_inline
def _falling(z: D64) -> D64:
    """z / (e^z - 1), 1 at 0."""
    if deq(z, D64_ZERO):
        return D64_ONE
    if dgt(z, dfrom_int(700)):
        return D64_ZERO
    return ddiv(z, sd_expm1(z))


@always_inline
def _wallenius_slope(u: D64, x: D64, y: D64, a: D64, b: D64) -> D64:
    var s = dexp(u)
    return dadd(dsub(D64_ONE, s), dadd(dmul(x, _falling(dmul(a, s))), dmul(y, _falling(dmul(b, s)))))


def wallenius_mean_start(total: D64, m1: D64, drawn: D64, w: D64) -> D64:
    """The mean of the continuous process: the root mu of (1 - mu / m1)^(1 / w) = 1 - (N - mu) / m2 (Manly 1974), near the law's
    mean and mode."""
    var m2 = dsub(total, m1)
    var lo = nch_lower(total, m1, drawn)
    var hi = nch_upper(m1, drawn)
    if deq(m1, D64_ZERO) or deq(m2, D64_ZERO):
        return lo
    for _ in range(60):  # small-loop(the bisection of one scalar)
        var mu = dmul(D64_HALF, dadd(lo, hi))
        var left = dlog(dmax(D64_ZERO, dsub(D64_ONE, ddiv(mu, m1))))
        var right = dmul(w, dlog(dmax(D64_ZERO, dsub(D64_ONE, ddiv(dsub(drawn, mu), m2)))))
        if dgt(left, right):
            lo = mu
        else:
            hi = mu
    return dmul(D64_HALF, dadd(lo, hi))
