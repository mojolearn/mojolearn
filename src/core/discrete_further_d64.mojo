# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISCRETE LAWS WITH MORE THAN THREE PARAMETERS (lane w808, 2026-12-23), over binary64 words: scipy.stats.poisson_binom
(the number of successes of n trials whose probabilities are a list) and nchypergeom_fisher and nchypergeom_wallenius (M, n, N, odds;
their masses core/noncentral_hyper_d64.mojo). core/special_tails_eval.mojo calls `pbinom_eval` and `nch_eval` where it calls
core/discrete_d64.mojo `disc_eval` for the others, and core/stats_dist_eval.mojo `pbinom_stat` and `nch_stat`.

poisson_binom's GENERATING FUNCTION is the product of 1 - p_i + p_i z. On the n + 1 points z = r e^(2 pi i j / (n + 1)) the discrete
Fourier sum of it is the mass itself, for any r > 0 (every coefficient past n is 0). r is the root of sum p_i r / (1 - p_i + p_i r) =
k, the law's own tilt to a mean of k, so the sum loses about the square root of the variance of its digits and no more: a mass of 1e-200 is
as good as one of 1/2. The lower tail takes the geometric sum of the points' powers under the same r; the upper one is the
lower one of n - X. n is the trials that are not certain: a p of 0 or 1 moves the support alone.

A QUANTILE is the smallest k with cdf(k) >= q, read from the smaller tail, a cdf within a relative 1e-13 of q counting as equal
(core/discrete_d64.mojo's rule).

No allocation, no launch, no state.
"""
from std.memory import bitcast
from std.sys.info import is_apple_gpu
from core.d64_math import dcospi, dsinpi
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dexp, dlog, dneg,
    dabs, deq, dgt, dge, dlt, dle, disnan, dfrom_int, dto_int, dfloor, dmax, dmin, dsqrt,
)
from core.discrete_d64 import (
    DISC_CDF, DISC_LOGPMF, DISC_PMF, DISC_PPF, DISC_SF, _exp_word, _positive, _unit, _whole,
)
from core.noncentral_hyper_d64 import (
    fisher_central, fisher_logpmf, fisher_moments, fisher_tail, nch_lower, nch_upper, wallenius_logpmf, wallenius_mean_start,
)
from core.special_d64 import sd_expm1, sd_log1p
from core.tails_d64 import _q

comptime _E_17 = bitcast[DType.uint64](Float64(1.0e-17))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _SIX = bitcast[DType.uint64](Float64(6.0))

#: the laws of this file (`_tail`)
comptime DF_POISSON_BINOM = 0
comptime DF_FISHER = 1
comptime DF_WALLENIUS = 2

#: a list of probabilities as the plan holds it: whole words
comptime ListP = MutPointer[UInt64, MutAnyOrigin]


# ================================================================ poisson_binom


@always_inline
def _chance(p: ListP, i: Int, mirrored: Bool) -> D64:
    return dsub(D64_ONE, p[unsafe_offset=i]) if mirrored else p[unsafe_offset=i]


@always_inline
def _is_open(p: ListP, i: Int) -> Bool:
    """The trial is not certain, as `_certain` counts them: read from p itself, for 1 - p is 1 to rounding at a p below 1e-16 (lane
    w831: such a trial was counted and its factor left out: poisson_binom([1e-20, .5, .5]).sf(1) answered .75 for .25)."""
    return dgt(p[unsafe_offset=i], D64_ZERO) and dlt(p[unsafe_offset=i], D64_ONE)


def _certain(p: ListP, n: Int) -> SIMD[DType.uint64, 4]:
    """The certain successes, the trials that are neither, the mean, and 1 for a list of probabilities (0: one is not in [0, 1])."""
    var sure = 0
    var open_ = 0
    var mean = D64_ZERO
    for i in range(n):  # small-loop(the trials of one scalar's law)
        if not (dge(p[unsafe_offset=i], D64_ZERO) and dle(p[unsafe_offset=i], D64_ONE)):
            return SIMD[DType.uint64, 4](D64_ZERO, D64_ZERO, D64_NAN, D64_ZERO)
        mean = dadd(mean, p[unsafe_offset=i])
        if deq(p[unsafe_offset=i], D64_ONE):
            sure += 1
        elif not deq(p[unsafe_offset=i], D64_ZERO):
            open_ += 1
    return SIMD[DType.uint64, 4](dfrom_int(sure), dfrom_int(open_), mean, D64_ONE)


def _tilt(k: D64, p: ListP, n: Int, mirrored: Bool) -> D64:
    """log r with the tilted mean k, 0 < k < the open trials (the certain ones left out): it rises with r; the bracket grows by
    doubling steps, then halves. A rough root serves: any r gives the sum."""
    var lo = D64_NEG_INF
    var hi = D64_INF
    var at = D64_ZERO
    var step = D64_ONE
    for _ in range(70):  # small-loop(the solution of one scalar)
        var r = dexp(at)
        var mean = D64_ZERO
        for i in range(n):  # small-loop(the trials)
            if _is_open(p, i):
                var up = dmul(_chance(p, i, mirrored), r)
                mean = dadd(mean, ddiv(up, dadd(_chance(p, i, not mirrored), up)))
        if dlt(mean, k):
            lo = at
        else:
            hi = at
        if deq(hi, D64_INF):
            at = dadd(at, step)
            step = dmul(D64_TWO, step)
        elif deq(lo, D64_NEG_INF):
            at = dsub(at, step)
            step = dmul(D64_TWO, step)
        else:
            at = dmul(D64_HALF, dadd(lo, hi))
            if dlt(dsub(hi, lo), _q(1, 1000000)):
                break
    return at


def _pb_sum(k: Int, p: ListP, n: Int, open_: Int, mirrored: Bool, cumulative: Bool) -> D64:
    """The logarithm of P(Y = k), or of P(Y <= k), Y the successes among the `open_` uncertain trials (or their failures, `mirrored`),
    0 <= k <= open_."""
    if k == 0 or (k == open_ and not cumulative):
        var total = D64_ZERO
        for i in range(n):  # small-loop(the trials)
            var c = p[unsafe_offset=i]
            if dgt(c, D64_ZERO) and dlt(c, D64_ONE):
                total = dadd(total, dlog(c) if (k == 0) == mirrored else sd_log1p(dneg(c)))
        return total
    if k >= open_:
        return D64_ZERO
    var tilt = _tilt(dfrom_int(k), p, n, mirrored)
    var r = dexp(tilt)
    var points = open_ + 1
    # the point z = r: the tilted law's mass is whole there; for the tail the sum of r^(k - i), i = 0 .. k
    var total = D64_ONE
    if cumulative:
        total = dfrom_int(k + 1)
        if not deq(tilt, D64_ZERO):
            total = ddiv(sd_expm1(dmul(dfrom_int(k + 1), tilt)), sd_expm1(tilt))
    var log_head = D64_ZERO
    for i in range(n):  # small-loop(the trials)
        if _is_open(p, i):
            var c = _chance(p, i, mirrored)
            log_head = dadd(log_head, dlog(dadd(_chance(p, i, not mirrored), dmul(c, r))) if dgt(c, D64_HALF)
                            else sd_log1p(dmul(c, sd_expm1(tilt))))
    for j in range(1, points // 2 + 1):  # small-loop(the points above the real axis; those below are their conjugates)
        var turn = ddiv(dfrom_int(2 * j), dfrom_int(points))
        var off = dcospi(turn)
        var sine = dsinpi(turn)
        var half = dsinpi(dmul(D64_HALF, turn))
        var less = dmul(dneg(D64_TWO), dmul(half, half))  # cos - 1
        var re = D64_ONE
        var im = D64_ZERO
        for i in range(n):  # small-loop(the trials)
            if _is_open(p, i):
                var up = dmul(_chance(p, i, mirrored), r)
                var w = ddiv(up, dadd(_chance(p, i, not mirrored), up))
                var a = dadd(D64_ONE, dmul(w, less))
                var b = dmul(w, sine)
                var next_ = dsub(dmul(re, a), dmul(im, b))
                im = dadd(dmul(re, b), dmul(im, a))
                re = next_
        # times e^(-i k t), or the sum of r^(k - i) e^(-i i t) over i <= k: (r^(k + 1) - e^(-i (k + 1) t)) / (r - e^(-i t))
        var fa: D64
        var fb: D64
        if cumulative:
            var place = ddiv(dfrom_int(2 * (((k + 1) * j) % points)), dfrom_int(points))
            var lift = dexp(dmul(dfrom_int(k + 1), tilt))
            var ta = dsub(lift, dcospi(place))
            var tb = dsinpi(place)
            var da = dsub(r, off)
            var size = dadd(dmul(da, da), dmul(sine, sine))
            fa = ddiv(dadd(dmul(ta, da), dmul(tb, sine)), size)
            fb = ddiv(dsub(dmul(tb, da), dmul(ta, sine)), size)
        else:
            var place = ddiv(dfrom_int(2 * ((k * j) % points)), dfrom_int(points))
            fa = dcospi(place)
            fb = dneg(dsinpi(place))
        var part = dsub(dmul(re, fa), dmul(im, fb))
        total = dadd(total, part if 2 * j == points else dmul(D64_TWO, part))
    if not dgt(total, D64_ZERO):
        return D64_NEG_INF
    return dadd(dsub(log_head, dmul(dfrom_int(k), tilt)), dlog(ddiv(total, dfrom_int(points))))


def _pb_tail(k: D64, p: ListP, n: Int, upper: Bool) -> D64:
    """P(X <= k) or P(X > k) at an integer k: the side away from the mean is summed, the other is its complement."""
    var law = _certain(p, n)
    var sure = dto_int(law[0])
    var open_ = dto_int(law[1])
    if dlt(k, law[0]):
        return D64_ONE if upper else D64_ZERO
    if dge(k, dfrom_int(sure + open_)):
        return D64_ZERO if upper else D64_ONE
    var i = dto_int(k) - sure
    var side: D64
    var above = dge(k, law[2])
    if above:
        side = _unit(_exp_word(_pb_sum(open_ - i - 1, p, n, open_, True, True)))
    else:
        side = _unit(_exp_word(_pb_sum(i, p, n, open_, False, True)))
    return side if above == upper else dsub(D64_ONE, side)


def pbinom_stat(which: Int, p: ListP, n: Int) -> D64:
    """The mean (1), variance (2), skewness (3) or excess kurtosis (4): sums over the trials."""
    if n == 0 or deq(_certain(p, n)[3], D64_ZERO):
        return D64_NAN
    var m1 = D64_ZERO
    var m2 = D64_ZERO
    var m3 = D64_ZERO
    var m4 = D64_ZERO
    for i in range(n):  # small-loop(the trials)
        var c = p[unsafe_offset=i]
        var v = dmul(c, dsub(D64_ONE, c))
        m1 = dadd(m1, c)
        m2 = dadd(m2, v)
        m3 = dadd(m3, dmul(v, dsub(D64_ONE, dmul(D64_TWO, c))))
        m4 = dadd(m4, dmul(v, dsub(D64_ONE, dmul(_SIX, v))))
    if which == 1:
        return m1
    if which == 2:
        return m2
    if which == 3:
        return ddiv(m3, dmul(m2, dsqrt(m2)))
    return ddiv(m4, dmul(m2, m2))


# ================================================================ Wallenius' sums


def _wallenius_side(k: D64, total: D64, good: D64, drawn: D64, w: D64, up: Bool) -> D64:
    """The masses from k on upwards (or downwards), away from the mode, until one is lost."""
    var end = nch_upper(good, drawn) if up else nch_lower(total, good, drawn)
    var acc = D64_ZERO
    var i = k
    while True:  # small-loop(the masses of one scalar's tail)
        var term = _exp_word(wallenius_logpmf(i, total, good, drawn, w))
        acc = dadd(acc, term)
        if deq(i, end) or not dgt(term, dmul(_E_17, acc)):
            return acc
        i = dadd(i, D64_ONE) if up else dsub(i, D64_ONE)


def _wallenius_moment(order: Int, centre: D64, total: D64, good: D64, drawn: D64, w: D64) -> D64:
    """The mean of (X - centre)^order: the masses outwards from the law's middle."""
    return _wallenius_moment_arm(order, centre, total, good, drawn, w)


@always_inline
def _wallenius_moment_arm(order: Int, centre: D64, total: D64, good: D64, drawn: D64, w: D64) -> D64:
    """`_wallenius_moment`'s statements, inlined, for an Apple kernel's loop over the moments (`nch_stat`; AGENTS.md part 6)."""
    var middle = dfloor(wallenius_mean_start(total, good, drawn, w))
    var acc = D64_ZERO
    for side in range(2):  # small-loop(up from the middle, then down)
        var up = side == 0
        var end = nch_upper(good, drawn) if up else nch_lower(total, good, drawn)
        var i = middle
        if not up:
            if not dgt(middle, end):
                continue
            i = dsub(middle, D64_ONE)
        while True:  # small-loop(the masses of one scalar's moment)
            var term = _exp_word(wallenius_logpmf(i, total, good, drawn, w))
            var gap = dsub(i, centre)
            var value = term
            for _ in range(order):  # small-loop(a power of at most four)
                value = dmul(value, gap)
            acc = dadd(acc, value)
            if deq(i, end) or not dgt(term, dmul(_E_17, _E_17)):
                break
            i = dadd(i, D64_ONE) if up else dsub(i, D64_ONE)
    return acc


# ================================================================ the laws together


@always_inline
def nch_ok(total: D64, good: D64, drawn: D64, w: D64) -> Bool:
    return (_whole(total) and _whole(good) and _whole(drawn) and dge(good, D64_ZERO) and dge(drawn, D64_ZERO)
            and dle(good, total) and dle(drawn, total) and _positive(w))


def _tail[LAW: Int](k: D64, s1: D64, s2: D64, s3: D64, s4: D64, p: ListP, n: Int, upper: Bool) -> D64:
    """P(X <= k) or P(X > k) at an integer k."""
    comptime if LAW == DF_POISSON_BINOM:
        return _pb_tail(k, p, n, upper)
    elif LAW == DF_FISHER:
        return fisher_tail(k, s1, s2, s3, s4, upper)
    else:
        if dlt(k, nch_lower(s1, s2, s3)):
            return D64_ONE if upper else D64_ZERO
        if not dlt(k, nch_upper(s2, s3)):
            return D64_ZERO if upper else D64_ONE
        var above = dge(k, dfloor(wallenius_mean_start(s1, s2, s3, s4)))
        var side = _unit(_wallenius_side(dadd(k, D64_ONE) if above else k, s1, s2, s3, s4, above))
        return side if above == upper else dsub(D64_ONE, side)


def _quantile[LAW: Int](q: D64, lower: D64, upper: D64, start: D64, s1: D64, s2: D64, s3: D64, s4: D64, p: ListP,
                        n: Int) -> D64:
    """The smallest k with cdf(k) >= q (the module note), 0 < q < 1: from `start` by doubling steps, then halving."""
    var slack = _q(1, 10000000000000)  # 1e-13
    var above = dgt(q, D64_HALF)
    var goal = dmul(dsub(D64_ONE, q), dadd(D64_ONE, slack)) if above else dmul(q, dsub(D64_ONE, slack))
    var lo = dsub(lower, D64_ONE)
    var hi = upper
    var k = dmin(upper, dmax(lower, dfloor(start)))
    var step = D64_ONE
    var up = False
    var down = False
    for _ in range(200):  # small-loop(the search of one scalar)
        if not dgt(dsub(hi, lo), D64_ONE):
            break
        var r = _tail[LAW](k, s1, s2, s3, s4, p, n, above)
        if (dle(r, goal) if above else dge(r, goal)):
            hi = k
            down = True
        else:
            lo = k
            up = True
        if up and down:
            k = dadd(lo, dfloor(dmul(D64_HALF, dsub(hi, lo))))
        else:
            k = dmax(dadd(lo, D64_ONE), dsub(hi, step)) if down else dmin(dsub(hi, D64_ONE), dadd(lo, step))
            step = dmul(D64_TWO, step)
    return hi


@always_inline
def _further[LAW: Int, METHOD: Int](x: D64, loc: D64, lower: D64, upper: D64, centre: D64, s1: D64, s2: D64, s3: D64,
                                    s4: D64, p: ListP, n: Int) -> D64:
    """The method at x, the parameters in their domain."""
    comptime if METHOD == DISC_PPF:
        if dlt(x, D64_ZERO) or dgt(x, D64_ONE):
            return D64_NAN
        if deq(x, D64_ZERO):
            return dadd(loc, dsub(lower, D64_ONE))
        if deq(x, D64_ONE):
            return dadd(loc, upper)
        return dadd(loc, _quantile[LAW](x, lower, upper, centre, s1, s2, s3, s4, p, n))
    else:
        var k = dsub(x, loc)
        if disnan(k):
            return D64_NAN
        comptime if METHOD == DISC_CDF or METHOD == DISC_SF:
            comptime UPPER = METHOD == DISC_SF
            if dlt(k, lower):
                return D64_ONE if UPPER else D64_ZERO
            if dge(k, upper):
                return D64_ZERO if UPPER else D64_ONE
            return _tail[LAW](dfloor(k), s1, s2, s3, s4, p, n, UPPER)
        else:
            var lp = D64_NEG_INF
            if _whole(k) and dge(k, lower) and dle(k, upper):
                comptime if LAW == DF_POISSON_BINOM:
                    var law = _certain(p, n)
                    var i = dsub(k, law[0])
                    if dge(i, D64_ZERO) and dle(i, law[1]):
                        lp = _pb_sum(dto_int(i), p, n, dto_int(law[1]), False, False)
                elif LAW == DF_FISHER:
                    lp = fisher_logpmf(k, s1, s2, s3, s4)
                else:
                    lp = wallenius_logpmf(k, s1, s2, s3, s4)
            return lp if METHOD == DISC_LOGPMF else _unit(_exp_word(lp))


def pbinom_eval[METHOD: Int](x: D64, p: ListP, n: Int, loc: D64) -> D64:
    """scipy.stats.poisson_binom.<METHOD>(x, p, loc), the `n` probabilities as words at `p`."""
    if disnan(x) or disnan(loc) or n == 0:
        return D64_NAN
    var law = _certain(p, n)
    if deq(law[3], D64_ZERO):
        return D64_NAN
    return _further[DF_POISSON_BINOM, METHOD](x, loc, D64_ZERO, dfrom_int(n), law[2], D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO,
                                              p, n)


def nch_eval[WALLENIUS: Bool, METHOD: Int](x: D64, total: D64, good: D64, drawn: D64, w: D64, loc: D64,
                                           beyond: ListP) -> D64:
    """scipy.stats.nchypergeom_fisher (or, WALLENIUS, nchypergeom_wallenius).<METHOD>(x, M, n, N, odds, loc). `beyond` is the plan's
    list, which these laws hand on and never read (`_further` is poisson_binom's body too)."""
    if disnan(x) or disnan(loc) or not nch_ok(total, good, drawn, w):
        return D64_NAN
    comptime LAW = DF_WALLENIUS if WALLENIUS else DF_FISHER
    var lower = nch_lower(total, good, drawn)
    var upper = nch_upper(good, drawn)
    var centre = D64_ZERO
    comptime if METHOD == DISC_PPF:
        centre = (wallenius_mean_start(total, good, drawn, w) if WALLENIUS else
                  fisher_moments(total, good, drawn, w)[2])
    return _further[LAW, METHOD](x, loc, lower, upper, centre, total, good, drawn, w, beyond, 0)


def nch_stat[WALLENIUS: Bool](which: Int, total: D64, good: D64, drawn: D64, w: D64) -> D64:
    """The mean (1), variance (2), skewness (3) or excess kurtosis (4), parameters in their domain."""
    var mean = D64_ZERO
    var square = D64_ZERO
    var high = D64_ZERO
    comptime if WALLENIUS and is_apple_gpu():
        # (audit w953c: the mean, the variance and the higher moment are turns at one site: its mass is some 240,000 instructions)
        for turn in range(3):  # small-loop(at most three moments)
            var v = _wallenius_moment_arm(1 if turn == 0 else (2 if turn == 1 else which), mean, total, good, drawn, w)
            if turn == 0:
                mean = v
            elif turn == 1:
                square = v
            else:
                high = v
            if which == turn + 1 and turn < 2:  # (the mean or the variance itself)
                return v
    elif WALLENIUS:
        mean = _wallenius_moment(1, D64_ZERO, total, good, drawn, w)
        if which == 1:
            return mean
        square = _wallenius_moment(2, mean, total, good, drawn, w)
    else:
        var m = fisher_moments(total, good, drawn, w)
        mean = m[2]
        square = m[3]
        if which == 1:
            return mean
    if which == 2:
        return square
    comptime if not (WALLENIUS and is_apple_gpu()):
        high = (_wallenius_moment(which, mean, total, good, drawn, w) if WALLENIUS else
                fisher_central(total, good, drawn, w, which))
    if which == 3:
        return ddiv(high, dmul(square, dsqrt(square)))
    return dsub(ddiv(high, dmul(square, square)), _THREE)
