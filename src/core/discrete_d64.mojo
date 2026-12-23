# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY OF THE DISCRETE DISTRIBUTIONS (lane w731, 2026-12-23): scipy.stats' binom, bernoulli, poisson, geom,
nbinom, hypergeom and randint over binary64 WORDS (core/d64_words.mojo), so the same function is the host loop's and
every GPU kernel's. One body with a row per distribution in each small table below (its domain, its support, its log
mass, its tails, its moments); what a method does with them (`disc_eval`, `disc_quantile`) is written once.

WHO CALLS IT. The functions `stats.<d>.pmf`, `logpmf`, `cdf`, `sf`, `ppf` (core/special_tails_eval.mojo: the
distributions ST_BINOM .. of the one tail table) and `mean`, `var`, `std`, `stats` (core/stats_dist_eval.mojo), and the
exact tests of x_prep/stats_exact.mojo (binomtest, fisher_exact, barnard_exact, boschloo_exact).

THE MATHEMATICS is core/tails_d64.mojo's: no log Gamma, no incomplete beta or gamma of its own.
  log mass    binomial  C(n, k) p^k q^(n-k) = x^a y^b / B(a, b) / (p q (n + 1)) at a = k + 1, b = n - k + 1, x = p
              poisson   mu^k e^-mu / k! = x^a e^-x / Gamma(a) / mu at a = k + 1, x = mu
              nbinom    x^a y^b / B(a, b) / (q (n + k)) at a = n, b = k + 1, x = p
              hypergeom b(k; n, r) b(N - k; M - n, r) / b(N; M, r), r = N / M, three binomial masses (Loader's form)
              each prefix formed around its mode for large shapes, so no difference of large log Gammas is taken
  tails       binomial I_(1-p)(n - k, k + 1) and I_p(k + 1, n - k), poisson Q(k + 1, mu) and P(k + 1, mu), nbinom
              I_p(n, k + 1) and its complement, geometric -expm1(k log1p(-p)) and exp(k log1p(-p)); hypergeometric: the
              sum of the masses away from the mean, by their exact ratios, on the side of k that does not hold it, the
              other side its complement
  quantile    the smallest k of the support with cdf(k) >= q (SciPy's definition), by doubling steps from the mean and a
              bisection on this body's own cdf. For q > 1/2 the test is sf(k) <= 1 - q (1 - q is exact there). A tail
              within 1e-13 (relative) of the target counts as equal to it, so ppf(cdf(k)) is k although the two are
              each rounded: the value a boundary q names never depends on the last bit of an incomplete beta.

THE METHODS follow scipy.stats.rv_discrete: k' = k - loc; NaN for a NaN argument or parameters outside their domain; the
mass 0 (its log -inf) off the support or at a k' that is no integer; cdf and sf of floor(k'), 0 / 1 below and 1 / 0 from
the support's upper end on; ppf(0) the point below the support, ppf(1) its upper end, NaN outside [0, 1].
AN INFINITE n (binom, nbinom) OR mu (poisson) is in the domain, as SciPy's `_argcheck` has it, and is answered as SciPy
1.18 answers it (`_disc_unbounded`; the moments by their formulas): off the support and at the ends of q as any other
parameter; on it NaN for binom and nbinom (Boost's domain), and for poisson the limit, cdf 0, sf 1, quantile inf (the mass
0 at k = 0, NaN past it, where SciPy's k log mu - mu is inf - inf). An infinite population or bound (hypergeom, randint)
is outside the domain here: SciPy converts those to 64-bit integers, which has no defined answer.

No state, no allocation, no launch: a body that inlines into the host loop and every kernel.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dexp, dlog,
    dsqrt, dneg, dabs, deq, dgt, dge, dlt, dle, disnan, dfrom_int, dfloor, dmax, dmin,
)
from core.special_d64 import sd_expm1, sd_log1p
from core.tails_d64 import _d_gamma_log_front, _q, d_betainc, d_betaincc, d_beta_log_front, d_gammainc, d_gammaincc

#: the distributions, one row each in every table below
comptime DISC_BINOM = 0
comptime DISC_BERNOULLI = 1
comptime DISC_POISSON = 2
comptime DISC_GEOM = 3
comptime DISC_NBINOM = 4
comptime DISC_HYPERGEOM = 5
comptime DISC_RANDINT = 6
comptime DISC_COUNT = 7

#: `disc_eval`'s methods
comptime DISC_CDF = 0
comptime DISC_SF = 1
comptime DISC_PPF = 2
comptime DISC_PMF = 4
comptime DISC_LOGPMF = 5

comptime _EPS = UInt64(0x3C9CD2B297D889BC)  # 1e-16: a term below it (relative) and falling ends a sum
#: doublings of the quantile's step: every finite float64 is reached in fewer
comptime _DOUBLINGS = 1100
#: bisection steps: a bracket of float64 integers halves to one in fewer
comptime _BISECTIONS = 1100


# ================================================================ the domain and the support


@always_inline
def _whole(x: D64) -> Bool:
    """A finite integer (False for NaN)."""
    if disnan(x) or deq(dabs(x), D64_INF):
        return False
    return deq(dfloor(x), x)


@always_inline
def _probability(p: D64) -> Bool:
    return dge(p, D64_ZERO) and dle(p, D64_ONE)


@always_inline
def disc_ok[DIST: Int](s1: D64, s2: D64, s3: D64) -> Bool:
    """The parameters are in their domain (SciPy's `_argcheck`; False for NaN)."""
    comptime if DIST == DISC_BINOM:
        return (_whole(s1) or deq(s1, D64_INF)) and dge(s1, D64_ZERO) and _probability(s2)
    elif DIST == DISC_BERNOULLI:
        return _probability(s1)
    elif DIST == DISC_POISSON:
        return dge(s1, D64_ZERO)
    elif DIST == DISC_GEOM:
        return dgt(s1, D64_ZERO) and dle(s1, D64_ONE)
    elif DIST == DISC_NBINOM:
        return dgt(s1, D64_ZERO) and dgt(s2, D64_ZERO) and dle(s2, D64_ONE)
    elif DIST == DISC_HYPERGEOM:
        return (_whole(s1) and dgt(s1, D64_ZERO) and _whole(s2) and dge(s2, D64_ZERO) and dle(s2, s1)
                and _whole(s3) and dge(s3, D64_ZERO) and dle(s3, s1))
    else:
        return _whole(s1) and _whole(s2) and dgt(s2, s1)


@always_inline
def disc_lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The support's lower end."""
    comptime if DIST == DISC_GEOM:
        return D64_ONE
    elif DIST == DISC_HYPERGEOM:
        return dmax(D64_ZERO, dsub(s3, dsub(s1, s2)))
    elif DIST == DISC_RANDINT:
        return s1
    else:
        return D64_ZERO


@always_inline
def disc_upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The support's upper end."""
    comptime if DIST == DISC_BINOM:
        return s1
    elif DIST == DISC_BERNOULLI:
        return D64_ONE
    elif DIST == DISC_HYPERGEOM:
        return dmin(s2, s3)
    elif DIST == DISC_RANDINT:
        return dsub(s2, D64_ONE)
    else:
        return D64_INF


# ================================================================ the mass


@always_inline
def _exp_word(x: D64) -> D64:
    """exp(x), 0 at -inf."""
    return D64_ZERO if deq(x, D64_NEG_INF) else dexp(x)


@always_inline
def _unit(p: D64) -> D64:
    """A probability held to [0, 1] (SciPy's clip); NaN stays NaN."""
    return p if disnan(p) else dmin(D64_ONE, dmax(D64_ZERO, p))


def d_binom_logpmf(k: D64, n: D64, p: D64) -> D64:
    """log of C(n, k) p^k (1 - p)^(n - k) for integers 0 <= k <= n and 0 <= p <= 1 (the module note)."""
    if deq(n, D64_ZERO):
        return D64_ZERO
    if deq(p, D64_ZERO):
        return D64_ZERO if deq(k, D64_ZERO) else D64_NEG_INF
    if deq(p, D64_ONE):
        return D64_ZERO if deq(k, n) else D64_NEG_INF
    var front = d_beta_log_front(dadd(k, D64_ONE), dadd(dsub(n, k), D64_ONE), p, dsub(D64_ONE, p))
    return dsub(dsub(dsub(front, dlog(p)), sd_log1p(dneg(p))), dlog(dadd(n, D64_ONE)))


def d_hypergeom_logpmf(k: D64, total: D64, good: D64, drawn: D64) -> D64:
    """log of C(good, k) C(total - good, drawn - k) / C(total, drawn) for k in the support (the module note)."""
    if deq(drawn, D64_ZERO) or deq(drawn, total):
        return D64_ZERO  # one table only
    var r = ddiv(drawn, total)
    var head = dadd(d_binom_logpmf(k, good, r), d_binom_logpmf(dsub(drawn, k), dsub(total, good), r))
    return dsub(head, d_binom_logpmf(drawn, total, r))


def disc_logpmf[DIST: Int](k: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The log mass at an integer k of the support."""
    comptime if DIST == DISC_BINOM:
        return d_binom_logpmf(k, s1, s2)
    elif DIST == DISC_BERNOULLI:
        return sd_log1p(dneg(s1)) if deq(k, D64_ZERO) else dlog(s1)
    elif DIST == DISC_POISSON:
        if deq(s1, D64_ZERO):
            return D64_ZERO if deq(k, D64_ZERO) else D64_NEG_INF
        return dsub(_d_gamma_log_front(dadd(k, D64_ONE), s1), dlog(s1))
    elif DIST == DISC_GEOM:
        if deq(k, D64_ONE):
            return dlog(s1)
        if deq(s1, D64_ONE):
            return D64_NEG_INF
        return dadd(dmul(dsub(k, D64_ONE), sd_log1p(dneg(s1))), dlog(s1))
    elif DIST == DISC_NBINOM:
        if deq(s2, D64_ONE):
            return D64_ZERO if deq(k, D64_ZERO) else D64_NEG_INF
        var front = d_beta_log_front(s1, dadd(k, D64_ONE), s2, dsub(D64_ONE, s2))
        return dsub(dsub(front, sd_log1p(dneg(s2))), dlog(dadd(s1, k)))
    elif DIST == DISC_HYPERGEOM:
        return d_hypergeom_logpmf(k, s1, s2, s3)
    else:
        return dneg(dlog(dsub(s2, s1)))


@always_inline
def disc_pmf[DIST: Int](k: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The mass at an integer k of the support, at most 1 (SciPy's clip)."""
    comptime if DIST == DISC_BERNOULLI:
        return dsub(D64_ONE, s1) if deq(k, D64_ZERO) else s1
    elif DIST == DISC_RANDINT:
        return ddiv(D64_ONE, dsub(s2, s1))
    else:
        return _unit(_exp_word(disc_logpmf[DIST](k, s1, s2, s3)))


# ================================================================ the tails


def _hyper_side(k: D64, total: D64, good: D64, drawn: D64, upper: Bool) -> D64:
    """The sum of the hypergeometric masses at and below k (`upper` False) or at and above it, k in the support and the
    sum running away from the mean, each mass the last one times the exact ratio of the two, until a term is below
    1e-16 of the sum."""
    var bad_left = dadd(dsub(dsub(total, good), drawn), k)  # total - good - drawn + k
    var term = _exp_word(d_hypergeom_logpmf(k, total, good, drawn))
    var acc = term
    var i = k
    var end = dmin(good, drawn) if upper else dmax(D64_ZERO, dsub(k, bad_left))
    while not deq(i, end):  # small-loop(the masses of one scalar's tail)
        if upper:
            var next_ = dadd(i, D64_ONE)
            bad_left = dadd(bad_left, D64_ONE)
            term = dmul(term, ddiv(dmul(dsub(good, i), dsub(drawn, i)), dmul(next_, bad_left)))
            i = next_
        else:
            var up = dmul(dadd(dsub(good, i), D64_ONE), dadd(dsub(drawn, i), D64_ONE))
            term = dmul(term, ddiv(dmul(i, bad_left), up))
            bad_left = dsub(bad_left, D64_ONE)
            i = dsub(i, D64_ONE)
        acc = dadd(acc, term)
        if not dgt(term, dmul(acc, _EPS)):
            break
    return acc


def _hyper_tail(k: D64, total: D64, good: D64, drawn: D64, upper: Bool) -> D64:
    """P(X > k) (`upper`) or P(X <= k), lower end <= k < upper end: the side of k away from the mean is summed, the other
    one is its complement."""
    if dlt(k, ddiv(dmul(good, drawn), total)):
        var lo = _hyper_side(k, total, good, drawn, False)
        return dsub(D64_ONE, lo) if upper else lo
    var hi = _hyper_side(dadd(k, D64_ONE), total, good, drawn, True)
    return hi if upper else dsub(D64_ONE, hi)


def _disc_tail[DIST: Int, UPPER: Bool](k: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """P(X <= k), or P(X > k) for UPPER, at an integer k, lower end <= k < upper end: each formed directly."""
    comptime if DIST == DISC_BINOM:
        var a = dadd(k, D64_ONE)
        var b = dsub(s1, k)
        var q = dsub(D64_ONE, s2)
        comptime if UPPER:
            return d_betainc(a, b, s2, q)
        else:
            return d_betaincc(a, b, s2, q)
    elif DIST == DISC_BERNOULLI:
        comptime if UPPER:
            return s1
        else:
            return dsub(D64_ONE, s1)
    elif DIST == DISC_POISSON:
        comptime if UPPER:
            return d_gammainc(dadd(k, D64_ONE), s1)
        else:
            return d_gammaincc(dadd(k, D64_ONE), s1)
    elif DIST == DISC_GEOM:
        if deq(s1, D64_ONE):
            comptime if UPPER:
                return D64_ZERO
            else:
                return D64_ONE
        var e = dmul(k, sd_log1p(dneg(s1)))
        comptime if UPPER:
            return dexp(e)
        else:
            return dneg(sd_expm1(e))
    elif DIST == DISC_NBINOM:
        var q = dsub(D64_ONE, s2)
        comptime if UPPER:
            return d_betaincc(s1, dadd(k, D64_ONE), s2, q)
        else:
            return d_betainc(s1, dadd(k, D64_ONE), s2, q)
    elif DIST == DISC_HYPERGEOM:
        return _hyper_tail(k, s1, s2, s3, UPPER)
    else:
        comptime if UPPER:
            return ddiv(dsub(dsub(s2, D64_ONE), k), dsub(s2, s1))
        else:
            return ddiv(dadd(dsub(k, s1), D64_ONE), dsub(s2, s1))


def disc_tail[DIST: Int, UPPER: Bool](k: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """P(X <= k), or P(X > k) for UPPER, at any k (its floor), in [0, 1]."""
    if dlt(k, disc_lower[DIST](s1, s2, s3)):
        comptime if UPPER:
            return D64_ONE
        else:
            return D64_ZERO
    if dge(k, disc_upper[DIST](s1, s2, s3)):
        comptime if UPPER:
            return D64_ZERO
        else:
            return D64_ONE
    return _unit(_disc_tail[DIST, UPPER](dfloor(k), s1, s2, s3))


# ================================================================ the moments


def disc_mean[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    comptime if DIST == DISC_BINOM:
        return dmul(s1, s2)
    elif DIST == DISC_BERNOULLI or DIST == DISC_POISSON:
        return s1
    elif DIST == DISC_GEOM:
        return ddiv(D64_ONE, s1)
    elif DIST == DISC_NBINOM:
        return ddiv(dmul(s1, dsub(D64_ONE, s2)), s2)
    elif DIST == DISC_HYPERGEOM:
        return ddiv(dmul(s2, s3), s1)
    else:
        return dmul(D64_HALF, dsub(dadd(s1, s2), D64_ONE))


def disc_var[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    comptime if DIST == DISC_BINOM:
        if deq(s1, D64_INF):
            return D64_NAN  # SciPy's n p - n p^2 is inf - inf
        return dmul(dmul(s1, s2), dsub(D64_ONE, s2))
    elif DIST == DISC_BERNOULLI:
        return dmul(s1, dsub(D64_ONE, s1))
    elif DIST == DISC_POISSON:
        return s1
    elif DIST == DISC_GEOM:
        return ddiv(ddiv(dsub(D64_ONE, s1), s1), s1)
    elif DIST == DISC_NBINOM:
        return ddiv(ddiv(dmul(s1, dsub(D64_ONE, s2)), s2), s2)
    elif DIST == DISC_HYPERGEOM:
        # N (n / M) ((M - n) / M) (M - N) / (M - 1)
        var head = ddiv(dmul(s2, s3), s1)
        return dmul(dmul(head, ddiv(dsub(s1, s2), s1)), ddiv(dsub(s1, s3), dsub(s1, D64_ONE)))
    else:
        var d = dsub(s2, s1)
        return ddiv(dsub(dmul(d, d), D64_ONE), dfrom_int(12))


def disc_skew[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The skewness (SciPy's g1)."""
    comptime if DIST == DISC_BINOM or DIST == DISC_BERNOULLI:
        var p = s2 if DIST == DISC_BINOM else s1
        var npq = dmul(p, dsub(D64_ONE, p))
        comptime if DIST == DISC_BINOM:
            npq = dmul(s1, npq)
        if deq(npq, D64_ZERO):
            return D64_NAN  # one value only: SciPy's 1 / sd - 2 p / sd has no answer
        return ddiv(dsub(D64_ONE, dmul(D64_TWO, p)), dsqrt(npq))
    elif DIST == DISC_POISSON:
        return ddiv(D64_ONE, dsqrt(s1)) if dgt(s1, D64_ZERO) else D64_INF
    elif DIST == DISC_GEOM:
        return ddiv(dsub(D64_TWO, s1), dsqrt(dsub(D64_ONE, s1)))
    elif DIST == DISC_NBINOM:
        return ddiv(dsub(D64_TWO, s2), dsqrt(dmul(s1, dsub(D64_ONE, s2))))
    elif DIST == DISC_HYPERGEOM:
        # (M - 2 n) (M - 2 N) / (M (M - 2)) / sd
        var top = dmul(ddiv(dsub(s1, dmul(D64_TWO, s2)), s1), ddiv(dsub(s1, dmul(D64_TWO, s3)), dsub(s1, D64_TWO)))
        return ddiv(top, dsqrt(disc_var[DIST](s1, s2, s3)))
    else:
        return D64_ZERO


def disc_kurt[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The excess kurtosis (SciPy's g2)."""
    comptime if DIST == DISC_BINOM or DIST == DISC_BERNOULLI:
        var p = s2 if DIST == DISC_BINOM else s1
        var pq = dmul(p, dsub(D64_ONE, p))
        var npq = pq
        comptime if DIST == DISC_BINOM:
            if deq(s1, D64_ZERO):
                return D64_NAN  # no trial: SciPy's 1 / (n p q) - 6 / n has no answer
            npq = dmul(s1, pq)
        return ddiv(dsub(D64_ONE, dmul(dfrom_int(6), pq)), npq)
    elif DIST == DISC_POISSON:
        return ddiv(D64_ONE, s1) if dgt(s1, D64_ZERO) else D64_INF
    elif DIST == DISC_GEOM or DIST == DISC_NBINOM:
        # (6 q + p^2) / (r q), r = 1 for the geometric
        var p = s2 if DIST == DISC_NBINOM else s1
        var q = dsub(D64_ONE, p)
        var rq = dmul(s1, q) if DIST == DISC_NBINOM else q
        return ddiv(dadd(dmul(dfrom_int(6), q), dmul(p, p)), rq)
    elif DIST == DISC_HYPERGEOM:
        var m = dsub(s1, s2)
        var left = dsub(s1, s3)
        var six = dfrom_int(6)
        var drawn = dmul(s3, left)
        var kinds = dmul(s2, m)
        var g = dsub(dsub(dmul(s1, dadd(s1, D64_ONE)), dmul(six, drawn)), dmul(six, kinds))
        g = dmul(g, dmul(dsub(s1, D64_ONE), dmul(s1, s1)))
        g = dadd(g, dmul(dmul(six, dmul(kinds, drawn)), dsub(dmul(dfrom_int(5), s1), six)))
        var den = dmul(dmul(kinds, drawn), dmul(dsub(s1, D64_TWO), dsub(s1, dfrom_int(3))))
        return ddiv(g, den)
    else:
        var d = dsub(s2, s1)
        var d2 = dmul(d, d)
        return dneg(ddiv(dmul(dfrom_int(6), dadd(d2, D64_ONE)), dmul(dfrom_int(5), dsub(d2, D64_ONE))))


# ================================================================ the quantile


@always_inline
def _reaches[DIST: Int](k: D64, low: D64, high: D64, s1: D64, s2: D64, s3: D64) -> Bool:
    """cdf(k) >= q: by the upper tail when its target `high` is given (q > 1/2), else by the lower one."""
    if dge(high, D64_ZERO):
        return dle(disc_tail[DIST, True](k, s1, s2, s3), high)
    return dge(disc_tail[DIST, False](k, s1, s2, s3), low)


def disc_quantile[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The smallest k of the support with cdf(k) >= q, 0 < q < 1 (the module note)."""
    var slack = _q(1, 10000000000000)  # 1e-13
    var low = dmul(q, dsub(D64_ONE, slack))
    var high = dneg(D64_ONE)
    if dgt(q, D64_HALF):
        high = dmul(dsub(D64_ONE, q), dadd(D64_ONE, slack))
    var a = disc_lower[DIST](s1, s2, s3)
    var b = disc_upper[DIST](s1, s2, s3)
    var lo = dsub(a, D64_ONE)  # cdf(lo) = 0 < q
    var start = dmin(b, dmax(a, dfloor(disc_mean[DIST](s1, s2, s3))))
    var hi = start
    var step = D64_ONE
    if _reaches[DIST](start, low, high, s1, s2, s3):
        for _ in range(_DOUBLINGS):  # small-loop(the doubling steps of one scalar)
            var k = dsub(hi, step)
            if not dgt(k, lo):
                break
            if not _reaches[DIST](k, low, high, s1, s2, s3):
                lo = k
                break
            hi = k
            step = dadd(step, step)
    else:
        if disnan(disc_tail[DIST, False](start, s1, s2, s3)):
            return D64_NAN  # shapes past the incomplete beta's bound (1e16): no result
        lo = start
        for _ in range(_DOUBLINGS):  # small-loop(the doubling steps of one scalar)
            hi = dadd(lo, step)
            if not dlt(hi, b):
                hi = b
                break
            if _reaches[DIST](hi, low, high, s1, s2, s3):
                break
            lo = hi
            step = dadd(step, step)
    for _ in range(_BISECTIONS):  # small-loop(the bisection of one scalar)
        var mid = dadd(lo, dfloor(dmul(D64_HALF, dsub(hi, lo))))
        if not dgt(mid, lo) or not dlt(mid, hi):
            break
        if _reaches[DIST](mid, low, high, s1, s2, s3):
            hi = mid
        else:
            lo = mid
    return hi


# ================================================================ one method, one element


@always_inline
def _disc_unbounded[DIST: Int, METHOD: Int](x: D64, loc: D64) -> D64:
    """`disc_eval` of binom or nbinom at n = inf and of poisson at mu = inf, x and loc no NaN (AN INFINITE n OR mu in the
    module note): the support is 0 .. inf."""
    comptime POISSON = DIST == DISC_POISSON
    comptime if METHOD == DISC_PPF:
        if dlt(x, D64_ZERO) or dgt(x, D64_ONE):
            return D64_NAN
        if deq(x, D64_ZERO):
            return dsub(loc, D64_ONE)
        return dadd(loc, D64_INF) if (POISSON or deq(x, D64_ONE)) else D64_NAN
    else:
        var k = dsub(x, loc)
        if disnan(k):
            return D64_NAN
        comptime if METHOD == DISC_CDF or METHOD == DISC_SF:
            comptime BELOW = D64_ZERO if METHOD == DISC_CDF else D64_ONE
            comptime ABOVE = D64_ONE if METHOD == DISC_CDF else D64_ZERO
            if dlt(k, D64_ZERO):
                return BELOW
            if deq(k, D64_INF):
                return ABOVE
            return BELOW if POISSON else D64_NAN
        else:
            comptime NONE = D64_NEG_INF if METHOD == DISC_LOGPMF else D64_ZERO
            if dlt(k, D64_ZERO) or not _whole(k):
                return NONE
            return NONE if (POISSON and deq(k, D64_ZERO)) else D64_NAN


def disc_eval[DIST: Int, METHOD: Int](x: D64, s1: D64, s2: D64, s3: D64, loc: D64) -> D64:
    """scipy.stats.<DIST>.<METHOD>(x, shapes, loc) (the module note)."""
    if disnan(x) or disnan(loc) or not disc_ok[DIST](s1, s2, s3):
        return D64_NAN
    comptime if DIST == DISC_BINOM or DIST == DISC_POISSON or DIST == DISC_NBINOM:
        if deq(s1, D64_INF):
            return _disc_unbounded[DIST, METHOD](x, loc)
    comptime if METHOD == DISC_PPF:
        if dlt(x, D64_ZERO) or dgt(x, D64_ONE):
            return D64_NAN
        if deq(x, D64_ZERO):
            return dadd(loc, dsub(disc_lower[DIST](s1, s2, s3), D64_ONE))
        if deq(x, D64_ONE):
            return dadd(loc, disc_upper[DIST](s1, s2, s3))
        return dadd(loc, disc_quantile[DIST](x, s1, s2, s3))
    else:
        var k = dsub(x, loc)
        if disnan(k):
            return D64_NAN
        comptime if METHOD == DISC_CDF:
            return disc_tail[DIST, False](k, s1, s2, s3)
        elif METHOD == DISC_SF:
            return disc_tail[DIST, True](k, s1, s2, s3)
        else:
            var on = (_whole(k) and dge(k, disc_lower[DIST](s1, s2, s3))
                      and dle(k, disc_upper[DIST](s1, s2, s3)))
            comptime if METHOD == DISC_LOGPMF:
                return disc_logpmf[DIST](k, s1, s2, s3) if on else D64_NEG_INF
            else:
                return disc_pmf[DIST](k, s1, s2, s3) if on else D64_ZERO
