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

THE FURTHER ROWS (lane w803), DISC_FIRST ..: betabinom, betanbinom (the mass as a binomial or negative binomial one over two
beta prefixes at the posterior's mean; the tails summed mass by mass by their exact ratios, betanbinom's past 2^16 values as an
integral), boltzmann, planck and dlaplace (closed through expm1), logser (its terms, then Euler and Maclaurin's formula with the
exponential integral, so any p below 1), nhypergeom (P(X <= k) is the hypergeometric law's: at most k successes in the first k + r draws), skellam (the
noncentral chi-squared law's tails and density), yulesimon (k B(k, alpha + 1)), zipf (Hurwitz' zeta) and zipfian (harmonic
numbers by Euler and Maclaurin's formula, no loop over n).

No state, no allocation, no launch: a body that inlines into the host loop and every kernel.
"""
from std.sys.info import is_apple_gpu
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dexp, dlog,
    dsqrt, dneg, dabs, deq, dgt, dge, dlt, dle, disnan, dfrom_int, dto_int, dfloor, dmax, dmin,
)
from core.contin_d64 import _ncx2_logpdf, _ncx2_side, _ncx2_tail  # skellam's law is the noncentral chi-squared one's
from core.special_d64 import sd_expm1, sd_gammaln, sd_log1mexp, sd_log1p, sd_zeta, sd_zeta_riemann
from core.special_dist_d64 import gl16_at
from core.special_elem_d64 import sx_expn
from core.tails_d64 import (
    _d_gamma_log_front, _q, d_betainc, d_betaincc, d_beta_log_front, d_gammainc, d_gammaincc, d_log_gamma_ratio,
    d_beta_ask, d_beta_log_front_arm, d_gamma_side, D_BETA_VALUE,
)

#: the distributions, one row each in every table below
comptime DISC_BINOM = 0
comptime DISC_BERNOULLI = 1
comptime DISC_POISSON = 2
comptime DISC_GEOM = 3
comptime DISC_NBINOM = 4
comptime DISC_HYPERGEOM = 5
comptime DISC_RANDINT = 6
#: the rows from here on have their codes after the continuous distributions' (core/special_tails_eval.mojo ST_DISC_MORE)
comptime DISC_FIRST = 7
comptime DISC_BETABINOM = 7     # n, a, b
comptime DISC_BETANBINOM = 8    # n, a, b
comptime DISC_BOLTZMANN = 9     # lambda_, N
comptime DISC_DLAPLACE = 10     # a
comptime DISC_LOGSER = 11       # p
comptime DISC_NHYPERGEOM = 12   # M, n, r
comptime DISC_PLANCK = 13       # lambda_
comptime DISC_SKELLAM = 14      # mu1, mu2
comptime DISC_YULESIMON = 15    # alpha
comptime DISC_ZIPF = 16         # a
comptime DISC_ZIPFIAN = 17      # a, n
comptime DISC_COUNT = 18


def disc_shape_count(row: Int) -> Int:
    """The shape parameters of a row (once per call)."""
    if row == DISC_HYPERGEOM or row == DISC_BETABINOM or row == DISC_BETANBINOM or row == DISC_NHYPERGEOM:
        return 3
    if (row == DISC_BINOM or row == DISC_NBINOM or row == DISC_RANDINT or row == DISC_BOLTZMANN or row == DISC_SKELLAM
            or row == DISC_ZIPFIAN):
        return 2
    return 1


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
#: from here on betanbinom's masses are summed as an integral (`_betanbinom_between`)
comptime _SMOOTH = UInt64(0x40F0000000000000)  # 2^16
comptime _FORTY = UInt64(0x4044000000000000)  # e^40 = 2.4e17
comptime _EIGHT = UInt64(0x4020000000000000)
comptime _TWELVE = UInt64(0x4028000000000000)
comptime _SIXTY_FOUR = UInt64(0x4050000000000000)
comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)
comptime _TWO_PI = UInt64(0x401921FB54442D18)
comptime _THREE = UInt64(0x4008000000000000)
comptime _FOUR = UInt64(0x4010000000000000)
comptime _SIX = UInt64(0x4018000000000000)


# ================================================================ the domain and the support


@always_inline
def _whole(x: D64) -> Bool:
    """A finite integer (False for NaN)."""
    if disnan(x) or deq(dabs(x), D64_INF):
        return False
    return deq(dfloor(x), x)


@always_inline
def _positive(x: D64) -> Bool:
    """x > 0 and finite (False for NaN)."""
    return dgt(x, D64_ZERO) and not deq(x, D64_INF)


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
    elif DIST == DISC_BETABINOM or DIST == DISC_BETANBINOM:
        return _whole(s1) and dge(s1, D64_ZERO) and _positive(s2) and _positive(s3)
    elif DIST == DISC_BOLTZMANN:
        return _positive(s1) and _whole(s2) and dgt(s2, D64_ZERO)
    elif DIST == DISC_DLAPLACE or DIST == DISC_PLANCK or DIST == DISC_YULESIMON:
        return _positive(s1)
    elif DIST == DISC_LOGSER:
        return dgt(s1, D64_ZERO) and dlt(s1, D64_ONE)
    elif DIST == DISC_NHYPERGEOM:
        return (_whole(s1) and _whole(s2) and dge(s2, D64_ZERO) and dle(s2, s1) and _whole(s3) and dge(s3, D64_ZERO)
                and dle(s3, dsub(s1, s2)))
    elif DIST == DISC_SKELLAM:
        return _positive(s1) and _positive(s2)
    elif DIST == DISC_ZIPF:
        return dgt(s1, D64_ONE) and not deq(s1, D64_INF)
    elif DIST == DISC_ZIPFIAN:
        return dge(s1, D64_ZERO) and not deq(s1, D64_INF) and _whole(s2) and dgt(s2, D64_ZERO)
    else:
        return _whole(s1) and _whole(s2) and dgt(s2, s1)


@always_inline
def disc_lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The support's lower end."""
    comptime if (DIST == DISC_GEOM or DIST == DISC_LOGSER or DIST == DISC_YULESIMON or DIST == DISC_ZIPF
                 or DIST == DISC_ZIPFIAN):
        return D64_ONE
    elif DIST == DISC_DLAPLACE or DIST == DISC_SKELLAM:
        return D64_NEG_INF
    elif DIST == DISC_HYPERGEOM:
        return dmax(D64_ZERO, dsub(s3, dsub(s1, s2)))
    elif DIST == DISC_RANDINT:
        return s1
    else:
        return D64_ZERO


@always_inline
def disc_upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The support's upper end."""
    comptime if DIST == DISC_BINOM or DIST == DISC_BETABINOM:
        return s1
    elif DIST == DISC_NHYPERGEOM or DIST == DISC_ZIPFIAN:
        return s2
    elif DIST == DISC_BOLTZMANN:
        return dsub(s2, D64_ONE)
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
    return _binom_logpmf_arm(k, n, p)


@always_inline
def _binom_logpmf_arm(k: D64, n: D64, p: D64) -> D64:
    """`d_binom_logpmf`'s statements, inlined: for an Apple kernel's loop of three (`d_hypergeom_logpmf`), which keeps one site only
    where its body is the inlined function (AGENTS.md part 6; audit w953c)."""
    if deq(n, D64_ZERO):
        return D64_ZERO
    if deq(p, D64_ZERO):
        return D64_ZERO if deq(k, D64_ZERO) else D64_NEG_INF
    if deq(p, D64_ONE):
        return D64_ZERO if deq(k, n) else D64_NEG_INF
    return _binom_of_front(d_beta_log_front_arm(dadd(k, D64_ONE), dadd(dsub(n, k), D64_ONE), p, dsub(D64_ONE, p)), n, p)


@always_inline
def _binom_of_front(front: D64, n: D64, p: D64) -> D64:
    """The binomial log mass from its beta prefix, 0 < p < 1: less log p, log(1 - p) and log(n + 1)."""
    return dsub(dsub(dsub(front, dlog(p)), sd_log1p(dneg(p))), dlog(dadd(n, D64_ONE)))


def d_hypergeom_logpmf(k: D64, total: D64, good: D64, drawn: D64) -> D64:
    """log of C(good, k) C(total - good, drawn - k) / C(total, drawn) for k in the support (the module note)."""
    if deq(drawn, D64_ZERO) or deq(drawn, total):
        return D64_ZERO  # one table only
    var r = ddiv(drawn, total)
    comptime if is_apple_gpu():
        # (audit w953c: the three binomial masses are turns at one site: each some 147,000 instructions inlined)
        var head = D64_ZERO
        for leg in range(3):  # small-loop(the three masses, in the order of the statements below)
            var v = _binom_logpmf_arm(k if leg == 0 else (dsub(drawn, k) if leg == 1 else drawn),
                                      good if leg == 0 else (dsub(total, good) if leg == 1 else total), r)
            head = v if leg == 0 else (dadd(head, v) if leg == 1 else dsub(head, v))
        return head
    else:
        var head = dadd(d_binom_logpmf(k, good, r), d_binom_logpmf(dsub(drawn, k), dsub(total, good), r))
        return dsub(head, d_binom_logpmf(drawn, total, r))


@always_inline
def d_hypergeom_row_pmf(k: D64, total: D64, good: D64, drawn: D64, rate: D64, whole: D64) -> D64:
    """`disc_pmf` of the hypergeometric law for a caller that walks k with the margins held: `rate` = drawn / total and `whole` =
    `d_binom_logpmf(drawn, total, rate)`, which no k changes, are formed once by the caller. The word `disc_pmf` answers."""
    if deq(drawn, D64_ZERO) or deq(drawn, total):
        return D64_ONE  # one table only
    var head = D64_ZERO
    comptime if is_apple_gpu():
        for leg in range(2):  # small-loop(the two masses at one site, as in `d_hypergeom_logpmf`)
            var v = _binom_logpmf_arm(k if leg == 0 else dsub(drawn, k), good if leg == 0 else dsub(total, good), rate)
            head = v if leg == 0 else dadd(head, v)
    else:
        head = dadd(d_binom_logpmf(k, good, rate), d_binom_logpmf(dsub(drawn, k), dsub(total, good), rate))
    return _unit(_exp_word(dsub(head, whole)))


@always_inline
def _posterior_fronts(a: D64, b: D64, up: D64, down: D64, a3: D64, b3: D64, x: D64, y: D64, y3: D64, third: Bool,
                      mut head: D64) -> D64:
    """What betabinom's and betanbinom's log masses read, in an Apple kernel: the beta prefix at (a, b, x, y) less the one at
    (up, down, x, y) into `head`, and for `third` the one at (a3, b3, x, y3), as three turns at one site (audit w953c)."""
    var last = D64_ZERO
    for leg in range(3):  # small-loop(the three prefixes)
        if leg == 2 and not third:
            break
        var v = d_beta_log_front_arm(a if leg == 0 else (up if leg == 1 else a3), b if leg == 0 else (down if leg == 1 else b3),
                                     x, y3 if leg == 2 else y)
        if leg == 0:
            head = v
        elif leg == 1:
            head = dsub(head, v)
        else:
            last = v
    return last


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
    elif DIST == DISC_RANDINT:
        return dneg(dlog(dsub(s2, s1)))
    elif DIST == DISC_BETABINOM:
        # C(n, k) B(k + a, n - k + b) / B(a, b) as binomial(k; n, x) over the two beta prefixes at x, the posterior's mean
        if deq(s1, D64_ZERO):
            return D64_ZERO
        var up = dadd(k, s2)
        var down = dadd(dsub(s1, k), s3)
        var whole = dadd(up, down)
        var x = ddiv(up, whole)
        var y = ddiv(down, whole)
        comptime if is_apple_gpu():
            var head = D64_ZERO
            var inside = not deq(x, D64_ZERO) and not deq(x, D64_ONE)
            var front = _posterior_fronts(s2, s3, up, down, dadd(k, D64_ONE), dadd(dsub(s1, k), D64_ONE), x, y,
                                          dsub(D64_ONE, x), inside, head)
            var mass: D64
            if inside:
                mass = _binom_of_front(front, s1, x)
            else:  # (`d_binom_logpmf` at p = 0 and 1)
                mass = D64_ZERO if deq(k, s1 if deq(x, D64_ONE) else D64_ZERO) else D64_NEG_INF
            return dadd(head, mass)
        else:
            var head = dsub(d_beta_log_front(s2, s3, x, y), d_beta_log_front(up, down, x, y))
            return dadd(head, d_binom_logpmf(k, s1, x))
    elif DIST == DISC_BETANBINOM:
        # nbinom(k; n, x) over the two beta prefixes at x = (a + n) / (a + n + b + k)
        if deq(s1, D64_ZERO):
            return D64_ZERO if deq(k, D64_ZERO) else D64_NEG_INF
        var up = dadd(s2, s1)
        var down = dadd(s3, k)
        var whole = dadd(up, down)
        var x = ddiv(up, whole)
        var y = ddiv(down, whole)
        comptime if is_apple_gpu():
            var head = D64_ZERO
            var front = _posterior_fronts(s2, s3, up, down, s1, dadd(k, D64_ONE), x, y, y, True, head)
            return dadd(head, dsub(dsub(front, dlog(y)), dlog(dadd(s1, k))))
        else:
            var head = dsub(d_beta_log_front(s2, s3, x, y), d_beta_log_front(up, down, x, y))
            return dadd(head, dsub(dsub(d_beta_log_front(s1, dadd(k, D64_ONE), x, y), dlog(y)), dlog(dadd(s1, k))))
    elif DIST == DISC_BOLTZMANN:
        var fact = dsub(sd_log1mexp(s1), sd_log1mexp(dmul(s1, s2)))
        return dsub(fact, dmul(s1, k))
    elif DIST == DISC_PLANCK:
        return dsub(sd_log1mexp(s1), dmul(s1, k))
    elif DIST == DISC_DLAPLACE:
        # tanh(a / 2) = (1 - e^-a) / (1 + e^-a)
        var e = dneg(sd_expm1(dneg(s1)))
        return dsub(dsub(dlog(e), sd_log1p(dexp(dneg(s1)))), dmul(s1, dabs(k)))
    elif DIST == DISC_LOGSER:
        return dsub(dsub(dmul(k, dlog(s1)), dlog(k)), dlog(dneg(sd_log1p(dneg(s1)))))
    elif DIST == DISC_NHYPERGEOM:
        # k successes and r - 1 failures in the first k + r - 1 draws, then a failure
        if deq(s3, D64_ZERO):
            return D64_ZERO if deq(k, D64_ZERO) else D64_NEG_INF
        var before = dsub(dadd(k, s3), D64_ONE)
        var share = ddiv(dadd(dsub(dsub(s1, s2), s3), D64_ONE), dsub(s1, before))
        return dadd(d_hypergeom_logpmf(k, s1, s2, before), dlog(share))
    elif DIST == DISC_SKELLAM:
        # twice the noncentral chi-squared density at the one mean, with 2 (|k| + 1) degrees of freedom and the other
        var below = dlt(k, D64_ZERO)
        var one = dmul(D64_TWO, s2 if below else s1)
        var two = dmul(D64_TWO, s1 if below else s2)
        return dadd(_LN2, _ncx2_logpdf(one, dmul(D64_TWO, dadd(dabs(k), D64_ONE)), two))
    elif DIST == DISC_YULESIMON:
        return dadd(dlog(s1), _yule_log_beta(k, s1))
    elif DIST == DISC_ZIPF:
        return dneg(dadd(dmul(s1, dlog(k)), dlog(sd_zeta_riemann(s1))))
    else:
        comptime assert DIST == DISC_ZIPFIAN, "a law without a mass"
        return dneg(dadd(dmul(s1, dlog(k)), dlog(d_power_sum(s1, D64_ONE, s2))))


@always_inline
def _yule_log_beta(k: D64, alpha: D64) -> D64:
    """log B(k, alpha + 1) = log Gamma(alpha + 1) - log(Gamma(k + alpha + 1) / Gamma(k))."""
    var up = dadd(alpha, D64_ONE)
    return dsub(sd_gammaln(up), d_log_gamma_ratio(k, up))


def d_power_sum(a: D64, lo: D64, hi: D64) -> D64:
    """sum_k k^-a over the integers lo <= k <= hi, 1 <= lo, any finite a: the first 32 + 2 a terms one by one (fewer where
    they fall below 1e-16 of the sum), the rest by Euler and Maclaurin's formula, whose sixth correction is then below
    1e-16 of it: a generalized harmonic number without a loop over n."""
    if dgt(lo, hi):
        return D64_ZERO
    var direct = 32
    if dgt(a, D64_ZERO):
        direct += 2 * dto_int(dmin(a, dfrom_int(100000)))
    var total = D64_ZERO
    var k = lo
    for _ in range(direct):  # small-loop(the first terms of one scalar's sum)
        var term = dexp(dneg(dmul(a, dlog(k))))
        total = dadd(total, term)
        if deq(k, hi) or (dgt(a, D64_TWO) and not dgt(dmul(term, k), dmul(total, _EPS))):
            return total
        k = dadd(k, D64_ONE)
    # from k on: the integral, the half ends, and B_2j / (2 j)! (a)_(2 j - 1) (k^(-a - 2 j + 1) - hi^(-a - 2 j + 1))
    var span = dlog(ddiv(hi, k))
    var low = dexp(dneg(dmul(a, dlog(k))))
    var high = dexp(dneg(dmul(a, dlog(hi))))
    var rest = dsub(D64_ONE, a)
    var integral = span if deq(rest, D64_ZERO) else ddiv(sd_expm1(dmul(rest, span)), rest)
    var part = dadd(dmul(dmul(low, k), integral), dmul(D64_HALF, dadd(low, high)))
    var up = ddiv(dmul(a, low), k)
    var down = ddiv(dmul(a, high), hi)
    for j in range(1, 7):  # small-loop(the six corrections)
        var weight: D64
        if j == 1:
            weight = _q(1, 12)
        elif j == 2:
            weight = _q(-1, 720)
        elif j == 3:
            weight = _q(1, 30240)
        elif j == 4:
            weight = _q(-1, 1209600)
        elif j == 5:
            weight = _q(1, 47900160)
        else:
            weight = _q(-691, 1307674368000)
        part = dadd(part, dmul(weight, dsub(up, down)))
        var rise = dmul(dadd(a, dfrom_int(2 * j - 1)), dadd(a, dfrom_int(2 * j)))
        up = ddiv(ddiv(dmul(up, rise), k), k)
        down = ddiv(ddiv(dmul(down, rise), hi), hi)
    return dadd(total, part)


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


@always_inline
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


@always_inline
def _hyper_tail(k: D64, total: D64, good: D64, drawn: D64, upper: Bool) -> D64:
    """P(X > k) (`upper`) or P(X <= k), lower end <= k < upper end: the side of k away from the mean is summed, the other
    one is its complement."""
    comptime if is_apple_gpu():
        # (lane w953 round 4: the two sides of the mean at one site, as betabinom's: the same call on the same operands)
        var below = dlt(k, ddiv(dmul(good, drawn), total))
        var side = _hyper_side(k if below else dadd(k, D64_ONE), total, good, drawn, not below)
        return dsub(D64_ONE, side) if below == upper else side
    else:
        if dlt(k, ddiv(dmul(good, drawn), total)):
            var lo = _hyper_side(k, total, good, drawn, False)
            return dsub(D64_ONE, lo) if upper else lo
        var hi = _hyper_side(dadd(k, D64_ONE), total, good, drawn, True)
        return hi if upper else dsub(D64_ONE, hi)


@always_inline
def _mass_ratio[DIST: Int](k: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """P(k + 1) / P(k) of the laws summed mass by mass."""
    var k1 = dadd(k, D64_ONE)
    comptime if DIST == DISC_BETABINOM:
        var left = dsub(s1, k)
        return ddiv(dmul(left, dadd(k, s2)), dmul(k1, dadd(dsub(left, D64_ONE), s3)))
    elif DIST == DISC_BETANBINOM:
        return ddiv(dmul(dadd(s1, k), dadd(s3, k)), dmul(k1, dadd(dadd(s1, s2), dadd(s3, k))))
    else:
        comptime assert DIST == DISC_NHYPERGEOM, "a law without a ratio"
        return ddiv(dmul(dadd(k, s3), dsub(s2, k)), dmul(k1, dsub(dsub(s1, s3), k)))


def _mass_side[DIST: Int](k: D64, upper: Bool, s1: D64, s2: D64, s3: D64) -> D64:
    """The sum of the masses at and below k (`upper` False) or at and above it, each the last one times the exact ratio of the
    two, until a falling term is below 1e-16 of the sum."""
    var term = _exp_word(disc_logpmf[DIST](k, s1, s2, s3))
    var acc = term
    var i = k
    var end = disc_upper[DIST](s1, s2, s3) if upper else D64_ZERO
    while not deq(i, end):  # small-loop(the masses of one scalar's tail)
        var next_: D64
        if upper:
            next_ = dmul(term, _mass_ratio[DIST](i, s1, s2, s3))
            i = dadd(i, D64_ONE)
        else:
            i = dsub(i, D64_ONE)
            next_ = ddiv(term, _mass_ratio[DIST](i, s1, s2, s3))
        acc = dadd(acc, next_)
        if dle(next_, term) and not dgt(next_, dmul(acc, _EPS)):
            break
        term = next_
    return acc


def _logser_beyond(first: D64, p: D64) -> D64:
    """sum_(j >= first) p^j / j for any p of (0, 1). With r = -log p: at r >= 1/8 the terms themselves (they fall by e^-r: at
    most 300); below it the terms up to 63, then from K = max(first, 64) Euler and Maclaurin's formula for f(x) = e^(-r x) / x:
    the integral E1(r K), half of f(K), and four corrections B_2m / (2 m)! e^(-z) S_(2m - 1)(z) / K^(2 m), z = r K, S_n = n
    S_(n - 1) + z^n (the derivatives' polynomials); the fifth is below 1e-16 of the sum."""
    var rate = dneg(dlog(p))
    var smooth = dlt(rate, _q(1, 8))
    var total = D64_ZERO
    var j = first
    while not smooth or dlt(j, _SIXTY_FOUR):  # small-loop(the first terms of one scalar's sum)
        var term = ddiv(dexp(dneg(dmul(rate, j))), j)
        total = dadd(total, term)
        if not smooth and not dgt(dmul(_EIGHT, term), dmul(total, _EPS)):
            return total
        j = dadd(j, D64_ONE)
    var z = dmul(rate, j)
    var fall = ddiv(dexp(dneg(z)), j)
    var part = dadd(sx_expn(D64_ONE, z), dmul(D64_HALF, fall))
    var poly = D64_ONE
    var power = D64_ONE
    var scale = fall
    for n in range(1, 8):  # small-loop(the derivatives of the four corrections)
        power = dmul(power, z)
        poly = dadd(dmul(dfrom_int(n), poly), power)
        scale = ddiv(scale, j)
        if n == 1:
            part = dadd(part, dmul(_q(1, 12), dmul(poly, scale)))
        elif n == 3:
            part = dadd(part, dmul(_q(-1, 720), dmul(poly, scale)))
        elif n == 5:
            part = dadd(part, dmul(_q(1, 30240), dmul(poly, scale)))
        elif n == 7:
            part = dadd(part, dmul(_q(-1, 1209600), dmul(poly, scale)))
    return dadd(total, part)


@always_inline
def _logser_tail(k: D64, p: D64, upper: Bool) -> D64:
    """logser's tails at any k and p: the upper one summed on its own side (`_logser_beyond`), the lower one its complement but
    for the first 64 values, whose terms are added. (`upper` is a compile-time word but in an Apple kernel's quantile: lane
    w953 round 4, `_disc_tail_side`.)"""
    var whole = dneg(sd_log1p(dneg(p)))
    if not upper:
        if dle(k, _SIXTY_FOUR):
            var total = D64_ZERO
            var rate = dlog(p)
            var j = D64_ONE
            while dle(j, k):  # small-loop(the sum of one scalar)
                total = dadd(total, ddiv(dexp(dmul(rate, j)), j))
                j = dadd(j, D64_ONE)
            return ddiv(total, whole)
    var far = ddiv(_logser_beyond(dadd(k, D64_ONE), p), whole)
    return far if upper else dsub(D64_ONE, far)


@always_inline
def _betanbinom_mass(x: D64, n: D64, a: D64, b: D64) -> D64:
    """x P(x), the mass continued to a real x."""
    return dexp(dadd(disc_logpmf[DISC_BETANBINOM](x, n, a, b), dlog(x)))


def _betanbinom_between(lo: D64, hi: D64, n: D64, a: D64, b: D64) -> D64:
    """sum of the masses of betanbinom at the integers lo <= k <= hi, lo >= 2^16, `hi` +inf for all above. The mass is smooth
    over a unit there (its logarithm's slope is a few shapes over k), so Euler and Maclaurin's formula with one correction
    leaves less than 1e-16: the integral, the half ends, a twelfth of the slopes' difference (P(k + 1) / P(k) - 1 for f' /
    f). The integral runs over u = log x by 16-point Gauss-Legendre panels no wider than the law of log X (whose deviation
    is at least that of the shapes' own, sqrt(1 / a + 1 / b + 1 / n)); above, until a panel past the mode adds nothing, or
    until x passes e^40 times the shapes' sum, from where the mass is a power: x P(x) / a is left."""
    var share = dadd(dadd(ddiv(D64_ONE, a), ddiv(D64_ONE, b)), ddiv(D64_ONE, n))
    var wide = dmin(D64_ONE, dsqrt(share))
    var u = dlog(lo)
    var endless = deq(hi, D64_INF)
    var end = dadd(dlog(dmax(lo, dadd(dadd(n, a), b))), _FORTY) if endless else dlog(hi)
    var total = D64_ZERO
    var before = D64_ZERO
    var done = False
    while dlt(u, end):  # small-loop(the panels of one scalar's integral: at most (40 + log of the shapes) / width)
        var width = dmin(wide, dsub(end, u))
        var half = dmul(D64_HALF, width)
        var middle = dadd(u, half)
        var panel = D64_ZERO
        for j in range(8):  # small-loop(the rule's nodes)
            var gx = D64_ZERO
            var gw = D64_ZERO
            gl16_at(j, gx, gw)
            var off = dmul(half, gx)
            var pair = dadd(_betanbinom_mass(dexp(dadd(middle, off)), n, a, b),
                            _betanbinom_mass(dexp(dsub(middle, off)), n, a, b))
            panel = dadd(panel, dmul(gw, pair))
        panel = dmul(half, panel)
        total = dadd(total, panel)
        u = dadd(u, width)
        if endless and dle(panel, before) and not dgt(panel, dmul(total, _EPS)):
            done = True
            break
        before = panel
    var first = ddiv(_betanbinom_mass(lo, n, a, b), lo)
    var slope = dmul(first, dsub(_mass_ratio[DISC_BETANBINOM](lo, n, a, b), D64_ONE))
    total = dsub(dadd(total, dmul(D64_HALF, first)), ddiv(slope, _TWELVE))
    if endless:
        return total if done else dadd(total, ddiv(_betanbinom_mass(dexp(end), n, a, b), a))
    var last = ddiv(_betanbinom_mass(hi, n, a, b), hi)
    slope = dmul(last, dsub(_mass_ratio[DISC_BETANBINOM](hi, n, a, b), D64_ONE))
    return dadd(dadd(total, dmul(D64_HALF, last)), ddiv(slope, _TWELVE))


@always_inline
def _betanbinom_between_one(lo: D64, hi: D64, n: D64, a: D64, b: D64) -> D64:
    """`_betanbinom_between` in an Apple kernel (audit w953c: the Mojo compiler's Metal path inlines every call, and the mass, three
    beta prefixes, stood at five sites there): each of its readings of the mass is a turn at ONE site, at the same places in
    the same order, and the same sums are made of them. `read`: 0 to 15 a panel's nodes, two a node of the rule (above the middle,
    then below it), 16 the lower end, 17 the upper end or the far end of an endless sum."""
    var share = dadd(dadd(ddiv(D64_ONE, a), ddiv(D64_ONE, b)), ddiv(D64_ONE, n))
    var wide = dmin(D64_ONE, dsqrt(share))
    var u = dlog(lo)
    var endless = deq(hi, D64_INF)
    var end = dadd(dlog(dmax(lo, dadd(dadd(n, a), b))), _FORTY) if endless else dlog(hi)
    var total = D64_ZERO
    var before = D64_ZERO
    var done = False
    var width = D64_ZERO
    var half = D64_ZERO
    var middle = D64_ZERO
    var panel = D64_ZERO
    var above = D64_ZERO
    var read_ = 0 if dlt(u, end) else 16
    while True:  # small-loop(the readings of one scalar's integral)
        var x = lo
        var gw = D64_ZERO
        if read_ < 16:
            if read_ == 0:
                width = dmin(wide, dsub(end, u))
                half = dmul(D64_HALF, width)
                middle = dadd(u, half)
                panel = D64_ZERO
            var gx = D64_ZERO
            gl16_at(read_ // 2, gx, gw)
            var off = dmul(half, gx)
            x = dexp(dadd(middle, off) if read_ % 2 == 0 else dsub(middle, off))
        elif read_ == 17:
            x = dexp(end) if endless else hi
        var v = _betanbinom_mass(x, n, a, b)
        if read_ < 16:
            if read_ % 2 == 0:
                above = v
            else:
                panel = dadd(panel, dmul(gw, dadd(above, v)))
            read_ += 1
            if read_ == 16:
                panel = dmul(half, panel)
                total = dadd(total, panel)
                u = dadd(u, width)
                if endless and dle(panel, before) and not dgt(panel, dmul(total, _EPS)):
                    done = True
                else:
                    before = panel
                    if dlt(u, end):
                        read_ = 0
            continue
        var place = lo if read_ == 16 else hi
        if read_ == 17 and endless:
            return dadd(total, ddiv(v, a))
        var own = ddiv(v, place)
        var slope = ddiv(dmul(own, dsub(_mass_ratio[DISC_BETANBINOM](place, n, a, b), D64_ONE)), _TWELVE)
        total = dadd(total, dmul(D64_HALF, own))
        if read_ == 17:
            return dadd(total, slope)
        total = dsub(total, slope)
        if done:
            return total
        read_ = 17


@always_inline
def _betanbinom_side(k: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """betanbinom's tails in an Apple kernel (audit w953c), the statements of `_disc_tail_side`'s other columns with the sum of the
    masses (`_mass_side`) and the integral at one site each. `near`: the value next to k on the side asked for is below 2^16. Then
    the masses up to k; the upper tail is one less them, or above a half the masses from 2^16 down to k + 1 and the integral
    beyond. Else the integral from k + 1 on, the upper tail itself; the lower one is one less it, or above a half, the second
    turn, the masses below 2^16 and the integral from there to k."""
    var from_ = dadd(k, D64_ONE)
    var near = dlt(from_ if upper else k, _SMOOTH)
    var part = D64_ZERO
    for leg in range(2):  # small-loop(at most two integrals)
        if near or leg == 1:
            part = _mass_side[DISC_BETANBINOM](k if near else dsub(_SMOOTH, D64_ONE), False, s1, s2, s3)
            if near:
                if not upper:
                    return part
                if dle(part, D64_HALF):
                    return dsub(D64_ONE, part)
                # the masses up to 2^16 from above down, then what is beyond
                var i = dsub(_SMOOTH, D64_ONE)
                var term = _exp_word(disc_logpmf[DISC_BETANBINOM](i, s1, s2, s3))
                part = term
                while dgt(i, from_):  # small-loop(the masses of one scalar's tail)
                    i = dsub(i, D64_ONE)
                    term = ddiv(term, _mass_ratio[DISC_BETANBINOM](i, s1, s2, s3))
                    part = dadd(part, term)
        var beyond = _betanbinom_between_one(_SMOOTH if near or leg == 1 else from_, k if leg == 1 else D64_INF, s1, s2, s3)
        if near or leg == 1:
            return dadd(part, beyond)
        if upper:
            return beyond
        if dle(beyond, D64_HALF):
            return dsub(D64_ONE, beyond)
    return part  # (every path has answered)


@always_inline
def _disc_tail_side[DIST: Int](k: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """P(X <= k), or P(X > k) for `upper`, at an integer k, lower end <= k < upper end: each formed directly.
    ONE ARM for the two sides (lane w953 round 4; core/tails_d64.mojo's note at its imports): `disc_tail[DIST, UPPER]` calls
    it with the side a compile-time word, which folds to the statements each side had; an Apple kernel that reads a tail
    whose side is known at run time (`disc_quantile`: the side is the half of [0, 1] its probability lies in) calls it once
    with the side a word, and binom's, nbinom's and poisson's incomplete beta or gamma stand once (`d_beta_ask`,
    `d_gamma_side`)."""
    comptime if DIST == DISC_BINOM:
        var a = dadd(k, D64_ONE)
        var b = dsub(s1, k)
        var q = dsub(D64_ONE, s2)
        comptime if is_apple_gpu():
            # (`d_beta_side` through the inlined site, `d_beta_ask`: a short loop over a bare call is written out again)
            return d_beta_ask(a, b, s2, q, not upper, D_BETA_VALUE)
        else:
            if upper:
                return d_betainc(a, b, s2, q)
            else:
                return d_betaincc(a, b, s2, q)
    elif DIST == DISC_BERNOULLI:
        if upper:
            return s1
        else:
            return dsub(D64_ONE, s1)
    elif DIST == DISC_POISSON:
        comptime if is_apple_gpu():
            return d_gamma_side(dadd(k, D64_ONE), s1, not upper)
        else:
            if upper:
                return d_gammainc(dadd(k, D64_ONE), s1)
            else:
                return d_gammaincc(dadd(k, D64_ONE), s1)
    elif DIST == DISC_GEOM:
        if deq(s1, D64_ONE):
            if upper:
                return D64_ZERO
            else:
                return D64_ONE
        var e = dmul(k, sd_log1p(dneg(s1)))
        if upper:
            return dexp(e)
        else:
            return dneg(sd_expm1(e))
    elif DIST == DISC_NBINOM:
        var q = dsub(D64_ONE, s2)
        comptime if is_apple_gpu():
            return d_beta_ask(s1, dadd(k, D64_ONE), s2, q, upper, D_BETA_VALUE)
        else:
            if upper:
                return d_betaincc(s1, dadd(k, D64_ONE), s2, q)
            else:
                return d_betainc(s1, dadd(k, D64_ONE), s2, q)
    elif DIST == DISC_HYPERGEOM:
        return _hyper_tail(k, s1, s2, s3, upper)
    elif DIST == DISC_RANDINT:
        if upper:
            return ddiv(dsub(dsub(s2, D64_ONE), k), dsub(s2, s1))
        else:
            return ddiv(dadd(dsub(k, s1), D64_ONE), dsub(s2, s1))
    elif DIST == DISC_BETABINOM:
        # the side of k away from the mean is summed, the other one is its complement
        comptime if is_apple_gpu():
            # (the two sides at one site: core/contin_d64.mojo's module note, ONE SITE)
            var below = dlt(k, ddiv(dmul(s1, s2), dadd(s2, s3)))
            var side = _mass_side[DIST](k if below else dadd(k, D64_ONE), not below, s1, s2, s3)
            return dsub(D64_ONE, side) if below == upper else side
        else:
            if dlt(k, ddiv(dmul(s1, s2), dadd(s2, s3))):
                var lo = _mass_side[DIST](k, False, s1, s2, s3)
                return dsub(D64_ONE, lo) if upper else lo
            var hi = _mass_side[DIST](dadd(k, D64_ONE), True, s1, s2, s3)
            return hi if upper else dsub(D64_ONE, hi)
    elif DIST == DISC_BETANBINOM:
        # its upper tail falls as k^-a only: mass by mass up to 2^16, past it both sides by `_betanbinom_between`
        if deq(s1, D64_ZERO):
            return D64_ZERO if upper else D64_ONE
        comptime if is_apple_gpu():
            return _betanbinom_side(k, s1, s2, s3, upper)
        else:
            if upper:
                var from_ = dadd(k, D64_ONE)
                if dge(from_, _SMOOTH):
                    return _betanbinom_between(from_, D64_INF, s1, s2, s3)
                var lo = _mass_side[DIST](k, False, s1, s2, s3)
                if dle(lo, D64_HALF):
                    return dsub(D64_ONE, lo)
                var near = D64_ZERO
                if dlt(from_, _SMOOTH):
                    # the masses up to 2^16 from above down, then what is beyond
                    var i = dsub(_SMOOTH, D64_ONE)
                    var term = _exp_word(disc_logpmf[DIST](i, s1, s2, s3))
                    near = term
                    while dgt(i, from_):  # small-loop(the masses of one scalar's tail)
                        i = dsub(i, D64_ONE)
                        term = ddiv(term, _mass_ratio[DIST](i, s1, s2, s3))
                        near = dadd(near, term)
                return dadd(near, _betanbinom_between(_SMOOTH, D64_INF, s1, s2, s3))
            else:
                if dlt(k, _SMOOTH):
                    return _mass_side[DIST](k, False, s1, s2, s3)
                var beyond = _betanbinom_between(dadd(k, D64_ONE), D64_INF, s1, s2, s3)
                if dle(beyond, D64_HALF):
                    return dsub(D64_ONE, beyond)
                return dadd(_mass_side[DIST](dsub(_SMOOTH, D64_ONE), False, s1, s2, s3),
                            _betanbinom_between(_SMOOTH, k, s1, s2, s3))
    elif DIST == DISC_BOLTZMANN:
        var whole = sd_expm1(dneg(dmul(s1, s2)))
        var k1 = dadd(k, D64_ONE)
        if upper:
            return dmul(dexp(dneg(dmul(s1, k1))), ddiv(sd_expm1(dneg(dmul(s1, dsub(s2, k1)))), whole))
        else:
            return ddiv(sd_expm1(dneg(dmul(s1, k1))), whole)
    elif DIST == DISC_PLANCK:
        var e = dneg(dmul(s1, dadd(k, D64_ONE)))
        return dexp(e) if upper else dneg(sd_expm1(e))
    elif DIST == DISC_DLAPLACE:
        # below 0: e^(a k) / (1 + e^-a); from 0 on the upper tail e^(-a (k + 1)) / (1 + e^-a)
        var low = dlt(k, D64_ZERO)
        var far = ddiv(dexp(dmul(s1, k if low else dneg(dadd(k, D64_ONE)))), dadd(D64_ONE, dexp(dneg(s1))))
        return far if low != upper else dsub(D64_ONE, far)
    elif DIST == DISC_LOGSER:
        return _logser_tail(k, s1, upper)
    elif DIST == DISC_NHYPERGEOM:
        # at most k successes before the r-th failure: at most k of them in the first k + r draws
        if deq(s3, D64_ZERO):
            return D64_ZERO if upper else D64_ONE
        return _hyper_tail(k, s1, s2, dadd(k, s3), upper)
    elif DIST == DISC_SKELLAM:
        # P(X <= k) is the noncentral chi-squared law's (Johnson, 1959), its other tail from the side of 0 that k is on
        var one = dmul(D64_TWO, s1)
        var two = dmul(D64_TWO, s2)
        comptime if is_apple_gpu():
            # (the two sides of 0 at one site: core/contin_d64.mojo's module note, ONE SITE)
            var below = dlt(k, D64_ZERO)
            var x = dmul(dneg(D64_TWO), k) if below else dmul(D64_TWO, dadd(k, D64_ONE))
            return _ncx2_side(two if below else one, x, one if below else two, below == upper)
        else:
            if dlt(k, D64_ZERO):
                return (_ncx2_tail[True](two, dmul(dneg(D64_TWO), k), one) if upper
                        else _ncx2_tail[False](two, dmul(dneg(D64_TWO), k), one))
            return (_ncx2_tail[False](one, dmul(D64_TWO, dadd(k, D64_ONE)), two) if upper
                    else _ncx2_tail[True](one, dmul(D64_TWO, dadd(k, D64_ONE)), two))
    elif DIST == DISC_YULESIMON:
        var e = dadd(dlog(k), _yule_log_beta(k, s1))
        return dexp(e) if upper else dneg(sd_expm1(e))
    elif DIST == DISC_ZIPF:
        if upper:
            return ddiv(sd_zeta(s1, dadd(k, D64_ONE)), sd_zeta_riemann(s1))
        else:
            return ddiv(d_power_sum(s1, D64_ONE, k), sd_zeta_riemann(s1))
    else:
        comptime assert DIST == DISC_ZIPFIAN, "a law without a tail"
        var whole = d_power_sum(s1, D64_ONE, s2)
        if upper:
            return ddiv(d_power_sum(s1, dadd(k, D64_ONE), s2), whole)
        else:
            return ddiv(d_power_sum(s1, D64_ONE, k), whole)


def disc_tail[DIST: Int, UPPER: Bool](k: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """P(X <= k), or P(X > k) for UPPER, at any k (its floor), in [0, 1]."""
    return disc_tail_side[DIST](k, s1, s2, s3, UPPER)


@always_inline
def disc_tail_side[DIST: Int](k: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`disc_tail` with the side a word (`_disc_tail_side`'s note): the statements `disc_tail` had."""
    if dlt(k, disc_lower[DIST](s1, s2, s3)):
        if upper:
            return D64_ONE
        else:
            return D64_ZERO
    if dge(k, disc_upper[DIST](s1, s2, s3)):
        if upper:
            return D64_ZERO
        else:
            return D64_ONE
    return _unit(_disc_tail_side[DIST](dfloor(k), s1, s2, s3, upper))


@always_inline
def disc_tails_sum[DIST: Int](near_at: D64, near_upper: Bool, two: Bool, far_at: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The tail of side `near_upper` at `near_at`, and for `two` plus the tail of the other side at `far_at` (an exact test's
    one-sided or two-sided p-value: lane w953 round 4). In an Apple kernel the two tails are two turns at one site of
    `disc_tail_side`; elsewhere the two calls, the first one first, as they were written."""
    comptime if is_apple_gpu():
        var total = D64_ZERO
        for leg in range(2):  # small-loop(the near tail, then the far one)
            if leg == 1 and not two:
                break
            var v = disc_tail_side[DIST](far_at if leg == 1 else near_at, s1, s2, s3, near_upper != (leg == 1))
            total = dadd(total, v) if leg == 1 else v
        return total
    else:
        var near = disc_tail_side[DIST](near_at, s1, s2, s3, near_upper)
        if not two:
            return near
        return dadd(near, disc_tail_side[DIST](far_at, s1, s2, s3, not near_upper))


# ================================================================ the moments


def _bose_part(x: D64, r: Int) -> D64:
    """The r-th derivative (r <= 3) of 1 / (e^x - 1) - 1 / x at 0 < x < 2: of its series -1/2 + sum_j c_j x^(2 j - 1),
    c_j = 2 (-1)^(j + 1) zeta(2 j) / (2 pi)^(2 j), whose twentieth term is below 1e-17."""
    var total = dneg(D64_HALF) if r == 0 else D64_ZERO
    var square = dmul(_TWO_PI, _TWO_PI)
    var weight = D64_TWO  # 2 (-1)^(j + 1) (2 pi)^(-2 j) x^(2 j - 1)
    var lx = dmul(x, x)
    for j in range(1, 21):  # small-loop(the series' terms of one scalar)
        weight = ddiv(weight, square) if j == 1 else dneg(ddiv(dmul(weight, lx), square))
        var term = dmul(weight, sd_zeta_riemann(dfrom_int(2 * j)))
        var power = 2 * j - 1
        for i in range(r):  # small-loop(the derivative's factors: at most three)
            term = dmul(term, dfrom_int(max(power - i, 0)))
        # x^(2 j - 1 - r): the weight holds x^(2 j - 2)
        if power >= r:
            total = dadd(total, dmul(term, x) if r == 0 else (term if r == 1 else ddiv(term, x if r == 2 else lx)))
    return total


@always_inline
def _bose(x: D64, r: Int) -> D64:
    """The r-th derivative (r <= 3) of 1 / (e^x - 1), x > 0."""
    var n = ddiv(D64_ONE, sd_expm1(x))
    if r == 0:
        return n
    var nn = dmul(n, dadd(D64_ONE, n))
    if r == 1:
        return dneg(nn)
    if r == 2:
        return dmul(nn, dadd(D64_ONE, dmul(D64_TWO, n)))
    return dneg(dmul(nn, dadd(D64_ONE, dmul(_SIX, nn))))


def _boltzmann_cumulant(lam: D64, count: D64, r: Int) -> D64:
    """The cumulant r + 1 of boltzmann: (-1)^r (g^(r)(lam) - N^(r + 1) g^(r)(lam N)), g(x) = 1 / (e^x - 1); below lam N = 2 of
    g less 1 / x, whose parts cancel exactly."""
    var wide = dmul(lam, count)
    var power = count
    for _ in range(r):  # small-loop(at most three factors)
        power = dmul(power, count)
    var value: D64
    if dlt(wide, D64_TWO):
        value = dsub(_bose_part(lam, r), dmul(power, _bose_part(wide, r)))
    else:
        value = dsub(_bose(lam, r), dmul(power, _bose(wide, r)))
    return dneg(value) if r % 2 == 1 else value


def _logser_rest(p: D64) -> D64:
    """-log(1 - p) - p, by its series below a tenth."""
    if not dlt(p, _q(1, 10)):
        return dsub(dneg(sd_log1p(dneg(p))), p)
    var power = p
    var total = D64_ZERO
    for j in range(2, 20):  # small-loop(the series' terms of one scalar)
        power = dmul(power, p)
        total = dadd(total, ddiv(power, dfrom_int(j)))
    return total


def _nhyper_central(order: Int, mean: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The central moment of nhypergeom, its masses from the mean's place outwards by their ratios."""
    var middle = dfloor(mean)
    var first = _exp_word(disc_logpmf[DISC_NHYPERGEOM](middle, s1, s2, s3))
    var total = D64_ZERO
    for side in range(2):  # small-loop(up from the middle, then down)
        var k = middle
        var mass = first
        while True:  # small-loop(the masses of one scalar's moment)
            var gap = dsub(k, mean)
            var square = dmul(gap, gap)
            var term = dmul(mass, dmul(square, gap if order == 3 else square))
            if side == 0 or not deq(k, middle):
                total = dadd(total, term)
            if not dgt(mass, UInt64(0x3920000000000000)):  # 2^-109: nothing of any power of the gap is left
                break
            if side == 0:
                if not dlt(k, s2):
                    break
                mass = dmul(mass, _mass_ratio[DISC_NHYPERGEOM](k, s1, s2, s3))
                k = dadd(k, D64_ONE)
            else:
                if not dgt(k, D64_ZERO):
                    break
                k = dsub(k, D64_ONE)
                mass = ddiv(mass, _mass_ratio[DISC_NHYPERGEOM](k, s1, s2, s3))
    return total


@always_inline
def _raw_ratio[DIST: Int](m: Int, a: D64, n: D64) -> D64:
    """E k^m of zipf (zeta(a - m) / zeta(a)) or zipfian (a ratio of harmonic numbers)."""
    var less = dsub(a, dfrom_int(m))
    comptime if DIST == DISC_ZIPF:
        return ddiv(sd_zeta_riemann(less), sd_zeta_riemann(a))
    else:
        return ddiv(d_power_sum(less, D64_ONE, n), d_power_sum(a, D64_ONE, n))


def _steep_stat[DIST: Int, WHICH: Int](a: D64, n: D64) -> D64:
    """zipf's and zipfian's variance, skewness and excess kurtosis at a > 14 (lane w831): nearly all of the mass is at 1, and the
    moments of X are 1 and a rest of the order 2^-a that their differences lost (all of it from a = 53 on). The moments of X - 1
    are sums of positive terms (k - 1)^m k^-a that fall as k^-10 or faster."""
    var whole = D64_ONE
    var m1 = D64_ZERO
    var m2 = D64_ZERO
    var m3 = D64_ZERO
    var m4 = D64_ZERO
    var k = D64_TWO
    for _ in range(100):  # small-loop(the terms of one scalar's sums: some sixty at a = 14)
        comptime if DIST == DISC_ZIPFIAN:
            if dgt(k, n):
                break
        var less = dsub(k, D64_ONE)
        var mass = dexp(dneg(dmul(a, dlog(k))))
        var one = dmul(mass, less)
        var two = dmul(one, less)
        var three = dmul(two, less)
        var four = dmul(three, less)
        whole = dadd(whole, mass)
        m1 = dadd(m1, one)
        m2 = dadd(m2, two)
        m3 = dadd(m3, three)
        m4 = dadd(m4, four)
        if not dgt(four, dmul(m4, _EPS)):
            break
        k = dadd(k, D64_ONE)
    m1 = ddiv(m1, whole)
    m2 = ddiv(m2, whole)
    var sq1 = dmul(m1, m1)
    var square = dsub(m2, sq1)
    comptime if WHICH == 2:
        return square
    else:
        if not dgt(square, D64_ZERO):
            return D64_NAN
        m3 = ddiv(m3, whole)
        comptime if WHICH == 3:
            var top = dadd(dsub(m3, dmul(dmul(_THREE, m1), m2)), dmul(D64_TWO, dmul(m1, sq1)))
            return ddiv(ddiv(top, square), dsqrt(square))
        else:
            m4 = ddiv(m4, whole)
            var top = dadd(dsub(m4, dmul(dmul(_FOUR, m1), m3)), dmul(dmul(_SIX, sq1), m2))
            top = dsub(top, dmul(_THREE, dmul(sq1, sq1)))
            return dsub(ddiv(ddiv(top, square), square), _THREE)


def _further_stat[DIST: Int, WHICH: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The mean (1), variance (2), skewness (3) or excess kurtosis (4) of a row from DISC_FIRST on: SciPy's formulas, those
    that cancel rearranged. A moment that diverges is SciPy's: +inf, or NaN where the variance has none."""
    comptime MEAN = WHICH == 1
    comptime VAR = WHICH == 2
    comptime SKEW = WHICH == 3
    comptime if DIST == DISC_BETABINOM:
        var s = dadd(s2, s3)
        var n = s1
        var ep = ddiv(s2, s)
        var eq_ = ddiv(s3, s)
        comptime if MEAN:
            return dmul(n, ep)
        else:
            var square = ddiv(dmul(dmul(n, dadd(s, n)), dmul(ep, eq_)), dadd(s, D64_ONE))
            comptime if VAR:
                return square
            else:
                if not dgt(square, D64_ZERO):
                    return D64_NAN
                comptime if SKEW:
                    var top = dmul(dadd(s, dmul(D64_TWO, n)), dsub(s3, s2))
                    return ddiv(top, dmul(dsqrt(square), dmul(dadd(s, D64_TWO), s)))
                else:
                    var ab = dmul(s2, s3)
                    var n2 = dmul(n, n)
                    var g = dmul(s, dadd(dsub(s, D64_ONE), dmul(_SIX, n)))
                    g = dadd(g, dmul(dmul(_THREE, ab), dsub(n, D64_TWO)))
                    g = dadd(g, dmul(_SIX, n2))
                    g = dsub(g, dmul(dmul(dmul(_THREE, ep), dmul(s3, n)), dsub(_SIX, n)))
                    g = dsub(g, dmul(dmul(dfrom_int(18), dmul(ep, eq_)), n2))
                    g = dmul(g, dmul(dmul(s, s), dadd(D64_ONE, s)))
                    var low = dmul(dmul(n, ab), dmul(dmul(dadd(s, D64_TWO), dadd(s, _THREE)), dadd(s, n)))
                    return dsub(ddiv(g, low), _THREE)
    elif DIST == DISC_BETANBINOM:
        var n = s1
        var a = s2
        var b = s3
        comptime if WHICH > 2:
            if not dgt(a, D64_TWO):
                return D64_NAN  # (over a variance that has none itself, as yulesimon's and zipf's: lane w867)
        if not dgt(a, dfrom_int(WHICH)):
            return D64_INF
        var a1 = dsub(a, D64_ONE)
        var a2 = dsub(a, D64_TWO)
        comptime if MEAN:
            return ddiv(dmul(n, b), a1)
        else:
            var na = dadd(n, a1)
            var ba = dadd(b, a1)
            var nb = dmul(n, b)
            comptime if VAR:
                return ddiv(dmul(dmul(nb, na), ba), dmul(a2, dmul(a1, a1)))
            else:
                if not dgt(nb, D64_ZERO):
                    return D64_NAN
                var a3 = dsub(a, _THREE)
                comptime if SKEW:
                    var top = dmul(dadd(n, na), dadd(b, ba))
                    return ddiv(ddiv(top, a3), dsqrt(ddiv(dmul(dmul(nb, na), ba), a2)))
                else:
                    var five = dadd(a, dfrom_int(5))
                    var sq1 = dmul(a1, a1)
                    var core = dadd(dmul(five, dmul(b, b)), dadd(dmul(dmul(five, a1), b), dmul(D64_TWO, sq1)))
                    var head = dadd(dmul(a, a), dmul(a, dsub(dmul(_SIX, b), D64_ONE)))
                    head = dmul(sq1, dadd(head, dmul(_SIX, dmul(dsub(b, D64_ONE), b))))
                    var tail = dmul(dmul(_THREE, dadd(dmul(n, n), dmul(a1, n))), core)
                    var low = dmul(dmul(dsub(a, _FOUR), a3), dmul(nb, dmul(ba, na)))
                    return dsub(ddiv(dmul(a2, dadd(head, tail)), low), _THREE)
    elif DIST == DISC_BOLTZMANN:
        comptime if MEAN or VAR:
            return _boltzmann_cumulant(s1, s2, WHICH - 1)
        else:
            var square = _boltzmann_cumulant(s1, s2, 1)
            var top = _boltzmann_cumulant(s1, s2, WHICH - 1)
            if deq(s2, D64_ONE):
                return D64_NAN  # one value only
            return ddiv(top, dmul(square, dsqrt(square) if SKEW else square))
    elif DIST == DISC_PLANCK:
        comptime if MEAN:
            return _bose(s1, 0)
        elif VAR:
            return dneg(_bose(s1, 1))
        else:
            # 2 cosh(lambda / 2) and 4 + 2 cosh(lambda)
            var e = dexp(dmul(D64_HALF, s1) if SKEW else s1)
            var both = dadd(e, ddiv(D64_ONE, e))
            return both if SKEW else dadd(_FOUR, both)
    elif DIST == DISC_DLAPLACE:
        comptime if MEAN or SKEW:
            return D64_ZERO
        elif VAR:
            return dmul(dneg(D64_TWO), _bose(s1, 1))  # 2 e^a / (e^a - 1)^2
        else:
            var e = dexp(s1)
            return dadd(D64_TWO, dmul(D64_HALF, dadd(e, ddiv(D64_ONE, e))))
    elif DIST == DISC_LOGSER:
        var d = _logser_rest(s1)
        var l = dadd(s1, d)
        var unit = dmul(l, dsub(D64_ONE, s1))
        comptime if MEAN:
            return ddiv(s1, unit)
        else:
            var square = ddiv(dmul(s1, d), dmul(unit, unit))
            comptime if VAR:
                return square
            else:
                var p2 = dmul(s1, s1)
                var d2 = dmul(d, d)
                comptime if SKEW:
                    # (1 + p) L^2 - 3 p L + 2 p^2 at L = p + d
                    var top = dadd(dsub(dmul(s1, p2), dmul(s1, d)), dadd(d2, dmul(dmul(D64_TWO, p2), d)))
                    top = dadd(top, dmul(s1, d2))
                    var third = ddiv(dmul(s1, top), dmul(unit, dmul(unit, unit)))
                    return ddiv(third, dmul(square, dsqrt(square)))
                else:
                    # (1 + 4 p + p^2) L^3 - 4 p (1 + p) L^2 + 6 p^2 L - 3 p^3 at L = p + d
                    var p4 = dmul(_FOUR, s1)
                    var top = dmul(dmul(p2, p2), s1)
                    top = dadd(top, dmul(dmul(p2, d), dadd(dadd(D64_ONE, p4), dmul(_THREE, p2))))
                    top = dadd(top, dmul(dmul(s1, d2), dsub(dadd(dmul(D64_TWO, p4), dmul(_THREE, p2)), D64_ONE)))
                    top = dadd(top, dmul(dmul(d2, d), dadd(dadd(D64_ONE, p4), p2)))
                    var unit2 = dmul(unit, unit)
                    return dsub(ddiv(ddiv(dmul(s1, top), dmul(unit2, unit2)), dmul(square, square)), _THREE)
    elif DIST == DISC_NHYPERGEOM:
        var fail = dadd(dsub(s1, s2), D64_ONE)
        var mean = ddiv(dmul(s3, s2), fail)
        comptime if MEAN:
            return mean
        else:
            var square = ddiv(dmul(dmul(mean, dadd(s1, D64_ONE)), dsub(fail, s3)), dmul(dadd(fail, D64_ONE), fail))
            comptime if VAR:
                return square
            else:
                if not dgt(square, D64_ZERO):
                    return D64_NAN
                var top = _nhyper_central(WHICH, mean, s1, s2, s3)
                comptime if SKEW:
                    return ddiv(top, dmul(square, dsqrt(square)))
                else:
                    return dsub(ddiv(top, dmul(square, square)), _THREE)
    elif DIST == DISC_SKELLAM:
        var square = dadd(s1, s2)
        comptime if MEAN:
            return dsub(s1, s2)
        elif VAR:
            return square
        elif SKEW:
            return ddiv(ddiv(dsub(s1, s2), square), dsqrt(square))
        else:
            return ddiv(D64_ONE, square)
    elif DIST == DISC_YULESIMON:
        comptime if MEAN:
            return ddiv(s1, dsub(s1, D64_ONE)) if dgt(s1, D64_ONE) else D64_INF
        else:
            # (the variance is infinite wherever the second moment is, an infinite mean too, as every law's here: lane w868)
            if not VAR and not dgt(s1, D64_TWO):
                return D64_NAN
            if not dgt(s1, dfrom_int(WHICH)):
                return D64_INF
            var a2 = dsub(s1, D64_TWO)
            comptime if VAR:
                var r = ddiv(s1, dsub(s1, D64_ONE))
                return ddiv(dmul(r, r), a2)
            elif SKEW:
                var up = dadd(s1, D64_ONE)
                return ddiv(dmul(dsqrt(a2), dmul(up, up)), dmul(s1, dsub(s1, _THREE)))
            else:
                var top = dsub(dmul(s1, dsub(dmul(dfrom_int(11), dmul(s1, s1)), dfrom_int(49))), dfrom_int(22))
                return dadd(dadd(s1, _THREE), ddiv(top, dmul(s1, dmul(dsub(s1, _FOUR), dsub(s1, _THREE)))))
    else:
        comptime assert DIST == DISC_ZIPF or DIST == DISC_ZIPFIAN, "a law without moments"
        comptime if DIST == DISC_ZIPF:
            if not dgt(s1, dfrom_int(WHICH + 1)):
                return D64_INF if MEAN or VAR or dgt(s1, _THREE) else D64_NAN
        var m1 = _raw_ratio[DIST](1, s1, s2)
        comptime if MEAN:
            return m1
        else:
            if dgt(s1, dfrom_int(14)):
                return _steep_stat[DIST, WHICH](s1, s2)
            var m2 = _raw_ratio[DIST](2, s1, s2)
            var square = dsub(m2, dmul(m1, m1))
            comptime if VAR:
                return square
            else:
                if not dgt(square, D64_ZERO):
                    return D64_NAN
                var m3 = _raw_ratio[DIST](3, s1, s2)
                comptime if SKEW:
                    var top = dadd(dsub(m3, dmul(dmul(_THREE, m1), m2)), dmul(D64_TWO, dmul(m1, dmul(m1, m1))))
                    return ddiv(top, dmul(square, dsqrt(square)))
                else:
                    var sq1 = dmul(m1, m1)
                    var top = dsub(_raw_ratio[DIST](4, s1, s2), dmul(dmul(_FOUR, m1), m3))
                    top = dadd(top, dmul(dmul(_SIX, sq1), m2))
                    top = dsub(top, dmul(_THREE, dmul(sq1, sq1)))
                    return dsub(ddiv(top, dmul(square, square)), _THREE)


def disc_mean[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    comptime if DIST >= DISC_FIRST:
        return _further_stat[DIST, 1](s1, s2, s3)
    elif DIST == DISC_BINOM:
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
    comptime if DIST >= DISC_FIRST:
        return _further_stat[DIST, 2](s1, s2, s3)
    elif DIST == DISC_BINOM:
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
    comptime if DIST >= DISC_FIRST:
        return _further_stat[DIST, 3](s1, s2, s3)
    elif DIST == DISC_BINOM or DIST == DISC_BERNOULLI:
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
    comptime if DIST >= DISC_FIRST:
        return _further_stat[DIST, 4](s1, s2, s3)
    elif DIST == DISC_BINOM or DIST == DISC_BERNOULLI:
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
    return disc_quantile_inlined[DIST](q, s1, s2, s3)


@always_inline
def disc_quantile_inlined[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """`disc_quantile`'s body, inlined: for an Apple kernel that reads two quantiles of one law as two turns of a loop, which
    keeps one site only where its body is the inlined function (AGENTS.md part 6; lane w953 round 4)."""
    var slack = _q(1, 10000000000000)  # 1e-13
    var low = dmul(q, dsub(D64_ONE, slack))
    var high = dneg(D64_ONE)
    if dgt(q, D64_HALF):
        high = dmul(dsub(D64_ONE, q), dadd(D64_ONE, slack))
    var a = disc_lower[DIST](s1, s2, s3)
    var b = disc_upper[DIST](s1, s2, s3)
    var lo = dsub(a, D64_ONE)  # cdf(lo) = 0 < q
    var start = dmin(b, dmax(a, dfloor(disc_mean[DIST](s1, s2, s3))))
    comptime if DIST == DISC_BETANBINOM or DIST == DISC_YULESIMON or DIST == DISC_ZIPF:
        if deq(start, D64_INF):
            start = a  # (a law without a mean)
    var hi = start
    var step = D64_ONE
    comptime if is_apple_gpu():
        # THE SEARCH AS ONE LOOP WHOSE BODY READS THE TAIL ONCE (lane w953 round 4). The Mojo compiler's Metal path inlines every
        # call: the statements under `else` hold the law's tail at five sites of `_reaches`, each both tails, and once more for
        # the NaN test: eleven copies (a counts' draw kernel was 14.6 million instructions). Here every read is a turn at ONE
        # site of `disc_tail_side`, whose side is the one `_reaches` reads for this q (the upper tail above 1/2), but for the
        # NaN test's turn, which reads the lower tail as the statement below does. The turns are the reads the statements
        # below make, at the same k in the same order, each decided by the same compare, and `lo`, `hi` and `step` move as
        # there: the same integer comes out. `phase`: 0 the start, 1 the NaN test (only where the side is the upper one: else
        # the start's own read is that tail), 2 the steps down, 3 the steps up, 4 the bisection.
        var upper = dge(high, D64_ZERO)
        var phase = 0
        var k = start
        var doubled = 0
        var halved = 0
        for _ in range(2 + _DOUBLINGS + _BISECTIONS):  # small-loop(the reads of one scalar's search)
            var v = disc_tail_side[DIST](k, s1, s2, s3, upper and phase != 1)
            var reached = dle(v, high) if upper else dge(v, low)
            if phase == 0:
                if reached:
                    phase = 2
                elif upper:
                    phase = 1
                    continue
                else:
                    if disnan(v):
                        return D64_NAN  # shapes past the incomplete beta's bound (1e16): no result
                    lo = start
                    phase = 3
            elif phase == 1:
                if disnan(v):
                    return D64_NAN
                lo = start
                phase = 3
            elif phase == 2:
                if reached:
                    hi = k
                    step = dadd(step, step)
                    doubled += 1
                else:
                    lo = k
                    phase = 4
            elif phase == 3:
                if reached:
                    phase = 4
                else:
                    lo = hi
                    step = dadd(step, step)
                    doubled += 1
            else:
                if reached:
                    hi = k
                else:
                    lo = k
                halved += 1
            # the next read's k, or the end
            if phase == 2:
                k = dsub(hi, step)
                if doubled >= _DOUBLINGS or not dgt(k, lo):
                    phase = 4
            elif phase == 3:
                if doubled >= _DOUBLINGS:
                    phase = 4
                else:
                    hi = dadd(lo, step)
                    if not dlt(hi, b):
                        hi = b
                        phase = 4
                    else:
                        k = hi
            if phase == 4:
                if halved >= _BISECTIONS:
                    break
                k = dadd(lo, dfloor(dmul(D64_HALF, dsub(hi, lo))))
                if not dgt(k, lo) or not dlt(k, hi):
                    break
    else:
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
    return disc_eval_inlined[DIST, METHOD](x, s1, s2, s3, loc)


@always_inline
def disc_eval_inlined[DIST: Int, METHOD: Int](x: D64, s1: D64, s2: D64, s3: D64, loc: D64) -> D64:
    """`disc_eval`'s body, inlined, its tails through `disc_tail_side`: for an Apple kernel that reads the method at two points
    as two turns of a loop, which keeps one site only where its body is the inlined function (AGENTS.md part 6; lane w953
    round 4)."""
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
            return disc_tail_side[DIST](k, s1, s2, s3, False)
        elif METHOD == DISC_SF:
            return disc_tail_side[DIST](k, s1, s2, s3, True)
        else:
            var on = (_whole(k) and dge(k, disc_lower[DIST](s1, s2, s3))
                      and dle(k, disc_upper[DIST](s1, s2, s3)))
            comptime if METHOD == DISC_LOGPMF:
                return disc_logpmf[DIST](k, s1, s2, s3) if on else D64_NEG_INF
            else:
                return disc_pmf[DIST](k, s1, s2, s3) if on else D64_ZERO
