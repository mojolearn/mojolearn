# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE EXACT TESTS (lane w731, 2026-12-23): scipy.stats `binomtest` (and its `proportion_ci`),
`fisher_exact`, `barnard_exact` and `boschloo_exact`, in the prep lane's program model (x_prep/common.mojo: one function
per work item, run by the host over its cores and by one device thread per item, so the host column and every GPU
vendor hold the same words by construction). x_prep/stats_ktests_entry.mojo stages them; their kinds are
x_prep/stats_ktests.mojo's.

ONE BODY EACH. The masses, tails and quantiles are core/discrete_d64.mojo's binomial and hypergeometric (stats.binom's
and stats.hypergeom's own), the interval's quantile core/tails_d64.mojo's inverse incomplete beta, all over
core/d64_words.mojo binary64 words. What is new here:
  the two-sided p-value   the sum of the masses no larger than the observed one (`_two_sided`), one body for the
                          binomial and the hypergeometric: the observed side's tail, and on the other side of the mode,
                          where the masses fall monotonically, the tail from the first one within a relative slack of
                          the observed mass (found by bisection). The slack is SciPy's 1e-7 for binomtest; for
                          fisher_exact 1e-12 (SciPy 1e-14: two masses equal in exact arithmetic are formed here
                          through different logarithms, which agree to about 1e-13).
  the r x c Monte Carlo   one table a unit, drawn cell by cell from its conditional hypergeometric (the uniform of
                          counter t r c + cell of the seeded stream, inverted), so no label array is shuffled; the
                          table's log mass is the sum of the same conditional log masses. SciPy's fisher_exact draws
                          9999 tables the same null gives (scipy.stats.random_table) from an unseeded generator; here
                          the seed is fixed.
  the r x c enumeration   for a PermutationMethod that asks for every arrangement (SciPy: n_resamples >= N!, N the
                          table's total): the p-value is the summed mass of the tables at most as probable. SciPy walks
                          the N! orderings of the labels; each table is as many of them as its mass times N!, so the
                          tables themselves are walked here, by the digits of the unit's index, and their masses
                          (the same conditional log masses) summed.
  the unconditional tests P(pi) = sum_s h_s C(N, s) pi^s (1 - pi)^(N - s), h_s the hypergeometric probability of the
                          rejection region among the tables whose first row sums to s: one unit per s forms h_s, one
                          unit per grid point j evaluates P at j / G and its two neighbours and, where it is the
                          largest of the three, closes in by golden section. SciPy maximizes over pi by `shgo` from the
                          first G points of a Sobol sequence, which are these grid points, and refines each local
                          maximum: the same candidates, found here in one fixed order. Barnard's and Boschloo's regions
                          compare a table's statistic with the observed one; a relative slack of 1e-11 keeps tables
                          whose statistics are equal in exact arithmetic together (SciPy: exact equality for Barnard,
                          1e-13 for Boschloo).

No state, no allocation, no launch.
"""
from std.sys.info import is_apple_gpu
from x_prep.common import FP, IP, p, ldi
from x_prep.stats_measures import _get_d, _put_d, st_put64
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog,
    dlt, dle, dgt, dge, deq, dneg, dabs, dfrom_int, dto_int, dfloor, dmin, dmax,
)
from core.discrete_d64 import (
    DISC_BINOM, DISC_HYPERGEOM, disc_lower, disc_upper, disc_pmf, disc_quantile, disc_tail, d_binom_logpmf,
    d_hypergeom_logpmf, d_hypergeom_row_pmf, disc_tails_sum, _binom_logpmf_arm,
)
from core.special_d64 import sd_log1p, sd_ndtri
from core.tails_d64 import _q, d_beta_inv_of, d_betaincinv, d_betainccinv, D_TAIL_LESS, D_TAIL_GREATER
from core.uniform_midpoint import _uniform_midpoint

#: golden-section steps of one refined maximum: the bracket of two grid cells shrinks by 0.618^48 < 1e-10, below which
#: the polynomial's value no longer moves (its slope there is zero)
comptime _GOLDEN = 48
comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)  # 0.6931471805599453


# ================================================================ the two-sided p-value


def _two_sided[DIST: Int](k: D64, mode: D64, slack: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The probability of the values whose mass is at most (1 + slack) times k's (the module note)."""
    comptime if is_apple_gpu():
        return _exact_pv[DIST](k, mode, slack, not dlt(k, mode), True, s1, s2, s3)
    else:
        if dlt(k, mode):
            return _exact_pv[DIST](k, mode, slack, False, True, s1, s2, s3)
        return _exact_pv[DIST](k, mode, slack, True, True, s1, s2, s3)


@always_inline
def _exact_pv[DIST: Int](k: D64, mode: D64, slack: D64, rising: Bool, two: Bool, s1: D64, s2: D64, s3: D64) -> D64:
    """An exact test's p-value at k, ONE ARM (lane w953 round 4; core/tails_d64.mojo's note at its imports) for its sides:
      two, not rising  k below the mode: cdf(k) plus the upper tail from the first i in [mode, upper end] with mass <= top (the
                       masses fall there; one past the end when none has), at most 1;
      two, rising      k at or above the mode: sf(k - 1) plus the lower tail up to the last i in [lower end, mode] with mass
                       <= top (the masses rise there; one below the end when none has), at most 1;
      not two          one side alone: cdf(k) (not rising: 'less') or sf(k - 1) (rising: 'greater').
    top is (1 + slack) times k's mass. Everywhere but in an Apple kernel `rising` and `two` are compile-time words and each
    case is the statements it had; in an Apple kernel one call with the words at run time holds the law's mass and its tail
    once each (the tails are two turns of core/discrete_d64.mojo `disc_tails_sum`)."""
    var lo = k
    var hi = k
    if two:
        lo = dsub(disc_lower[DIST](s1, s2, s3), D64_ONE) if rising else dsub(mode, D64_ONE)
        hi = dadd(mode, D64_ONE) if rising else dadd(disc_upper[DIST](s1, s2, s3), D64_ONE)
        comptime if is_apple_gpu():
            # (audit w953c: k's own mass is the first turn at the bisection's site)
            var top = D64_ZERO
            var own = True
            while own or dgt(dsub(hi, lo), D64_ONE):  # small-loop(k's mass, then the bisection of one scalar)
                var at = k if own else dadd(lo, dfloor(dmul(D64_HALF, dsub(hi, lo))))
                var mass = disc_pmf[DIST](at, s1, s2, s3)
                if own:
                    top = dmul(mass, dadd(D64_ONE, slack))
                    own = False
                elif dle(mass, top) != rising:
                    hi = at
                else:
                    lo = at
        else:
            var top = dmul(disc_pmf[DIST](k, s1, s2, s3), dadd(D64_ONE, slack))
            while dgt(dsub(hi, lo), D64_ONE):  # small-loop(the bisection of one scalar)
                var mid = dadd(lo, dfloor(dmul(D64_HALF, dsub(hi, lo))))
                if dle(disc_pmf[DIST](mid, s1, s2, s3), top) != rising:
                    hi = mid
                else:
                    lo = mid
    var total = disc_tails_sum[DIST](dsub(k, D64_ONE) if rising else k, rising, two, lo if rising else dsub(hi, D64_ONE),
                                     s1, s2, s3)
    return dmin(D64_ONE, total) if two else total


# ================================================================ binomtest


@always_inline
def _counts(k: D64, n: D64) -> Bool:
    """k successes of n trials: integers with 0 <= k <= n, n >= 1 (False for NaN)."""
    return (dge(k, D64_ZERO) and dle(k, n) and dge(n, D64_ONE) and not deq(n, D64_INF) and deq(dfloor(k), k)
            and deq(dfloor(n), n))


def sx_binomtest_unit(t: Int, f: FP, q: IP):
    """q = [K, N, P, RANK, PLAN, ALT, STAT, PV, KO, NO]; t = element of the broadcast of the arrays K, N and P (float64
    words): PLAN (int words) holds the answer's RANK extents, then the strides of K, of N and of P (0 on an axis an
    array is broadcast along). scipy.stats.binomtest: the estimate k / n and the p-value: 'less' cdf(k), 'greater'
    sf(k - 1), 'two-sided' the masses no larger than k's; KO and NO the element's k and n. All NaN where k and n are no
    counts (`_counts`) or p is outside [0, 1]."""
    var rank = p(q, 3)
    var plan = p(q, 4)
    var kt = 0
    var nt = 0
    var pt = 0
    var left = t
    for r in range(rank):  # small-loop(the answer's axes, last first)
        var ax = rank - 1 - r
        var ext = ldi(f, plan + ax)
        var i = left % ext
        left //= ext
        kt += i * ldi(f, plan + rank + ax)
        nt += i * ldi(f, plan + 2 * rank + ax)
        pt += i * ldi(f, plan + 3 * rank + ax)
    var k = _get_d(f, p(q, 0) + 2 * kt)
    var n = _get_d(f, p(q, 1) + 2 * nt)
    var pr = _get_d(f, p(q, 2) + 2 * pt)
    var alt = p(q, 5)
    if not (_counts(k, n) and dge(pr, D64_ZERO) and dle(pr, D64_ONE)):
        for o in range(4):  # small-loop(the four answers)
            _put_d(f, p(q, 6 + o) + 2 * t, D64_NAN)
        return
    var pv: D64
    comptime if is_apple_gpu():
        # (lane w953 round 4: the three alternatives at ONE site of `_exact_pv`, the calls the statements under `else` make:
        # the Mojo compiler's Metal path inlines every call, and binom's tail, an incomplete beta, stood at six sites here)
        var two = alt != D_TAIL_LESS and alt != D_TAIL_GREATER
        var mode = dmin(n, dfloor(dmul(dadd(n, D64_ONE), pr)))
        var rising = (not dlt(k, mode)) if two else alt == D_TAIL_GREATER
        pv = _exact_pv[DISC_BINOM](k, mode, _q(1, 10000000), rising, two, n, pr, D64_ZERO)
    else:
        if alt == D_TAIL_LESS:
            pv = disc_tail[DISC_BINOM, False](k, n, pr, D64_ZERO)
        elif alt == D_TAIL_GREATER:
            pv = disc_tail[DISC_BINOM, True](dsub(k, D64_ONE), n, pr, D64_ZERO)
        else:
            var mode = dmin(n, dfloor(dmul(dadd(n, D64_ONE), pr)))
            pv = _two_sided[DISC_BINOM](k, mode, _q(1, 10000000), n, pr, D64_ZERO)
    _put_d(f, p(q, 6) + 2 * t, ddiv(k, n))
    _put_d(f, p(q, 7) + 2 * t, pv)
    _put_d(f, p(q, 8) + 2 * t, k)
    _put_d(f, p(q, 9) + 2 * t, n)


def sx_binom_ci_unit(t: Int, f: FP, q: IP):
    """q = [K, N, LEVEL, ALT, METHOD, LO, HI]; t = element. BinomTestResult.proportion_ci of K[t] successes of N[t]
    (float64 words) at LEVEL (a float64 word): METHOD 0 'exact' (Clopper and Pearson: the p with sf(k - 1) = alpha and
    with cdf(k) = alpha, beta quantiles), 1 'wilson', 2 'wilsoncc' (Newcombe's forms, SciPy's `_binom_wilson_conf_int`);
    'less' has the lower end 0, 'greater' the upper end 1. NaN where k and n are no counts with 0 <= k <= n, n >= 1."""
    var k = _get_d(f, p(q, 0) + 2 * t)
    var n = _get_d(f, p(q, 1) + 2 * t)
    var level = _get_d(f, p(q, 2))
    var alt = p(q, 3)
    var method = p(q, 4)
    var lo = D64_NAN
    var hi = D64_NAN
    if _counts(k, n):
        var one_sided = alt == D_TAIL_LESS or alt == D_TAIL_GREATER
        if method == 0:
            var alpha = dsub(D64_ONE, level)
            if not one_sided:
                alpha = dmul(D64_HALF, alpha)
            lo = D64_ZERO
            hi = D64_ONE
            comptime if is_apple_gpu():
                # (audit w953c: the two ends' beta quantiles are two turns at one site)
                for leg in range(2):  # small-loop(the lower end, then the upper)
                    var top = leg == 1
                    if (alt == D_TAIL_GREATER or not dlt(k, n)) if top else (alt == D_TAIL_LESS or not dgt(k, D64_ZERO)):
                        continue
                    var end = d_beta_inv_of(dadd(k, D64_ONE) if top else k, dsub(n, k) if top else dadd(dsub(n, k), D64_ONE),
                                            alpha, top)
                    if top:
                        hi = end
                    else:
                        lo = end
            else:
                if alt != D_TAIL_LESS and dgt(k, D64_ZERO):
                    lo = d_betaincinv(k, dadd(dsub(n, k), D64_ONE), alpha)
                if alt != D_TAIL_GREATER and dlt(k, n):
                    hi = d_betainccinv(dadd(k, D64_ONE), dsub(n, k), alpha)
        else:
            var z = sd_ndtri(level if one_sided else dadd(D64_HALF, dmul(D64_HALF, level)))
            var z2 = dmul(z, z)
            var pr = ddiv(k, n)
            var qr = dsub(D64_ONE, pr)
            var denom = dmul(D64_TWO, dadd(n, z2))
            var center = ddiv(dadd(dmul(D64_TWO, k), z2), denom)
            var four_p = dmul(dfrom_int(4), pr)
            var dlo: D64
            var dhi: D64
            if method == 2:
                var nq = dmul(n, qr)
                var base = dsub(z2, ddiv(D64_ONE, n))
                var in_lo = dadd(dsub(base, D64_TWO), dmul(four_p, dadd(nq, D64_ONE)))
                var in_hi = dadd(dadd(base, D64_TWO), dmul(four_p, dsub(nq, D64_ONE)))
                dlo = ddiv(dadd(D64_ONE, dmul(z, dsqrt(in_lo))), denom)
                dhi = ddiv(dadd(D64_ONE, dmul(z, dsqrt(in_hi))), denom)
            else:
                dlo = dmul(ddiv(z, denom), dsqrt(dadd(dmul(dmul(four_p, n), qr), z2)))
                dhi = dlo
            lo = D64_ZERO if (alt == D_TAIL_LESS or deq(k, D64_ZERO)) else dsub(center, dlo)
            hi = D64_ONE if (alt == D_TAIL_GREATER or deq(k, n)) else dadd(center, dhi)
    _put_d(f, p(q, 5) + 2 * t, lo)
    _put_d(f, p(q, 6) + 2 * t, hi)


# ================================================================ fisher_exact


def sx_fisher_unit(t: Int, f: FP, q: IP):
    """q = [CELLS, ALT, STAT, PV]; t = 0. The 2 x 2 table's cells a, b, c, d (float64 words, row-major, counts) under
    fixed margins: a ~ hypergeometric(a + b + c + d, a + b, a + c). STAT the sample odds ratio a d / (b c) (+inf when b
    or c is 0), PV the test's side; NaN and 1 for a margin of 0 (SciPy's rule)."""
    var a = _get_d(f, p(q, 0))
    var b = _get_d(f, p(q, 0) + 2)
    var c = _get_d(f, p(q, 0) + 4)
    var d = _get_d(f, p(q, 0) + 6)
    var alt = p(q, 1)
    var r1 = dadd(a, b)
    var r2 = dadd(c, d)
    var c1 = dadd(a, c)
    var stat = D64_NAN
    var pv = D64_ONE
    if dgt(r1, D64_ZERO) and dgt(r2, D64_ZERO) and dgt(c1, D64_ZERO) and dgt(dadd(b, d), D64_ZERO):
        var total = dadd(r1, r2)
        stat = D64_INF
        if dgt(b, D64_ZERO) and dgt(c, D64_ZERO):
            stat = ddiv(dmul(a, d), dmul(b, c))
        comptime if is_apple_gpu():
            # (lane w953 round 4: the three alternatives at one site of `_exact_pv`, as the binomial test's)
            var two = alt != D_TAIL_LESS and alt != D_TAIL_GREATER
            var mode = dfloor(ddiv(dmul(dadd(c1, D64_ONE), dadd(r1, D64_ONE)), dadd(total, D64_TWO)))
            mode = dmin(disc_upper[DISC_HYPERGEOM](total, r1, c1), dmax(disc_lower[DISC_HYPERGEOM](total, r1, c1), mode))
            var rising = (not dlt(a, mode)) if two else alt == D_TAIL_GREATER
            pv = _exact_pv[DISC_HYPERGEOM](a, mode, _q(1, 1000000000000), rising, two, total, r1, c1)
        else:
            if alt == D_TAIL_LESS:
                pv = disc_tail[DISC_HYPERGEOM, False](a, total, r1, c1)
            elif alt == D_TAIL_GREATER:
                pv = disc_tail[DISC_HYPERGEOM, True](dsub(a, D64_ONE), total, r1, c1)
            else:
                var mode = dfloor(ddiv(dmul(dadd(c1, D64_ONE), dadd(r1, D64_ONE)), dadd(total, D64_TWO)))
                mode = dmin(disc_upper[DISC_HYPERGEOM](total, r1, c1), dmax(disc_lower[DISC_HYPERGEOM](total, r1, c1), mode))
                pv = _two_sided[DISC_HYPERGEOM](a, mode, _q(1, 1000000000000), total, r1, c1)
    _put_d(f, p(q, 2), stat)
    _put_d(f, p(q, 3), pv)


def sx_rxc_unit(t: Int, f: FP, q: IP):
    """q = [CELLS, ROWS, COLS, r, c, B, SEED, WORK, LP, EVERY]; t = table. Table t < B is drawn under the fixed row and
    column sums ROWS and COLS (float64 words), row by row, cell (i, j) from its conditional hypergeometric distribution
    given the cells before it (the uniform of counter t r c + i c + j of the stream SEED, two int words, inverted); table
    B is the observed one (CELLS, row-major). LP[t] (a float64 word) = its log mass, the sum of the conditional log
    masses in that order. WORK: c float64 words a table, the column sums left.
    EVERY: the tables are not drawn but enumerated: the (r - 1)(c - 1) cells that are free are the digits of t, cell
    (i, j) in base min(ROWS[i], COLS[j]) + 1, the first cell the lowest, so B (the product of the bases) indices reach
    every table with these sums once; an index whose cells do not fit the sums has mass 0 (LP -inf)."""
    var r = p(q, 3)
    var c = p(q, 4)
    var given = t == p(q, 5)
    var every = p(q, 9) != 0
    var digits = t
    var seed = _get_d(f, p(q, 6))  # (two int words read as one 64-bit word)
    var left = p(q, 7) + 2 * c * t
    var below = D64_ZERO  # the observations of this row and the rows after it (counts: every sum exact)
    for j in range(c):  # small-loop(the table's columns)
        var sum_ = _get_d(f, p(q, 2) + 2 * j)
        _put_d(f, left + 2 * j, sum_)
        below = dadd(below, sum_)
    var lp = D64_ZERO
    for i in range(r - 1):  # small-loop(the table's rows but the last, which the others decide)
        var row = _get_d(f, p(q, 1) + 2 * i)
        var row_sum = row
        var total = below
        below = dsub(below, row)
        for j in range(c):  # small-loop(the table's columns)
            var col = _get_d(f, left + 2 * j)
            var x = row  # the last column takes what is left of the row
            if j < c - 1:
                var digit = D64_ZERO
                if every and not given:
                    var base = dto_int(dmin(row_sum, _get_d(f, p(q, 2) + 2 * j))) + 1
                    digit = dfrom_int(digits % base)
                    digits //= base
                    if (dlt(digit, disc_lower[DISC_HYPERGEOM](total, col, row))
                            or dgt(digit, disc_upper[DISC_HYPERGEOM](total, col, row))):
                        _put_d(f, p(q, 8) + 2 * t, D64_NEG_INF)
                        return
                if deq(row, D64_ZERO) or deq(col, D64_ZERO):
                    x = D64_ZERO
                else:
                    if given:
                        x = _get_d(f, p(q, 0) + 2 * (i * c + j))
                    elif every:
                        x = digit
                    else:
                        var u = _uniform_midpoint(seed, t * r * c + i * c + j)
                        x = disc_quantile[DISC_HYPERGEOM](u, total, col, row)
                    lp = dadd(lp, d_hypergeom_logpmf(x, total, col, row))
                total = dsub(total, col)
            row = dsub(row, x)
            _put_d(f, left + 2 * j, dsub(col, x))
    _put_d(f, p(q, 8) + 2 * t, lp)


def sx_rxc_count_unit(t: Int, f: FP, q: IP):
    """q = [LP, B, REC, W, MASS]; t = chunk. Of the tables t W .. min(B, t W + W) those whose log mass is at most the
    observed one's (LP[B]) plus 1e-10 (tables of equal mass formed through different logarithms): REC[t] = how many
    (int64; the drawn ones), or for MASS the sum of their masses (float64; the enumerated ones)."""
    var b = p(q, 1)
    var w = p(q, 3)
    var mass = p(q, 4) != 0
    var top = dadd(_get_d(f, p(q, 0) + 2 * b), _q(1, 10000000000))
    var count = 0
    var acc = D64_ZERO
    for i in range(t * w, min(b, t * w + w)):  # one chunk's tables
        var lp = _get_d(f, p(q, 0) + 2 * i)
        if not dle(lp, top):
            continue
        if mass:
            if not deq(lp, D64_NEG_INF):
                acc = dadd(acc, dexp(lp))
        else:
            count += 1
    if mass:
        _put_d(f, p(q, 2) + 2 * t, acc)
    else:
        st_put64(f, p(q, 2) + 2 * t, count)


# ================================================================ barnard_exact and boschloo_exact


@always_inline
def _pooled_error(s: D64, n1: D64, n2: D64) -> D64:
    """The pooled standard error of p1 - p2 for s successes of n1 + n2: one value for all the tables of a row sum."""
    var pr = ddiv(s, dadd(n1, n2))
    return dsqrt(dmul(dmul(pr, dsub(D64_ONE, pr)), dadd(ddiv(D64_ONE, n1), ddiv(D64_ONE, n2))))


@always_inline
def _wald_over(x1: D64, x2: D64, n1: D64, n2: D64, pooled: Bool, pooled_error: D64) -> D64:
    """`sx_wald`, the pooled standard error given."""
    if deq(dmul(x1, n2), dmul(x2, n1)):
        return D64_ZERO
    var p1 = ddiv(x1, n1)
    var p2 = ddiv(x2, n2)
    var error = pooled_error
    if not pooled:
        error = dsqrt(dadd(ddiv(dmul(p1, dsub(D64_ONE, p1)), n1), ddiv(dmul(p2, dsub(D64_ONE, p2)), n2)))
    return ddiv(dsub(p1, p2), error)


def sx_wald(x1: D64, x2: D64, n1: D64, n2: D64, pooled: Bool) -> D64:
    """Barnard's Wald statistic of x1 successes of n1 and x2 of n2: (p1 - p2) / sqrt(variance), the variance pooled or
    not; 0 where p1 = p2, infinite where the variance is 0. The equality is tested on the exact products of counts."""
    return _wald_over(x1, x2, n1, n2, pooled, _pooled_error(dadd(x1, x2), n1, n2) if pooled else D64_ZERO)


@always_inline
def _slack11() -> D64:
    return _q(1, 100000000000)


@always_inline
def _row_words(s: D64, total: D64, rate: D64, mut whole: D64) -> D64:
    """log C(N, s) (the binomial's log mass at 1/2 plus N log 2), and into `whole` the log mass at `rate` = s / N, which every
    table of the row sum shares (core/discrete_d64.mojo `d_hypergeom_row_pmf`): two turns at one site in an Apple kernel."""
    var at_half = D64_ZERO
    comptime if is_apple_gpu():
        for leg in range(2):  # small-loop(the two log masses)
            var v = _binom_logpmf_arm(s, total, rate if leg == 0 else D64_HALF)
            if leg == 0:
                whole = v
            else:
                at_half = v
    else:
        whole = d_binom_logpmf(s, total, rate)
        at_half = d_binom_logpmf(s, total, D64_HALF)
    return dadd(at_half, dmul(total, _LN2))


def sx_barnard_row_unit(t: Int, f: FP, q: IP):
    """q = [CELLS, POOLED, ALT, H]; t = s, the first row's sum, 0 .. N. h_s: the hypergeometric probability of the
    tables of that sum (x1 of column 1's n1, s - x1 of column 2's n2) whose Wald statistic is at least as extreme as the
    observed table's; H + 4 s holds (h_s, log C(N, s)) as float64 words."""
    var x1 = _get_d(f, p(q, 0))
    var x2 = _get_d(f, p(q, 0) + 2)
    var n1 = dadd(x1, _get_d(f, p(q, 0) + 4))
    var n2 = dadd(x2, _get_d(f, p(q, 0) + 6))
    var pooled = p(q, 1) != 0
    var alt = p(q, 2)
    var seen = sx_wald(x1, x2, n1, n2, pooled)
    var room = dmul(dabs(seen), _slack11())
    if deq(dabs(seen), D64_INF):
        room = D64_ZERO
    var total = dadd(n1, n2)
    var s = dfrom_int(t)
    var i = dmax(D64_ZERO, dsub(s, n2))
    var end = dmin(s, n1)
    var error = _pooled_error(s, n1, n2) if pooled else D64_ZERO
    var most = dadd(seen, room)
    var least = dsub(seen, room)
    var far = dsub(dabs(seen), room)
    var h = D64_ZERO
    var rate = ddiv(s, total)
    var whole = D64_ZERO
    var choices = _row_words(s, total, rate, whole)
    while dle(i, end):  # small-loop(the tables of one row sum)
        var w = _wald_over(i, dsub(s, i), n1, n2, pooled, error)
        var hit: Bool
        if alt == D_TAIL_LESS:
            hit = dle(w, most)
        elif alt == D_TAIL_GREATER:
            hit = dge(w, least)
        else:
            hit = dge(dabs(w), far)
        if hit:
            h = dadd(h, d_hypergeom_row_pmf(i, total, n1, s, rate, whole))
        i = dadd(i, D64_ONE)
    _put_d(f, p(q, 3) + 4 * t, h)
    _put_d(f, p(q, 3) + 4 * t + 2, choices)


def sx_boschloo_row_unit(t: Int, f: FP, q: IP):
    """q = [CELLS, GREATER, SEEN, H]; t = s, the first row's sum, 0 .. N. h_s for Boschloo's test: the tables of that
    sum whose one-sided Fisher p-value (P(X1 <= x1), or P(X1 >= x1) when GREATER) is at most the observed table's (SEEN,
    a float64 word). Those p-values grow along the row from the tail, so h_s is the last one within the bound: the
    masses are summed from that tail, smallest first."""
    var x1 = _get_d(f, p(q, 0))
    var x2 = _get_d(f, p(q, 0) + 2)
    var n1 = dadd(x1, _get_d(f, p(q, 0) + 4))
    var n2 = dadd(x2, _get_d(f, p(q, 0) + 6))
    var greater = p(q, 1) != 0
    var top = dmul(_get_d(f, p(q, 2)), dadd(D64_ONE, _slack11()))
    var total = dadd(n1, n2)
    var s = dfrom_int(t)
    var lo = dmax(D64_ZERO, dsub(s, n2))
    var hi = dmin(s, n1)
    var i = hi if greater else lo
    var end = lo if greater else hi
    var h = D64_ZERO
    var acc = D64_ZERO
    var rate = ddiv(s, total)
    var whole = D64_ZERO
    var choices = _row_words(s, total, rate, whole)
    while True:  # small-loop(the tables of one row sum)
        acc = dadd(acc, d_hypergeom_row_pmf(i, total, n1, s, rate, whole))
        if not dle(acc, top):
            break
        h = acc
        if deq(i, end):
            break
        i = dsub(i, D64_ONE) if greater else dadd(i, D64_ONE)
    _put_d(f, p(q, 3) + 4 * t, h)
    _put_d(f, p(q, 3) + 4 * t + 2, choices)


def _nuisance_p(pi: D64, f: FP, rows: Int, h_at: Int) -> D64:
    """P(pi) = sum_s h_s C(N, s) pi^s (1 - pi)^(N - s), s ascending over the `rows` = N + 1 pairs at `h_at`."""
    if not dgt(pi, D64_ZERO):
        return _get_d(f, h_at)
    if not dlt(pi, D64_ONE):
        return _get_d(f, h_at + 4 * (rows - 1))
    var lp = dlog(pi)
    var lq = sd_log1p(dneg(pi))
    var acc = D64_ZERO
    for s in range(rows):  # small-loop(the row sums)
        var h = _get_d(f, h_at + 4 * s)
        if deq(h, D64_ZERO):
            continue
        var e = dadd(dadd(_get_d(f, h_at + 4 * s + 2), dmul(dfrom_int(s), lp)), dmul(dfrom_int(rows - 1 - s), lq))
        acc = dadd(acc, dmul(h, dexp(e)))
    return acc


def sx_nuisance_max_unit(t: Int, f: FP, q: IP):
    """q = [H, ROWS, G, OUT]; t = grid point 0 .. G. OUT[t] (a float64 word) = the largest of P at t / G and, where it is
    at least its two neighbours, of the golden-section points between them (the module note)."""
    var h_at = p(q, 0)
    var rows = p(q, 1)
    var g = p(q, 2)
    var step = ddiv(D64_ONE, dfrom_int(g))
    var x = dmul(dfrom_int(t), step)
    var a = dmax(D64_ZERO, dsub(x, step))
    var b = dmin(D64_ONE, dadd(x, step))
    var best = _nuisance_p(x, f, rows, h_at)
    if dge(best, _nuisance_p(a, f, rows, h_at)) and dge(best, _nuisance_p(b, f, rows, h_at)):
        var ratio = dmul(D64_HALF, dsub(dsqrt(dfrom_int(5)), D64_ONE))  # 0.618...
        var width = dsub(b, a)
        var x1 = dsub(b, dmul(ratio, width))
        var x2 = dadd(a, dmul(ratio, width))
        var f1 = _nuisance_p(x1, f, rows, h_at)
        var f2 = _nuisance_p(x2, f, rows, h_at)
        for _ in range(_GOLDEN):  # small-loop(golden-section steps of one maximum)
            best = dmax(best, dmax(f1, f2))
            if dlt(f1, f2):
                a = x1
                x1 = x2
                f1 = f2
                x2 = dadd(a, dmul(ratio, dsub(b, a)))
                f2 = _nuisance_p(x2, f, rows, h_at)
            else:
                b = x2
                x2 = x1
                f2 = f1
                x1 = dsub(b, dmul(ratio, dsub(b, a)))
                f1 = _nuisance_p(x1, f, rows, h_at)
        best = dmax(best, dmax(f1, f2))
    _put_d(f, p(q, 3) + 2 * t, best)


def sx_fold_unit(t: Int, f: FP, q: IP):
    """q = [SRC, n, DST, W, SUM]; t = chunk. DST[t] = the largest of the float64 probabilities SRC[t W .. min(n, t W + W)),
    or for SUM their sum, first to last; at most 1: one level of a fixed tree (the entry stages levels until one word is
    left, so the order of the sum is the same on every column)."""
    var w = p(q, 3)
    var total = p(q, 4) != 0
    var acc = _get_d(f, p(q, 0) + 2 * t * w)
    for i in range(t * w + 1, min(p(q, 1), t * w + w)):  # one chunk's words
        var v = _get_d(f, p(q, 0) + 2 * i)
        acc = dadd(acc, v) if total else dmax(acc, v)
    _put_d(f, p(q, 2) + 2 * t, dmin(D64_ONE, acc))
