# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY OF THE DISTRIBUTION TAILS (lane w530-t2, 2026-12-20; task T2 of the expose list,
~/mojolearn-evidence/briefs-20261220b/w522-expose-result.md section D): the regularized incomplete gamma and beta
functions, their complements and inverses, and the Student, chi-square, F, gamma and normal tails built on them, over
binary64 WORDS (core/d64_words.mojo), so the same function is the host loop's and every GPU kernel's.

WHO CALLS IT. The public functions `special.betainc`, `betaincc`, `betaincinv`, `betainccinv`, `gammainc`,
`gammaincc`, `gammaincinv`, `gammainccinv`, `stdtr`, `stdtrit`, `chdtr`, `chdtrc`, `chdtri`, `fdtr`, `fdtrc`,
`fdtri`, `gdtr`, `gdtrc`, `log_ndtr` and the distribution functions `stats.norm`, `stats.t`, `stats.chi2`, `stats.f`,
`stats.beta`, `stats.gamma` (core/special_tails_eval.mojo); the float64 p-values of every statistics test
(core/tails64.mojo, which forwards here); the bioequivalence interval (pharmadev/be_bodies.mojo), the survival AFT
log-normal tail (survx/), the feature-selection p-values (x_prep/stats.mojo), the npde summary tests (pmx/words.mojo),
the copula's Student margin (mcrisk/copula.mojo) and MinCovDet's chi-square consistency factor (x_decomp/chi2.mojo).
Every one of them had its own copy until this lane (the four betainc copies, the three gamma-tail copies, the
chi-square and t tail copies of the audit); those copies are deleted and their callers read these words.

  (log Gamma, log1p, erfc and the normal CDF and quantile are the special functions' one bodies, core/special_d64.mojo
   `sd_gammaln`, `sd_log1p` / `sd_log1p_core`, `sd_erfc`, `sd_ndtr`, `sd_ndtri` of lane w530-t1, imported here: no copy
   of them is kept)
  d_log_gamma_ratio(a, b)        log Gamma(a + b) - log Gamma(a): the Stirling form for a >= 10 (no cancellation of
                                 two large logs), else the two values of `sd_gammaln`
  d_gammainc / d_gammaincc       P(a, x) and Q(a, x): for a > 20 and |x - a| < 3a/10 Temme's uniform asymptotic
                                 expansion (DLMF 8.12.3 / 8.12.4, SciPy's Cephes `asymptotic_series`, the coefficient
                                 table core/tails_temme.mojo), so no a, however large, needs more than about a hundred
                                 terms; elsewhere the series of P below x = a + 1, the modified Lentz continued
                                 fraction of Q above (Numerical Recipes 6.2), the other one as the complement, but
                                 for Q at a small x and a its own series (`_d_gamma_q_series`). The
                                 prefix x^a e^-x / Gamma(a) is formed for a >= 10 as a (log1p(t) - t) + log(a / 2 pi) / 2
                                 - delta(a), t = (x - a) / a, delta the Stirling series (Boost's construction), so a
                                 large a loses no digits to log Gamma(a)
  d_betainc / d_betaincc         I_x(a, b) and its complement: DiDonato and Morris' continued fraction in
                                 lambda = a y - b x (`_d_beta_fraction`) on the side of the mean that converges
                                 (O(sqrt(max(a, b))) terms, bounded by `_d_beta_fraction_terms`, which follows
                                 the shapes: NaN, no result, only past max(a, b) = 1e16 near the mean), the other side
                                 by I_x(a, b) = 1 - I_y(b, a), y = 1 - x given by the caller (a law whose own argument
                                 gives lambda to more digits than x and y do hands it over: `D_LAM_GIVEN`,
                                 `D_LAM_ADD`); the prefix
                                 x^a y^b / B(a, b) for large a and b in the same log1p form around the mode
                                 (a log1p(s) + b log1p(r), s = (x - x0) / x0, x0 = a / (a + b))
  d_gammaincinv / d_gammainccinv NR 3rd ed. 6.2.1 `invgammp`: the starting value, then Halley steps on P (or on Q for
                                 a target of the upper tail), always on the smaller of the two tails, whose target is the
                                 one given or 1 less a number above 1/2, which is exact
  d_betaincinv / d_betainccinv   NR 3rd ed. 6.4 `invbetai`: the starting value, then Halley steps on I (or its
                                 complement)
  d_stdtr / d_stdtrit            Student's CDF and quantile through I_x(df / 2, 1 / 2)
  d_chdtr, d_chdtrc, d_chdtri    the chi-square tails, P(v / 2, x / 2), Q, and 2 Q^-1(v / 2, p)
  d_fdtr, d_fdtrc, d_fdtri       the F tails through I (the complement x formed directly)
  d_gdtr, d_gdtrc                the gamma distribution's tails P(b, a x), Q(b, a x)
  d_normal_sf2, d_log_ndtr       the normal two-sided tail 2 ndtr(-|z|) (the statistics tests' p-value) and log of the
                                 CDF (log1p of the upper tail; Mills' series past 30)
  the distributions' log densities d_*_logpdf, on the same prefixes

Each stopped at relative step 1e-16 (series), a factor within 2^-52 of 1 (fractions) or 1e-8 (a Halley step: the
error after it is about the cube), or at the term bound. Products through `dmul` (never fused), log and exp through
`dlog` / `dexp` (the portable float64 functions on the host, their soft twins in an Apple kernel), square roots and
quotients IEEE: the same words on every column. Every decision is a word comparison, false for NaN, as the host's
`<`. Constants are IEEE words or exact integer quotients (`_q`: one correctly rounded division, the word of the
decimal literal), so no float64 value exists in an Apple kernel. No module state, no allocation, no launch: a second binary compiling this file holds nothing.

Edge values follow SciPy 1.18 (scipy.special, read for names and semantics): NaN for a NaN argument or one outside
the domain; betainc's limits at a or b = 0 and infinite a or b are the pointwise limits in x its docstring states;
gammainc(0, x) is 1 for x > 0; the inverses answer 0 and +inf (or 1) at the ends of [0, 1].
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp,
    dlog, dfma, disnan, dlt, dle, dgt, dge, deq, dneg, dabs, dmax, dmin, dfrom_int, dceil_int, dfrom_f32, dfloor, dto_int,
)
# lane w530-t1's one bodies (no cycle: special_d64 and d64_math import nothing of this file)
from core.special_d64 import (
    sd_gammaln, sd_lgamma1p, sd_log1p, sd_log1p_core, sd_expm1, sd_erfc, sd_expit, sd_ndtr, sd_ndtr_lacks, sd_ndtri, sd_round_f32,
    sd_gammaln_diff,
)
# AN APPLE KERNEL HOLDS EVERY CALL INLINED (lane w953, 2026-12-27: the Mojo compiler's Metal path marks every function of a
# kernel `alwaysinline`, so Apple's linker copies a routine into every site that calls it; a Student CDF kernel was 29
# million instructions and the linker passed 4 GiB on it). So where a routine below was reached at two sites, one a side
# of a decision (the mean, a shape's size, the series or the fraction), the two sides are ONE ARM FUNCTION with the side
# as a Bool: everywhere else it is called once a side with the Bool a compile-time word, which folds to the statements
# each side had (the same operations on the same operands in the same order, no compare or select added); in an Apple
# kernel (`comptime if is_apple_gpu()`, the test core/d64_words.mojo takes) it is called ONCE with the Bool a run-time
# word, so the routine under it stands once. One body of mathematics on every column: the same words.
from std.memory import bitcast
from std.sys.info import is_apple_gpu
from core.d64_math import d_horner, dlgamma
from core.d64_pairs import (  # (a leaf: it imports nothing of this file)
    pair_log, pair_log_core, pair_log_split, pair_product, pair_sum, pair_sum_ordered,
)
from core.tails_temme import temme_ck, TEMME_K  # Temme's coefficients (the large-shape route of P and Q)

# A FAR TAIL'S LOGARITHM IN TWO WORDS (lane w982, 2026-12-28; audit w982a). A tail of the gamma or beta law is a series or a
# continued fraction times a prefix e^L, L = a log x - x - log Gamma(a) or a log x + b log y - log B(a, b). One float64 word of
# an L of -690 is 1.1e-13 from the next and each of its sums was rounded at that size, so a tail of 1e-300 held 2^-52 |L| of
# itself, 1.5e-13, and a quantile solved on it could hold no more. Where L is below `_FAR_LEVEL` it is formed again in two words
# (core/d64_pairs.mojo): its leading term (the powers: what grows with the level) and the sum of that with the log-gammas, which
# is rounded at the level's size too (audit w982a: the lane had left that sum in one word, and a tail whose log-gammas are not 0
# still held 2^-53 |L|). What the one-word L lacks of it, `lacks`, goes into the value as tail + tail lacks: the exponential is
# still taken once, of a float64, and its rounding is the tail's own. The log-gammas do not grow with the level and are one word
# each, rounded at their own size: 2^-53 of log Gamma of a shape below 10 (12.8 at most, and |log a| at a tiny a) or of
# log(a / 2 pi) / 2 of a larger one.
#   WHO PAYS: a tail below e^-32 only. Every other path takes the compare it took (it asked for L < -700, where the series or
#   the fraction is joined to L as a logarithm; it asks for L < -32 now and finds -700 behind it) and the statements it had.
#   THE EXPANSIONS LEAVE THEIR FAR VALUES TO THE FRACTIONS: Temme's of P and Q, and TOMS 708's two of I (`basym`, `bgrat`) and its
#   power series, take exponentials (or an erfc) of one-word logarithms. A value of theirs below e^-32 is formed again as a
#   continued fraction times the prefix in two words. That far from the mean every one of these fractions converges at least as fast
#   as Laplace's fraction of the normal tail 1 / (z + 1 / (z + 2 / (z + ..))) at the value's own distance z >= 7.6 deviations,
#   whose n-th step gains (sqrt(z^2 + 4 n) + z) / (sqrt(z^2 + 4 n) - z): 2^-53 after 17 steps at every shape, however large
#   (`_d_gamma_fraction`, `_d_beta_fraction`). The near values, and a complement that is 1 to rounding, are the expansions' own.
#   WHAT REMAINS. An argument that a law forms by rounded operations from its own (Student's x = df / (df + t^2) and F's, whose
#   two shapes are large) moves the far tail by 2^-53 |L| or so for each of them, the tail of a t or an x within a last place or
#   two of the one given: the word of t itself moves it as much. nct's tails keep one word throughout (`_d_beta_pick_tail`'s PLAIN).
#   THE INVERSES solve log(tail) = log(level) by Newton's steps (`_d_gamma_inv_far`, `_d_beta_low_odds`), and both logarithms
#   were one word each: the step's error was 2^-52 |log q| again. The error is now read off the tail itself, (tail - level) /
#   level, exact beside the root (`_d_far_over`), and the beta law's last step is handed over as a second word of the log
#   odds (`d_beta_odds_pair`): one word of log odds of -460 is 5e-14 of x.
#: the level below which a prefix's logarithm is carried in two words: e^-32 is 1.3e-14, and one rounding of a logarithm of
#: -32 is 2^-48 of the tail, sixteen of its last places
comptime _FAR_LEVEL = UInt64(0xC040000000000000)     # -32
#: e^-32: a value of an expansion below it is the continued fraction's (the note above)
comptime _FAR_VALUE = bitcast[DType.uint64](Float64(1.2664165549094176e-14))
comptime _EIGHTH = UInt64(0x3FC0000000000000)        # 1 / 8
#: 2^-1021, twice the least normal number: a tail from here up has all its digits
comptime _NORMAL_FROM = UInt64(0x0020000000000000)

#: The alternatives of a one- or two-sided p-value (x_prep/stats_tests.mojo ST_ALT_* and core/tails64.mojo TAIL_* are
#: these).
comptime D_TAIL_TWO_SIDED = 0
comptime D_TAIL_LESS = 1
comptime D_TAIL_GREATER = 2

comptime _EPS = UInt64(0x3C9CD2B297D889BC)           # 1e-16
#: 2^-52, the spacing of the words above 1: a Lentz step whose factor is within one rounding of 1 has converged
#: (NR 3rd ed. stops at |delta - 1| <= epsilon; 1e-16 would admit only delta = 1 or 1 - 2^-53 and a fraction whose
#: factor rounds to 1 + 2^-52 for ever would never stop)
comptime _ULP1 = UInt64(0x3CB0000000000000)
comptime _TINY = UInt64(0x01A56E1FC2F8F359)          # 1e-300
comptime _E8 = UInt64(0x3E45798EE2308C3A)            # 1e-8
comptime _E17 = UInt64(0x4376345785D8A000)           # 1e17
comptime _FAR_TAIL = UInt64(0x3EE4F8B588E368F1)      # 1e-5: below it an inverse beta's start is held to the tail's own law
comptime _LOG_SQRT_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.91893853320467274178
comptime _LOG_2PI = UInt64(0x3FFD67F1C864BEB5)       # 1.8378770664093455 (the word above doubled)
comptime _INV_SQRT_2PI = UInt64(0x3FD9884533D43651)  # 1 / sqrt(2 pi) = 0.39894228040143267794
comptime _THREE = UInt64(0x4008000000000000)
comptime _NORMAL_FAR = UInt64(0x401E800000000000)    # 7.625 (`d_normal_sf2`; core/special_d64.mojo's `_NDTR_FAR`)
comptime _THIRD = UInt64(0x3FD5555555555555)         # 1.0 / 3.0
comptime _FOUR = UInt64(0x4010000000000000)
comptime _SIX = UInt64(0x4018000000000000)
comptime _TEN = UInt64(0x4024000000000000)
comptime _THIRTY = UInt64(0x403E000000000000)
comptime _TWENTY = UInt64(0x4034000000000000)
comptime _1_1 = UInt64(0x3FF199999999999A)           # 1.1
comptime _2_5 = UInt64(0x3FD999999999999A)           # 0.4
comptime _THREE_TENTHS = UInt64(0x3FD3333333333333)  # 0.3
comptime _QUARTER = UInt64(0x3FD0000000000000)
comptime _FIVE_SIXTHS = UInt64(0x3FEAAAAAAAAAAAAB)   # 5.0 / 6.0
comptime _NEG_TWO = UInt64(0xC000000000000000)
comptime _PI = UInt64(0x400921FB54442D18)
comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)           # 0.6931471805599453
#: the gamma series and fraction outside Temme's band converge within a few hundred terms for every a (the bound is a
#: guard; the beta fraction's bound follows its shapes, `_d_beta_fraction_terms`)
comptime _TERMS = 200000
#: Halley steps of an inverse (NR takes 10 for the beta, 12 for the gamma; a step after convergence moves nothing)
comptime _HALLEY = 20
#: Newton's steps on a tail's logarithm (monotone from their second one on: some ten; the cap ends no search that converges)
comptime _FAR_STEPS = 100
#: the longest of those steps in log x, over the lesser shape or 1: from the far side of a flat tail the first one overshoots
comptime _FAR_MOVE = UInt64(0x4044000000000000)      # 40
comptime _EULER = UInt64(0x3FE2788CFC6FB619)         # 0.5772156649015329
#: the Stirling forms take over from Lanczos at a = 10 (delta's series to 1/a^13 is then below 1e-17)
comptime _STIRLING_FROM = _TEN


@always_inline
def _q(num: Int, den: Int) -> D64:
    """num / den rounded once: the word of the decimal constant num / den (both exact integers)."""
    return ddiv(dfrom_int(num), dfrom_int(den))


@always_inline
def _clamp_tiny(d: D64) -> D64:
    return _TINY if dlt(dabs(d), _TINY) else d


# ================================================================ log Gamma and its Stirling tail


def _d_stirling_tail(z: D64) -> D64:
    """delta(z) = log Gamma(z) - ((z - 1/2) log z - z + log(2 pi) / 2) for z >= 10: the Stirling series
    1/(12z) - 1/(360z^3) + 1/(1260z^5) - 1/(1680z^7) + 1/(1188z^9) - 691/(360360z^11) + 1/(156z^13), Horner in 1/z^2."""
    var r = ddiv(D64_ONE, z)
    var r2 = dmul(r, r)
    # (lane w953: core/d64_math.mojo `d_horner`, the chain's steps; a term subtracted is its negative added, the same word)
    var s = d_horner[7, False](r2, _q(1, 156), dneg(_q(691, 360360)), _q(1, 1188), dneg(_q(1, 1680)), _q(1, 1260),
                               dneg(_q(1, 360)), _q(1, 12))
    return dmul(s, r)


def _d_log1pmx(t: D64) -> D64:
    """log(1 + t) - t without cancellation (t > -1): the series -t^2/2 + t^3/3 - ... for |t| < 1/4, else
    log1p(t) - t."""
    if deq(t, D64_ZERO):
        return D64_ZERO
    if dlt(dabs(t), _QUARTER):
        var tk = t
        var total = D64_ZERO
        for k in range(2, 80):  # small-loop(series terms of one scalar: 1/4^k / k < 1e-17 by k = 30)
            tk = dmul(tk, t)
            var term = ddiv(tk, dfrom_int(k))
            total = dsub(total, term) if k % 2 == 0 else dadd(total, term)
            if dlt(dabs(term), dmul(dabs(total), _EPS)):
                break
        return total
    return dsub(sd_log1p(t), t)


@always_inline
def _d_log_gamma_ratio_far(a: D64, b: D64) -> D64:
    """`d_log_gamma_ratio` at a >= 10: the Stirling form."""
    var head = D64_ZERO
    var tail = D64_ZERO
    return _d_log_gamma_ratio_far_parts(a, b, head, tail)


@always_inline
def _d_log_gamma_ratio_far_parts(a: D64, b: D64, mut head: D64, mut tail: D64) -> D64:
    """`_d_log_gamma_ratio_far`, and its terms but b log(a + b) into `head` and `tail` (audit w982a: a far prefix forms that one
    in two words with the power it belongs to, `_d_beta_front_lacks`; for every other reader the two words are not read)."""
    var r = ddiv(b, a)
    head = dsub(dmul(dsub(a, D64_HALF), _d_log1pmx(r)), dmul(D64_HALF, r))
    var s = dadd(head, dmul(b, dlog(dadd(a, b))))
    tail = dsub(_d_stirling_tail(dadd(a, b)), _d_stirling_tail(a))
    return dadd(s, tail)


def d_log_gamma_ratio(a: D64, b: D64) -> D64:
    """log Gamma(a + b) - log Gamma(a) for a > 0, b > 0. For a >= 10 the Stirling form
    (a - 1/2) log1pmx(b / a) - b / (2a) + b log(a + b) + delta(a + b) - delta(a), which has no cancellation of the two
    large logs (Student's density and tail at many degrees of freedom). Below it, for b < 1/4, whose value is of the order b and
    was the difference of two numbers next to each other (lane w867: 3e-12 of a small shape's quantiles), that form at a + n
    less the n <= 10 steps log1p(b / (a + k)) of the recurrence; else the two Lanczos values."""
    comptime if is_apple_gpu():
        var far = dge(a, _STIRLING_FROM)
        if far or dlt(b, _QUARTER):
            return _d_log_gamma_ratio_stirling(a, b, not far)
    else:
        if dge(a, _STIRLING_FROM):
            return _d_log_gamma_ratio_stirling(a, b, False)
        if dlt(b, _QUARTER):
            return _d_log_gamma_ratio_stirling(a, b, True)
    return sd_gammaln_diff(dadd(a, b), a)


@always_inline
def _d_log_gamma_ratio_stirling(a: D64, b: D64, climb: Bool) -> D64:
    """`d_log_gamma_ratio` by the Stirling form, ONE ARM for its two uses (the note at the imports): at a >= 10 itself, or for
    `climb` (a below 10, b below 1/4) at a + n less the n <= 10 steps log1p(b / (a + k)) of the recurrence."""
    var at = a
    var steps = D64_ZERO
    if climb:
        while dlt(at, _STIRLING_FROM):  # small-loop(the recurrence's steps of one scalar: at most ten)
            steps = dadd(steps, sd_log1p_core(ddiv(b, at)))
            at = dadd(at, D64_ONE)
    var v = _d_log_gamma_ratio_far(at, b)
    if climb:
        return dsub(v, steps)
    return v


@always_inline
def _d_log_gamma_ratio_small(a: D64, b: D64) -> D64:
    """`d_log_gamma_ratio` for a caller that KNOWS 0 < b < 1/4 (`_d_beta_rest_series`): the two Lanczos values cannot be reached
    and are not compiled. The same words, a compare less."""
    comptime if is_apple_gpu():
        return _d_log_gamma_ratio_stirling(a, b, not dge(a, _STIRLING_FROM))
    else:
        if dge(a, _STIRLING_FROM):
            return _d_log_gamma_ratio_stirling(a, b, False)
        return _d_log_gamma_ratio_stirling(a, b, True)


@always_inline
def d_log_beta(a: D64, b: D64) -> D64:
    """log B(a, b) for finite a, b > 0: log Gamma(b) - log(Gamma(a + b) / Gamma(a)), a the larger, so two large log-gammas
    never cancel. Inlined, as the order statistics' copy was: their density takes it once a value (core/dist_law_cells.mojo
    `_density`). The one body of positive arguments (lane w886: it was core/special_gamma_d64.mojo's; the order statistics
    and the laws' moments held one each, the moments' the plain three log-gammas)."""
    return dsub(sd_gammaln(dmin(a, b)), d_log_gamma_ratio(dmax(a, b), dmin(a, b)))


# ================================================================ the incomplete gamma function


def _d_gamma_log_front(a: D64, x: D64) -> D64:
    """log(x^a e^-x / Gamma(a)) for a > 0, x > 0. For a >= 10: a (log1p(t) - t) + log(a / (2 pi)) / 2 - delta(a),
    t = (x - a) / a (a log(x / a) + a - x when |t| >= 1/2); else a log x - x - log Gamma(a)."""
    return _d_gamma_log_front_arm(a, x)


@always_inline
def _d_gamma_log_front_arm(a: D64, x: D64) -> D64:
    """`_d_gamma_log_front`'s statements, for the loop of two in `d_gamma_log_fronts` too (its body must stand in the loop: a loop
    of two over a call is written out as two calls)."""
    var plus = D64_ZERO
    var minus = D64_ZERO
    return _d_gamma_front_parts(a, x, False, D64_ZERO, plus, minus)


@always_inline
def _d_gamma_front_parts(a: D64, x: D64, given: Bool, s: D64, mut plus: D64, mut minus: D64) -> D64:
    """`_d_gamma_log_front`'s statements (lane w982: they stood in `_d_gamma_log_front_arm`, the same operations in the same order),
    and its terms beside the powers, which a far tail's reader joins to those in two words (`_d_gamma_front_lacks`): the prefix is
    the powers, plus `plus`, less `minus`. For every other reader the two words are not read. `given`: x is a (1 + s), s itself
    handed over (Temme's band, `_d_gamma_pq`)."""
    if dge(a, _STIRLING_FROM):
        var t = s if given else ddiv(dsub(x, a), a)
        var main: D64
        if dlt(dabs(t), D64_HALF):
            main = dmul(a, _d_log1pmx(t))
        else:
            main = dsub(dadd(dmul(a, dlog(ddiv(x, a))), a), x)
        plus = dmul(D64_HALF, dsub(dlog(a), _LOG_2PI))
        minus = _d_stirling_tail(a)
        return dsub(dadd(main, plus), minus)
    minus = dlgamma(a)  # (lane w1002: a > 0 here, where `sd_gammaln` is this call; its reflection below 0 is not compiled)
    return dsub(dsub(dmul(a, dlog(x)), x), minus)


@always_inline
def _d_far_join(total: D64, total_low: D64, rest: D64, front: D64) -> D64:
    """What the one-word prefix's logarithm `front` lacks of (total, total_low) + rest: the powers in two words, the low one below a
    last place or two of the top one, and the log-gammas' one word, summed exactly. (That sum and `front` are next to each other:
    their difference is exact.)"""
    var low = D64_ZERO
    var whole = pair_sum(total, rest, low)
    return dadd(dsub(whole, front), dadd(low, total_low))


@always_inline
def _d_gamma_front_lacks(a: D64, x: D64, given: Bool, s: D64, s_low: D64, front: D64, plus: D64, minus: D64) -> D64:
    """What `_d_gamma_front_parts`' word `front` lacks of the prefix's logarithm (core/d64_pairs.mojo). The powers are a log x - x at
    a < 10; a (log(x / a) - (x - a) / a) above, from the quotient x / a in two words by its exact remainder and a - x by the exact
    sum, or for `given`, x = a (1 + s + s_low), a times log(1 + s + s_low) - (s + s_low) with that difference's own digits
    (core/d64_pairs.mojo `pair_log_core`'s `less`: pearson3 asks at shapes up to 4e200, where s is 1e-99).
    THE ERROR: a times the two-word logarithm's. Below a = 10, 4e-17 of the tail. Above, 1e-15 a |s|^3 / 12 in Temme's band and 4e-18 a
    outside it (|s| >= 3/10), while one last place of x moves the tail by 2^-53 a |s| of it at the least: the tail is that of a
    point within an eighth of a last place of x at every shape. (Out of the one-word prefix it was within some three.)
    Read for a far tail only (the note at the imports): 4 quotients, 3 fused steps and some 60 sums and products, where the
    series or the fraction beside it takes hundreds."""
    var k = 0
    var off = s
    var off_low = s_low
    var add = D64_ZERO
    var add_low = D64_ZERO
    if not given:
        var arg = x
        var arg_low = D64_ZERO
        add = dneg(x)
        if dge(a, _STIRLING_FROM):
            arg = ddiv(x, a)
            arg_low = ddiv(dfma(dneg(arg), a, x), a)
            add = pair_sum(a, dneg(x), add_low)
        var m = D64_ONE
        k = pair_log_split(arg, m)
        off = dsub(m, D64_ONE)
        off_low = ddiv(dmul(arg_low, m), arg)
    var log_low = D64_ZERO
    var log_top = pair_log_core(k, off, off_low, given, log_low)
    var prod_low = D64_ZERO
    var prod = pair_product(a, log_top, prod_low)
    var sum_low = D64_ZERO
    var total = pair_sum(prod, add, sum_low)
    return _d_far_join(total, dadd(dadd(sum_low, add_low), dadd(prod_low, dmul(a, log_low))), dsub(plus, minus), front)


@always_inline
def d_gamma_log_fronts(a: D64, x: D64, c: D64, z: D64, mut first: D64, mut second: D64):
    """`_d_gamma_log_front(a, x)` into `first` and `_d_gamma_log_front(c, z)` into `second`: two calls everywhere but in an Apple
    kernel, where the prefix stands once, in a loop of two (the note at the imports)."""
    comptime if is_apple_gpu():
        var shape = a
        var point = x
        for leg in range(2):  # small-loop(two values)
            var v = _d_gamma_log_front_arm(shape, point)
            if leg == 0:
                first = v
                shape = c
                point = z
            else:
                second = v
    else:
        first = _d_gamma_log_front(a, x)
        second = _d_gamma_log_front(c, z)


@always_inline
def d_gamma_power(a: D64, x: D64, over: D64, log: Bool = False) -> D64:
    """x^a e^-x / Gamma(a) / over, over > 0, a far prefix from its logarithm in two words (audit w982a, the note at the imports): a
    step (over 1) or a Poisson weight (over x) that a noncentral mixture's walk starts from. `log`: its logarithm in one word. The
    quotient is taken in the logarithm, log(over) in two words too beside a far prefix: a weight e^-x x / x at a tiny x is 1."""
    var plus = D64_ZERO
    var minus = D64_ZERO
    var front = _d_gamma_front_parts(a, x, False, D64_ZERO, plus, minus)
    var less = D64_ZERO if deq(over, D64_ONE) else dlog(over)
    var top = dsub(front, less)
    if log:
        return top
    var rest = D64_ZERO
    if dlt(front, _FAR_LEVEL):
        top = pair_sum(front, dneg(less), rest)
        rest = dadd(rest, dsub(_d_gamma_front_lacks(a, x, False, D64_ZERO, D64_ZERO, front, plus, minus), _d_log_lacks(over, less)))
        if not dlt(dabs(rest), D64_ONE):  # (`_d_part_far`'s rule)
            rest = D64_ZERO
    var e = dexp(top)
    return dadd(e, dmul(e, rest))  # (rest is 0 for a near one)


@always_inline
def d_gamma_powers(a: D64, x: D64, c: D64, z: D64, mut first: D64, mut second: D64):
    """`d_gamma_power(a, x, 1)` into `first` and `d_gamma_power(c, z, z)` into `second`: as `d_gamma_log_fronts`, one site in an Apple
    kernel."""
    comptime if is_apple_gpu():
        var shape = a
        var point = x
        var over = D64_ONE
        for leg in range(2):  # small-loop(two values)
            var v = d_gamma_power(shape, point, over)
            if leg == 0:
                first = v
                shape = c
                point = z
                over = z
            else:
                second = v
    else:
        first = d_gamma_power(a, x, D64_ONE)
        second = d_gamma_power(c, z, z)


@always_inline
def _d_gamma_p_sum(a: D64, x: D64) -> D64:
    """P(a, x) over its prefix e^`_d_gamma_log_front` (for x < a + 1): sum_n x^n / (a (a + 1) ... (a + n))."""
    var term = ddiv(D64_ONE, a)
    var total = term
    var ap = a
    for _ in range(_TERMS):  # small-loop(series terms of one scalar)
        ap = dadd(ap, D64_ONE)
        term = dmul(term, ddiv(x, ap))
        total = dadd(total, term)
        if dlt(dabs(term), dmul(dabs(total), _EPS)):
            break
    return total


@always_inline
def _d_part_of(part: D64, level: D64) -> D64:
    """part e^level, part > 0. Below e^-700 the two are joined as logarithms: e^level alone is a subnormal number there, or 0,
    and has fewer digits than the product (lane w868: invgamma(0.001).cdf(0.0014) = 8.7e-317)."""
    comptime if is_apple_gpu():
        # (the two exponentials at one site: the note at the imports)
        var far = dlt(level, _NEG_SEVEN_HUNDRED)
        var e = dexp(dadd(level, dlog(part)) if far else level)
        return e if far else dmul(part, e)
    else:
        if dlt(level, _NEG_SEVEN_HUNDRED):
            return dexp(dadd(level, dlog(part)))
        return dmul(part, dexp(level))


@always_inline
def _d_part_far(part: D64, level: D64, lacks: D64, far: Bool, log: Bool) -> D64:
    """part e^(level + lacks), part > 0, for a `far` level (below `_FAR_LEVEL`: the note at the imports), `lacks` what the word
    `level` lacks of the prefix's logarithm in two words: part e^level, plus that times lacks. Below e^-700, where e^level
    alone is a subnormal number or 0 (`_d_part_of`), and for `log`, the part is joined as a logarithm, level + log(part) in two
    words; for `log` the answer is that logarithm in one word, the low words joined to it once. Not `far` (and then not `log`):
    part e^level and nothing else, for an Apple kernel that holds its one exponential here (every other column forms that
    product where it stood)."""
    var top = level
    var rest = D64_ZERO
    var deep = False
    if far:
        rest = lacks
        deep = log or dlt(level, _NEG_SEVEN_HUNDRED)
        if deep:
            var low = D64_ZERO
            top = pair_sum(level, dlog(part), low)
            rest = dadd(low, lacks)
        if not dlt(dabs(rest), D64_ONE):  # (a level or a part outside the numbers: nothing is given back)
            rest = D64_ZERO
    if log:
        return dadd(top, rest)
    var e = dexp(top)
    var v = e if deep else dmul(part, e)
    if far:
        return dadd(v, dmul(v, rest))
    return v


@always_inline
def _d_gamma_part(a: D64, x: D64, series: Bool, complement: Bool, log: Bool, given: Bool, s: D64, s_low: D64) -> D64:
    """P(a, x) by its series (`series`, for x < a + 1) or Q(a, x) by its continued fraction (for x >= a + 1), each over the
    one prefix: ONE ARM for the two (the note at the imports), so an Apple kernel holds the prefix once. Held to [0, 1], or for
    `complement` 1 less it (0 where it is not below 1): P or Q, whichever is asked for.
    `given` (audit w982a): a far value inside Temme's band at x = a (1 + s + s_low), P (`series`) or Q by the fraction of its side.
    A prefix below e^-32 is carried in two words (lane w982, the note at the imports; `_d_part_far`), but for a complement, which is
    1 there. `log`: the logarithm of the value, the series' or the fraction's joined to the two-word prefix's, at any depth.
    Everywhere else: the product it was, behind the compare it took."""
    var part: D64
    if series and not given:
        part = _d_gamma_p_sum(a, x)
    else:
        part = _d_gamma_fraction(a, x, dfma(a, s, dmul(a, s_low)) if given else dsub(x, a), series)
    var plus = D64_ZERO
    var minus = D64_ZERO
    var front = _d_gamma_front_parts(a, x, given, s, plus, minus)
    var v: D64
    comptime if is_apple_gpu():
        # (the exponential and the two-word term at one site each: the note at the imports)
        var far = log or (dlt(front, _FAR_LEVEL) and not complement)
        var lacks = D64_ZERO
        if far:
            lacks = _d_gamma_front_lacks(a, x, given, s, s_low, front, plus, minus)
        v = _d_part_far(part, front, lacks, far, log)
    else:
        if log or (dlt(front, _FAR_LEVEL) and not complement):
            v = _d_part_far(part, front, _d_gamma_front_lacks(a, x, given, s, s_low, front, plus, minus), True, log)
        else:
            v = dmul(part, dexp(front))
    if log:
        return v
    if complement:
        return dsub(D64_ONE, v) if dlt(v, D64_ONE) else D64_ZERO
    return v if dlt(v, D64_ONE) else D64_ONE


@always_inline
def _d_gamma_fraction(a: D64, x: D64, over: D64, lower: Bool) -> D64:
    """Q(a, x) over its prefix e^`_d_gamma_log_front` by its continued fraction for x >= a + 1, or for `lower` P(a, x) by its own for
    x below a, `over` = x - a, both by the modified Lentz recurrence (NR 6.2):
        Q  1 / (x - a + 1 + 1 (a - 1) / (x - a + 3 + 2 (a - 2) / (x - a + 5 + ..)))    (DLMF 8.9.2, its even part)
        P  1 / (a - x + x / (a - x + 1 + 2 x / (a - x + 2 + 3 x / (a - x + 3 + ..))))
    (P's: with g_n = integral_0^x (x - t)^n t^(a - 1) e^-t dt, one integration by parts gives n x g_(n - 1) = (a - x + n) g_n + g_(n + 1),
    and x^a e^-x = (a - x) g_0 + g_1: the fraction of that recurrence.) Audit w982a: P's far values in Temme's band, whose series
    takes sqrt(a) terms and was cut at 200,000 of them, 3e-4 of the far logarithm at a shape of 1e12.
    THE BOUND ON THE TERMS IN THE BAND, where only a value below e^-32 reaches this function: n x / (a - x + n)^2 for P and n (a - n) /
    (x - a + 2 n)^2 for Q are at most n / z^2, z^2 = (x - a)^2 / x for P and (x - a)^2 / a for Q, and both are at least 58 there (58 beside
    x = a, 65 and 69 at the band's two ends), so each step gains what the normal tail's fraction gains at z (the note at the
    imports): 17 terms, whatever a is. Outside it as before: some hundred.
    x - a + 1 is formed from x - a (it was x + 1 - a, whose 1 a shape past 1e16 loses)."""
    var b = dneg(over) if lower else dadd(over, D64_ONE)
    var pace = D64_ONE if lower else D64_TWO
    var c = ddiv(D64_ONE, _TINY)
    var d = ddiv(D64_ONE, b)
    var h = d
    for i in range(1, _TERMS + 1):  # small-loop(continued-fraction terms of one scalar)
        var fi = dfrom_int(i)
        var an = dmul(fi, x if lower else dsub(a, fi))
        b = dadd(b, pace)
        d = _clamp_tiny(dadd(dmul(an, d), b))
        c = _clamp_tiny(dadd(b, ddiv(an, c)))
        d = ddiv(D64_ONE, d)
        var delta = dmul(d, c)
        h = dmul(h, delta)
        if dle(dabs(dsub(delta, D64_ONE)), _ULP1):
            break
    return h


def _d_gamma_q_series(a: D64, x: D64, level: D64) -> D64:
    """Q(a, x) for 0 < x <= 1.1 and a below about 1.2, level = log x: 1 - x^a / Gamma(1 + a), through expm1, less
    x^a / Gamma(a) sum_{n >= 1} (-x)^n / (n! (a + n)) (DLMF 8.7.3; Cephes' `igamc_series`, lane w744a)."""
    return _d_gamma_q_series_at(a, x, level, sd_lgamma1p(a) if dle(a, D64_HALF) else dlgamma(dadd(D64_ONE, a)))


@always_inline
def _d_gamma_q_series_at(a: D64, x: D64, level: D64, lg: D64) -> D64:
    """`_d_gamma_q_series` with lg = log Gamma(1 + a) given."""
    var power = dsub(dmul(a, level), lg)
    var fact = D64_ONE
    var total = D64_ZERO
    for n in range(1, 60):  # small-loop(series terms of one scalar: under twenty at x = 1.1)
        var at = dfrom_int(n)
        fact = dmul(fact, ddiv(dneg(x), at))
        var term = ddiv(fact, dadd(a, at))
        total = dadd(total, term)
        if dle(dabs(term), dmul(dabs(total), _EPS)):
            break
    var q = dsub(dneg(sd_expm1(power)), dmul(dmul(a, dexp(power)), total))
    return q if dlt(q, D64_ONE) else D64_ONE


@always_inline
def _d_gamma_temme_band(a: D64, x: D64) -> Bool:
    """The large-shape route: a > 20 and |x - a| / a < 3/10 (SciPy's band for 20 < a < 200, taken for every larger a
    too: Temme's expansion is uniform in eta, and the series and fraction outside the band converge within about a
    hundred terms whatever a is, so no a, however large, reaches the term bound)."""
    return dgt(a, _TWENTY) and dlt(dabs(dsub(x, a)), dmul(_THREE_TENTHS, a))


def _d_gamma_temme(a: D64, s: D64, upper: Bool, mut value: D64) -> Bool:
    """P(a, x) (upper False) or Q(a, x) (upper True) at x = a (1 + s), a > 20 and |s| < 3/10, into `value` by Temme's uniform
    asymptotic expansion, DLMF 8.12.3 / 8.12.4 (SciPy's Cephes igam.c `asymptotic_series`): eta = sign(s) sqrt(-2 log1pmx(s));
    Q = erfc(eta sqrt(a / 2)) / 2 + R, P = erfc(-eta sqrt(a / 2)) / 2 - R, R = exp(-a eta^2 / 2) / sqrt(2 pi a) *
    sum_k c_k(eta) a^-k (core/tails_temme.mojo), the sum stopped when a term grows or falls below 1e-16 of the sum.
    False where the value is a far one, below e^-32 on its own side of a: its erfc and its exponential are taken at rounded
    arguments and hold 2^-52 of the level's logarithm, and the fraction in two words answers instead (`_d_gamma_pq`; the note at
    the imports). (Audit w982a: below 1e-300 the logarithm of the normal tail times 1 plus Temme's sum over Mills' ratio stood
    here, `_d_log_gamma_temme_from`; the fraction holds more digits at every depth, and it is deleted.)"""
    var e2 = dmul(_NEG_TWO, _d_log1pmx(s))  # eta^2 >= 0
    var eta = dsqrt(e2)
    if dlt(s, D64_ZERO):
        eta = dneg(eta)
    var total = _d_temme_sum(a, eta)
    var u = dmul(eta, dsqrt(dmul(D64_HALF, a)))
    var head = dmul(D64_HALF, sd_erfc(u if upper else dneg(u)))
    var r = ddiv(dmul(dexp(dneg(dmul(D64_HALF, dmul(a, e2)))), total), dsqrt(dmul(dmul(D64_TWO, _PI), a)))
    var v = dadd(head, r) if upper else dsub(head, r)
    if not dlt(v, _FAR_VALUE):  # (the one compare that asked for v < 1e-300 before)
        value = D64_ONE if dgt(v, D64_ONE) else v
        return True
    if dgt(s, D64_ZERO) != upper:
        value = dmax(D64_ZERO, v)
        return True
    return False


def d_gamma_temme_at(a: D64, s: D64, upper: Bool) -> D64:
    """P(a, x) or for `upper` Q(a, x) at x = a (1 + s), a > 20 and |s| < 3/10, from s itself: a caller that has s keeps the digits
    that x - a loses at a large a (stats.pearson3 at a small skew, lane w831)."""
    return _d_gamma_pq(a, a, upper, False, True, s)


def d_log_gamma_temme_at(a: D64, s: D64, upper: Bool) -> D64:
    """The logarithm of `d_gamma_temme_at`, at any depth (lane w834)."""
    return _d_gamma_pq(a, a, upper, True, True, s)


@always_inline
def _d_temme_sum(a: D64, eta: D64) -> D64:
    """sum_k c_k(eta) a^-k of `_d_gamma_temme`."""
    var total = D64_ZERO
    var afac = D64_ONE
    var old = D64_INF
    var inv_a = ddiv(D64_ONE, a)
    for k in range(TEMME_K):  # small-loop(the expansion's terms of one scalar: at most 25)
        var term = dmul(temme_ck(k, eta), afac)
        var mag = dabs(term)
        if dgt(mag, old):
            break
        total = dadd(total, term)
        if dlt(mag, dmul(_EPS, dabs(total))):
            break
        old = mag
        afac = dmul(afac, inv_a)
    return total


def d_upper_gamma_q(a: D64, x: D64) -> D64:
    """Q(a, x) for a > 0 finite, x >= 0 (1 for x not above 0). Near x = a for
    a > 20 Temme's expansion (`_d_gamma_temme`), else the series of P below a + 1 and the fraction of Q above."""
    return _d_gamma_pq(a, x, True)


def d_lower_gamma_p(a: D64, x: D64) -> D64:
    """P(a, x) for a > 0 finite, x >= 0 (0 for x not above 0); the routes of `d_upper_gamma_q`."""
    return _d_gamma_pq(a, x, False)


@always_inline
def _d_gamma_pq(a: D64, x_in: D64, upper: Bool, log: Bool = False, given: Bool = False, s_in: D64 = D64_ZERO) -> D64:
    """`d_upper_gamma_q` (`upper`) and `d_lower_gamma_p`, ONE ARM for the two (the note at the imports): a caller in an Apple kernel
    that reads one tail or the other holds the function once.
    `log` (lane w982): the logarithm of the tail asked for, x > 0, where the caller has found the tail below 1e-300, at the same site
    of the series, the fractions and the prefix: for the one-site readers (`_d_gamma_level_front`), which held the three a second
    time for it.
    `given` (audit w982a): x is a (1 + s_in), a > 20 and |s_in| < 3/10, and x_in is not read (`d_gamma_temme_at`; with `log`
    `d_log_gamma_temme_at`, at any depth). A caller that leaves the last three out has the statements the function had."""
    var x = x_in
    if not given:
        if not dgt(x, D64_ZERO):
            return D64_ONE if upper else D64_ZERO
    var s = s_in
    var s_low = D64_ZERO
    var band = False  # a far value inside Temme's band: the fraction of its own side, from s
    if given or _d_gamma_temme_band(a, x):
        var over = D64_ZERO
        if given:
            x = dfma(a, s, a)
        else:
            over = dsub(x, a)
            s = ddiv(over, a)
        if given or not log:
            var near = D64_ZERO
            if _d_gamma_temme(a, s, upper, near):
                return dlog(near) if log else near
        if not given:
            s_low = ddiv(dfma(dneg(s), a, over), a)  # (x - a is exact here, and so is its quotient's remainder)
        band = True
    # (lane w953, the note at the imports: the series complemented, or the fraction, through the one arm `_d_gamma_part`)
    var own = D64_ZERO
    comptime if is_apple_gpu():
        var series = dlt(x, dadd(a, D64_ONE))
        if log or band:
            series = not upper  # (a far value: Q by its fraction, P by its series or in the band its fraction, wherever x is)
        elif upper and series:
            if _d_gamma_q_small(a, x, own):
                return own
        return _d_gamma_part(a, x, series, series == upper, log, band, s, s_low)
    else:
        if band:
            return _d_gamma_part(a, x, not upper, False, log, True, s, s_low)
        if log:
            return _d_gamma_part(a, x, not upper, False, True, False, D64_ZERO, D64_ZERO)
        if dlt(x, dadd(a, D64_ONE)):
            if upper:
                if _d_gamma_q_small(a, x, own):
                    return own
            return _d_gamma_part(a, x, True, upper, False, False, D64_ZERO, D64_ZERO)
        return _d_gamma_part(a, x, False, not upper, False, False, D64_ZERO, D64_ZERO)


def _d_gamma_far_log(a: D64, x: D64, upper: Bool) -> D64:
    """log Q(a, x) (`upper`) or log P(a, x) where that tail is below 1e-300, at any depth (`_d_gamma_pq`'s `log`)."""
    return _d_gamma_pq(a, x, upper, True)


@always_inline
def _d_gamma_q_small(a: D64, x: D64, mut q: D64) -> Bool:
    """For x < a + 1: whether Q is taken by its own series, and then that value into q (x <= 1.1 and a small a)."""
    if dle(x, _1_1):
        var level = dlog(x)
        if _d_gamma_q_is_small(a, x, level):
            q = _d_gamma_q_series(a, x, level)
            return True
    return False


@always_inline
def _d_gamma_q_is_small(a: D64, x: D64, level: D64) -> Bool:
    """Whether Q(a, x), level = log x, is taken by its own series: P is near 1 there for a small a, and 1 - P would lose Q's digits
    (Q(1e-10, 1/2) is 5.6e-11): SciPy's rule, for x <= 1.1 (False above it)."""
    if not dle(x, _1_1):
        return False
    return dle(dmul(a, dneg(level)), _2_5) if dle(x, D64_HALF) else dle(a, dmul(x, _1_1))


def d_log_gamma_tail[UPPER: Bool](a: D64, x: D64) -> D64:
    """log P(a, x), or log Q(a, x) for UPPER, a > 0 finite, x >= 0 (lane w831): log1p of the other one above 1/2, and where the
    value itself nears the end of the float64 range (it is then far out on its own side of a) the prefix's logarithm plus
    that of the series or the fraction, so it keeps its digits at any depth."""
    return d_log_gamma_side(a, x, UPPER)


@always_inline
def d_log_gamma_tail_of(a: D64, x: D64, upper: Bool) -> D64:
    """`d_log_gamma_tail` of a side known at run time: the call of that side, or in an Apple kernel the one arm."""
    comptime if is_apple_gpu():
        return d_log_gamma_side(a, x, upper)
    else:
        return d_log_gamma_tail[True](a, x) if upper else d_log_gamma_tail[False](a, x)


@always_inline
def d_log_gamma_side(a: D64, x: D64, upper: Bool) -> D64:
    """`d_log_gamma_tail`, ONE ARM for its two sides (the note at the imports)."""
    comptime if is_apple_gpu():
        return d_log_gamma_side_form[True](a, x, upper)
    else:
        return d_log_gamma_side_form[False](a, x, upper)


@always_inline
def d_log_gamma_side_form[ONE_SITE: Bool](a: D64, x: D64, upper: Bool) -> D64:
    """`d_log_gamma_side`'s body: with ONE_SITE as an Apple kernel holds it, else as every other column does. The two are the same
    words: checks/native_tests/one_site_forms.mojo runs both on the host and compares them."""
    var unread = D64_ZERO
    return _d_log_gamma_side_value[ONE_SITE](a, x, upper, unread)


@always_inline
def _d_log_gamma_side_value[ONE_SITE: Bool](a: D64, x: D64, upper: Bool, mut value: D64) -> D64:
    """`d_log_gamma_side_form`'s statements, and into `value` the tail asked for itself where it is at most a half (0 where it is
    not, or at an end): what a far quantile's step reads its error from (`_d_far_over`, lane w982)."""
    comptime if ONE_SITE:
        # the ends, then the tail asked for and where it is above 1/2 the other one at one site: `_d_gamma_level_front`'s
        # turns (lane w961: the one text of them; they stood here)
        var unread = D64_ZERO
        return _d_gamma_level_front[False](a, x, upper, True, unread, value)
    else:
        value = D64_ZERO
        if not dgt(x, D64_ZERO):
            return D64_ZERO if upper else D64_NEG_INF
        if deq(x, D64_INF):
            return D64_NEG_INF if upper else D64_ZERO
        var v = d_upper_gamma_q(a, x) if upper else d_lower_gamma_p(a, x)
        if dgt(v, D64_HALF):
            return sd_log1p(dneg(d_lower_gamma_p(a, x) if upper else d_upper_gamma_q(a, x)))
        value = v
        if dgt(v, _TINY):
            return dlog(v)
        # (lane w982: the prefix in two words; it was the one-word sum of the prefix's logarithm and the part's)
        return _d_gamma_far_log(a, x, upper)


def d_gammainc(a: D64, x: D64) -> D64:
    """scipy.special.gammainc(a, x): P(a, x); NaN for NaN, a < 0 or x < 0; at a = 0, 1 for x > 0 (NaN at x = 0);
    an infinite a gives 0 (NaN with an infinite x); an infinite x gives 1."""
    return d_gamma_side(a, x, False)


def d_gammaincc(a: D64, x: D64) -> D64:
    """scipy.special.gammaincc(a, x): Q(a, x) = 1 - P(a, x), formed directly (the same edges mirrored)."""
    return d_gamma_side(a, x, True)


@always_inline
def d_gamma_side(a: D64, x: D64, upper: Bool) -> D64:
    """`d_gammaincc` (`upper`) and `d_gammainc`, ONE ARM for the two (the note at the imports)."""
    if disnan(a) or disnan(x) or dlt(a, D64_ZERO) or dlt(x, D64_ZERO):
        return D64_NAN
    if deq(a, D64_ZERO):
        if not dgt(x, D64_ZERO):
            return D64_NAN
        return D64_ZERO if upper else D64_ONE
    if deq(a, D64_INF):
        if deq(x, D64_INF):
            return D64_NAN
        return D64_ONE if upper else D64_ZERO
    if deq(x, D64_INF):
        return D64_ZERO if upper else D64_ONE
    comptime if is_apple_gpu():
        return _d_gamma_pq(a, x, upper)
    else:
        return d_upper_gamma_q(a, x) if upper else d_lower_gamma_p(a, x)


@always_inline
def d_gamma_side_or_log(a: D64, x: D64, upper: Bool, log: Bool, given: Bool = False, s: D64 = D64_ZERO) -> D64:
    """`d_gamma_side(a, x, upper)`, or for `log` `d_log_gamma_tail_of(a, x, upper)` (a > 0 finite, x >= 0): the call of the one
    asked for, or in an Apple kernel the two at ONE site of `_d_gamma_pq` with `log` a run-time word (lane w961, the note at
    the imports: a law that reads the gamma law's tail and, where that has left the float64 range, its logarithm, held the
    incomplete gamma function twice). The statements of the two functions, on the same operands in the same order.
    `given`: x is a (1 + s), and the two are `d_gamma_temme_at(a, s, upper)` and `d_log_gamma_temme_at(a, s, upper)`, at the same site."""
    comptime if is_apple_gpu():
        return d_gamma_side_or_log_form[True](a, x, upper, log, given, s)
    else:
        return d_gamma_side_or_log_form[False](a, x, upper, log, given, s)


@always_inline
def d_gamma_side_or_log_form[ONE_SITE: Bool](a: D64, x: D64, upper: Bool, log: Bool, given: Bool = False,
                                             s: D64 = D64_ZERO) -> D64:
    """`d_gamma_side_or_log`'s body: with ONE_SITE as an Apple kernel holds it, else as every other column does; the same words
    (checks/native_tests/one_site_forms.mojo)."""
    comptime if ONE_SITE:
        if not log:  # (`d_gamma_side`'s edges; the logarithm's are `_d_gamma_level_front`'s)
            if disnan(a) or disnan(x) or dlt(a, D64_ZERO) or dlt(x, D64_ZERO):
                return D64_NAN
            if deq(a, D64_ZERO):
                if not dgt(x, D64_ZERO):
                    return D64_NAN
                return D64_ZERO if upper else D64_ONE
            if deq(a, D64_INF):
                if deq(x, D64_INF):
                    return D64_NAN
                return D64_ONE if upper else D64_ZERO
            if deq(x, D64_INF):
                return D64_ZERO if upper else D64_ONE
        var unread = D64_ZERO
        var no_value = D64_ZERO
        return _d_gamma_level_front[False](a, x, upper, log, unread, no_value, given, s)
    else:
        if given:
            return d_log_gamma_temme_at(a, s, upper) if log else d_gamma_temme_at(a, s, upper)
        if log:
            return d_log_gamma_tail[True](a, x) if upper else d_log_gamma_tail[False](a, x)
        return d_gammaincc(a, x) if upper else d_gammainc(a, x)


@always_inline
def _d_log_gamma1p(a: D64) -> D64:
    """log Gamma(1 + a), a > 0, with a small a's digits."""
    return sd_lgamma1p(a) if dle(a, D64_HALF) else sd_gammaln(dadd(a, D64_ONE))


@always_inline
def d_gamma_low_log(a: D64, log_x: D64) -> D64:
    """log P(a, x) by its leading term x^a / Gamma(a + 1), from log x (lane w831): P itself to rounding for x below 1e-16, however
    far below the float64 range x is (a small a still has mass there)."""
    return dsub(dmul(a, log_x), _d_log_gamma1p(a))


@always_inline
def d_gamma_lead_log(a: D64, log_p: D64) -> D64:
    """`d_gamma_low_log`'s inverse, log x of the root of the leading term: a lower bound of the x with P(a, x) = p, since
    e^-t <= 1 under the integral, and that x itself to rounding where it is below 1e-16."""
    return ddiv(dadd(log_p, _d_log_gamma1p(a)), a)


def _d_gamma_inv_far(a: D64, start: D64, target: D64, upper: Bool) -> D64:
    """`_d_gamma_inv` for a target below 1e-5 (lane w831). There Halley's step on P or Q itself moves the tail by no more than a
    factor e^2, or x by a factor 3, so its twenty steps did not reach the root from the normal start: gammaincinv(2, 1e-30)
    answered 3e-13 for 1.4e-15 and gammainccinv(2, 1e-300) 1808 for 697. Newton's step on the logarithm of the tail,
    which is concave in x (Q) and in log x (P), falls to the root from any start."""
    var goal = dlog(target)
    var x = start
    if _d_gamma_far_start(a, start, target, goal, upper, x):
        return x
    for _ in range(_FAR_STEPS):  # small-loop(Newton steps of one scalar)
        # (`d_log_gamma_tail_of`'s statements, which stood here, with the tail itself beside its logarithm: lane w982)
        var value = D64_ZERO
        var level = _d_log_gamma_side_value[False](a, x, upper, value)
        var front = _d_gamma_log_front(a, x)
        if _d_gamma_far_step(goal, target, level, value, front, upper, x):
            break
    return x


@always_inline
def _d_far_over(value: D64, target: D64, level: D64, goal: D64) -> D64:
    """log(tail / target) for a far quantile's Newton step, `level` and `goal` the two logarithms in one word each and `value`
    the tail itself, or 0 where the reader has none (lane w982, the note at the imports). The difference of the two words
    holds 2^-52 of a logarithm, 1.5e-13 at 1e-300, and the search stopped that far from the root. Beside the root the tail is
    within an eighth of the target and a normal number: there d = (tail - target) / target is exact but for one rounding of
    its own, and log(1 + d) is d - d^2 / 2 to d^3 / 3, which is below 1e-24 where the search ends (|d| at most 1e-8).
    Elsewhere, and below the normal numbers, the difference of the logarithms as before."""
    if dge(value, _NORMAL_FROM):
        var d = ddiv(dsub(value, target), target)
        if dlt(dabs(d), _EIGHTH):
            return dsub(d, dmul(D64_HALF, dmul(d, d)))
    return dsub(level, goal)


@always_inline
def _d_gamma_far_start(a: D64, start: D64, target: D64, goal: D64, upper: Bool, mut x: D64) -> Bool:
    """`_d_gamma_inv_far`'s starting value into x (`goal` = log target); True where it is 0, the answer itself."""
    var a1 = dsub(a, D64_ONE)
    if upper and not dgt(start, D64_ZERO):
        x = dexp(dneg(dadd(ddiv(target, a), _EULER)))  # a small a: Q is a (-log x - gamma) for a small x
    elif upper:
        # the root of x^(a - 1) e^-x / Gamma(a) = q, near Q's own: Newton's steps on x - (a - 1) log x
        var level = dneg(dadd(goal, sd_gammaln(a)))
        for _ in range(8):  # small-loop(Newton steps of one scalar's start)
            var room = dsub(x, a1)
            if not dgt(room, D64_ZERO) or not dgt(x, D64_ZERO):
                break
            x = dsub(x, dmul(dsub(dsub(x, dmul(a1, dlog(x))), level), ddiv(x, room)))
        if not dgt(x, dmax(a1, D64_ZERO)):
            x = start
    else:
        var lead = dexp(d_gamma_lead_log(a, goal))
        x = dmax(lead, start) if dgt(start, _q(1, 1000)) else lead
        if deq(x, D64_ZERO):
            return True
    return False


@always_inline
def _d_gamma_far_step(goal: D64, target: D64, level: D64, value: D64, front: D64, upper: Bool, mut x: D64) -> Bool:
    """One of `_d_gamma_inv_far`'s Newton steps from the tail's logarithm `level` and the prefix's `front` at x; True where it is
    the last. `target` and `value`: the level asked for and the tail itself, which the step's error is read from beside the
    root (`_d_far_over`)."""
    var over = _d_far_over(value, target, level, goal)
    var slope = dexp(dsub(front, level))  # |d level / d log x|
    var move = ddiv(over, slope)
    if upper:
        var next_ = dadd(x, dmul(x, move))
        x = next_ if dgt(next_, D64_ZERO) else dmul(D64_HALF, x)
    else:
        x = dmul(x, dexp(dmin(_FAR_MOVE, dmax(dneg(_FAR_MOVE), dneg(move)))))
    return not dgt(dabs(over), _E8)  # the next step would be its square


@always_inline
def _d_gamma_halley(a1: D64, p: D64, q: D64, tail: D64, front: D64, upper: Bool, j: Int, mut x: D64) -> Bool:
    """Step j of `_d_gamma_inv`'s Halley iteration from the tail of its side and the prefix's logarithm at x, a1 = a - 1; True
    where it ends there."""
    var err = dsub(q, tail) if upper else dsub(tail, p)
    var t = ddiv(dexp(front), x)
    if not dgt(t, D64_ZERO):
        return True
    var u = ddiv(err, t)
    var corr = dmul(u, dsub(ddiv(a1, x), D64_ONE))
    var step = ddiv(u, dsub(D64_ONE, dmul(D64_HALF, corr if dlt(corr, D64_ONE) else D64_ONE)))
    x = dsub(x, step)
    if dle(x, D64_ZERO):
        x = dmul(D64_HALF, dadd(x, step))
    return dlt(dabs(step), dmul(_E8, x)) and j > 0


@always_inline
def _d_gamma_level_front[FRONT: Bool](a: D64, x: D64, upper: Bool, log: Bool, mut front: D64, mut value: D64,
                                      given: Bool = False, s: D64 = D64_ZERO) -> D64:
    """FOR AN APPLE KERNEL (the note at the imports; lane w961, as `_d_beta_level_front`), what a reader takes of the gamma law at
    x, at ONE site of `_d_gamma_pq`: for `log` `d_log_gamma_tail`'s value (the tail asked for; above a half log1p of less the
    other one; below 1e-300 the prefix's logarithm plus the series' or the fraction's), else `_d_gamma_pq(a, x, upper)`.
    FRONT (compile time): and into `front` `_d_gamma_log_front(a, x)`, which both steps of `_d_gamma_inv` read. The one text of
    these turns: `d_log_gamma_side`, `d_gamma_side_or_log` and `_d_gamma_inv` read it.
    Lane w982: the far logarithm is a third turn at the same site (`_d_gamma_pq`'s `log`: the prefix in two words), where the
    series, the fraction and the prefix stood a second time for it; and for `log` the tail asked for itself goes into `value`
    where it is at most a half (0 otherwise), as `_d_log_gamma_side_value` hands it over.
    `given`: x is a (1 + s) (`_d_gamma_pq`'s), whose logarithm is one turn: `d_log_gamma_temme_at` finds itself whether the tail is
    a far one."""
    var edge = False
    var level = D64_ZERO
    if log:
        if not dgt(x, D64_ZERO):
            level = D64_ZERO if upper else D64_NEG_INF
            edge = True
        elif deq(x, D64_INF):
            level = D64_NEG_INF if upper else D64_ZERO
            edge = True
    var v = D64_ZERO
    var other = False
    var deep = given and log
    value = D64_ZERO
    if not edge:
        for _ in range(3):  # small-loop(the tail asked for; for its logarithm the other one above a half, or the far logarithm)
            v = _d_gamma_pq(a, x, upper != other, deep, given, s)
            if deep or not log or other:
                break
            if dgt(v, D64_HALF):
                other = True
                continue
            value = v
            if dgt(v, _TINY):
                break
            deep = True
    comptime if FRONT:
        front = _d_gamma_log_front(a, x)
    if edge:
        return level
    if not log or deep:
        return v
    if other:
        return sd_log1p(dneg(v))
    return dlog(v)


@always_inline
def _d_gamma_inv_start(a: D64, p: D64, q: D64) -> D64:
    """`_d_gamma_inv`'s starting value (NR 3rd ed. `invgammp`): Wilson and Hilferty's for a > 1, the small-a one otherwise."""
    var x: D64
    if dgt(a, D64_ONE):
        var pp = p if dlt(p, D64_HALF) else q
        var t = dsqrt(dmul(_NEG_TWO, dlog(pp)))
        x = dsub(ddiv(dadd(UInt64(0x400275D249E44FA0), dmul(t, UInt64(0x3FD151AC9AFE1DA8))),
                      dadd(D64_ONE, dmul(t, dadd(UInt64(0x3FEFC0D6F544BB1B), dmul(t, UInt64(0x3FA6F156191148FE)))))),
                 t)
        if dlt(p, D64_HALF):
            x = dneg(x)
        var w = dsub(dsub(D64_ONE, ddiv(D64_ONE, dmul(dfrom_int(9), a))), ddiv(x, dmul(_THREE, dsqrt(a))))
        var cube = dmul(a, dmul(w, dmul(w, w)))
        var floor = _q(1, 1000)
        x = cube if dgt(cube, floor) else floor
    else:
        var t = dsub(D64_ONE, dmul(a, dadd(_q(253, 1000), dmul(a, _q(12, 100)))))
        if dlt(p, t):
            x = dexp(dmul(ddiv(D64_ONE, a), dlog(ddiv(p, t))))
        else:
            x = dsub(D64_ONE, dlog(ddiv(q, dsub(D64_ONE, t))))
    return x


def _d_gamma_inv(a: D64, p: D64, q: D64, upper: Bool) -> D64:
    """x with P(a, x) = p (upper False) or Q(a, x) = q (upper True), a > 0 finite, 0 < p, q < 1, p + q = 1 with the
    target the smaller of the two, given exactly (the other only steers the start). NR 3rd ed. `invgammp`:
    Wilson-Hilferty's start for a > 1, the small-a start otherwise, then Halley steps on f(x) = P(a, x) - p = q - Q(a, x),
    f' the density; a far tail by `_d_gamma_inv_far`.
    ONE SITE OF THE GAMMA LAW IN AN APPLE KERNEL (lane w961, the note at the imports; as `_d_beta_inv_side`): the far target's
    Newton steps read the tail's logarithm and the prefix, the Halley steps the tail and the prefix, at three sites of the
    incomplete gamma function and three of its prefix; the inverse alone was 600,000 instructions (argus' two quantile
    kernels 735,000). There the steps of the two are the steps of ONE loop whose reads are `_d_gamma_level_front`'s. The
    start (`_d_gamma_inv_start`, `_d_gamma_far_start`) and the steps (`_d_gamma_far_step`, `_d_gamma_halley`) are one text
    for every column; what stands twice is the loop that takes them, and this is why: off Apple the two loops are entered
    by one test of the target, and merged they would test `far` a step."""
    comptime if is_apple_gpu():
        return _d_gamma_inv_form[True](a, p, q, upper)
    else:
        return _d_gamma_inv_form[False](a, p, q, upper)


@always_inline
def _d_gamma_inv_form[ONE_SITE: Bool](a: D64, p: D64, q: D64, upper: Bool) -> D64:
    """`_d_gamma_inv`'s body: with ONE_SITE as an Apple kernel holds it (one loop, one site of the gamma law), else as every other
    column does. The two are the same words: checks/native_tests/one_site_forms.mojo runs both on the host and compares them."""
    var x = _d_gamma_inv_start(a, p, q)
    var a1 = dsub(a, D64_ONE)
    comptime if ONE_SITE:
        var target = q if upper else p
        var far = dlt(target, _FAR_TAIL)
        var goal = D64_ZERO
        if far:
            goal = dlog(target)
            var start = x
            if _d_gamma_far_start(a, start, target, goal, upper, x):
                return x
        var bound = _FAR_STEPS if far else _HALLEY
        var j = 0
        while j < bound:  # small-loop(the steps of one scalar: Newton's on the logarithm, or Halley's)
            if not far:
                if not dgt(x, D64_ZERO):
                    return D64_ZERO
                if deq(x, D64_INF):
                    return x
            var front = D64_ZERO
            var value = D64_ZERO
            var level = _d_gamma_level_front[True](a, x, upper, far, front, value)
            if far:
                if _d_gamma_far_step(goal, target, level, value, front, upper, x):
                    break
            elif _d_gamma_halley(a1, p, q, level, front, upper, j, x):
                break
            j += 1
        return x
    else:
        if dlt(q if upper else p, _FAR_TAIL):
            return _d_gamma_inv_far(a, x, q if upper else p, upper)
        for j in range(_HALLEY):  # small-loop(Halley steps of one scalar)
            if not dgt(x, D64_ZERO):
                return D64_ZERO
            if deq(x, D64_INF):
                return x
            var tail = d_upper_gamma_q(a, x) if upper else d_lower_gamma_p(a, x)
            var front = _d_gamma_log_front(a, x)
            if _d_gamma_halley(a1, p, q, tail, front, upper, j, x):
                break
        return x


def d_gammaincinv(a: D64, y: D64) -> D64:
    """scipy.special.gammaincinv(a, y): x with P(a, x) = y; 0 at y = 0, +inf at y = 1; NaN for NaN, a <= 0, an
    infinite a or y outside [0, 1]. Above 1/2 it is solved on Q(a, x) = 1 - y, which is exact there: P's last place is 1e-7 of a
    Q of 1e-9 (lane w867)."""
    if disnan(a) or disnan(y) or not dgt(a, D64_ZERO) or deq(a, D64_INF) or dlt(y, D64_ZERO) or dgt(y, D64_ONE):
        return D64_NAN
    if deq(y, D64_ZERO):
        return D64_ZERO
    if deq(y, D64_ONE):
        return D64_INF
    return _d_gamma_inv(a, y, dsub(D64_ONE, y), dgt(y, D64_HALF))


def d_gammainccinv(a: D64, y: D64) -> D64:
    """scipy.special.gammainccinv(a, y): x with Q(a, x) = y; +inf at y = 0, 0 at y = 1; NaN as gammaincinv."""
    if disnan(a) or disnan(y) or not dgt(a, D64_ZERO) or deq(a, D64_INF) or dlt(y, D64_ZERO) or dgt(y, D64_ONE):
        return D64_NAN
    if deq(y, D64_ZERO):
        return D64_INF
    if deq(y, D64_ONE):
        return D64_ZERO
    return _d_gamma_inv(a, dsub(D64_ONE, y), y, not dgt(y, D64_HALF))  # (`d_gammaincinv`'s rule)


@always_inline
def d_gamma_inv_of(a: D64, y: D64, upper: Bool) -> D64:
    """`d_gammainccinv` (`upper`) or `d_gammaincinv`, the side known at run time: the call of that side, or in an Apple kernel the
    two as one site of `_d_gamma_inv` (the note at the imports)."""
    comptime if is_apple_gpu():
        if disnan(a) or disnan(y) or not dgt(a, D64_ZERO) or deq(a, D64_INF) or dlt(y, D64_ZERO) or dgt(y, D64_ONE):
            return D64_NAN
        if deq(y, D64_ZERO):
            return D64_INF if upper else D64_ZERO
        if deq(y, D64_ONE):
            return D64_ZERO if upper else D64_INF
        var rest = dsub(D64_ONE, y)
        return _d_gamma_inv(a, rest if upper else y, y if upper else rest, dgt(y, D64_HALF) != upper)
    else:
        return d_gammainccinv(a, y) if upper else d_gammaincinv(a, y)


# ================================================================ the incomplete beta function


#: the beta fraction's first term bound: it is at least `_d_beta_fraction_terms` for every max(a, b) up to about 3700, so
#: the bound that follows the shapes (a square root) is formed only by a fraction still running past it
comptime _CF_FIRST = 4096

#: WHERE THE INCOMPLETE BETA'S lambda = a y - b x COMES FROM (`_d_beta_pick_any`'s LAM, a compile-time word). lambda is
#: (a + b) (x0 - x), the distance of x below the mean x0 = a / (a + b) in the shapes' units; the prefix around the mode and
#: the continued fraction read it, and far from 0 it is a difference of two products next to each other.
#:   D_LAM_NONE   from x and y themselves with whole products (`_d_beta_lam`): right for a caller whose x and y are the data;
#:   D_LAM_GIVEN  the caller's own word: the F law, whose a y - b x is dfn dfd (1 - x) / (2 (dfn x + dfd)) with no difference
#:                but 1 - x (from its rounded w / (w + dfd) and dfd / (w + dfd) it lost sigma / 18 rounding errors, sigma^2 =
#:                a b / (a + b): 1e-11 of a far logarithm at two degrees of freedom of 2e12);
#:   D_LAM_ADD    `_d_beta_lam` plus the caller's word: the beta law and scipy.special.betainc, whose x is the datum and whose
#:                y = 1 - x is rounded below x = 1/2: the word is a ((1 - y) - x), what a y lacks (exact; 0 from 1/2 on).
comptime D_LAM_NONE = 0
comptime D_LAM_GIVEN = 1
comptime D_LAM_ADD = 2


@always_inline
def _d_beta_lam(a: D64, b: D64, x: D64, y: D64) -> D64:
    """lambda = a y - b x with its two products whole (lane w869's statements of `d_beta_log_front`, which reads them here
    now: out of x - x0, x0 rounded, a (x - x0) / x0 was off by a's last places, 5e-12 of I at a = 5e4)."""
    var ay_low = D64_ZERO
    var ay = pair_product(a, y, ay_low)
    var bx_low = D64_ZERO
    var bx = pair_product(b, x, bx_low)
    return dadd(dsub(ay, bx), dsub(ay_low, bx_low))


@always_inline
def _d_beta_fraction_terms(a: D64, b: D64) -> Int:
    """The term bound of `_d_beta_fraction` past `_CF_FIRST`: 200 + 64 ceil(sqrt(max(a, b))). The fraction converges in
    O(sqrt(max(a, b))) terms and stops at convergence; the bound follows the shapes so that no shape, however
    large, is cut short (every max(a, b) up to 1e16; past that 0, and the fraction answers NaN)."""
    var root = dsqrt(dmax(a, b))
    if dgt(root, dfrom_int(100000000)):
        return 0
    return 200 + 64 * dceil_int(root)


def _d_beta_fraction(a: D64, b: D64, x: D64, y: D64, lam: D64) -> D64:
    """I_x(a, b) B(a, b) / (x^a y^b) for x below the mean, y = 1 - x, lam = a y - b x: DiDonato and Morris' continued fraction
    (ACM TOMS 18 (1992) 360-373, Algorithm 708 `bfrac`; the even part of DLMF 8.17.22),
        1 / (beta_0 + alpha_1 / (beta_1 + alpha_2 / (beta_2 + ..))),
        alpha_n = (a + n - 1) (a + b + n - 1) n (b - n) x^2 / (a + 2n - 1)^2,
        beta_n = n + n (b - n) x / (a + 2n - 1) + (a + n) (lam + 1 + n (1 + y)) / (a + 2n + 1),
    by the forward recurrence of its numerators and denominators, both scaled by the denominator after every step (TOMS
    708's), stopped where two convergents in a row are within one rounding of each other; NaN when it has not converged
    within the bound (no result, as SciPy answers when its series does not converge).
    WHY THIS FRACTION (lane w961; it replaces NR 6.4's `betacf`, the same fraction a term at a time): there every second
    partial denominator is 1 less a number next to 1 once a shape is large, (lam + 1 + ..) / a formed as 1 - (a + b) x /
    (a + 1), and an a-th of the rounding of 1 was lost at every level: eps a / lam of the fraction, 1e-4 of it at a = 5e14
    (stats.t.logsf(40, 1e15): 1e-7 of the logarithm), some thirty rounding errors at a = b = 1000 a standard deviation
    from the mean. Here that
    difference is lam + 1 itself, handed over whole, and every other term is a sum of terms of one sign or a small
    correction of one: the fraction holds a few rounding errors at every shape, on both sides of the tail at 1e-300
    (the value and its far logarithm read this one function).
    EVERY STEP STARTS SCALED (audit w961a): the denominator before a step is 1 and the numerator the convergent itself, the first
    step's too. Scaled only behind the step, beta_1 beta_0 = lambda^2 left the float64 range at shapes past 1e154, and the
    far logarithm there was -inf for a finite number; and a product by that 1 was formed a term.
    c = 1 + lam is above 2 (a + 1) / (a + b + 2) on this side of the mean and may round to 0 where b is past 1e16: one
    rounding of the 1 stands for it then, and beta_1 on carry the fraction.
    The quotients (a + n - 1) / (a + 2n - 1) are formed as written, not through 1 / a as TOMS 708 scales them, so a shape
    below 1e-154 does not square 1 / a out of the float64 range."""
    var c = dadd(D64_ONE, lam)
    var yp1 = dadd(y, D64_ONE)
    var up = a                      # a + n - 1 of the step to come
    var s = dadd(a, D64_ONE)        # a + 2n - 1 of the step to come
    if deq(c, D64_ZERO):
        c = _ULP1
    var an = D64_ZERO               # the numerator and the denominator of the convergent before r, over r's denominator
    var bn = ddiv(D64_ONE, dmul(ddiv(a, s), c))  # 1 / beta_0
    var r = bn                      # the convergent, its denominator 1
    var bound = _CF_FIRST
    var n = 1
    while n <= bound:  # small-loop(continued-fraction terms of one scalar)
        var nf = dfrom_int(n)
        var w = dmul(dmul(nf, dsub(b, nf)), x)
        var alpha = dmul(dmul(ddiv(up, s), ddiv(dadd(up, b), s)), dmul(w, x))
        up = dadd(up, D64_ONE)
        var beta = dadd(dadd(nf, ddiv(w, s)), dmul(ddiv(up, dadd(s, D64_TWO)), dadd(c, dmul(nf, yp1))))
        s = dadd(s, D64_TWO)
        var top = dadd(dmul(alpha, an), dmul(beta, r))
        var low = dadd(dmul(alpha, bn), beta)
        var r0 = r
        r = ddiv(top, low)
        if dle(dabs(dsub(r, r0)), dmul(_ULP1, r)):
            return r
        an = ddiv(r0, low)
        bn = ddiv(D64_ONE, low)
        if n == _CF_FIRST:
            bound = max(_CF_FIRST, _d_beta_fraction_terms(a, b))
        n += 1
    return D64_NAN


@always_inline
def _d_log_of_part(x: D64, y: D64) -> D64:
    """log x, x + y = 1: as log1p(-y) where x is the larger."""
    return sd_log1p_core(dneg(y)) if dgt(x, D64_HALF) else dlog(x)


def d_beta_log_front(a: D64, b: D64, x: D64, y: D64) -> D64:
    """log(x^a y^b / B(a, b)) for a, b > 0 finite, 0 < x, y < 1, x + y = 1 (log x taken as log1p(-y) when x is the
    larger, so a value near 1 keeps its digits). For a, b >= 10, around the mode x0 = a / (a + b):
    a log1pmx(s) + b log1pmx(r) + log(ab / (a + b)) / 2 - log(2 pi) / 2 + delta(a + b) - delta(a) -
    delta(b), s = (x - x0) / x0, r = (y - y0) / y0 (a log(x / x0) + b log(y / y0) when either is 1/2 or more);
    one large shape: log Gamma(a + b) - log Gamma(big) by `d_log_gamma_ratio`; else the three Lanczos values.
    (Lanes w867 and w869 repaired the same loss, the rounding of x0 and of a y next to 1 taken a or b times over: 1e-3 of
    the logarithm at b = 1e15, 5e-12 of I at a = 5e4. One body is kept, w869's: s and r from lambda = a y - b x with whole
    products, which holds w867's one distance read from the smaller of x and y and is exact at the mode too.)"""
    return d_beta_log_front_arm(a, b, x, y)


def d_beta_log_front_lam(a: D64, b: D64, x: D64, y: D64, lam: D64) -> D64:
    """`d_beta_log_front` with lambda = a y - b x given (`D_LAM_GIVEN`): the incomplete beta's last route, which has formed it
    for its continued fraction, and the F law's density."""
    return _d_beta_front_of[D_LAM_GIVEN](a, b, x, y, lam)


def d_beta_log_front_add(a: D64, b: D64, x: D64, y: D64, lacks: D64) -> D64:
    """`d_beta_log_front` with what a y lacks given (`D_LAM_ADD`: the beta law's density, x the datum)."""
    return _d_beta_front_of[D_LAM_ADD](a, b, x, y, lacks)


@always_inline
def d_beta_log_front_arm(a: D64, b: D64, x: D64, y: D64) -> D64:
    """`d_beta_log_front`'s statements, inlined: for an Apple kernel that reads several prefixes as turns of a short loop
    (core/discrete_d64.mojo), which keeps one site only where its body is the inlined function (AGENTS.md part 6)."""
    return _d_beta_front_of[D_LAM_NONE](a, b, x, y, D64_ZERO)


@always_inline
def _d_beta_front_of[LAM: Int](a: D64, b: D64, x: D64, y: D64, lam_in: D64) -> D64:
    """`d_beta_log_front`'s statements, lambda from where LAM says (the note at `D_LAM_NONE`; `lam_in` is not read for
    D_LAM_NONE). Only two shapes of 10 or more read lambda, and D_LAM_NONE and D_LAM_ADD form it there."""
    var one = D64_ZERO
    var two = D64_ZERO
    var less = D64_ZERO
    return _d_beta_front_parts[LAM](a, b, x, y, lam_in, one, two, less)


@always_inline
def _d_beta_front_parts[LAM: Int](a: D64, b: D64, x: D64, y: D64, lam_in: D64, mut one: D64, mut two: D64, mut less: D64) -> D64:
    """`_d_beta_front_of`'s statements (lane w982: they stood there, the same operations in the same order), and its terms that do
    not grow with the level, which a far tail's reader joins in two words to the ones that do (`_d_beta_front_lacks`): the prefix
    is those plus `one` and `two`, less `less`, where those are
      a log(x / x0) + b log(y / y0) around the mode, for two shapes of 10 or more;
      the powers a log x + b log y, and for one such shape with the small one times log(a + b), log Gamma(a + b) - log Gamma(big)'s
      own leading term.
    For every other reader the three words are not read."""
    var big_a = dge(a, _STIRLING_FROM)
    var big_b = dge(b, _STIRLING_FROM)
    if big_a and big_b:
        var ab = dadd(a, b)
        # (lane w870: the logarithms of x and y and the quotients a / ab, b / ab are formed only where they are read)
        # lambda = (a + b) (y - y0) = a y - b x, its products whole (`_d_beta_lam`); s = -lambda / a and r = lambda / b, so
        # a s + b r is 0 and is not formed
        var lam = lam_in
        comptime if LAM == D_LAM_NONE:
            lam = _d_beta_lam(a, b, x, y)
        elif LAM == D_LAM_ADD:
            lam = dadd(_d_beta_lam(a, b, x, y), lam_in)
        var s = dneg(ddiv(lam, a))
        var r = ddiv(lam, b)
        var near_x = dlt(dabs(s), D64_HALF)
        var near_y = dlt(dabs(r), D64_HALF)
        var main: D64
        # (lane w953a: each shape's term is `_d_beta_mode_term`, in an Apple kernel at one site)
        comptime if is_apple_gpu():
            main = _d_beta_two_terms(a, b, x, y, s, r, ab, near_x and near_y, near_x, near_y)
        else:
            if near_x and near_y:
                main = dadd(_d_beta_mode_term(a, x, y, s, ab, True, near_x), _d_beta_mode_term(b, y, x, r, ab, True, near_y))
            else:
                main = dadd(_d_beta_mode_term(a, x, y, s, ab, False, near_x), _d_beta_mode_term(b, y, x, r, ab, False, near_y))
        one = dmul(D64_HALF, dsub(dlog(ddiv(dmul(a, b), ab)), _LOG_2PI))
        two = dsub(_d_stirling_tail(ab), dadd(_d_stirling_tail(a), _d_stirling_tail(b)))
        return dadd(dadd(main, one), two)
    var powers = _d_beta_powers(a, b, x, y)
    comptime if is_apple_gpu():
        # (audit w953c: the log-gammas of both returns below, `_d_beta_front_one_big_parts`' one and the last line's three, are turns at
        # one site: the same values and the same sums of them. Lane w1002: `dlgamma` itself, which `sd_gammaln` is above 0, on
        # every column: its reflection below 0, a sine and a logarithm, was compiled for shapes that are never there)
        var one_big = big_a or big_b
        var turned = big_b  # (not both: b the large shape)
        var g = Array[UInt64, 3](fill=a if turned else b)
        g[1] = dadd(a, b)
        g[2] = a
        for i in range(3):  # small-loop(at most three log-gammas)
            if one_big and i > 0:
                break
            g[i] = dlgamma(g[i])
        if one_big:
            less = g[0]
            return dsub(dadd(powers, _d_log_gamma_ratio_far_parts(b if turned else a, a if turned else b, one, two)), less)
        one = dsub(dsub(g[1], g[2]), g[0])
        return dadd(one, powers)
    else:
        if big_a:
            return _d_beta_front_one_big_parts(powers, a, b, one, two, less)
        if big_b:
            return _d_beta_front_one_big_parts(powers, b, a, one, two, less)
        one = dsub(dsub(dlgamma(dadd(a, b)), dlgamma(a)), dlgamma(b))
        return dadd(one, powers)


@always_inline
def _d_beta_mode_term(shape: D64, x: D64, y: D64, off: D64, ab: D64, series: Bool, near: Bool) -> D64:
    """One shape's term of `d_beta_log_front` around the mode, x its own argument and `off` that one's distance from the mode over
    the mode: shape log1pmx(off) for `series` (both arguments near the mode), else shape log(x / (shape / ab)), as log1p(off) for
    `near`."""
    if series:
        return dmul(shape, _d_log1pmx(off))
    return dmul(shape, sd_log1p_core(off) if near else dsub(_d_log_of_part(x, y), dlog(ddiv(shape, ab))))


@always_inline
def _d_beta_two_terms(a: D64, b: D64, x: D64, y: D64, s: D64, r: D64, ab: D64, series: Bool, near_x: Bool,
                      near_y: Bool) -> D64:
    """The first shape's `_d_beta_mode_term` plus the second's, at one site (an Apple kernel: the note at the imports)."""
    var one = D64_ZERO
    var two = D64_ZERO
    for leg in range(2):  # small-loop(two values)
        var lead = leg == 0
        var v = _d_beta_mode_term(a if lead else b, x if lead else y, y if lead else x, s if lead else r, ab, series,
                                  near_x if lead else near_y)
        if lead:
            one = v
        else:
            two = v
    return dadd(one, two)


@always_inline
def _d_beta_powers(a: D64, b: D64, x: D64, y: D64) -> D64:
    """a log x + b log y, x + y = 1 (each logarithm as `_d_log_of_part` takes it)."""
    return dadd(dmul(a, _d_log_of_part(x, y)), dmul(b, _d_log_of_part(y, x)))


@always_inline
def _d_beta_front_one_big_parts(powers: D64, big: D64, small: D64, mut one: D64, mut two: D64, mut less: D64) -> D64:
    """`d_beta_log_front` where one shape, `big`, is at least 10 and the other below it, off Apple: the powers plus
    log Gamma(big + small) - log Gamma(big), which at big >= 10 is `d_log_gamma_ratio`'s Stirling form (its first return,
    taken here directly: the same statement without the compare that leads to it), less log Gamma(small); with
    `_d_beta_front_parts`' three words."""
    var ratio = _d_log_gamma_ratio_far_parts(big, small, one, two)
    less = dlgamma(small)
    return dsub(dadd(powers, ratio), less)


@always_inline
def _d_beta_lam_lacks[LAM: Int](a: D64, b: D64, x: D64, y: D64, lam: D64, lam_in: D64) -> D64:
    """What the word `lam` lacks of lambda = a y - b x (plus, for D_LAM_ADD, `lam_in`, what a y lacks; `lam` is `_d_beta_lam`'s word
    then, with that added). A far prefix at two large shapes is e^(-lambda^2 / 2 sigma^2 ..), so one rounding of lambda is twice
    2^-53 of the level's logarithm. 0 for D_LAM_GIVEN: that word is the law's, formed from its own argument by rounded operations
    which move it as a last place or two of that argument do (the note at the imports)."""
    comptime if LAM == D_LAM_GIVEN:
        return D64_ZERO
    else:
        var ay_low = D64_ZERO
        var ay = pair_product(a, y, ay_low)
        var bx_low = D64_ZERO
        var bx = pair_product(b, x, bx_low)
        var low = D64_ZERO
        var word = pair_sum(ay, dneg(bx), low)
        low = dadd(low, dsub(ay_low, bx_low))
        comptime if LAM == D_LAM_ADD:
            low = dadd(low, lam_in)
        return dadd(dsub(word, lam), low)


@always_inline
def _d_beta_front_lacks[LAM: Int](a: D64, b: D64, x: D64, y: D64, lam: D64, lam_in: D64, front: D64, rest: D64) -> D64:
    """What `_d_beta_front_parts`' word `front` lacks of the prefix's logarithm (lane w982, the note at the imports; core/d64_pairs.mojo):
    the terms that grow with the level in two words, and `rest`, the sum of its other ones, joined to them (`_d_far_join`). Each
    shape's part is the shape times a two-word logarithm, of
      x (or y) itself, the larger of the two as 1 less the other in two words (`_d_log_of_part`'s rule), for the powers; at one
      shape of 10 or more the small one's times a + b (audit w982a: b log(a + b) of the log-gammas' ratio is 340 at a shape of
      1e15 and b = 9.9, against a power that cancels it, and one word of the two held 1e-13 of the tail);
      for two shapes of 10 or more, of x / x0 (y / y0): 1 + off, off = -lambda / a (lambda / b) with what it lacks, where |off| <
      3/10, less off where both are (the two offs' parts cancel by hand), else x (a + b) / a formed in two words;
    and the two parts are summed exactly. `lam`: lambda = a y - b x, read only for two shapes of 10 or more (the caller's own word
    for D_LAM_GIVEN, else `_d_beta_lam`'s, with `lam_in` for D_LAM_ADD, given back what it lacks: `_d_beta_lam_lacks`).
    THE ERROR: each shape times its two-word logarithm's, 4e-18 at most and 1e-15 |off|^3 / 12 beside the mode, where the two parts
    cancel: below shapes of 10, 8e-17 of the tail; at every larger one an eighth of what one last place of x moves it by
    (`_d_gamma_front_lacks`' account: the tail moves by the shape times off, both ways).
    Read for a far tail only: 2 logarithms in two words, some 8 quotients and 110 sums and products, beside a continued
    fraction of tens to thousands of terms. The two shapes are turns of one loop, so an Apple kernel holds the logarithm once."""
    var big_a = dge(a, _STIRLING_FROM)
    var big_b = dge(b, _STIRLING_FROM)
    var big = big_a and big_b
    var lam_low = D64_ZERO
    if big:
        lam_low = _d_beta_lam_lacks[LAM](a, b, x, y, lam, lam_in)
    # (both offs below 3/10: log(1 + off) - off of each, for a times the one off plus b times the other is lambda less lambda)
    var mode = big and dlt(dabs(lam), dmul(_THREE_TENTHS, dmin(a, b)))
    var ab_low = D64_ZERO
    var ab = pair_sum(a, b, ab_low)
    var total = D64_ZERO
    var total_low = D64_ZERO
    for leg in range(2):  # small-loop(the two shapes' parts)
        var first = leg == 0
        var shape = a if first else b
        var part = x if first else y
        var other = y if first else x
        var k = 0
        var off = D64_ZERO
        var off_low = D64_ZERO
        var beside = False
        if big:
            var num = dneg(lam) if first else lam
            off = ddiv(num, shape)
            beside = mode or dlt(dabs(off), _THREE_TENTHS)
            off_low = ddiv(dadd(dfma(dneg(off), shape, num), dneg(lam_low) if first else lam_low), shape)
        # the small one of two shapes on either side of 10 (its argument times a + b), or either of two large ones (over the mode)
        var scaled = big or ((big_b if first else big_a) and dlt(shape, _STIRLING_FROM))
        if not beside and not scaled and dgt(part, D64_HALF) and dlt(other, _THREE_TENTHS):
            off = dneg(other)  # log(1 - other) from the other itself: a large shape's x is next to 1, or 1 to rounding
            beside = True
        if not beside:
            var arg = part
            var arg_low = D64_ZERO
            if dgt(part, D64_HALF):
                arg = pair_sum_ordered(D64_ONE, dneg(other), arg_low)  # (the other is below 1/2: 1's exponent is not below its)
            if scaled:
                var by = shape if big else D64_ONE
                var up_low = D64_ZERO
                var up = pair_product(arg, ab, up_low)
                up_low = dadd(up_low, dadd(dmul(arg, ab_low), dmul(arg_low, ab)))
                arg = ddiv(up, by)
                arg_low = ddiv(dadd(dfma(dneg(arg), by, up), up_low), by)
            var m = D64_ONE
            k = pair_log_split(arg, m)
            off = dsub(m, D64_ONE)
            off_low = ddiv(dmul(arg_low, m), arg)
        var log_low = D64_ZERO
        var log_top = pair_log_core(k, off, off_low, mode, log_low)
        var term_low = D64_ZERO
        var term = pair_product(shape, log_top, term_low)
        term_low = dadd(term_low, dmul(shape, log_low))
        if first:
            total = term
            total_low = term_low
        else:
            var sum_low = D64_ZERO
            total = pair_sum(total, term, sum_low)
            total_low = dadd(dadd(total_low, term_low), sum_low)
    return _d_far_join(total, total_low, rest, front)


# ---------------------------------------------------------------- the large-shape routes (lane w612a, 2026-12-22)
# Near its mean the continued fraction above takes O(sqrt(max(a, b))) terms, each with its rounding, and a factor that
# moves by less than 2^-52 per term is taken for convergence: at a = 5e11, b = 1/2 (stdtr at 1e12 degrees of freedom)
# it answered 0.974999312 for 0.97499999999986 and at a = b = 5e7, x = 1/2 (fdtr(1e8, 1e8, 1)) 0.49999999999854 for
# 1/2 (the C replay of job cpc1-0002). The routes below are the standard large-parameter forms of DiDonato and Morris,
# ACM TOMS 708 (1992), which SciPy's betainc (Boost's ibeta) also takes there:
#   both shapes >= 100 within 3 % of min(a, b) of the mean, in lambda = (a + b) y - b: `basym`, the uniform asymptotic
#     (Temme) expansion, TOMS 708 eq. (5.x) (its bratio's band: a0, b0 > 100 and lambda <= 0.03 min);
#   one shape >= 15 and the other below 40, on the large shape's end of [0, 1] (x > 0.7 for a large): `bgrat`, the
#     expansion in the large shape with the incomplete gamma Q(b, u) as its leading term, TOMS 708 section 9 (Boost's
#     `beta_small_b_large_a_series`), the small shape first brought into (0, 1] by the exact recurrence
#     I_x(a, c + 1) = I_x(a, c) + x^a y^c / (c B(a, c)) (Boost's `ibeta_a_step`); where the wanted value is the
#     complement and it is the small side, the power series of I_y(b, a) for b <= 1 (TOMS 708 `bpser`);
#   elsewhere the continued fraction (its O(sqrt) region is then never near the mean of a large shape).
# Each route answers NaN where its prefix would underflow (exp(-f) or u^b e^-u / Gamma(b) below e^-700, far in the
# tail), and a value of any of them below e^-32 is not taken (lane w982 and its audit: their exponentials are of one-word
# logarithms); the fraction answers instead. All on words: the same bits on every column.
# HOW MANY TERMS THE FRACTION TAKES THERE (audit w982a), a launch's length on every device; each step gains a factor (sqrt(B^2 + 4 A) + B) /
# |sqrt(B^2 + 4 A) - B|, A and B its partial numerator and denominator, and the stop asks for 2^-53:
#   beside the mean of two shapes of 100 or more (`basym`'s far values): A_n is at most n s^2, s^2 = a b / (a + b), and B_n at least
#     lambda = z s, so a step gains what the normal tail's fraction gains at z >= 7.6 (the note at the imports): 17 terms at every shape.
#   a large shape a and a small one b < 40 at x next to 1 (`bgrat`'s): with u = a y the fraction is Q(b, u)'s but for terms of n / a,
#     A_n = n (b - n), B_n = u - b + 2 n + 1, and B^2 + 4 A is about (u - b)^2 + 4 n u: whatever a is, 1e8, 1e15 or more. A value below e^-32
#     has u >= 26 at b >= 1/10 and u >= 108 at b = 40, where a step gains e^3.3 or more through the tenth: some ten terms. Where b itself
#     is tiny the value is below e^-32 at any u; the fraction is asked for x below its mean only, u >= 1, there a step gains
#     e^(2 sqrt(u / n)), N of them e^(4 sqrt(u N)), so N is (37 / 4)^2 = 86 and a few; past the mean `_d_beta_rest_series` answers.
#   the power series' (y^b with b y small): x is far below its mean and A_n / B_n^2 is of the order x: a few terms.

comptime _FIFTEEN = UInt64(0x402E000000000000)
comptime _FORTY = UInt64(0x4044000000000000)
comptime _HUNDRED = UInt64(0x4059000000000000)
comptime _NEG_SEVEN_HUNDRED = UInt64(0xC085E00000000000)  # -700
comptime _SEVEN_HUNDRED = UInt64(0x4085E00000000000)      # 700
#: the terms of `bgrat` (TOMS 708: 30) and the even steps of `basym` (TOMS 708 num_IT = 20, arrays of 21)
comptime _BGRAT_TERMS = 30
comptime _BASYM_IT = 20


# ONE COPY OF WHAT THE LARGE-AND-SMALL ROUTES SHARE (lane w1002, 2026-12-28). `bgrat`, the exact steps behind it and the power series of
# the complement read the same few words of the shapes: log Gamma(a + b) - log Gamma(a) of the large one by Stirling's form,
# log Gamma of the small one, log x and log y. Each route formed its own (a prefix for the steps, a second one inside Q(b, u),
# which the leading term J_0 divided out again), on every column; in an Apple kernel, where every call is inlined, they were
# some 145,000 of the 600,000 instructions of the incomplete beta. They are formed once now, in `_d_beta_large_routes`, and only
# behind the returns that do without them, so no route forms a word it did not read. BITS CHANGE on every column together, for
# bgrat's own values alone: J_0 is the fraction itself where Q was that fraction times a prefix (two roundings fewer). The
# steps and the series are the same words.


@always_inline
def _d_bgrat_lead(b: D64, z: D64, log_z: D64, lg: D64, log_r: D64) -> D64:
    """`bgrat`'s J_0 = Q(b, z) / (z^b e^-z / Gamma(b)), 0 < b <= 1, z > 0, from log z, lg = log Gamma(b) and `log_r`, the divisor's
    logarithm: from z = b + 1 on Q's continued fraction, which is that quotient; below it Q by its own series at a small z and b
    (`_d_gamma_q_is_small`'s rule) or as 1 - P, over the divisor. (`d_upper_gamma_q`'s routes at a shape up to 1.)"""
    if not dlt(z, dadd(b, D64_ONE)):
        return _d_gamma_fraction(b, z, dsub(z, b), False)
    var front = dexp(log_r)
    var q: D64
    if _d_gamma_q_is_small(b, z, log_z):
        # (log Gamma(1 + b): log Gamma(b) + log b above b = 1/2, where neither is small beside the sum's own rounding)
        q = _d_gamma_q_series_at(b, z, log_z, sd_lgamma1p(b) if dle(b, D64_HALF) else dadd(lg, dlog(b)))
    else:
        var p = dmul(_d_gamma_p_sum(b, z), front)
        q = dsub(D64_ONE, p) if dlt(p, D64_ONE) else D64_ZERO
    return ddiv(q, front)


def _d_bgrat(a: D64, b: D64, y: D64) -> D64:
    """I_x(a, b) for a >= 15, 0 < b <= 1, y = 1 - x < 0.3, by `bgrat` alone (`_d_beta_large_routes`): Student's tail, b = 1/2."""
    return _d_beta_large_routes(a, b, y, True, False)


@always_inline
def _d_bgrat_sum(a: D64, b: D64, lnx: D64, nu: D64, z: D64, log_z: D64, lg: D64, log_r: D64, ratio: D64) -> D64:
    """I_x(a, b) for a >= 15, 0 < b <= 1, y = 1 - x < 0.3: TOMS 708 `bgrat` (DiDonato and Morris section 9).
    nu = a + (b - 1) / 2, u = -nu log x, M = u^b e^-u / Gamma(b) * Gamma(a + b) / (Gamma(a) nu^b),
    I = M sum_n p_n J_n, J_0 = Q(b, u) / (u^b e^-u / Gamma(b)),
    J_n = ((b + 2n - 2)(b + 2n - 1) J_(n-1) + (u + b + 2n - 1) (log(x) / 2)^(2n - 2)) / (4 nu^2),
    p_0 = 1, p_n = (b - 1) / (2n + 1)! + (1 / n) sum_(i=1)^(n-1) (i b - n) p_(n-i) / (2i + 1)!.
    The caller's words: lnx = log x, nu, z = u, its logarithm, lg = log Gamma(b), log_r = the logarithm of u^b e^-u / Gamma(b) and
    ratio = log Gamma(a + b) - log Gamma(a). NaN where the sum is not positive."""
    var bm1 = dsub(b, D64_ONE)
    var log_u = dsub(dadd(log_r, ratio), dmul(b, dlog(nu)))
    var j = _d_bgrat_lead(b, z, log_z, lg, log_r)
    var v = ddiv(_QUARTER, dmul(nu, nu))
    var t2 = dmul(dmul(lnx, _QUARTER), lnx)
    var total = j
    var t = D64_ONE
    var cn = D64_ONE
    var n2 = D64_ZERO
    var c = Array[UInt64, _BGRAT_TERMS](fill=D64_ZERO)
    var d = Array[UInt64, _BGRAT_TERMS](fill=D64_ZERO)
    for n in range(1, _BGRAT_TERMS + 1):  # small-loop(the expansion's terms of one scalar: at most 30)
        var bp2n = dadd(b, n2)
        j = dmul(dadd(dmul(dmul(bp2n, dadd(bp2n, D64_ONE)), j), dmul(dadd(dadd(z, bp2n), D64_ONE), t)), v)
        n2 = dadd(n2, D64_TWO)
        t = dmul(t, t2)
        cn = ddiv(cn, dmul(n2, dadd(n2, D64_ONE)))
        var nm1 = n - 1
        c[nm1] = cn
        var s = D64_ZERO
        var coef = dsub(b, dfrom_int(n))
        for i in range(1, n):  # small-loop(the coefficient's convolution: fewer than 30 words)
            s = dadd(s, dmul(dmul(coef, c[i - 1]), d[nm1 - i]))
            coef = dadd(coef, b)
        d[nm1] = dadd(dmul(bm1, cn), ddiv(s, dfrom_int(n)))
        var dj = dmul(d[nm1], j)
        total = dadd(total, dj)
        if dle(dabs(dj), dmul(_EPS, total)):
            break
    if not dgt(total, D64_ZERO):
        return D64_NAN
    return dmul(dexp(log_u), total)


@always_inline
def _d_beta_large_routes(a: D64, b: D64, y: D64, whole: Bool, rest: Bool) -> D64:
    """The routes of a large shape a >= 15 beside a small one 0 < b < 40 at y = 1 - x < 0.3, ONE ARM (the notes above and at the
    imports):
      `rest`  1 - I_x(a, b) = I_y(b, a) by its power series (b <= 1: `whole` too);
      else    I_x(a, b): `_d_bgrat_sum` at bbar = b - n in (0, 1], plus the n exact steps x^a y^c / (c B(a, c)), c = bbar .. b - 1,
              each from the last by the factor y (a + c) / (c + 1) (all positive); `whole` (b <= 1): at b itself, no step.
    NaN where bgrat's prefix underflows (u past about 700) or a sum is not positive."""
    var n = 0
    var bbar = b
    if not whole:
        var fb = dfloor(b)
        n = dto_int(fb)
        bbar = dsub(b, fb)
        if deq(bbar, D64_ZERO):
            n -= 1
            bbar = D64_ONE
    var lg = dlgamma(bbar)
    var lnx = D64_ZERO
    var nu = D64_ZERO
    var z = D64_ZERO
    var log_z = D64_ZERO
    var log_r = D64_ZERO
    if not rest:
        nu = dadd(a, dmul(D64_HALF, dsub(bbar, D64_ONE)))
        lnx = sd_log1p_core(dneg(y))  # log x without the rounding of x = 1 - y
        z = dneg(dmul(nu, lnx))
        log_z = dlog(z)
        log_r = dsub(dsub(dmul(bbar, log_z), z), lg)
        if dlt(log_r, _NEG_SEVEN_HUNDRED):
            return D64_NAN
    # (a >= 15: `d_log_gamma_ratio(a, bbar)` is its Stirling form, taken here directly)
    var ratio = _d_log_gamma_ratio_far(a, bbar)
    if rest:
        return _d_beta_power_series(b, a, y, ratio, lg)
    var base = _d_bgrat_sum(a, bbar, lnx, nu, z, log_z, lg, log_r, ratio)
    if whole or disnan(base):
        return base
    # (the prefix at (a, bbar), `d_beta_log_front`'s one-large-shape statements on the words above: y < 0.3, so log x is lnx there)
    var front = dsub(dadd(dadd(dmul(a, lnx), dmul(bbar, dlog(y))), ratio), lg)
    var term = ddiv(dexp(front), bbar)
    var steps = D64_ZERO
    var cc = bbar
    for _ in range(n):  # small-loop(the recurrence's steps of one scalar: fewer than 40)
        steps = dadd(steps, term)
        term = dmul(term, ddiv(dmul(y, dadd(a, cc)), dadd(cc, D64_ONE)))
        cc = dadd(cc, D64_ONE)
    return dadd(base, steps)


@always_inline
def _d_beta_power_series(a: D64, b: D64, x: D64, ratio: D64, lg: D64) -> D64:
    """I_x(a, b) for 0 < a <= 1, b >= 15 and b x < 1 (TOMS 708 `bpser`, DLMF 8.17.7):
    x^a Gamma(a + b) / (Gamma(a) Gamma(b)) sum_n (1 - b)_n x^n / (n! (a + n)); NaN if the sum is not positive. The caller's
    words: ratio = log Gamma(a + b) - log Gamma(b), lg = log Gamma(a)."""
    var log_pre = dsub(dadd(dmul(a, dlog(x)), ratio), lg)
    var total = ddiv(D64_ONE, a)
    var cf = D64_ONE
    for n in range(1, _TERMS):  # small-loop(series terms of one scalar: b x < 1, so a few dozen)
        var nn = dfrom_int(n)
        cf = dmul(cf, ddiv(dmul(dsub(nn, b), x), nn))
        var term = ddiv(cf, dadd(a, nn))
        total = dadd(total, term)
        if dlt(dabs(term), dmul(_EPS, dabs(total))):
            break
    if not dgt(total, D64_ZERO):
        return D64_NAN
    return dmul(dexp(log_pre), total)


def _d_beta_rest_series(a: D64, b: D64, x: D64) -> D64:
    """1 - I_x(a, b) for 0 < a < 1/4 and 0 < x < (a + 1) / (a + b + 2) (lane w867: I itself is next to 1 at a small a, and 1 - I had
    lost the digits of a: 5e-12 of F(0.001, 4)'s tail at 1000). `_d_beta_power_series`'s sum with its first term apart, as
    `_d_gamma_q_series` has it: with e^L = x^a / (a B(a, b)), -expm1(L) - a e^L sum_{n >= 1} (1 - b)_n x^n / (n! (a + n)). There
    b x < 3/2, or x < 0.6 at a small b: the terms fall from the first ones on."""
    var level = dsub(dadd(dmul(a, dlog(x)), _d_log_gamma_ratio_small(b, a)), sd_lgamma1p(a))
    var total = D64_ZERO
    var cf = D64_ONE
    for n in range(1, 400):  # small-loop(series terms of one scalar: at most some seventy)
        var nn = dfrom_int(n)
        cf = dmul(cf, ddiv(dmul(dsub(nn, b), x), nn))
        var term = ddiv(cf, dadd(a, nn))
        total = dadd(total, term)
        if dle(dabs(term), dmul(_EPS, dabs(total))):
            break
    var rest = dsub(dneg(sd_expm1(level)), dmul(dmul(a, dexp(level)), total))
    return rest if dlt(rest, D64_ONE) else D64_ONE


def _d_beta_large_small(a: D64, b: D64, y: D64, upper: Bool) -> D64:
    """I_x(a, b) (upper False) or its complement (upper True) for a >= 15, b < 40, y = 1 - x < 0.3: `bgrat` with its exact steps;
    the complement above the mean (lambda = (a + b) y - b < 0, where it is the small side) by the power series of
    I_y(b, a) for b <= 1, else NaN (the continued fraction answers)."""
    var lam = dsub(dmul(dadd(a, b), y), b)
    var whole = dle(b, D64_ONE)
    var rest = upper and dlt(lam, D64_ZERO)
    if rest and not whole:
        return D64_NAN
    var v: D64
    comptime if is_apple_gpu():
        v = _d_beta_large_routes(a, b, y, whole, rest)
    else:
        if rest:
            return _d_beta_large_routes(a, b, y, True, True)
        if whole:
            v = _d_beta_large_routes(a, b, y, True, False)
        else:
            v = _d_beta_large_routes(a, b, y, False, False)
    if rest or disnan(v):
        return v
    return dsub(D64_ONE, v) if upper else v


def _d_basym(a: D64, b: D64, lam: D64) -> D64:
    """I_x(a, b) for a, b >= 100 and 0 <= lam = (a + b) y - b <= 0.03 min(a, b): TOMS 708 `basym`, Temme's uniform
    asymptotic expansion, f = a rlog1(-lam / a) + b rlog1(lam / b) (rlog1(t) = t - log(1 + t)),
    I = (2 / sqrt pi) e^-f e^-bcorr(a, b) sum, bcorr = delta(a) + delta(b) - delta(a + b) (the Stirling tails), the sum
    over the even and odd terms d_n w0^n J_n with J_0 = sqrt(pi) / 4 exp(f) erfc(sqrt f), J_1 = 2^-3/2 and TOMS 708's
    recurrences for a0, b0, c, d, stopped when a pair of terms falls below 1e-16 of the sum. NaN for f above 700 (the
    value is then below e^-700)."""
    var f = dneg(dadd(dmul(a, _d_log1pmx(dneg(ddiv(lam, a)))), dmul(b, _d_log1pmx(ddiv(lam, b)))))
    if dgt(f, _SEVEN_HUNDRED):
        return D64_NAN
    var t = dexp(dneg(f))
    var e0 = ddiv(D64_TWO, dsqrt(_PI))  # 2 / sqrt(pi)
    var e1 = dsqrt(_q(1, 8))           # 2^(-3/2)
    var z0 = dsqrt(f)
    var z = dmul(D64_HALF, ddiv(z0, e1))
    var z2 = dadd(f, f)
    var h: D64
    var r1: D64
    var w0: D64
    if dlt(a, b):
        h = ddiv(a, b)
        r1 = ddiv(dsub(b, a), b)
        w0 = ddiv(D64_ONE, dsqrt(dmul(a, dadd(h, D64_ONE))))
    else:
        h = ddiv(b, a)
        r1 = ddiv(dsub(b, a), a)
        w0 = ddiv(D64_ONE, dsqrt(dmul(b, dadd(h, D64_ONE))))
    var r0 = ddiv(D64_ONE, dadd(h, D64_ONE))
    var a0 = Array[UInt64, _BASYM_IT + 1](fill=D64_ZERO)
    var b0 = Array[UInt64, _BASYM_IT + 1](fill=D64_ZERO)
    var c = Array[UInt64, _BASYM_IT + 1](fill=D64_ZERO)
    var d = Array[UInt64, _BASYM_IT + 1](fill=D64_ZERO)
    a0[0] = dmul(r1, _q(2, 3))
    c[0] = dneg(dmul(D64_HALF, a0[0]))
    d[0] = dneg(c[0])
    var j0 = dmul(ddiv(D64_HALF, e0), dmul(dexp(dmul(z0, z0)), sd_erfc(z0)))
    var j1 = e1
    var total = dadd(j0, dmul(dmul(d[0], w0), j1))
    var s = D64_ONE
    var h2 = dmul(h, h)
    var hn = D64_ONE
    var w = w0
    var znm1 = z
    var zn = z2
    for n in range(2, _BASYM_IT + 1, 2):  # small-loop(the expansion's even steps of one scalar: at most 10)
        hn = dmul(hn, h2)
        a0[n - 1] = ddiv(dmul(dmul(r0, D64_TWO), dadd(dmul(h, hn), D64_ONE)), dfrom_int(n + 2))
        var np1 = n + 1
        s = dadd(s, hn)
        a0[np1 - 1] = ddiv(dmul(dmul(r1, D64_TWO), s), dfrom_int(n + 3))
        for i in range(n, np1 + 1):  # small-loop(two coefficients per step)
            var r = dneg(dmul(dfrom_int(i + 1), D64_HALF))
            b0[0] = dmul(r, a0[0])
            for m in range(2, i + 1):  # small-loop(at most 21 words)
                var bsum = D64_ZERO
                for jj in range(1, m):  # small-loop(at most 20 words)
                    var mmj = m - jj
                    bsum = dadd(bsum, dmul(dmul(dsub(dmul(dfrom_int(jj), r), dfrom_int(mmj)), a0[jj - 1]),
                                           b0[mmj - 1]))
                b0[m - 1] = dadd(dmul(r, a0[m - 1]), ddiv(bsum, dfrom_int(m)))
            c[i - 1] = ddiv(b0[i - 1], dfrom_int(i + 1))
            var dsum = D64_ZERO
            for jj in range(1, i):  # small-loop(at most 20 words)
                dsum = dadd(dsum, dmul(d[i - jj - 1], c[jj - 1]))
            d[i - 1] = dneg(dadd(dsum, c[i - 1]))
        j0 = dadd(dmul(e1, znm1), dmul(dfrom_int(n - 1), j0))
        j1 = dadd(dmul(e1, zn), dmul(dfrom_int(n), j1))
        znm1 = dmul(z2, znm1)
        zn = dmul(z2, zn)
        w = dmul(w, w0)
        var t0 = dmul(dmul(d[n - 1], w), j0)
        w = dmul(w, w0)
        var t1 = dmul(dmul(d[np1 - 1], w), j1)
        total = dadd(total, dadd(t0, t1))
        if dle(dadd(dabs(t0), dabs(t1)), dmul(_EPS, total)):
            break
    var bcorr = dsub(dadd(_d_stirling_tail(a), _d_stirling_tail(b)), _d_stirling_tail(dadd(a, b)))
    return dmul(dmul(dmul(e0, t), dexp(dneg(bcorr))), total)


def _d_beta_pick(a: D64, b: D64, x: D64, y: D64, upper: Bool) -> D64:
    """I_x(a, b) (upper False) or 1 - I_x(a, b) (upper True) for a, b > 0 finite, 0 < x, y < 1, x + y = 1: the route
    for the shapes (the block comment above), each formed on its small side and complemented once; the complement of a
    value that a small shape puts next to 1 by its own series (`_d_beta_rest_series`)."""
    return _d_beta_pick_any(a, b, x, y, upper, D_BETA_VALUE)


def _d_beta_pick_lam(a: D64, b: D64, x: D64, y: D64, upper: Bool, lam: D64) -> D64:
    """`_d_beta_pick` with lambda = a y - b x given (`D_LAM_GIVEN`: the F law)."""
    return _d_beta_pick_any[False, D_LAM_GIVEN](a, b, x, y, upper, D_BETA_VALUE, lam)


def _d_beta_pick_add(a: D64, b: D64, x: D64, y: D64, upper: Bool, lacks: D64) -> D64:
    """`_d_beta_pick` with what a y lacks given (`D_LAM_ADD`: the beta law and scipy.special.betainc, x the datum)."""
    return _d_beta_pick_any[False, D_LAM_ADD](a, b, x, y, upper, D_BETA_VALUE, lacks)


#: `_d_beta_pick_any`'s further asks beside the value (the censored kernels' one site, lane w953 round 3)
comptime D_BETA_VALUE = 0
#: the logarithm of I_x(a, b) where it is below 1e-300: the prefix's plus the continued fraction's (`d_log_beta_far`)
comptime D_BETA_FAR = 1
#: the prefix's logarithm alone, `d_beta_log_front(a, b, x, y)` (the densities of the laws built on it)
comptime D_BETA_FRONT = 2
#: the prefix itself, x^a y^b / B(a, b), a far one from its logarithm in two words (the step a noncentral mixture's walk starts from)
comptime D_BETA_POWER = 3


@always_inline
def _d_beta_pick_any[STUDENT: Bool = False, LAM: Int = 0, PLAIN: Bool = False](a: D64, b: D64, x: D64, y: D64, upper: Bool,
                                                                                ask: Int, lam_in: D64 = D64_ZERO) -> D64:
    """`_d_beta_pick` (ask D_BETA_VALUE), or at the SAME SITE of the continued fraction and the prefix one of the three other
    words a law's kernel reads from them (the note at the imports): D_BETA_FAR, the far tail's logarithm, D_BETA_FRONT, the
    prefix's logarithm alone, and D_BETA_POWER, the prefix (these with `upper` False); they go to the last route with x on its low
    side and take no other route. With `ask` a compile-time
    word (every caller but an Apple kernel's one site) the function folds to the statements of that ask alone.
    STUDENT (compile time): the caller is Student's tail, b = 1/2 and upper False; then the asymptotic route (both shapes
    at least 100), the second large-and-small route (b at least 15), the power series (upper) and the complement's series
    (a shape below 1/4 on the side asked for) cannot be reached and are not compiled: the same words, fewer compares.
    LAM (compile time; 0 is D_LAM_NONE) and `lam_in`: where lambda = a y - b x comes from (the note at `D_LAM_NONE`).
    PLAIN (compile time): `_d_beta_pick_tail`'s, the prefix's logarithm in one word at every level (the noncentral laws)."""
    var found = False
    var lam_law = lam_in
    comptime if LAM == D_LAM_ADD:
        lam_law = dadd(_d_beta_lam(a, b, x, y), lam_in)
    if ask == D_BETA_VALUE:
        comptime if not STUDENT:
            if dge(a, _HUNDRED) and dge(b, _HUNDRED):
                var lam = lam_law
                comptime if LAM == D_LAM_NONE:
                    # (a + b) y - b, which is a - (a + b) x: from the smaller of x and y (`d_beta_log_front`)
                    lam = dsub(dmul(dadd(a, b), y), b) if dlt(y, x) else dsub(a, dmul(dadd(a, b), x))
                var band = dmul(_q(3, 100), dmin(a, b))
                # (lane w953, the note at the imports: each route's two sides of the mean are one arm, `_d_beta_pick_*`)
                comptime if is_apple_gpu():
                    var s = _d_beta_pick_basym(a, b, lam, band, dge(lam, D64_ZERO), upper, found)
                    if found:
                        return s
                else:
                    if dge(lam, D64_ZERO):
                        var s = _d_beta_pick_basym(a, b, lam, band, True, upper, found)
                        if found:
                            return s
                    else:
                        var s = _d_beta_pick_basym(a, b, lam, band, False, upper, found)
                        if found:
                            return s
        var first = dge(a, _FIFTEEN) and dlt(b, _FORTY) and dlt(y, _THREE_TENTHS)
        comptime if STUDENT:
            if first:
                var s = _d_bgrat(a, b, y)  #(`_d_beta_large_small` at b <= 1 and upper False: nothing but this)
                # (lane w982: a value below e^-32 is the continued fraction's, `_d_beta_pick_large`'s note; the one compare
                # that asked for a NaN, which is no number at or above e^-32 either)
                if dge(s, _FAR_VALUE):
                    return s
        else:
            var second = not first and dge(b, _FIFTEEN) and dlt(a, _FORTY) and dlt(x, _THREE_TENTHS)
            comptime if is_apple_gpu():
                if first or second:
                    var s = _d_beta_pick_large(a, b, x, y, upper, first, found)
                    if found:
                        return s
            else:
                if first:
                    var s = _d_beta_pick_large(a, b, x, y, upper, True, found)
                    if found:
                        return s
                elif second:
                    var s = _d_beta_pick_large(a, b, x, y, upper, False, found)
                    if found:
                        return s
    # lambda once for the last route: the side of the mean, the fraction and the prefix read the one word
    var lam_tail = lam_law
    comptime if LAM == D_LAM_NONE:
        # (the prefix's logarithm alone, an Apple kernel's ask of this site, reads it only at two shapes of 10 or more, where
        # `d_beta_log_front` formed it too)
        if ask != D_BETA_FRONT or (dge(a, _STIRLING_FROM) and dge(b, _STIRLING_FROM)):
            lam_tail = _d_beta_lam(a, b, x, y)
    # THE SIDE OF THE MEAN, x < (a + 1) / (a + b + 2), IS lambda + y - x > 0 (a y - b x + 1 - 2 x, x + y = 1), and is asked so (audit
    # w982a; one sum less than the quotient's compare took): at a shape past 3e17 x and that quotient are both the float64 1 for an x many
    # deviations below the mean, the other side's fraction was taken, and 1 less it answered a far tail with the rounding of 1.
    var low = ask != D_BETA_VALUE or dgt(dadd(lam_tail, dsub(y, x)), D64_ZERO)
    comptime if is_apple_gpu():
        return _d_beta_pick_tail[STUDENT, LAM, PLAIN](a, b, x, y, upper, low, ask, lam_tail, lam_in)
    else:
        if low:
            return _d_beta_pick_tail[STUDENT, LAM, PLAIN](a, b, x, y, upper, True, ask, lam_tail, lam_in)
        return _d_beta_pick_tail[STUDENT, LAM, PLAIN](a, b, x, y, upper, False, ask, lam_tail, lam_in)


@always_inline
def _d_beta_pick_basym(a: D64, b: D64, lam: D64, band: D64, near: Bool, upper: Bool, mut found: Bool) -> D64:
    """`_d_beta_pick`'s asymptotic route for both sides of the mean, ONE ARM: `near` (lam >= 0, x at or below the mean) is
    I_x(a, b) by `_d_basym(a, b, lam)`; else I_y(b, a) = 1 - I_x(a, b) by `_d_basym(b, a, -lam)`; each inside its band only,
    and complemented where the other one is asked for. `found` where the route answered: not for a NaN, nor (audit w982a, the note
    at the imports) for a value below e^-32, whose e^-f holds 2^-52 f of itself: the continued fraction's prefix in two words
    answers, in some seventeen terms (the block comment above). One compare, the one that asked for a NaN; the complement of
    such a value, 1, is taken as before."""
    var mag = lam if near else dneg(lam)
    if dle(mag, band):
        var s = _d_basym(a if near else b, b if near else a, mag)
        if dge(s, _FAR_VALUE):
            found = True
            return dsub(D64_ONE, s) if upper == near else s
        if upper == near and dge(s, D64_ZERO):
            found = True
            return dsub(D64_ONE, s)
    return D64_ZERO


@always_inline
def _d_beta_pick_large(a: D64, b: D64, x: D64, y: D64, upper: Bool, first: Bool, mut found: Bool) -> D64:
    """`_d_beta_pick`'s large-and-small-shape route, ONE ARM: `first` is `_d_beta_large_small(a, b, y, upper)` (a the large
    shape); else I_y(b, a) = 1 - I_x(a, b), `_d_beta_large_small(b, a, x, not upper)`. `found` unless it answers NaN, or
    (lane w982, the note at the imports) a value below e^-32: this route's prefixes are exponentials of one-word logarithms
    (`_d_bgrat`'s e^-u u^b, the recurrence's x^a y^c, the power series' x^a), and that far in the tail the continued fraction,
    whose prefix is carried in two words, answers, as it already did below e^-700. One compare, the one that asked for a NaN
    (no number at or above e^-32 either)."""
    var s = _d_beta_large_small(a if first else b, b if first else a, y if first else x, upper == first)
    if dge(s, _FAR_VALUE):
        found = True
    return s


@always_inline
def _d_beta_pick_tail[STUDENT: Bool = False, LAM: Int = 0, PLAIN: Bool = False](a: D64, b: D64, x: D64, y: D64, upper: Bool,
                                                                                 low: Bool, ask: Int, lam: D64,
                                                                                 lam_in: D64) -> D64:
    """`_d_beta_pick`'s last route, ONE ARM for the two sides of the mean: `low` (x below (a + 1) / (a + b + 2)) is the
    continued fraction of I_x(a, b); else that of I_y(b, a); each times the one prefix at (a, b, x, y), and complemented
    where the other one is asked for; the complement of a value that a small shape puts next to 1 by its own series.
    `ask` (`_d_beta_pick_any`): from the same continued fraction and prefix, the far tail's logarithm
    front + log(fraction) (what `d_log_beta_lower` returns below 1e-300), or the prefix alone, its logarithm or itself.
    `lam`: lambda = a y - b x, formed ONCE, by `_d_beta_pick_any` or the caller (LAM, with `lam_in` for what it lacks); the
    fraction and the prefix both read that word (the other side's fraction its negative, exactly b x - a y).
    A prefix below e^-32, and the far logarithm's at any level, is carried in two words (lane w982, the note at the imports:
    `_d_beta_front_lacks`, `_d_part_far`), but for a complement, which is 1 there; every other value is the product it was, behind
    the compare it took.
    PLAIN (compile time; a word of every column, so one body): the prefix's logarithm in one word at every level. FOR NCT ALONE
    (core/contin_d64.mojo; audit w982a: ncf's mixture and its law at nc = 0 took it too). THE FLOOR IT LEAVES: 2^-52 |log q| of a
    tail of q, 7e-15 at 1e-14, 1.5e-13 at 1e-300. WHY THERE: this prefix is not what holds nct's far tails back. Its lower tail is
    Phi(-nc) + (M(0) + M(1/2)) / 2, and as Phi(-nc) alone is below 1e-14 only from nc = 7.6 on, a far one lies in the normal word and
    in the Poisson weights, e^(-nc^2 / 2 ..), both of one word; its upper tail is a quadrature whose every node is e^(L(v) - log D), L and log
    D one word each. Two words here would mend one factor of three. All of them (the weights + 20,000, the prefix here + 34,000, the
    quadrature's exponent and the normal logarithm + 25,000 or more, by reading) do not fit its Apple kernels: 934,889 instructions of the
    million a Metal kernel may be (measured, AGENTS.md part 6). To lift it, that kernel is cut first."""
    var aa = a if low else b
    var bb = b if low else a
    var xx = x if low else y
    var yy = y if low else x
    comptime if not STUDENT:
        if ask == D_BETA_VALUE and upper == low and dlt(aa, _QUARTER):
            return _d_beta_rest_series(aa, bb, xx)
    var fraction = D64_ONE
    if ask == D_BETA_VALUE or ask == D_BETA_FAR:
        fraction = _d_beta_fraction(aa, bb, xx, yy, lam if low else dneg(lam))
    var v: D64
    comptime if PLAIN:
        var front = d_beta_log_front_lam(a, b, x, y, lam)
        if ask == D_BETA_FRONT:
            return front
        if ask == D_BETA_FAR:
            return dadd(front, dlog(fraction))
        v = _d_part_of(fraction, front)
    else:
        # (`d_beta_log_front_lam`'s statements, with their terms that do not grow with the level beside them)
        var one = D64_ZERO
        var two = D64_ZERO
        var less = D64_ZERO
        var front = _d_beta_front_parts[D_LAM_GIVEN](a, b, x, y, lam, one, two, less)
        if ask == D_BETA_FRONT:
            return front
        var deep = ask == D_BETA_FAR
        comptime if is_apple_gpu():
            # (the exponential and the two-word term at one site each: the note at the imports)
            var far = deep or (dlt(front, _FAR_LEVEL) and upper != low)
            var lacks = D64_ZERO
            if far:
                lacks = _d_beta_front_lacks[LAM](a, b, x, y, lam, lam_in, front, dadd(one, dsub(two, less)))
            v = _d_part_far(fraction, front, lacks, far, deep)
        else:
            if deep or (dlt(front, _FAR_LEVEL) and upper != low):
                v = _d_part_far(fraction, front,
                                _d_beta_front_lacks[LAM](a, b, x, y, lam, lam_in, front, dadd(one, dsub(two, less))), True, deep)
            else:
                v = dmul(fraction, dexp(front))
        if deep:
            return v
    return dsub(D64_ONE, v) if upper == low else v


def d_log_beta_far(a: D64, b: D64, x: D64, y: D64) -> D64:
    """log I_x(a, b) where I is below 1e-300 (x far below the mean): the prefix's logarithm plus the continued fraction's
    (lane w831's far branch of `d_log_beta_lower`, lane w953: a function of its own, which a caller that has found the tail
    below 1e-300 itself calls without the incomplete beta that `d_log_beta_lower` forms first).
    ONE FORM AT EVERY SHAPE (lane w961): the fraction is `_d_beta_fraction`, which reads lambda = a y - b x whole, so a
    shape of 1e15 holds the digits a shape of 10 does (it was 1e-7 of the logarithm at 5e14: that function's note); the
    value above 1e-300 reads the same fraction on the same lambda, or TOMS 708's expansions, which hold 1e-15 of it: the
    logarithm does not step at 1e-300."""
    return _d_beta_pick_any(a, b, x, y, False, D_BETA_FAR)


def d_log_beta_far_lam(a: D64, b: D64, x: D64, y: D64, lam: D64) -> D64:
    """`d_log_beta_far` with lambda = a y - b x given (`D_LAM_GIVEN`: the F law)."""
    return _d_beta_pick_any[False, D_LAM_GIVEN](a, b, x, y, False, D_BETA_FAR, lam)


def d_log_beta_far_add(a: D64, b: D64, x: D64, y: D64, lacks: D64) -> D64:
    """`d_log_beta_far` with what a y lacks given (`D_LAM_ADD`: the beta law, x the datum)."""
    return _d_beta_pick_any[False, D_LAM_ADD](a, b, x, y, False, D_BETA_FAR, lacks)


@always_inline
def d_beta_ask[STUDENT: Bool = False, LAM: Int = 0, PLAIN: Bool = False](a: D64, b: D64, x: D64, y: D64, upper: Bool,
                                                                          ask: Int, lam_in: D64 = D64_ZERO) -> D64:
    """`d_beta_side` (ask D_BETA_VALUE), `d_log_beta_far` (D_BETA_FAR) or `d_beta_log_front` (D_BETA_FRONT) at ONE SITE, for a
    law's Apple kernel that reads more than one of them an element (the note at the imports): `ask` is a run-time word
    there. Not for the other columns, which call the three functions themselves. LAM and `lam_in`: `_d_beta_pick_any`'s
    (the F and the beta law hand their lambda over; the functions the other columns call are the `_lam` and `_add` ones).
    PLAIN: `_d_beta_pick_tail`'s (the other columns' are `d_beta_side_of` and `d_log_beta_lower_of`). D_BETA_POWER: `d_beta_power`."""
    if ask == D_BETA_VALUE:
        if not dgt(x, D64_ZERO):
            return D64_ONE if upper else D64_ZERO
        if not dgt(y, D64_ZERO):
            return D64_ZERO if upper else D64_ONE
    return _d_beta_pick_any[STUDENT, LAM, PLAIN](a, b, x, y, upper, ask, lam_in)


@always_inline
def d_beta_side_of[PLAIN: Bool](a: D64, b: D64, x: D64, y: D64, upper: Bool) -> D64:
    """`d_beta_side`, or for PLAIN with the prefix's logarithm in one word at every level (`_d_beta_pick_tail`'s): the noncentral
    laws' mixtures off Apple, nct's PLAIN and ncf's not (in an Apple kernel theirs is `d_beta_ask`, the same statements)."""
    comptime if PLAIN:
        if not dgt(x, D64_ZERO):
            return D64_ONE if upper else D64_ZERO
        if not dgt(y, D64_ZERO):
            return D64_ZERO if upper else D64_ONE
        return _d_beta_pick_any[False, D_LAM_NONE, True](a, b, x, y, upper, D_BETA_VALUE)
    else:
        return d_beta_side(a, b, x, y, upper)


def d_beta_power[PLAIN: Bool](a: D64, b: D64, x: D64, y: D64) -> D64:
    """x^a y^b / B(a, b), e^`d_beta_log_front`, a far one from its logarithm in two words but for PLAIN (D_BETA_POWER, off Apple)."""
    return _d_beta_pick_any[False, D_LAM_NONE, PLAIN](a, b, x, y, False, D_BETA_POWER)


def d_log_beta_lower_of[PLAIN: Bool](a: D64, b: D64, x: D64, y: D64) -> D64:
    """`d_log_beta_lower` of `d_beta_side_of` (the noncentral laws' far logarithm at nc = 0 and of their mixtures' ends, off
    Apple: core/contin_d64.mojo `_central_log_side`)."""
    var v = d_beta_side_of[PLAIN](a, b, x, y, False)
    if dgt(v, D64_HALF):
        return sd_log1p(dneg(d_beta_side_of[PLAIN](a, b, x, y, True)))
    if not dle(v, _TINY):  # (a NaN too)
        return dlog(v)
    return _d_beta_pick_any[False, D_LAM_NONE, PLAIN](a, b, x, y, False, D_BETA_FAR)


@always_inline
def d_beta_half_ask(a: D64, x: D64, y: D64, ask: Int) -> D64:
    """I_x(a, 1/2) (ask D_BETA_VALUE), or its logarithm below 1e-300 (D_BETA_FAR), for a law of that shape other than Student's
    (rdist, semicircular): `d_betainc(a, 1/2, x, y)` and `d_log_beta_far(a, 1/2, x, y)`; in an Apple kernel the one site of
    `d_beta_ask` with the routes such a shape cannot reach left out (`_d_beta_pick_any`'s STUDENT: b = 1/2, the lower side)."""
    comptime if is_apple_gpu():
        return d_beta_ask[True](a, D64_HALF, x, y, False, ask)
    else:
        if ask == D_BETA_FAR:
            return d_log_beta_far(a, D64_HALF, x, y)
        return d_betainc(a, D64_HALF, x, y)


def d_betainc(a: D64, b: D64, x: D64, y: D64) -> D64:
    """The regularized incomplete beta I_x(a, b) for a, b > 0 finite, 0 <= x <= 1, with y = 1 - x formed exactly by
    the caller (core/tails64.mojo `betainc`): the route for the shapes, `_d_beta_pick`."""
    return d_beta_side(a, b, x, y, False)


def d_betaincc(a: D64, b: D64, x: D64, y: D64) -> D64:
    """1 - I_x(a, b) formed directly (each route on its small side, the other side's value itself)."""
    return d_beta_side(a, b, x, y, True)


@always_inline
def d_beta_side(a: D64, b: D64, x: D64, y: D64, upper: Bool) -> D64:
    """`d_betaincc` (`upper`) and `d_betainc`, ONE ARM for the two (the note at the imports)."""
    if not dgt(x, D64_ZERO):
        return D64_ONE if upper else D64_ZERO
    if not dgt(y, D64_ZERO):
        return D64_ZERO if upper else D64_ONE
    return _d_beta_pick(a, b, x, y, upper)


@always_inline
def d_beta_side_lam(a: D64, b: D64, x: D64, y: D64, upper: Bool, lam: D64) -> D64:
    """`d_beta_side` with lambda = a y - b x given (`D_LAM_GIVEN`: the F law and scipy.special.fdtr / fdtrc)."""
    if not dgt(x, D64_ZERO):
        return D64_ONE if upper else D64_ZERO
    if not dgt(y, D64_ZERO):
        return D64_ZERO if upper else D64_ONE
    return _d_beta_pick_lam(a, b, x, y, upper, lam)


@always_inline
def d_beta_side_add(a: D64, b: D64, x: D64, y: D64, upper: Bool, lacks: D64) -> D64:
    """`d_beta_side` with what a y lacks given (`D_LAM_ADD`: the beta law and scipy.special.betainc / betaincc)."""
    if not dgt(x, D64_ZERO):
        return D64_ONE if upper else D64_ZERO
    if not dgt(y, D64_ZERO):
        return D64_ZERO if upper else D64_ONE
    return _d_beta_pick_add(a, b, x, y, upper, lacks)


@always_inline
def d_beta_lacks(a: D64, x: D64, y: D64) -> D64:
    """What a y lacks of a (1 - x) where y is 1 - x rounded and x is the datum: a ((1 - y) - x). Both differences are exact
    (1 - y by Sterbenz' lemma, y in [1/2, 1]; the second is the part of x below y's last place), and from x = 1/2 on y is
    exact and the word is 0. `D_LAM_ADD`'s word."""
    return dmul(a, dsub(dsub(D64_ONE, y), x))


@always_inline
def _d_beta_args_bad(a: D64, b: D64, x: D64) -> Bool:
    """NaN, a or b negative, x outside [0, 1], or a limit no point of view defines (a = b = 0, a = b = inf)."""
    if disnan(a) or disnan(b) or disnan(x) or dlt(a, D64_ZERO) or dlt(b, D64_ZERO):
        return True
    if dlt(x, D64_ZERO) or dgt(x, D64_ONE):
        return True
    if deq(a, D64_ZERO) and deq(b, D64_ZERO):
        return True
    return deq(a, D64_INF) and deq(b, D64_INF)


def d_betainc_pub(a: D64, b: D64, x: D64) -> D64:
    """scipy.special.betainc(a, b, x): I_x(a, b) as a family of functions of x (its docstring's pointwise limits): at
    a = 0 or an infinite b all the mass is at 0 (0 at x = 0, else 1), at b = 0 or an infinite a at 1 (1 at x = 1, else
    0); NaN for NaN, a or b negative or x outside [0, 1]."""
    if _d_beta_args_bad(a, b, x):
        return D64_NAN
    if deq(a, D64_ZERO) or deq(b, D64_INF):
        return D64_ZERO if deq(x, D64_ZERO) else D64_ONE
    if deq(b, D64_ZERO) or deq(a, D64_INF):
        return D64_ONE if deq(x, D64_ONE) else D64_ZERO
    var y = dsub(D64_ONE, x)
    return d_beta_side_add(a, b, x, y, False, d_beta_lacks(a, x, y))  # (x is the datum: `D_LAM_ADD`, as the beta law)


def d_betaincc_pub(a: D64, b: D64, x: D64) -> D64:
    """scipy.special.betaincc(a, b, x): 1 - I_x(a, b) formed directly (the same limits, complemented)."""
    if _d_beta_args_bad(a, b, x):
        return D64_NAN
    if deq(a, D64_ZERO) or deq(b, D64_INF):
        return D64_ONE if deq(x, D64_ZERO) else D64_ZERO
    if deq(b, D64_ZERO) or deq(a, D64_INF):
        return D64_ZERO if deq(x, D64_ONE) else D64_ONE
    var y = dsub(D64_ONE, x)
    return d_beta_side_add(a, b, x, y, True, d_beta_lacks(a, x, y))


@always_inline
def _d_odds_share(l: D64) -> D64:
    """1 / (1 + e^-l), e^l itself far below 0 (down to the end of the float64 range)."""
    return dexp(l) if dlt(l, dneg(_FAR_MOVE)) else sd_expit(l)


def d_log_beta_lower(a: D64, b: D64, x: D64, y: D64) -> D64:
    """log I_x(a, b), 0 < x, y < 1, y = 1 - x (lane w831): `d_log_gamma_tail`'s rule, the prefix's logarithm plus the continued
    fraction's where the value nears the end of the float64 range."""
    var unread = D64_ZERO
    return _d_log_beta_lower_value(a, b, x, y, unread)


@always_inline
def _d_log_beta_lower_value(a: D64, b: D64, x: D64, y: D64, mut value: D64) -> D64:
    """`d_log_beta_lower`'s statements, and into `value` I_x(a, b) itself where it is at most a half (0 where it is not): what a
    far quantile's step reads its error from (`_d_far_over`, lane w982)."""
    comptime if is_apple_gpu():
        # the value, where it is above 1/2 its complement, and the far logarithm, at one site (the note at the imports)
        var unread = D64_ZERO
        return _d_beta_level_front(a, b, x, y, False, True, False, unread, value)
    else:
        value = D64_ZERO
        var v = d_betainc(a, b, x, y)
        if dgt(v, D64_HALF):
            return sd_log1p(dneg(d_betaincc(a, b, x, y)))
        value = v
        if not dle(v, _TINY):  # (a NaN too)
            return dlog(v)
        return d_log_beta_far(a, b, x, y)  # (lane w953: the statement that stood here, a function of its own)


@always_inline
def d_beta_low_log(a: D64, b: D64, log_x: D64) -> D64:
    """log I_x(a, b) by its leading term x^a / (a B(a, b)), from log x (lane w831): I itself to rounding where b x is lost beside
    1, however far below the float64 range x is."""
    return dadd(dsub(dmul(a, log_x), _d_log_gamma1p(a)), d_log_gamma_ratio(b, a))


@always_inline
def d_beta_lead_log(a: D64, b: D64, log_p: D64) -> D64:
    """`d_beta_low_log`'s inverse: log x of the root of the leading term."""
    return ddiv(dsub(dadd(log_p, _d_log_gamma1p(a)), d_log_gamma_ratio(b, a)), a)


@always_inline
def _d_beta_level_front(a: D64, b: D64, x: D64, y: D64, upper: Bool, log: Bool, fronts: Bool, mut front: D64,
                        mut value: D64) -> D64:
    """FOR AN APPLE KERNEL (the note at the imports; lane w953 round 3, audit w953b), what a point's reader takes from the
    incomplete beta, as turns at the ONE site of `d_beta_ask`:
      log        `d_log_beta_lower(a, b, x, y)`: the value, its complement above a half, the far logarithm below 1e-300;
                 and into `value` the value itself where it is at most a half, 0 otherwise (`_d_log_beta_lower_value`);
      not log    `d_beta_side(a, b, x, y, upper)`;
      fronts     and then into `front` `d_beta_log_front(a, b, x, y)`:
    the calls those functions make, on the same operands in the same order."""
    var level = D64_ZERO
    var ask = D_BETA_VALUE
    var other = False
    value = D64_ZERO
    for _ in range(4):  # small-loop(at most three reads of one point)
        var v = d_beta_ask(a, b, x, y, other if log else upper, ask)
        if ask == D_BETA_FRONT:
            front = v
            break
        if log and ask == D_BETA_VALUE:
            if not other and dgt(v, D64_HALF):
                other = True
                continue
            if other:
                level = sd_log1p(dneg(v))
            else:
                value = v
                if not dle(v, _TINY):  # (a NaN too)
                    level = dlog(v)
                else:
                    ask = D_BETA_FAR
                    continue
        else:
            level = v
        if not fronts:
            break
        ask = D_BETA_FRONT
    return level


@always_inline
def _d_log_lacks(p: D64, word: D64) -> D64:
    """What `word`, the logarithm of a level p > 0 in one word, lacks of it: p = e^word (1 + d), d = (p - e^word) / e^word, whose
    difference is exact (the two are next to each other), so to the exponential's own last place. (Audit w982a: the two-word
    logarithm stood here, a second site of it in the kernels of the beta law's inverse, 10,500 instructions for 3,000; its further
    digits were below the last place of the level that is read back.)"""
    var e = dexp(word)
    return ddiv(dsub(p, e), e)


@always_inline
def _d_root_pair(log_top: D64, log_low: D64, shapes: D64, a: D64, mut low: D64) -> D64:
    """(log_top + log_low + shapes) / a in two words, the one returned and `low`."""
    var num_low = D64_ZERO
    var num = pair_sum(log_top, shapes, num_low)
    var l = ddiv(num, a)
    low = ddiv(dadd(dfma(dneg(l), a, num), dadd(num_low, log_low)), a)
    return l


#: the end of `_d_beta_low_odds`' search: e^-744 is the last float64 above 0
comptime _ODDS_END = UInt64(0x4087400000000000)  # 744


@always_inline
def _d_beta_low_start(a: D64, b: D64, p: D64, mut goal: D64, mut l: D64, mut low: D64) -> Bool:
    """`_d_beta_low_odds`' target log p into `goal` and its start into l; True where l is the answer itself, and then with
    `low` what l lacks of it (lane w982)."""
    # Where b x (a y at the other end) is below e^-40 the leading term is the function and x, or y, is its odds: the root of the term is
    # the answer, and a small shape divides the few last places of one logarithm and not those of the whole prefix (lane w869:
    # fdtri(0.01, 5, 1/2), a = 1/200, was 1e-12 off).
    goal = dlog(p)
    # (`d_beta_lead_log(a, b, goal)` with its two log-gammas joined first: the two-word root below reads the same word of them)
    var shapes = dsub(_d_log_gamma1p(a), d_log_gamma_ratio(b, a))
    var lead = ddiv(dadd(goal, shapes), a)
    # (the logarithm of the other shape is at least 0: it is formed only where the root alone is below e^-40, lane w870)
    if dlt(lead, dneg(_FAR_MOVE)) and dlt(dadd(lead, dlog(dmax(D64_ONE, b))), dneg(_FAR_MOVE)):
        # THE ROOT IN TWO WORDS (lane w982, the note at the imports): log p is some hundreds here, and one word of it over a is
        # 2^-52 |log p| / a of x, that much of the tail again times a. log p in two words (`_d_log_lacks`), the exact sum with the
        # shapes' word, and the quotient by a with its remainder: x = e^l (1 + low).
        l = _d_root_pair(goal, _d_log_lacks(p, goal), shapes, a, low)
        return True
    var rest = d_beta_lead_log(b, a, sd_log1p(dneg(p)))
    if dlt(rest, dneg(_FAR_MOVE)) and dlt(dadd(rest, dlog(dmax(D64_ONE, a))), dneg(_FAR_MOVE)):
        l = dneg(rest)
        return True
    l = dlog(ddiv(a, b))
    if dge(a, D64_ONE) and dge(b, D64_ONE):
        l = dadd(l, dmul(sd_ndtri(p), dsqrt(dadd(ddiv(D64_ONE, a), ddiv(D64_ONE, b)))))
        if dlt(lead, dneg(D64_ONE)):
            l = dmax(l, dsub(lead, sd_log1p(dneg(dexp(lead)))))
    elif dlt(lead, dneg(D64_ONE)):
        l = dsub(lead, sd_log1p(dneg(dexp(lead))))
    return False


@always_inline
def _d_beta_low_most(a: D64, b: D64) -> D64:
    """The longest of `_d_beta_low_odds`' steps."""
    return ddiv(_FAR_MOVE, dmin(D64_ONE, dmin(a, b)))


@always_inline
def _d_beta_low_step(goal: D64, target: D64, level: D64, value: D64, front: D64, most: D64, mut l: D64,
                     mut low: D64) -> Bool:
    """One Newton step of `_d_beta_low_odds` from the logarithm and the prefix at l; True where it is the last. `target` and
    `value`: the level asked for and the tail itself, which the step's error is read from beside the root (`_d_far_over`).
    THE LAST STEP IS NOT ADDED TO l (lane w982): it goes into `low`. One word of log odds of -460 is 5e-14 of x, so the
    sum, rounded, would give back what the step found; the answer is l + low, and its readers take x as
    `_d_odds_share_pair` has it. (A last step of an eighth or more is no last place: it is added as the others are.)"""
    var over = dneg(_d_far_over(value, target, level, goal))
    var move = ddiv(over, dexp(dsub(front, level)))
    var last = not dgt(dabs(over), _E8)  # the next step would be its square
    if last and dlt(dabs(move), _EIGHTH):
        low = move
    else:
        l = dadd(l, dmin(most, dmax(dneg(most), move)))
    return last


def _d_beta_low_odds(a: D64, b: D64, p: D64, q: D64, mut low: D64) -> D64:
    """The log odds l = log(x / (1 - x)) with I_x(a, b) = p, p <= q = 1 - p (lane w831): Newton's steps on log I over l, where it
    is concave, so they climb to the root from any start. Both x and 1 - x are read from l to their own digits.
    The answer is the word returned plus `low` (lane w982: the last step, or what the leading term's root lacks)."""
    var goal = D64_ZERO
    var l = D64_ZERO
    low = D64_ZERO
    if _d_beta_low_start(a, b, p, goal, l, low):
        return l
    var most = _d_beta_low_most(a, b)
    for _ in range(_FAR_STEPS):  # small-loop(Newton steps of one scalar)
        l = dmin(_ODDS_END, dmax(dneg(_ODDS_END), l))
        var x = _d_odds_share(l)
        var y = _d_odds_share(dneg(l))
        var level: D64
        var front = D64_ZERO
        var value = D64_ZERO
        comptime if is_apple_gpu():
            # (lane w953 round 3: the logarithm and the prefix are turns at one site, `_d_beta_level_front`)
            level = _d_beta_level_front(a, b, x, y, False, True, True, front, value)
        else:
            level = _d_log_beta_lower_value(a, b, x, y, value)
            front = d_beta_log_front(a, b, x, y)
        if _d_beta_low_step(goal, p, level, value, front, most, l, low):
            break
    return l


@always_inline
def _d_odds_share_pair(l: D64, low: D64) -> D64:
    """1 / (1 + e^-(l + low)), low a last place of l or less: the share at l plus its slope there, share (1 - share), times low."""
    var s = _d_odds_share(l)
    return dadd(s, dmul(dmul(s, _d_odds_share(dneg(l))), low))


def d_beta_odds_inv(a: D64, b: D64, p: D64, q: D64) -> D64:
    """The log odds of the x with I_x(a, b) = p, 0 < p, q < 1, p + q = 1, solved on the smaller of the two; the centre of a
    symmetric law exactly. In one word: `d_beta_odds_pair`'s two, summed."""
    var low = D64_ZERO
    var l = d_beta_odds_pair(a, b, p, q, low)
    return dadd(l, low)


@always_inline
def d_beta_odds_pair(a: D64, b: D64, p: D64, q: D64, mut low: D64) -> D64:
    """`d_beta_odds_inv` in two words, the one returned and `low` (lane w982, the note at the imports): a reader that forms x, 1 - x
    or a power of the odds from them gives the low word back to its own answer (`_d_odds_share_pair`, `d_stdtrit`,
    `_d_f_quantile`), and holds the digits that one word of far log odds does not."""
    low = D64_ZERO
    if deq(p, q) and deq(a, b):
        return D64_ZERO
    var side = dle(p, q)
    var l: D64
    comptime if is_apple_gpu():
        l = _d_beta_low_odds(a if side else b, b if side else a, p if side else q, q if side else p, low)
    else:
        if side:
            l = _d_beta_low_odds(a, b, p, q, low)
        else:
            l = _d_beta_low_odds(b, a, q, p, low)
    if side:
        return l
    low = dneg(low)
    return dneg(l)


@always_inline
def _d_beta_inv_start(a: D64, b: D64, p: D64, q: D64) -> D64:
    """`_d_beta_inv`'s starting value (NR 3rd ed. 6.4 `invbetai`)."""
    # (deleted by audit w953b, unreachable since lane w831: a start held to the leading term's root where the smaller of p and q is
    # below 1e-5. The smaller one is the target, `d_betaincinv`'s and `d_betainccinv`'s rule, and such a target is answered by
    # the Newton steps on its logarithm before this start is formed.)
    var x: D64
    if dge(a, D64_ONE) and dge(b, D64_ONE):
        var pp = p if dlt(p, D64_HALF) else q
        var t = dsqrt(dmul(_NEG_TWO, dlog(pp)))
        x = dsub(ddiv(dadd(UInt64(0x400275D249E44FA0), dmul(t, UInt64(0x3FD151AC9AFE1DA8))),
                      dadd(D64_ONE, dmul(t, dadd(UInt64(0x3FEFC0D6F544BB1B), dmul(t, UInt64(0x3FA6F156191148FE)))))),
                 t)
        if dlt(p, D64_HALF):
            x = dneg(x)
        var al = ddiv(dsub(dmul(x, x), _THREE), _SIX)
        var ia = ddiv(D64_ONE, dsub(dmul(D64_TWO, a), D64_ONE))
        var ib = ddiv(D64_ONE, dsub(dmul(D64_TWO, b), D64_ONE))
        var h = ddiv(D64_TWO, dadd(ia, ib))
        var w = dsub(ddiv(dmul(x, dsqrt(dadd(al, h))), h),
                     dmul(dsub(ib, ia), dsub(dadd(al, _FIVE_SIXTHS), ddiv(D64_TWO, dmul(_THREE, h)))))
        x = ddiv(a, dadd(a, dmul(b, dexp(dmul(D64_TWO, w)))))
    else:
        var lna = dlog(ddiv(a, dadd(a, b)))
        var lnb = dlog(ddiv(b, dadd(a, b)))
        var t = ddiv(dexp(dmul(a, lna)), a)
        var u = ddiv(dexp(dmul(b, lnb)), b)
        var w = dadd(t, u)
        if dlt(p, ddiv(t, w)):
            x = dexp(dmul(ddiv(D64_ONE, a), dlog(dmul(dmul(a, w), p))))
        else:
            x = dsub(D64_ONE, dexp(dmul(ddiv(D64_ONE, b), dlog(dmul(dmul(b, w), q)))))
    return x


@always_inline
def _d_beta_halley(a1: D64, b1: D64, y: D64, err: D64, front: D64, j: Int, mut x: D64) -> Bool:
    """Step j of `_d_beta_inv`'s Halley iteration from the error and the prefix at x, y = 1 - x, with a1 = a - 1 and b1 = b - 1;
    True where it ends there."""
    var t = ddiv(dexp(front), dmul(x, y))
    if not dgt(t, D64_ZERO):
        return True
    var u = ddiv(err, t)
    var corr = dmul(u, dsub(ddiv(a1, x), ddiv(b1, y)))
    var step = ddiv(u, dsub(D64_ONE, dmul(D64_HALF, corr if dlt(corr, D64_ONE) else D64_ONE)))
    x = dsub(x, step)
    if dle(x, D64_ZERO):
        x = dmul(D64_HALF, dadd(x, step))
    if dge(x, D64_ONE):
        x = dmul(D64_HALF, dadd(dadd(x, step), D64_ONE))
    return dlt(dabs(step), dmul(_E8, x)) and j > 0


def _d_beta_inv(a: D64, b: D64, p: D64, q: D64, upper: Bool) -> D64:
    """x with I_x(a, b) = p (upper False) or 1 - I_x(a, b) = q (upper True), a, b > 0 finite, 0 < p, q < 1, p + q = 1
    with the target exact and the smaller of the two. NR 3rd ed. 6.4 `invbetai`: the starting value, then Halley steps on
    f(x) = I_x - p = q - (1 - I_x), f' the density; a target below 1e-5 by `_d_beta_low_odds` (Halley's steps there move the
    tail by a factor e^2 at most, and twenty of them did not reach a root the start is far from: lane w831)."""
    comptime if is_apple_gpu():
        return _d_beta_inv_side(a, b, p, q, upper)
    else:
        if dlt(q if upper else p, _FAR_TAIL):
            # (lane w982: the log odds in two words, `_d_beta_low_step`'s note)
            var low = D64_ZERO
            if upper:
                var l = _d_beta_low_odds(b, a, q, p, low)
                return _d_odds_share_pair(dneg(l), dneg(low))
            var l = _d_beta_low_odds(a, b, p, q, low)
            return _d_odds_share_pair(l, low)
        var a1 = dsub(a, D64_ONE)
        var b1 = dsub(b, D64_ONE)
        var x = _d_beta_inv_start(a, b, p, q)
        for j in range(_HALLEY):  # small-loop(Halley steps of one scalar)
            if deq(x, D64_ZERO) or deq(x, D64_ONE):
                return x
            var y = dsub(D64_ONE, x)
            var err = dsub(q, d_betaincc(a, b, x, y)) if upper else dsub(d_betainc(a, b, x, y), p)
            var front = d_beta_log_front(a, b, x, y)
            if _d_beta_halley(a1, b1, y, err, front, j, x):
                break
        return x


@always_inline
def _d_beta_inv_side(a: D64, b: D64, p: D64, q: D64, upper: Bool) -> D64:
    """`_d_beta_inv` of an Apple kernel (the note at the imports; audit w953b): the Newton steps on the logarithm of a target below
    1e-5 (`_d_beta_low_odds` at the target's own side) and the Halley steps are the steps of ONE loop, whose reads of the
    incomplete beta are turns at one site (`_d_beta_level_front`): the same steps on the same words, chosen once."""
    var target = q if upper else p
    var far = dlt(target, _FAR_TAIL)
    # the far search's shapes: those of the tail asked for
    var fa = b if upper else a
    var fb = a if upper else b
    var goal = D64_ZERO
    var l = D64_ZERO
    var l_low = D64_ZERO  # (lane w982: the log odds' second word, `_d_beta_low_step`'s note)
    var most = D64_ZERO
    var at = D64_ZERO
    var bound = _FAR_STEPS if far else _HALLEY
    if far:
        if _d_beta_low_start(fa, fb, target, goal, l, l_low):
            bound = 0  # (the start is the answer: no step, and the one return of the two words below)
        most = _d_beta_low_most(fa, fb)
    else:
        at = _d_beta_inv_start(a, b, p, q)
    var a1 = dsub(a, D64_ONE)
    var b1 = dsub(b, D64_ONE)
    var j = 0
    while j < bound:  # small-loop(the steps of one scalar)
        var x = at
        var y = dsub(D64_ONE, at)
        if far:
            l = dmin(_ODDS_END, dmax(dneg(_ODDS_END), l))
            x = _d_odds_share(l)
            y = _d_odds_share(dneg(l))
        elif deq(at, D64_ZERO) or deq(at, D64_ONE):
            return at
        var front = D64_ZERO
        var value = D64_ZERO
        var level = _d_beta_level_front(fa if far else a, fb if far else b, x, y, upper and not far, far, True, front, value)
        if far:
            if _d_beta_low_step(goal, target, level, value, front, most, l, l_low):
                break
        else:
            var err = dsub(q, level) if upper else dsub(level, p)
            if _d_beta_halley(a1, b1, y, err, front, j, at):
                break
        j += 1
    if far:
        return _d_odds_share_pair(dneg(l) if upper else l, dneg(l_low) if upper else l_low)
    return at


@always_inline
def _d_beta_inv_bad(a: D64, b: D64, y: D64) -> Bool:
    if disnan(a) or disnan(b) or disnan(y) or not dgt(a, D64_ZERO) or not dgt(b, D64_ZERO):
        return True
    if deq(a, D64_INF) or deq(b, D64_INF):
        return True
    return dlt(y, D64_ZERO) or dgt(y, D64_ONE)


def d_betaincinv(a: D64, b: D64, y: D64) -> D64:
    """scipy.special.betaincinv(a, b, y): x with I_x(a, b) = y; 0 at y = 0, 1 at y = 1; NaN for NaN, a or b not
    positive and finite, or y outside [0, 1]."""
    if _d_beta_inv_bad(a, b, y):
        return D64_NAN
    if deq(y, D64_ZERO):
        return D64_ZERO
    if deq(y, D64_ONE):
        return D64_ONE
    return _d_beta_inv(a, b, y, dsub(D64_ONE, y), dgt(y, D64_HALF))  # (on the smaller tail, 1 - y exact: `d_gammaincinv`)


def d_betainccinv(a: D64, b: D64, y: D64) -> D64:
    """scipy.special.betainccinv(a, b, y): x with 1 - I_x(a, b) = y; 1 at y = 0, 0 at y = 1."""
    if _d_beta_inv_bad(a, b, y):
        return D64_NAN
    if deq(y, D64_ZERO):
        return D64_ONE
    if deq(y, D64_ONE):
        return D64_ZERO
    return _d_beta_inv(a, b, dsub(D64_ONE, y), y, not dgt(y, D64_HALF))  # (`d_gammaincinv`'s rule)


@always_inline
def d_beta_inv_of(a: D64, b: D64, y: D64, upper: Bool) -> D64:
    """`d_betainccinv` (`upper`) or `d_betaincinv` in an Apple kernel that reads both as turns of a loop (audit w953c; the note at
    the imports): their statements with the side a word. Not for the other columns, which call the two functions."""
    if _d_beta_inv_bad(a, b, y):
        return D64_NAN
    if deq(y, D64_ZERO):
        return D64_ONE if upper else D64_ZERO
    if deq(y, D64_ONE):
        return D64_ZERO if upper else D64_ONE
    var rest = dsub(D64_ONE, y)
    return _d_beta_inv_side(a, b, rest if upper else y, y if upper else rest, dgt(y, D64_HALF) != upper)


# ================================================================ the normal distribution


def d_normal_sf2(z: D64) -> D64:
    """P(|N(0, 1)| > |z|) = erfc(|z| / sqrt 2) = 2 ndtr(-|z|) (core/tails64.mojo `normal_sf2`, the statistics tests'
    normal p-value): the special functions' one normal CDF, core/special_d64.mojo `sd_ndtr` (lane w530-t1), doubled
    exactly. 0 at an infinite z, NaN for NaN.
    Past 7.625, where the tail is below 2.5e-14, with its last places (audit w982a, core/special_d64.mojo `sd_ndtr_held`'s note:
    2^-53 z^2 of it was lost, 1.5e-13 at 37). Below that one compare, the one that asked for a NaN."""
    var w = dabs(z)
    var v = dmul(D64_TWO, sd_ndtr(dneg(w)))
    if not dle(w, _NORMAL_FAR):
        if disnan(z):
            return D64_NAN
        if dgt(v, D64_ZERO):  # (0 from 38.6 on, and at an infinite z)
            return dadd(v, dmul(v, sd_ndtr_lacks(w)))
    return v


# PHI(-|x|), ONCE A PATH (lane w953a): `d_log_ndtr` and `d_normal_beyond` read `sd_ndtr` of the one -|x| in three branches (audit
# w982a: half of `d_normal_sf2` stood here, the same word, whose far values are given back what they lack now; the readers here do
# that themselves or read the logarithm, which holds 2^-52 of itself without it). Everywhere but in an Apple kernel each forms it
# where it reads it, as before; there `_d_half_tail` forms it ahead of the branches (the note at the imports) and they read that word.


@always_inline
def _d_half_tail(z: D64) -> D64:
    comptime if is_apple_gpu():
        return sd_ndtr(dneg(dabs(z)))
    else:
        return D64_ZERO  # (nothing reads it)


@always_inline
def _d_half_tail_read(z: D64, once: D64) -> D64:
    """Phi(-|z|), `once` the word of `_d_half_tail(z)` or of `_d_half_tail(-z)`."""
    comptime if is_apple_gpu():
        return once
    else:
        return sd_ndtr(dneg(dabs(z)))


def d_mills_series(w: D64) -> D64:
    """Q(w) / phi(w) * w for w above 30: 1 - 1/w^2 + 3/w^4 - 15/w^6 + 105/w^8 - .. + 2027025/w^16, Horner in 1/w^2
    (survx/aft.mojo `_mills_series`; survx's copy moved here). (Lane w831: to 1/w^8 alone it left 1.6e-12 of the tail at 30,
    a jump where the callers change over from erfc.)"""
    var r = ddiv(D64_ONE, dmul(w, w))
    # (lane w953: core/d64_math.mojo `d_horner`, the chain's steps; a term subtracted is its negative added, the same word)
    return d_horner[9, False](r, dfrom_int(2027025), dneg(dfrom_int(135135)), dfrom_int(10395), dneg(dfrom_int(945)),
                              dfrom_int(105), dneg(dfrom_int(15)), _THREE, dneg(D64_ONE), D64_ONE)


def d_normal_past_30(w: D64, times: D64) -> D64:
    """times Phi(-w), w > 30, 0 < times finite, to some 1e-15 of it down to the least subnormal, which is rounded into once:
    times (Mills' series) / (w sqrt(2 pi)) by e^(-w^2 / 4) twice, the last places of w^2 / 2 given back."""
    if not dle(w, _HUNDRED):  # e^-5000: 0 whatever `times` is
        return D64_NAN if disnan(w) else D64_ZERO
    var h = dmul(D64_HALF, w)
    var hw = dmul(h, w)
    var lacks = dfma(h, w, dneg(hw))  # w^2 / 2 = hw + lacks, below 1e-12
    var e = dexp(dneg(dmul(D64_HALF, hw)))
    var head = dmul(dmul(times, ddiv(d_mills_series(w), w)), _INV_SQRT_2PI)
    return dmul(dmul(dsub(head, dmul(head, lacks)), e), e)


def d_normal_beyond(x: D64) -> D64:
    """Phi(-x), x > 4, to some 1e-15 of it (lane w870; the one form of a far normal tail, for `d_log_ndtr` and core/contin_d64.mojo
    `_normal_low`). Up to 30 `sd_ndtr`, which takes erfc at c = x / sqrt 2 rounded, so the tail has x^2 times c's rounding (lane
    w869: 1.2e-13 of it at 30): c^2 less x^2 / 2, whole, is what the exponent lacks. Past 30 `d_normal_past_30`. The two are 2e-15
    apart at the most at 30, where one step of x moves the tail by 30 2^-48 = 1.1e-13 of itself: it falls from each float64 to
    the next across the change."""
    return _d_normal_beyond_arm(x, _d_half_tail(x))


@always_inline
def _d_normal_beyond_arm(x: D64, once: D64) -> D64:
    """`d_normal_beyond` with the word of `_d_half_tail` given."""
    if not dle(x, _THIRTY):
        return d_normal_past_30(x, D64_ONE)
    var tail = _d_half_tail_read(x, once)
    return dadd(tail, dmul(tail, sd_ndtr_lacks(x)))


@always_inline
def d_mills(w: D64) -> D64:
    """phi(w) / Q(w), the inverse Mills ratio (phi(z) / Phi(z) is `d_mills(-z)`): Mills' series above 30, else the density
    over the tail with its own digits. The one body (lane w886: survx/aft_body.mojo's, moved; the skew normal's copy took a
    logarithm and an exponential for the same quotient)."""
    if dgt(w, _THIRTY):
        return ddiv(w, d_mills_series(w))
    # (Phi(-|w|). Its rounded square is not given back: the density beside it takes w^2 / 2 rounded too, and the ratio's readers, the
    # slopes and steps of a search or a rule, need no last place)
    var beyond = sd_ndtr(dneg(dabs(w)))
    var q = beyond if dge(w, D64_ZERO) else dsub(D64_ONE, beyond)
    return ddiv(dmul(_INV_SQRT_2PI, dexp(dneg(dmul(D64_HALF, dmul(w, w))))), q)


def d_log_ndtr(x: D64) -> D64:
    """scipy.special.log_ndtr(x) = log Q(-x), Q the normal upper tail: past 30 the head -w^2/2 - log(2 pi)/2 with
    Mills' series (`d_mills_series`), w = -x; log(Q) from the gamma tail for 0 <= w <= 30; log1p(-Q(-w))
    below 0 (survx's `log_q`, moved here)."""
    if disnan(x):
        return D64_NAN
    var w = dneg(x)
    if dgt(w, _THIRTY):
        var head = dsub(dneg(dmul(D64_HALF, dmul(w, w))), _LOG_SQRT_2PI)
        return dsub(dadd(head, dlog(d_mills_series(w))), dlog(w))
    var once = _d_half_tail(w)
    if dge(w, D64_ZERO):
        return dlog(_d_half_tail_read(w, once))
    if dgt(x, _FOUR):
        var tail = _d_normal_beyond_arm(x, once)
        # log(1 - t) for t below 3.2e-5: -t (1 + t / 2 + t^2 / 3 + t^3 / 4), the next term 2e-19 of it. (Lane w870: a value past 4 pays
        # the correction with the logarithm it no longer takes, and one up to 4, where x^2 times the rounding is below 3e-15, a compare)
        var rise = dadd(D64_ONE, dmul(tail, dadd(D64_HALF, dmul(tail, dadd(_THIRD, dmul(tail, _QUARTER))))))
        return dneg(dmul(tail, rise))
    return sd_log1p_core(dneg(_d_half_tail_read(x, once)))  # argument in [-1/2, 0]: no edge test needed


def d_norm_logpdf(z: D64) -> D64:
    """log of the standard normal density: -z^2 / 2 - log(2 pi) / 2."""
    return dsub(dneg(dmul(D64_HALF, dmul(z, z))), _LOG_SQRT_2PI)


# ================================================================ Student's t


def d_student_sf2(dof: D64, t: D64) -> D64:
    """P(|T| > |t|) for Student's T with `dof` > 0 degrees of freedom: I_{dof / (dof + t^2)}(dof / 2, 1 / 2), the
    complement t^2 / (dof + t^2) formed directly; the normal tail at an infinite dof. NaN for NaN or dof <= 0; 0 at an
    infinite t (the statistics tests' two-sided t p-value)."""
    return d_student_ask(dof, t, False)


@always_inline
def d_student_ask(dof: D64, t: D64, far: Bool) -> D64:
    """ONE ARM (the note at the imports) for Student's two-sided tail and the far logarithm of its one-sided tail:
      far False  `d_student_sf2`: P(|T| > |t|), the statements that function had;
      far True   (core/contin_d64.mojo's `t_far_log_tail` until lane w953 round 3) the logarithm of the tail beyond |t| where
                 that is below 1e-300 (core/special_tails_eval.mojo `_FAR_LEAST`): half F(1, dof)'s at t^2, and past 1e150,
                 where the square nears the end of the float64 range, the leading power y^a / (2 a B(a, 1/2)), a = dof / 2,
                 from log y. (Lane w866: 100 octaves were taken out of t there, and the square of what was left is +inf again
                 from 1.7e184 on: NaN at 1e200.)
    Both end in the same incomplete beta, I at (dof / 2, 1 / 2, dof / (dof + t^2), t^2 / (dof + t^2)) (F(1, dof)'s upper
    tail at t^2 is that statement: `d_f_ask`), so an Apple kernel that reads both holds it once: there the arm is called
    with a run-time `far`; everywhere else `far` is a compile-time word and each side is its old statements."""
    if not far:
        if disnan(t) or disnan(dof) or not dgt(dof, D64_ZERO):
            return D64_NAN
    if deq(dof, D64_INF):
        if far:
            return d_log_ndtr(dneg(dabs(t)))
        return d_normal_sf2(t)
    var x = dabs(t)
    var t2 = dmul(t, t)
    # the leading power: for the tail where t^2 leaves the float64 range (lane w831: past 1e154 the tail is |t|^-dof, far from
    # 0 at a small dof), for its far logarithm past 1e150 (lane w866)
    var lead = dgt(x, _T_FAR_UP) if far else deq(t2, D64_INF)
    if lead:
        if not far and deq(x, D64_INF):
            return D64_ZERO
        if far:
            var log_y = dsub(dlog(dof), dmul(D64_TWO, dlog(x)))
            log_y = dsub(log_y, sd_log1p(ddiv(ddiv(dof, x), x)))
            return dsub(d_beta_low_log(dmul(D64_HALF, dof), D64_HALF, log_y), _LN2)
        # THE LEADING POWER'S VALUE IN TWO WORDS (lane w982, the note at the imports): it was e^`d_beta_low_log`, whose word,
        # some hundreds, held 2^-52 of itself (a tail of 1e-300 at 1.5 degrees of freedom is at t = 1e200). log y = log dof -
        # 2 log |t| from the two logarithms in two words (two turns of one loop: an Apple kernel holds the logarithm once),
        # a times it, and the shapes' log-gammas, one word, summed to it exactly: e^top (1 + rest).
        var a = dmul(D64_HALF, dof)
        var log_y = D64_ZERO
        var log_y_low = D64_ZERO
        for leg in range(2):  # small-loop(two logarithms)
            var piece_low = D64_ZERO
            var piece = pair_log(dof if leg == 0 else x, piece_low)
            if leg == 0:
                log_y = piece
                log_y_low = piece_low
            else:
                var sum_low = D64_ZERO
                log_y = pair_sum(log_y, dneg(dadd(piece, piece)), sum_low)
                log_y_low = dadd(dsub(log_y_low, dadd(piece_low, piece_low)), sum_low)
        var prod_low = D64_ZERO
        var prod = pair_product(a, log_y, prod_low)
        var top_low = D64_ZERO
        var top = pair_sum(prod, dsub(d_log_gamma_ratio(D64_HALF, a), _d_log_gamma1p(a)), top_low)
        var e = dexp(top)
        if not dgt(e, D64_ZERO):  # (audit w982a: a power past the float64 range, whose low words are no numbers, is 0)
            return D64_ZERO
        return dadd(e, dmul(e, dadd(dadd(top_low, prod_low), dmul(a, log_y_low))))
    comptime if is_apple_gpu():
        # (one site; the pick knows b = 1/2 and upper False: `_d_beta_pick_any`'s STUDENT)
        var core = d_f_ask[True](D64_ONE, dof, t2, True, D_BETA_FAR if far else D_BETA_VALUE)
        return dsub(core, _LN2) if far else core
    else:
        if far:
            # (STUDENT, as the Apple kernel's site above: lambda from the tail's own x and y, where b = 1/2 leaves it no difference
            # of near products; the F law's own lambda is for its two large degrees of freedom)
            return dsub(d_f_ask[True](D64_ONE, dof, t2, True, D_BETA_FAR), _LN2)
        var den = dadd(dof, t2)
        return d_betainc(dmul(D64_HALF, dof), D64_HALF, ddiv(dof, den), ddiv(t2, den))


def d_stdtr(df: D64, t: D64) -> D64:
    """scipy.special.stdtr(df, t): Student's CDF; 0 and 1 at -inf and +inf; NaN for NaN or df <= 0."""
    return d_student_side_ask(df, t, False)


@always_inline
def d_student_side_ask(df: D64, t: D64, far: Bool) -> D64:
    """`d_stdtr` (far False), or the far logarithm of the tail beyond |t| (`d_student_ask`), ONE ARM for an Apple kernel that
    reads both at one site."""
    if not far:
        if disnan(t) or disnan(df) or not dgt(df, D64_ZERO):
            return D64_NAN
    var m = d_student_ask(df, t, far)
    if far:
        return m
    var h = dmul(D64_HALF, m)
    return dsub(D64_ONE, h) if dgt(t, D64_ZERO) else h


def d_stdtrit(df: D64, p: D64) -> D64:
    """scipy.special.stdtrit(df, p): t with stdtr(df, t) = p; -inf at 0, +inf at 1, 0 at 1/2; NaN for NaN, df <= 0 or
    p outside [0, 1]; the normal quantile above 1e17 degrees of freedom (the next term is t^2 / (4 df) of it). The two-sided
    tail u = 2 min(p, 1 - p) is I_x(df/2, 1/2), x = df / (df + t^2), whose log odds are log(df / t^2): t keeps its digits
    where x or 1 - x is 1 to rounding (lane w831: stdtrit(1e10, 0.05), formed from x, had lost nine of them)."""
    if disnan(p) or disnan(df) or not dgt(df, D64_ZERO) or dlt(p, D64_ZERO) or dgt(p, D64_ONE):
        return D64_NAN
    if deq(p, D64_HALF):
        return D64_ZERO
    if deq(p, D64_ZERO):
        return D64_NEG_INF
    if deq(p, D64_ONE):
        return D64_INF
    if dgt(df, _E17):
        return sd_ndtri(p)
    var upper = dgt(p, D64_HALF)
    var u = dmul(D64_TWO, dsub(D64_ONE, p)) if upper else dmul(D64_TWO, p)
    # (lane w982: the log odds in two words, `d_beta_odds_pair`; t is sqrt(df) e^(-l / 2), so half the low word is given back)
    var low = D64_ZERO
    var l = d_beta_odds_pair(dmul(D64_HALF, df), D64_HALF, u, dsub(D64_ONE, u), low)
    if dlt(l, dneg(_FAR_MOVE)):
        # t^2 past e^40 df, where `_d_beta_low_odds` answers the leading term's root (lane w869's bound; it was -700 here before
        # the join): l is log y of y^a / (a B(a, 1/2)) = u, a = df / 2, and by the duplication formula
        # log(a B(a, 1/2)) = 2 log Gamma(1 + a) - log Gamma(1 + df) + df log 2, each with a small a's digits (lane w866: from
        # log Gamma(a + 1/2) - log Gamma(1/2) the sum held 1e-15, and l, the sum over a, 2e-12 at df = 0.001: 1e-12 of t)
        # In two words (lane w982): log u is some hundreds here, and one word of it held 2^-52 |log u| / df of t.
        var a = dmul(D64_HALF, df)
        var scale = dsub(dmul(D64_TWO, _d_log_gamma1p(a)), _d_log_gamma1p(df))
        var level = dlog(u)
        l = _d_root_pair(level, _d_log_lacks(u, level), dadd(dmul(df, _LN2), scale), a, low)
    # WHAT THE LOW WORD COSTS AT EVERY LEVEL (audit w982a): two products and a sum a call, where the search's last step paid a sum and two
    # compares more than it does now; no loop holds them. It is needed at near levels too: l in one word is rounded by up to
    # |l| 2^-53, and half of that is t's: at one degree of freedom and p = 1e-5, l = -20.7 (t = 31,831), 8.9e-16, four of t's last
    # places, which the step has found and the sum threw away.
    var t = dmul(dsqrt(df), dexp(dneg(dmul(D64_HALF, l))))
    t = dsub(t, dmul(t, dmul(D64_HALF, low)))
    return t if upper else dneg(t)


def d_t_logpdf(df: D64, z: D64) -> D64:
    """log of Student's density: log Gamma((df + 1)/2) - log Gamma(df/2) - log(df pi)/2 - (df + 1)/2 log1p(z^2/df);
    the normal's at an infinite df."""
    if deq(df, D64_INF):
        return d_norm_logpdf(z)
    var a = dmul(D64_HALF, df)
    var head = dsub(d_log_gamma_ratio(a, D64_HALF), dmul(D64_HALF, dlog(dmul(df, _PI))))
    var square = dmul(z, z)
    if deq(square, D64_INF):
        # |z| past 1.3e154: log(1 + z^2 / df) from log |z| (lane w866: the square was +inf and the density 0, which at a
        # small df is 1e-204 at 1e200). -inf at an infinite z still
        var az = dabs(z)
        var far = dadd(dsub(dmul(D64_TWO, dlog(az)), dlog(df)), sd_log1p(ddiv(ddiv(df, az), az)))
        return dsub(head, dmul(dadd(a, D64_HALF), far))
    return dsub(head, dmul(dadd(a, D64_HALF), sd_log1p(ddiv(square, df))))


# ================================================================ the p-values of a symmetric statistic


@always_inline
def _d_half_sf(x: D64, two: D64) -> D64:
    """P(X > x) of a symmetric distribution from `two` = P(|X| > |x|)."""
    var h = dmul(D64_HALF, two)
    if dge(x, D64_ZERO):
        return h
    return dsub(D64_ONE, h)


def d_tail_p(x: D64, two: D64, alt: Int) -> D64:
    """The p-value of statistic x under the alternative from its two-sided tail `two`, clipped to [0, 1] (SciPy's
    `_get_pvalue`: 'less' the CDF, 'greater' the survival function, 'two-sided' twice the survival of |x|)."""
    if disnan(two) or disnan(x):
        return D64_NAN
    var pv = two
    if alt == D_TAIL_GREATER:
        pv = _d_half_sf(x, two)
    elif alt == D_TAIL_LESS:
        pv = _d_half_sf(dneg(x), two)
    if dgt(pv, D64_ONE):
        pv = D64_ONE
    if dlt(pv, D64_ZERO):
        pv = D64_ZERO
    return pv


def d_normal_p(z: D64, alt: Int) -> D64:
    """The normal approximation's p-value of z (NaN for NaN, 0 or 1 at an infinite z)."""
    if disnan(z):
        return D64_NAN
    return d_tail_p(z, d_normal_sf2(z), alt)


def d_student_p(t: D64, dof: D64, alt: Int) -> D64:
    """Student's p-value of t with `dof` degrees of freedom (NaN for NaN or dof <= 0)."""
    var two = d_student_sf2(dof, t)
    if disnan(two):
        return D64_NAN
    return d_tail_p(t, two, alt)


# ================================================================ chi-square, F and gamma tails


def d_chdtr(v: D64, x: D64) -> D64:
    """scipy.special.chdtr(v, x) = gammainc(v / 2, x / 2)."""
    return d_gammainc(dmul(D64_HALF, v), dmul(D64_HALF, x))


def d_chdtrc(v: D64, x: D64) -> D64:
    """scipy.special.chdtrc(v, x) = gammaincc(v / 2, x / 2)."""
    return d_gammaincc(dmul(D64_HALF, v), dmul(D64_HALF, x))


def d_chdtri(v: D64, p: D64) -> D64:
    """scipy.special.chdtri(v, p): x with chdtrc(v, x) = p, 2 gammainccinv(v / 2, p)."""
    return dmul(D64_TWO, d_gammainccinv(dmul(D64_HALF, v), p))


def d_chi2_sf(stat: D64, dof: D64) -> D64:
    """P(chi2_dof > stat) for the statistics tests: 1 for a statistic that is not positive (or NaN) or dof < 1
    (core/tails64.mojo `chi2_sf`)."""
    if not dgt(stat, D64_ZERO) or dlt(dof, D64_ONE):
        return D64_ONE
    return d_upper_gamma_q(dmul(D64_HALF, dof), dmul(D64_HALF, stat))


@always_inline
def _d_f_bad(dfn: D64, dfd: D64, x: D64) -> Bool:
    return disnan(dfn) or disnan(dfd) or disnan(x) or not dgt(dfn, D64_ZERO) or not dgt(dfd, D64_ZERO)


def d_fdtr(dfn: D64, dfd: D64, x: D64) -> D64:
    """scipy.special.fdtr(dfn, dfd, x): I_{w / (w + dfd)}(dfn / 2, dfd / 2), w = dfn x, the complement dfd / (w + dfd)
    formed directly; 1 at an infinite x; NaN for NaN, a degree of freedom not positive or x < 0."""
    if _d_f_bad(dfn, dfd, x) or dlt(x, D64_ZERO):
        return D64_NAN
    var w = dmul(dfn, x)
    if deq(w, D64_INF):
        return D64_ONE
    var den = dadd(w, dfd)
    var a = dmul(D64_HALF, dfn)
    var b = dmul(D64_HALF, dfd)
    # an infinite degree of freedom: P(a, w / 2) at an infinite dfd, Q(b, dfd / (2 x)) at an infinite dfn. ONE SITE on every column
    # (lane w953 round 5; the note at the imports: in an Apple kernel the two were two sites of some 144,000 and 184,000)
    var first = deq(dfd, D64_INF)
    if first or deq(dfn, D64_INF):
        return d_gamma_side(a if first else b, dmul(D64_HALF, w) if first else ddiv(dmul(D64_HALF, dfd), x), not first)
    var hi = ddiv(dfd, den)
    return d_beta_side_lam(a, b, ddiv(w, den), hi, False, d_f_lam(a, hi, x))  # (`d_f_ask`'s value: the law's own lambda)


def d_fdtrc(dfn: D64, dfd: D64, x: D64) -> D64:
    """scipy.special.fdtrc(dfn, dfd, x): I_{dfd / (dfd + w)}(dfd / 2, dfn / 2), w = dfn x; 0 at an infinite x."""
    if _d_f_bad(dfn, dfd, x) or dlt(x, D64_ZERO):
        return D64_NAN
    var w = dmul(dfn, x)
    if deq(w, D64_INF):
        return D64_ZERO
    var den = dadd(w, dfd)
    var a = dmul(D64_HALF, dfn)
    var b = dmul(D64_HALF, dfd)
    # (an infinite degree of freedom: `d_fdtr`'s row, the other side)
    var first = deq(dfd, D64_INF)
    if first or deq(dfn, D64_INF):
        return d_gamma_side(a if first else b, dmul(D64_HALF, w) if first else ddiv(dmul(D64_HALF, dfd), x), first)
    var hi = ddiv(dfd, den)
    return d_beta_side_lam(b, a, hi, ddiv(w, den), False, dneg(d_f_lam(a, hi, x)))


def _d_f_quantile(dfn: D64, dfd: D64, p: D64, q: D64) -> D64:
    """x with fdtr(dfn, dfd, x) = p and fdtrc = q, dfn, dfd > 0 finite, 0 < p, q < 1, p + q = 1 (the smaller one exact):
    u = w / (w + dfd) solves I_u(dfn/2, dfd/2) = p, solved over its log odds, log(dfn x / dfd), on the smaller of p and q, so x
    keeps its digits where u or 1 - u is 1 to rounding (lane w831), and where the odds themselves leave the float64 range and x
    does not (lane w867)."""
    # (lane w982: the log odds in two words, `d_beta_odds_pair`; x is e^l times a unit, so the low word is given back whole,
    # and past 700 with it what the sum of l and the unit's logarithm, some hundreds, rounds away)
    var low = D64_ZERO
    var l = d_beta_odds_pair(dmul(D64_HALF, dfn), dmul(D64_HALF, dfd), p, q, low)
    var unit = ddiv(dfd, dfn)
    var v: D64
    if dgt(dabs(l), _SEVEN_HUNDRED):
        var sum_low = D64_ZERO
        v = dexp(pair_sum(l, dlog(unit), sum_low))
        low = dadd(low, sum_low)
    else:
        v = dmul(unit, dexp(l))
    return dadd(v, dmul(v, low))


def d_fdtri(dfn: D64, dfd: D64, p: D64) -> D64:
    """scipy.special.fdtri(dfn, dfd, p): x with fdtr(dfn, dfd, x) = p; 0 at p = 0, +inf at 1; NaN for NaN, a degree
    of freedom not positive and finite, or p outside [0, 1]."""
    if _d_f_bad(dfn, dfd, p) or deq(dfn, D64_INF) or deq(dfd, D64_INF) or dlt(p, D64_ZERO) or dgt(p, D64_ONE):
        return D64_NAN
    if deq(p, D64_ZERO):
        return D64_ZERO
    if deq(p, D64_ONE):
        return D64_INF
    return _d_f_quantile(dfn, dfd, p, dsub(D64_ONE, p))


def d_fdtri_c(dfn: D64, dfd: D64, q: D64) -> D64:
    """x with fdtrc(dfn, dfd, x) = q (stats.f.isf); +inf at q = 0, 0 at 1."""
    if _d_f_bad(dfn, dfd, q) or deq(dfn, D64_INF) or deq(dfd, D64_INF) or dlt(q, D64_ZERO) or dgt(q, D64_ONE):
        return D64_NAN
    if deq(q, D64_ZERO):
        return D64_INF
    if deq(q, D64_ONE):
        return D64_ZERO
    return _d_f_quantile(dfn, dfd, dsub(D64_ONE, q), q)


def d_gdtr(a: D64, b: D64, x: D64) -> D64:
    """scipy.special.gdtr(a, b, x) = gammainc(b, a x) (a the rate, b the shape); NaN for x < 0 or a < 0."""
    if disnan(a) or disnan(x) or dlt(x, D64_ZERO) or dlt(a, D64_ZERO):
        return D64_NAN
    return d_gammainc(b, dmul(a, x))


def d_gdtrc(a: D64, b: D64, x: D64) -> D64:
    """scipy.special.gdtrc(a, b, x) = gammaincc(b, a x)."""
    if disnan(a) or disnan(x) or dlt(x, D64_ZERO) or dlt(a, D64_ZERO):
        return D64_NAN
    return d_gammaincc(b, dmul(a, x))


# ================================================================ the log densities of the distributions


def d_gamma_logpdf(a: D64, x: D64) -> D64:
    """log of the gamma density x^(a-1) e^-x / Gamma(a) (a > 0): the prefix less log x; at x = 0, +inf (a < 1),
    0 (a = 1) or -inf (a > 1); -inf below 0 and at +inf."""
    var end = D64_ZERO
    if d_gamma_logpdf_end(a, x, end):
        return end
    return dsub(_d_gamma_log_front(a, x), dlog(x))


@always_inline
def d_gamma_logpdf_end(a: D64, x: D64, mut value: D64) -> Bool:
    """Whether x is an end of the gamma density's support or outside it, and then `d_gamma_logpdf`'s word there."""
    if dlt(x, D64_ZERO) or deq(x, D64_INF):
        value = D64_NEG_INF
        return True
    if deq(x, D64_ZERO):
        if dlt(a, D64_ONE):
            value = D64_INF
        else:
            value = D64_ZERO if deq(a, D64_ONE) else D64_NEG_INF
        return True
    return False


def d_chi2_logpdf(k: D64, x: D64) -> D64:
    """log of the chi-square density: the gamma's at (k/2, x/2) less log 2."""
    return dsub(d_gamma_logpdf(dmul(D64_HALF, k), dmul(D64_HALF, x)), _LN2)


def d_beta_logpdf(a: D64, b: D64, x: D64) -> D64:
    """log of the beta density x^(a-1) (1-x)^(b-1) / B(a, b): the prefix less log x and log(1 - x); at 0, +inf (a < 1),
    log b (a = 1) or -inf; at 1, the same with a and b exchanged; -inf outside [0, 1]."""
    return d_beta_law_ask(a, b, x, False, D_BETA_FRONT)


@always_inline
def d_beta_law_ask(a: D64, b: D64, x: D64, upper: Bool, ask: Int) -> D64:
    """THE BETA LAW AT ONE SITE (the note at the imports; lane w953 round 3), a and b finite and positive:
      D_BETA_FRONT  `d_beta_logpdf`: the statements that function had (its edges at 0, 1 and outside included);
      D_BETA_VALUE  for 0 < x < 1 the CDF I_x(a, b), or for `upper` its complement: what `d_betainc_pub` / `d_betaincc_pub`
                    come to at such shapes, `d_betainc` / `d_betaincc` at (x, 1 - x);
      D_BETA_FAR    for 0 < x < 1 the logarithm of that tail where it is below 1e-300: `d_log_beta_far` at (a, b, x, 1 - x),
                    or for `upper` at (b, a, 1 - x, x).
    In an Apple kernel `ask` is a run-time word and the incomplete beta, its continued fraction and its prefix stand once
    (`d_beta_ask`); everywhere else it is a compile-time word and each ask is its function's call.
    x IS THE DATUM (lane w961): y = 1 - x is rounded below x = 1/2, and lambda = a y - b x out of that y was off by
    a 2^-54, sigma / 37 rounding errors of a far logarithm at two large shapes (sigma^2 = a b / (a + b)). The incomplete
    beta is handed what a y lacks (`D_LAM_ADD`, `d_beta_lacks`: three operations a call, 0 from x = 1/2 on); the other
    side's shapes read its negative."""
    if ask == D_BETA_FRONT:
        if dlt(x, D64_ZERO) or dgt(x, D64_ONE):
            return D64_NEG_INF
        if deq(x, D64_ZERO):
            if dlt(a, D64_ONE):
                return D64_INF
            return dlog(b) if deq(a, D64_ONE) else D64_NEG_INF
        if deq(x, D64_ONE):
            if dlt(b, D64_ONE):
                return D64_INF
            return dlog(a) if deq(b, D64_ONE) else D64_NEG_INF
    var y = dsub(D64_ONE, x)
    var lacks = d_beta_lacks(a, x, y)
    var core: D64
    comptime if is_apple_gpu():
        var swap = upper and ask == D_BETA_FAR
        core = d_beta_ask[False, D_LAM_ADD](b if swap else a, a if swap else b, y if swap else x, x if swap else y,
                                            upper and ask == D_BETA_VALUE, ask, dneg(lacks) if swap else lacks)
    else:
        if ask == D_BETA_FRONT:
            core = d_beta_log_front_add(a, b, x, y, lacks)
        elif ask == D_BETA_FAR:
            core = d_log_beta_far_add(b, a, y, x, dneg(lacks)) if upper else d_log_beta_far_add(a, b, x, y, lacks)
        else:
            core = d_beta_side_add(a, b, x, y, upper, lacks)
    if ask == D_BETA_FRONT:
        var lx = sd_log1p_core(dneg(y)) if dgt(x, D64_HALF) else dlog(x)
        var ly = sd_log1p_core(dneg(x)) if dgt(y, D64_HALF) else dlog(y)
        return dsub(dsub(core, lx), ly)
    return core


def d_f_logpdf(dfn: D64, dfd: D64, x: D64) -> D64:
    """log of the F density: with u = w / (w + dfd), v = dfd / (w + dfd), w = dfn x, the beta prefix of (dfn/2, dfd/2)
    at (u, v) less log x (the Jacobian cancels the rest); at 0, +inf (dfn < 2), 0 (dfn = 2) or -inf; -inf below 0."""
    return d_f_ask(dfn, dfd, x, False, D_BETA_FRONT)


#: `d_f_ask`'s far logarithm: beside an end of the float64 range of dfn x, 200 octaves are taken out of x (2^-200, and
#: 200 log 2)
comptime _F_FAR_UP = bitcast[DType.uint64](Float64(1.0e300))
comptime _F_FAR_LOW = bitcast[DType.uint64](Float64(1.0e-300))
comptime _F_OCTAVES_DOWN = bitcast[DType.uint64](Float64(6.223015277861142e-61))
comptime _F_LOG_OCTAVES = bitcast[DType.uint64](Float64(138.62943611198907))
#: `d_student_ask`: from here on the far tail is taken as its leading power
comptime _T_FAR_UP = bitcast[DType.uint64](Float64(1.0e150))


@always_inline
def d_f_far_shift(x: D64, dfn: D64, dfd: D64, upper: Bool, mut out_of: D64) -> D64:
    """The far logarithm's argument: x, or where dfn x is beside an end of the float64 range x with 200 octaves taken out, and
    then into `out_of` what that takes out of the logarithm (the tail is its leading power there, x^(dfn / 2) or
    x^(-dfd / 2)). The statements core/contin_d64.mojo `_f_far_log_side` had, which calls this now."""
    var w = dmul(dfn, x)
    if upper:
        if dgt(w, _F_FAR_UP):
            out_of = dneg(dmul(dmul(D64_HALF, dfd), _F_LOG_OCTAVES))
            return dmul(x, _F_OCTAVES_DOWN)
    else:
        if dlt(w, _F_FAR_LOW):
            out_of = dneg(dmul(dmul(D64_HALF, dfn), _F_LOG_OCTAVES))
            return ddiv(x, _F_OCTAVES_DOWN)
    return x


@always_inline
def d_f_ask[STUDENT: Bool = False](dfn: D64, dfd: D64, x_in: D64, upper: Bool, ask: Int) -> D64:
    """THE F LAW AT ONE SITE (the note at the imports; lane w953 round 3), dfn and dfd finite and positive:
      D_BETA_FRONT  `d_f_logpdf`: the statements that function had (its edges at 0, below it and at infinity included);
      D_BETA_VALUE  for x > 0 the CDF, or for `upper` the survival function: what `d_fdtr` / `d_fdtrc` come to at finite
                    degrees of freedom, I at (dfn / 2, dfd / 2, w / (w + dfd), dfd / (w + dfd)), w = dfn x, or the same with
                    the shapes and the arguments exchanged;
      D_BETA_FAR    for x > 0 the logarithm of that tail where it is below 1e-300 (core/contin_d64.mojo `_f_far_log_side`
                    at nc = 0): `d_log_beta_far` at those arguments, x first through `d_f_far_shift`.
    STUDENT (compile time): Student's tail, dfn = 1 and `upper` (`_d_beta_pick_any`). In an Apple kernel `ask` is a run-time
    word and the incomplete beta stands once; everywhere else each ask is its function's call."""
    if ask == D_BETA_FRONT:
        if dlt(x_in, D64_ZERO) or deq(x_in, D64_INF):
            return D64_NEG_INF
        if deq(x_in, D64_ZERO):
            if dlt(dfn, D64_TWO):
                return D64_INF
            return D64_ZERO if deq(dfn, D64_TWO) else D64_NEG_INF
    var out_of = D64_ZERO
    var x = x_in
    if ask == D_BETA_FAR:
        x = d_f_far_shift(x_in, dfn, dfd, upper, out_of)
    var w = dmul(dfn, x)
    if ask == D_BETA_VALUE and deq(w, D64_INF):
        return D64_ZERO if upper else D64_ONE
    var den = dadd(w, dfd)
    var a = dmul(D64_HALF, dfn)
    var b = dmul(D64_HALF, dfd)
    var lo = ddiv(w, den)
    var hi = ddiv(dfd, den)
    var core: D64
    comptime if STUDENT:
        # (b = 1/2: lambda from the tail's own x and y, `D_LAM_NONE`; the statements of `d_student_ask`'s other columns)
        comptime if is_apple_gpu():
            core = d_beta_ask[True](b if upper else a, a if upper else b, hi if upper else lo, lo if upper else hi, False, ask)
        else:
            if ask == D_BETA_FRONT:
                core = d_beta_log_front(a, b, lo, hi)
            elif ask == D_BETA_FAR:
                core = d_log_beta_far(b, a, hi, lo) if upper else d_log_beta_far(a, b, lo, hi)
            else:
                core = d_betainc(b, a, hi, lo) if upper else d_betainc(a, b, lo, hi)
    else:
        # THE LAW'S OWN lambda (lane w961, `D_LAM_GIVEN`): a hi - b lo is dfn dfd (1 - x) / (2 den) = a hi (1 - x), a product
        # with no difference but 1 - x; the upper tail's shapes, exchanged, read its negative. Three operations a call.
        var lam = d_f_lam(a, hi, x)
        comptime if is_apple_gpu():
            core = d_beta_ask[False, D_LAM_GIVEN](b if upper else a, a if upper else b, hi if upper else lo,
                                                  lo if upper else hi, False, ask, dneg(lam) if upper else lam)
        else:
            if ask == D_BETA_FRONT:
                core = d_beta_log_front_lam(a, b, lo, hi, lam)
            elif ask == D_BETA_FAR:
                core = d_log_beta_far_lam(b, a, hi, lo, dneg(lam)) if upper else d_log_beta_far_lam(a, b, lo, hi, lam)
            else:
                core = d_beta_side_lam(b, a, hi, lo, False, dneg(lam)) if upper else d_beta_side_lam(a, b, lo, hi, False, lam)
    if ask == D_BETA_FRONT:
        return dsub(core, dlog(x))
    if ask == D_BETA_FAR:
        return dadd(out_of, core)
    return core


@always_inline
def d_f_lam(a: D64, hi: D64, x: D64) -> D64:
    """The F law's lambda at x: a hi (1 - x), a = dfn / 2 and hi = dfd / (dfn x + dfd) (`d_f_ask`, `d_fdtr`, `d_fdtrc`: one
    statement, so the law and the special functions hold the same words)."""
    return dmul(dmul(a, hi), dsub(D64_ONE, x))


# ================================================================ float32 callers


@always_inline
def d_gammaincc_f32(a: Float32, x: Float32) -> Float32:
    """Q(a, x) of float32 arguments (the scorecard's Wald and likelihood-ratio tails, the spatial autocorrelation's
    normal tail, the feature-selection chi-square p-values): `d_gammaincc`, rounded once."""
    return sd_round_f32(d_gammaincc(dfrom_f32(a), dfrom_f32(x)))


@always_inline
def d_fdtrc_f32(dfn: Float32, dfd: Float32, x: Float32) -> Float32:
    """fdtrc of float32 arguments with FINITE degrees of freedom (the feature-selection F p-values, whose degrees of freedom
    are counts: x_prep/stats.mojo `f_sf`, x_prep/select_blocked.mojo, x_prep/select_fast.mojo): `d_fdtrc`'s statements at
    finite degrees of freedom, the F law's one site (`d_f_ask`), rounded once; NaN for NaN, a degree of freedom that is not
    positive and finite, or x < 0.
    WITHOUT THE GAMMA LAW (lane w961): `d_fdtrc` answers an infinite degree of freedom by Q or P of the gamma law, a whole
    second routine (Temme's expansion with it) that an Apple kernel holds inlined beside the incomplete beta: f_regression's
    five final units were 720,000 instructions each, some 150,000 of them for degrees of freedom no count can be. The same
    words for every finite degree of freedom, on every column; an infinite one, which no caller forms, is NaN here on every
    column (it was the gamma law's tail)."""
    var n = dfrom_f32(dfn)
    var d = dfrom_f32(dfd)
    var v = dfrom_f32(x)
    if _d_f_bad(n, d, v) or dlt(v, D64_ZERO) or deq(n, D64_INF) or deq(d, D64_INF):
        return sd_round_f32(D64_NAN)
    return sd_round_f32(d_f_ask(n, d, v, True, D_BETA_VALUE))
