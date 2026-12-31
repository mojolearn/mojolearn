# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAWS WHOSE TAILS ARE AN INTEGRAL OR A FINITE SUM (lane w808, 2026-12-23): the bodies that rows LAW_IRWINHALL ..
LAW_DPARETO_LOGNORM of core/contin_laws.mojo call, over binary64 words. That file holds their domains, supports and row numbers.

ONE RULE FOR THE INTEGRALS (`line_log_integral`): the integral of e^g(u) over the real line by the trapezoid rule from the
peak of g outwards, for a g that rises once and falls. The variable is chosen so that the integrand is analytic for
|Im u| < pi / 2: the step is at most 1 / 8, where the rule errs by e^(-2 pi (pi / 2) 8) of its size, and at most half of the distance
at which the integrand has lost a factor e^(1/2) (a normal peak then errs by e^-79). Every term is positive, so a small tail keeps its
digits.
  geninvgauss        e^b K_p(b) as the integral of e^(p u - b (cosh u - 1)) / 2; the upper tail at v = x + e^u; the lower one is the upper
                     tail of 1 / X, the law at -p
  genhyperbolic      a normal law of mean b V and variance V, V a generalized inverse Gaussian: the upper tail is the mean of
  and norminvgauss   Phi((b V - x) / sqrt V), over log V; the lower one is the law at -b (norminvgauss is genhyperbolic at p = -1/2)
  gausshyper         over the log odds of t in x' = x t; the upper tail is the lower one of 1 - X, the law at (b, a, c, -z / (1 + z))
  studentized_range  the range of k normal values (over the largest value) under the law of log s; its upper tail from the
                     complement of each factor, never 1 less the other tail

levy_stable AND landau BY NOLAN'S INTEGRALS (Nolan 1997): with h(t) = z^(alpha / (alpha - 1)) V(t) monotone on (0, L), the tails are the
integrals of e^-h and 1 - e^-h and the density that of h e^-h. The range is cut where h = 1 and each side is taken by the
tanh-sinh rule from the cut to where its integrand ends, over the logarithm of the distance in units of the transition's width
(`_stable_integral`, `_stable_side`), so a transition however narrow is resolved: about 1e-13 relative where alpha is
not near 1 and at alpha = 1 (there 1e-10 of the density where |x| / |beta| is between 1e4 and 1e7: log h is then a difference of terms
that large), and about 1e-15 / |alpha - 1| near it, where the parameters themselves are that ill-conditioned. (Lane w825: over the
distance itself the nodes next to a narrow transition stood by equal ratios of the whole side: levy_stable.sf(1e8, 1.5, 0) erred
by 2.5e-3 of itself, landau's distribution function by 1e-10.) alpha = 2 is
the normal law of variance 2, alpha = 1 with beta = 0 the Cauchy law, alpha = 1 / 2 with beta = 1 or -1 the Levy law: exact. landau is
alpha = 1, beta = 1.

FINITE SUMS
  irwinhall   up to n = 64 the B-spline recurrence, a sum of positive terms; above it the inversion integral of the generating
              function on the line through (or near) its saddle point: the trapezoid rule there is the law's own mass at
              x + L, x + 2 L .. beside x, and L is forty deviations
  ksone       Smirnov's sum (core/special_dist_d64.mojo) and, for a small lower tail, its complement by Abel's identity; for n above
              10^6 Smirnov's expansion through n^(-3/2) or the integral of the sum's terms (`_smirnov_long`)
  kstwo       exact at every n: the matrix of Marsaglia, Tsang and Wang (2003) applied to a vector n times for n x up to 16, the
              same law as a sum over the zeros of its killed process's scale function above that (`_ks_modes`: some twelve closed
              terms, right to e^(-2.09 n x), where SciPy takes Pelz and Good's expansion, whose error is of the order n^-2: its
              values are no reference), and twice Smirnov's sum less the paths that leave on both sides in the far tail
  dpareto_lognorm  closed, by Mills' ratios whose differences are of one sign

No allocation, no launch, no state: bodies that inline into the host loop and every kernel.
"""
from std.memory import bitcast
from std.sys.info import is_apple_gpu
from core.atan_d64 import datan_pos, datan2_words
from core.contin_d64 import (
    _cauchy_low, _is_narrow, _log1p_square, _log_narrow_mass, _log_normal_mass, _power_end, chi_exponent, chi_log_norm,
)
from core.hyperbolic_d64 import _asinh, _sinh
from core.d64_math import d_horner, dcospi, dlgamma, dsinpi, dtanpi
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dexp, dlog, dsqrt,
    dneg, dabs, deq, dgt, dge, dlt, dle, disnan, dfrom_int, dto_int, dfloor, dmax, dmin,
)
from core.special_bessel_d64 import _hypotenuse
from core.special_d64 import sd_erf, sd_expit, sd_expm1, sd_gammaln, sd_log1mexp, sd_log1p, sd_logaddexp, sd_ndtr, sd_softplus
from core.special_dist_d64 import smirnov_sum
from core.tails_d64 import (
    D_BETA_FAR, D_BETA_FRONT, D_BETA_VALUE, _d_log1pmx, _d_stirling_tail, d_log_gamma_ratio, d_log_ndtr, d_mills_series,
    d_norm_logpdf, d_normal_sf2,
)

comptime _PI = UInt64(0x400921FB54442D18)
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime _TWO_PI = bitcast[DType.uint64](Float64(6.283185307179586))
comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)
comptime _LOG_PI = bitcast[DType.uint64](Float64(1.1447298858494002))
comptime _LOG_HALF_PI = bitcast[DType.uint64](Float64(0.4515827052894549))
comptime _LOG_SQRT_2PI = UInt64(0x3FED67F1C864BEB5)
comptime _SQRT2 = bitcast[DType.uint64](Float64(1.4142135623730951))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _TEN = bitcast[DType.uint64](Float64(10.0))
comptime _TWELVE = bitcast[DType.uint64](Float64(12.0))
comptime _THIRTY = bitcast[DType.uint64](Float64(30.0))
comptime _FORTY = bitcast[DType.uint64](Float64(40.0))
comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _EIGHTH = bitcast[DType.uint64](Float64(0.125))
comptime _SIXTEENTH = bitcast[DType.uint64](Float64(0.0625))
comptime _TWENTIETH = bitcast[DType.uint64](Float64(0.05))
comptime _E_150 = bitcast[DType.uint64](Float64(1.0e-150))
comptime _E_300_LOW = bitcast[DType.uint64](Float64(1.0e-300))
comptime _E_17_LOW = bitcast[DType.uint64](Float64(1.0e-17))
comptime _E_300_UP = bitcast[DType.uint64](Float64(1.0e300))
comptime _LEVEL = bitcast[DType.uint64](Float64(41.5))  # e^-41.5 = 1e-18
#: caps of loops that end by their own rule
comptime _CLIMBS = 400
comptime _NODES = 40000

#: the tanh-sinh rule's nodes t = j / 16 (core/contin_laws_moments.mojo's module note states its error)
comptime QUANTILE_LOW = 97
comptime QUANTILE_HIGH = 52


@always_inline
def quantile_node(j: Int) -> SIMD[DType.uint64, 2]:
    """Node j of the tanh-sinh rule on [0, 1]: s, to its own digits below 1/2, and its weight (to be divided by their sum). 1 - s
    is node -j's s."""
    var e = dexp(dmul(_SIXTEENTH, dfrom_int(j)))
    var back = ddiv(D64_ONE, e)
    var fall = dexp(dneg(dmul(_HALF_PI, dabs(dsub(e, back)))))
    var near = ddiv(D64_ONE, dadd(D64_ONE, fall))
    var rest = dmul(fall, near)
    return SIMD[DType.uint64, 2](rest if j < 0 else near, dmul(dadd(e, back), dmul(near, rest)))


# ================================================================ the integrands over the real line

#: the logarithm of what is integrated, its parameters p1 .. p5: `_line_term`'s up to LT_RANGE_PDF, closed; `_nested_term`'s from
#: LT_STUDENT_CDF on, each of whose values is an integral of the first kind (never the other way: no function here calls back)
# (lanes w831 and w836: the first three as squares, their exponents' largest value, -p2, taken out: at a b of a million the terms
# and the normalizer were each of the size b and their difference kept ten digits, at 1e8 eight. Each square is formed from the
# small quantity itself, e^|u| - 1 or v - 1, never from a difference of rounded values next to 1)
comptime LT_BESSEL = 0       # p1 u - p2 (cosh u - 1)
comptime LT_GIG_UPPER = 1    # (p1 - 1) log v - p2 (v - 1)^2 / (2 v) + u, v = p3 + e^u
comptime LT_MIX_UPPER = 2    # p1 u - (e^(-u / 2) - p2 e^(u / 2))^2 / 2 + log Phi((p3 e^u - p4) e^(-u / 2)), p2 = sqrt(a^2 - b^2)
comptime LT_GAUSS_LOWER = 3  # a log x' + (b - 1) log(1 - x') - c log(1 + z x') + log(1 - t), x' = p5 t, t = expit u
comptime LT_RANGE_CDF = 4    # log phi(u) + (k - 1) log(Phi(u) - Phi(u - w)), p1 = k, p2 = w
comptime LT_RANGE_SF = 5     # log phi(u) + (k - 1) log Phi(u) + log(1 - (1 - Phi(u - w) / Phi(u))^(k - 1))
comptime LT_RANGE_PDF = 6    # log phi(u) + log phi(u - w) + (k - 2) log(Phi(u) - Phi(u - w))
comptime LT_STUDENT_CDF = 7  # the three above at w = q e^u under the law of log s, p1 = k, p2 = df, p3 = q
comptime LT_STUDENT_SF = 8
comptime LT_STUDENT_PDF = 9
comptime LT_RANGE_MOMENT = 10  # p2 u + log(the range's density at e^u e^u), p1 = k
# (lane w834) the first three at an order above 1, over s = u less the peak u0 = asinh(p / b) of p u - b (cosh u - 1) and with its value there
# taken out: what is left is E(s) = -|p| (e^(+-s) - 1 -+ s) - r (cosh s - 1), + for p > 0, r = b^2 / (C + |p|), C = sqrt(p^2 + b^2)
# (`_past_peak`), of one sign. As p u and the powers p log x they were of the size p, and their difference kept nine digits at 1e6
comptime LT_BESSEL_PEAK = 11   # E(s), p1 = |p|, p2 = r
comptime LT_GIG_PEAK = 12      # E(log(v / M)) + u - log v, v = p3 + e^u, p1 = p, p2 = r, p4 = M the mode of v
comptime LT_MIX_PEAK = 13      # E(s) + log Phi((p3 v - p4) / sqrt v), v = p5 e^s, p1 = p, p2 = r
comptime LT_SMIRNOV = 14        # Smirnov's term at j = n (1 - x) expit u, p1 = n, p2 = x, less `_d_stirling_tail`(n)
comptime LT_SMIRNOV_SLOPE = 15  # minus its slope in x
# (lane w866) LT_MIX_PEAK and LT_MIX_UPPER where b and x are of one sign and the normal factor is a step that may be narrower than
# the rest of the integrand (`_mix_cliff`). There b V = x at one place, log V = p3, and the factor's argument is K sinh(t / 2) at the
# distance t from it, K = p4 = 2 sqrt(b x) with b's sign, |K| >= 8. The variable is q with K sinh(t / 2) = sinh q: the argument is
# sinh q itself, of unit width whatever K is, and t moves by at most 2 a unit of q, by 2 / |K| beside the step. (The rule over
# log V itself saw the step only where a node fell on it: 1.2e-2 of genhyperbolic(1, 1e6, 999000)'s tail at its median; and at
# x = 1e70 of a law with b = a the step is 1e-35 wide, the peak's search ended on a step of 1e-15 and the tail was 1e-9 of itself.
# Lane w870: t was (2 / K) sinh q, which has no bound on its steps: a rest of unit width a distance L from the step had nodes L / 8
# apart.)
comptime LT_MIX_PEAK_CLIFF = 16   # E(p3 + t) + log Phi(sinh q) + log |dt / dq|, p1 = p, p2 = r
comptime LT_MIX_UPPER_CLIFF = 17  # p1 (p3 + t) - (e^(-(p3 + t) / 2) - p2 e^((p3 + t) / 2))^2 / 2 + the same two
#: (lane w1002) in an Apple kernel, the one of the four LT_MIX_ terms of a tail's two sides `peak` and `cliff` (`_mix_term`): genhyperbolic's tail
#: took one of four integrals, and each held the logarithm of Phi and the rule again (its quantile kernels were 855,000 instructions)
comptime LT_MIX_ANY = 18


@always_inline
def gig_away(past: D64, v: D64, b: D64) -> D64:
    """b (v + 1 / v) / 2 - b, v > 0, as b past^2 / (2 v), past = v - 1 handed in to its own digits (a v = p3 + e^u next to 1 has
    rounded e^u away; 1 - 1 / v would cancel there too): the digits stay where b is large and v near 1, and it is infinite at
    both ends (past / v is inf / inf at an infinite v)."""
    return dmul(dmul(D64_HALF, b), dmul(past, ddiv(past, v))) if dlt(v, D64_INF) else D64_INF


@always_inline
def _cosh_less_one(u: D64) -> D64:
    """cosh u - 1 = m^2 / (2 (1 + m)), m = e^|u| - 1, as (m / 2) / (1 + 1 / m): 0 at 0, inf at a far u. (Lane w866: it was
    (m / 2) (1 - 1 / (1 + m)), whose difference holds 1e-16 / m of itself and is 0 below m = 1e-16: an integrand as narrow as
    that, the Bessel function's at an argument past 1e32, was a plateau 2e-16 wide; genhyperbolic's density at 1e70 was e^44
    too large, and at an argument of 1e12 the exponent had lost six digits.)"""
    var m = sd_expm1(dabs(u))
    return ddiv(dmul(D64_HALF, m), dadd(D64_ONE, ddiv(D64_ONE, m)))


@always_inline
def _past_peak(s: D64, p: D64, r: D64) -> D64:
    """E(s) of the list above, 0 at s = 0 and below it elsewhere, s finite."""
    var half = dmul(D64_HALF, s)
    var fall = chi_exponent(dabs(p), half if dgt(p, D64_ZERO) else dneg(half))
    return dsub(fall, dmul(r, _cosh_less_one(s))) if dgt(r, D64_ZERO) else fall


@always_inline
def _log_quotient(v: D64, gap: D64, m: D64) -> D64:
    """log(v / m), gap = v - m: from the gap where v is near m."""
    var q = ddiv(v, m)
    return dlog(q) if dlt(q, D64_HALF) or dgt(q, D64_TWO) else sd_log1p(ddiv(gap, m))


@always_inline
def _range_mass(u: D64, below: D64, w: D64) -> D64:
    """log(Phi(u) - Phi(u - w)), `below` = u - w. Where [u - w, u] is narrow it is formed from w itself: u - w holds w to 1e-16 of |u| only,
    so the mass of a range below 1e-10 had some digits and that of one below 1e-16 was 0 or a step of u's own words. The cdf fell as
    q^k for q^(k - 1) there, and beside a jump of the integrand the search has no step at which it settles: it ends after _CLIMBS
    halvings with a step below its place's own words, and the rule reads one point _NODES times to either side, an integral a
    node (lane w1138). One product, one difference and one compare a node, and where the interval is narrow its series in place
    of the wide one's two Mills' ratios."""
    var half = dmul(D64_HALF, w)
    var middle = dsub(u, half)
    if _is_narrow(middle, half):
        return _log_narrow_mass(middle, half)
    return _log_normal_mass(below, u)


@always_inline
def _range_term[TERM: Int](u: D64, k: D64, w: D64) -> D64:
    var head = d_norm_logpdf(u)
    var below = dsub(u, w)
    var mass = _range_mass(u, below, w)
    comptime if TERM == LT_RANGE_CDF:
        return dadd(head, dmul(dsub(k, D64_ONE), mass))
    elif TERM == LT_RANGE_PDF:
        return dadd(dadd(head, d_norm_logpdf(below)), dmul(dsub(k, D64_TWO), mass))
    else:
        var whole = d_log_ndtr(u)
        var part = d_log_ndtr(below)
        var order = dsub(k, D64_ONE)
        # log(1 - r), r = Phi(u - w) / Phi(u): the mass between over the mass below
        var rest = dsub(mass, whole)
        var share = dsub(part, whole)
        var lost = dmul(order, rest) if dgt(share, dneg(_LN2)) else dmul(order, sd_log1p(dneg(dexp(share))))
        if not dlt(lost, D64_ZERO):
            return D64_NEG_INF
        return dadd(dadd(head, dmul(order, whole)), sd_log1mexp(dneg(lost)))


@always_inline
def _mix_term(peak: Bool, cliff: Bool, u: D64, p1: D64, p2: D64, p3: D64, p4: D64, p5: D64) -> D64:
    """The logarithm of LT_MIX_UPPER, or for `peak` (an order above 1) of LT_MIX_PEAK, or for `cliff` (a narrow step) of that one's cliff,
    at u: ONE BODY (lane w1002; four branches of `_line_term` before). The two sides `mix_log_upper` finds once a tail, compile-time words
    everywhere but in an Apple kernel, as `_stable_side_arm`'s `leftwards` and `_d_gamma_part`'s `series` are (AGENTS.md part 6): one
    formula with two of its operands chosen, no table of formulas by a code (audit w1002a: it was one)."""
    var at = u
    var z = D64_ZERO
    var w = D64_ZERO  # sinh(t / 2)
    if cliff:
        z = _sinh(u)
        w = ddiv(z, p4)
        if deq(dabs(w), D64_INF):
            return D64_NEG_INF
        at = dadd(p3, dmul(D64_TWO, _asinh(w)))
    var root = D64_ONE
    if not (peak and cliff):
        root = dexp(dmul(D64_HALF, at))
    if not cliff:
        if peak:
            root = dmul(dsqrt(p5), root)
        z = dsub(dmul(p3, root), ddiv(p4, root))
    var base: D64
    if peak:
        base = _past_peak(at, p1, p2)
    else:
        var away = ddiv(D64_ONE, root)
        if not cliff or dgt(p2, D64_ZERO):  # (at r = 0 the cliff's infinite root has nothing to take away)
            away = dsub(away, dmul(p2, root))
        base = dsub(dmul(p1, at), dmul(D64_HALF, dmul(away, away)))
    var level = dadd(base, d_log_ndtr(z))
    if not cliff:
        return level
    # |dt / dq| = 2 cosh q / sqrt(K^2 + sinh^2 q), whose square is 4 (1 / K^2 + w^2) / (1 + w^2): no term of the size q
    var back = ddiv(D64_ONE, p4)
    var least = dmul(back, back)
    var wide = dmul(w, w)
    var share: D64
    if dgt(wide, D64_ONE):  # (from 1 / w^2, for w^2 may leave the float64 range)
        var less = ddiv(D64_ONE, wide)
        share = ddiv(dadd(D64_ONE, dmul(least, less)), dadd(D64_ONE, less))
    else:
        share = ddiv(dadd(least, wide), dadd(D64_ONE, wide))
    return dadd(level, dadd(_LN2, dmul(D64_HALF, dlog(share))))


def _line_term[TERM: Int](u: D64, p1: D64, p2: D64, p3: D64, p4: D64, p5: D64, peak: Bool = False, cliff: Bool = False) -> D64:
    """The logarithm of integrand TERM at u (the list above); -inf where the integrand is 0. `peak` and `cliff`: LT_MIX_ANY's."""
    comptime if TERM == LT_BESSEL:
        # (cosh u - 1 from e^|u| - 1: e^(u / 2) - e^(-u / 2) squared would lose 1e-16 / |u| of itself next to the peak at u = 0)
        return dsub(dmul(p1, u), dmul(p2, _cosh_less_one(u)))
    elif TERM == LT_GIG_UPPER:
        var e = dexp(u)
        var v = dadd(p3, e)
        var past = dadd(dsub(p3, D64_ONE), e)  # v - 1
        return dadd(dsub(dmul(dsub(p1, D64_ONE), dlog(v)), gig_away(past, v, p2)), u)
    elif TERM == LT_MIX_UPPER or TERM == LT_MIX_PEAK or TERM == LT_MIX_PEAK_CLIFF or TERM == LT_MIX_UPPER_CLIFF:
        return _mix_term(TERM == LT_MIX_PEAK or TERM == LT_MIX_PEAK_CLIFF, TERM == LT_MIX_PEAK_CLIFF or TERM == LT_MIX_UPPER_CLIFF,
                         u, p1, p2, p3, p4, p5)
    elif TERM == LT_MIX_ANY:
        return _mix_term(peak, cliff, u, p1, p2, p3, p4, p5)
    elif TERM == LT_GAUSS_LOWER:
        # p1 = a, p2 = b, p3 = c, p4 = z, p5 = x: 1 + z x' = (1 - x') + (1 + z) x'
        var x = dmul(p5, sd_expit(u))
        var log_t = dneg(sd_softplus(dneg(u)))
        var log_rest = dneg(sd_softplus(u))
        var other = dadd(dsub(D64_ONE, p5), dmul(p5, sd_expit(dneg(u))))
        if not dgt(other, D64_ZERO):
            return D64_NEG_INF
        var r = dadd(dmul(p1, dadd(log_t, dlog(p5))), dmul(dsub(p2, D64_ONE), dlog(other)))
        return dadd(dsub(r, dmul(p3, dlog(dadd(other, dmul(dadd(D64_ONE, p4), x))))), log_rest)
    elif TERM == LT_BESSEL_PEAK:
        return _past_peak(u, p1, p2)
    elif TERM == LT_GIG_PEAK:
        var e = dexp(u)
        var v = dadd(p3, e)
        if not dlt(v, D64_INF):
            return D64_NEG_INF
        return dadd(_past_peak(_log_quotient(v, dadd(dsub(p3, p4), e), p4), p1, p2), dsub(u, dlog(v)))
    elif TERM == LT_SMIRNOV or TERM == LT_SMIRNOV_SLOPE:
        # x C(n, j) (x + p)^(j - 1) (1 - x - p)^(n - j) dj/du by Stirling's form: j (log(1 + x / p) - x / p) + (n - j) (log(1 - x / (1 - p)) +
        # x / (1 - p)), whose terms n x were equal, p = j / n = (1 - x) expit(u)
        var left = dsub(D64_ONE, p2)
        var rest = sd_expit(dneg(u))
        var down = dmul(left, rest)  # 1 - x - p
        var p = dmul(left, sd_expit(u))
        var j = dmul(p1, p)
        if dlt(j, _TEN) or not dgt(down, D64_ZERO):
            return D64_NEG_INF
        var up = dadd(down, p2)  # 1 - p
        var after = dmul(p1, up)  # n - j
        var e = dadd(dmul(j, _d_log1pmx(ddiv(p2, p))), dmul(after, _d_log1pmx(dneg(ddiv(p2, up)))))
        e = dsub(e, dadd(dadd(_d_stirling_tail(j), _d_stirling_tail(after)), _LOG_SQRT_2PI))
        var size = dmul(dmul(ddiv(p2, dadd(p2, p)), dsqrt(dmul(p1, ddiv(j, after)))), rest)
        comptime if TERM == LT_SMIRNOV_SLOPE:
            # each term's slope in x: -(n x^2 - p (1 - x - p)) / (x (x + p) (1 - x - p)), below 0 where n x^2 > 1 / 4
            var gain = dsub(dmul(p1, dmul(p2, p2)), dmul(p, down))
            size = dmul(size, ddiv(ddiv(gain, dmul(p2, dadd(p2, p))), down))
        return dadd(e, dlog(size))
    else:
        comptime assert TERM == LT_RANGE_CDF or TERM == LT_RANGE_SF or TERM == LT_RANGE_PDF, "a term that is an integral itself"
        return _range_term[TERM](u, p1, p2)


@always_inline
def _mix_end(peak: Bool, cliff: Bool, right: Bool, p1: D64, p2: D64, p3: D64, p4: D64) -> SIMD[DType.uint64, 2]:
    """`_line_end` of `_mix_term`: the two of an order up to 1 (not `peak`) have a slow end at r = 0."""
    if peak:
        return SIMD[DType.uint64, 2](D64_INF, D64_ZERO)
    if not cliff:
        if right and deq(p2, D64_ZERO) and dgt(p3, D64_ZERO):
            # b s - x / s is at least 10 from s = e^(u / 2) = (10 + sqrt(100 + 4 b |x|)) / (2 b) on: Phi there is 1
            var least = dadd(dfrom_int(10), dsqrt(dadd(dfrom_int(100), dmul(_FOUR, dmul(p3, dabs(p4))))))
            var from_ = dmul(D64_TWO, dlog(ddiv(least, dmul(D64_TWO, p3))))
            return SIMD[DType.uint64, 2](dmax(_FORTY, from_), dneg(p1))
    else:
        if right and deq(p2, D64_ZERO) and dgt(p4, D64_ZERO):
            # t is 2 (q - log(K / 2)) to e^-40 from q = log(2 K) + 20 on, and e^(-u) is below e^-40 from u = p3 + t = 40 on
            var past = dmax(dfrom_int(20), dadd(D64_ONE, dmul(D64_HALF, dsub(_FORTY, p3))))
            return SIMD[DType.uint64, 2](dadd(dlog(dmul(D64_TWO, p4)), past), dmul(dneg(D64_TWO), p1))
    return SIMD[DType.uint64, 2](D64_INF, D64_ZERO)


@always_inline
def _line_end[TERM: Int](right: Bool, p1: D64, p2: D64, p3: D64, p4: D64, p5: D64, peak: Bool = False,
                         cliff: Bool = False) -> SIMD[DType.uint64, 2]:
    """(lane w817) The distance from 0 past which the integrand is e^(-rate |u|) to rounding on that side, and the rate; rate 0 where
    it falls faster than any exponential, or as e^-|u|, and is lost by itself. gausshyper's shapes a and b below a hundredth fall
    so slowly that the node cap, and past 745 the float64 range, cut them off: their ends are summed in closed form.
    What is dropped at distance E is e^-E times the slopes of the integrand's other factors, hence the logarithms."""
    comptime if TERM == LT_GAUSS_LOWER:
        var bend = dmul(dadd(dabs(p3), D64_ONE), dabs(p4))
        if not right:
            return SIMD[DType.uint64, 2](dadd(_FORTY, sd_log1p(dadd(bend, p2))), p1)
        if deq(p5, D64_ONE):
            return SIMD[DType.uint64, 2](dadd(_FORTY, sd_log1p(dadd(ddiv(bend, dadd(D64_ONE, p4)), p1))), p2)
    elif TERM == LT_MIX_UPPER or TERM == LT_MIX_UPPER_CLIFF:
        return _mix_end(False, TERM == LT_MIX_UPPER_CLIFF, right, p1, p2, p3, p4)
    elif TERM == LT_MIX_ANY:
        return _mix_end(peak, cliff, right, p1, p2, p3, p4)
    return SIMD[DType.uint64, 2](D64_INF, D64_ZERO)


struct LinePeak(Copyable, Movable):
    """The search of an integrand's peak (the module note): up the hill by doubling steps, then halved until one step from the peak
    loses at most a factor e^(1/2). It is handed the values; who forms them is the caller's (`line_log_integral`,
    `nested_log_integral`), so neither of the two calls the other's integrand."""
    var peak: D64
    var top: D64
    var step: D64

    def __init__(out self, start: D64, top: D64):
        self.peak = start
        self.top = top
        self.step = D64_ONE

    @always_inline
    def climbs(mut self, at: D64, value: D64) -> Bool:
        """`value`, the integrand one step away at `at`, is above the peak: it is the peak, and the step doubles."""
        if not dgt(value, self.top):
            return False
        self.peak = at
        self.top = value
        self.step = dmul(D64_TWO, self.step)
        return True

    @always_inline
    def settled(mut self, right: D64, left: D64) -> Bool:
        """Neither side is higher: whether the search is over (the step halved, or doubled where nothing was seen yet, if it is not)."""
        if deq(self.top, D64_NEG_INF):
            self.step = dmul(D64_TWO, self.step)
            return dgt(self.step, dfrom_int(4096))
        if dle(dsub(self.top, dmin(left, right)), D64_HALF):
            return True
        self.step = dmul(D64_HALF, self.step)
        return False

    @always_inline
    def spacing(self) -> D64:
        """The rule's step."""
        return dmin(_EIGHTH, dmul(D64_HALF, self.step))


# ONE SITE A PART IN AN APPLE KERNEL (audit w953c, 2026-12-27). The Mojo compiler's Metal path inlines every call, so a routine
# stands in a kernel once a site that calls it, and a kernel past a million instructions is not linked (AGENTS.md part 6). The
# two rules below hold their integrand at four sites and more (the start, one step to the right, one to the left, the nodes, the
# sum of a slow end), an integral of integrals sixteen; levy_stable's tail held `_stable_log_h` at 84. So each has a second form,
# `.._one`, compiled for an Apple kernel alone: ONE loop whose turn reads the integrand once, at the places the statements of the
# other columns read it, in their order, each answer going through the same compares and the same sums: the same words. The other
# columns' statements are unchanged.


def line_log_integral[TERM: Int](start: D64, p1: D64, p2: D64, p3: D64, p4: D64, p5: D64) -> D64:
    """The logarithm of the integral of e^(`_line_term`) over the real line (the module note), looked for from `start`; -inf where
    the integrand is below the float64 range everywhere looked at. It calls no function that comes back to it."""
    comptime if is_apple_gpu():
        return line_log_integral_one[TERM](start, p1, p2, p3, p4, p5)
    else:
        return _line_log_integral_sites[TERM](start, p1, p2, p3, p4, p5)


def _slow_end(term: Int) -> Bool:
    """(compile time) The integrands with a `_line_end`."""
    return term == LT_GAUSS_LOWER or term == LT_MIX_UPPER or term == LT_MIX_UPPER_CLIFF or term == LT_MIX_ANY


@always_inline
def line_log_integral_one[TERM: Int](start: D64, p1: D64, p2: D64, p3: D64, p4: D64, p5: D64, peak: Bool = False,
                                     cliff: Bool = False) -> D64:
    """`line_log_integral` of an Apple kernel (the note above). `phase`, what the turn's value is: 0 the start's, 1 the one a step to
    the right of the peak, 2 a step to the left, 3 a node's, 4 the one a slow end's series begins with. `peak`, `cliff`: LT_MIX_ANY's."""
    var hill = LinePeak(start, D64_ZERO)
    var at = start
    var phase = 0
    var climbs = 0
    var right = D64_ZERO
    var h = D64_ZERO
    var total = D64_ONE
    var side = -1  # 0 right of the peak, 1 left
    var j = 0
    var nodes = 0
    var rate = D64_ZERO
    while True:  # small-loop(the readings of one scalar's integral)
        var value = _line_term[TERM](at, p1, p2, p3, p4, p5, peak, cliff)
        if phase == 0:
            if disnan(value):
                return D64_NAN
            hill.top = value
            phase = 1
        elif phase == 1:
            if not hill.climbs(at, value):
                right = value
                at = dsub(hill.peak, hill.step)
                phase = 2
                continue
        elif phase == 2:
            phase = 1
            if not hill.climbs(at, value) and hill.settled(right, value):
                phase = 3
        elif phase == 3:
            var fall = dsub(value, hill.top)
            if dgt(fall, dneg(_LEVEL)):
                total = dadd(total, dexp(fall))
                j += 1
            else:
                rate = D64_ZERO
                j = nodes
        else:
            total = dadd(total, _slow_sum(dsub(value, hill.top), rate, h))
            rate = D64_ZERO
        if phase == 1:
            if climbs < _CLIMBS:
                climbs += 1
                at = dadd(hill.peak, hill.step)
                continue
            phase = 3
        # the search is over: the next node, j == nodes being the place of a slow end's sum
        if side < 0:
            if deq(hill.top, D64_NEG_INF):
                return D64_NEG_INF
            h = hill.spacing()
            comptime if TERM == LT_MIX_ANY:
                if cliff:
                    h = dmin(h, _SIXTEENTH)  # (log V moves by up to 2 h a node: `_mix_cliff`)
        while j >= nodes and not dgt(rate, D64_ZERO):  # small-loop(the sides: at most two)
            if side == 1:
                return dadd(hill.top, dlog(dmul(h, total)))
            side += 1
            j = 1
            nodes = _NODES
            comptime if _slow_end(TERM):
                var end = _line_end[TERM](side == 0, p1, p2, p3, p4, p5, peak, cliff)
                rate = end[1]
                if dgt(rate, D64_ZERO):
                    var steps = ddiv(dsub(end[0], hill.peak if side == 0 else dneg(hill.peak)), h)
                    nodes = 1 + dto_int(dmin(dfrom_int(_NODES - 1), dmax(D64_ZERO, steps)))
        phase = 4 if j >= nodes else 3
        var off = dmul(h, dfrom_int(j))
        at = dadd(hill.peak, off) if side == 0 else dsub(hill.peak, off)


@always_inline
def _slow_sum(first: D64, rate: D64, h: D64) -> D64:
    """The sum of the nodes of a slow end, a geometric series from e^`first` on, h apart, falling as e^(-rate |u|)."""
    return ddiv(dexp(first), dneg(sd_expm1(dneg(dmul(rate, h)))))


def _line_log_integral_sites[TERM: Int](start: D64, p1: D64, p2: D64, p3: D64, p4: D64, p5: D64) -> D64:
    """`line_log_integral` of every column but an Apple kernel."""
    var hill = LinePeak(start, _line_term[TERM](start, p1, p2, p3, p4, p5))
    if disnan(hill.top):
        return D64_NAN
    for _ in range(_CLIMBS):  # small-loop(the search of one scalar's peak)
        var after = dadd(hill.peak, hill.step)
        var right = _line_term[TERM](after, p1, p2, p3, p4, p5)
        if hill.climbs(after, right):
            continue
        var before = dsub(hill.peak, hill.step)
        var left = _line_term[TERM](before, p1, p2, p3, p4, p5)
        if hill.climbs(before, left):
            continue
        if hill.settled(right, left):
            break
    if deq(hill.top, D64_NEG_INF):
        return D64_NEG_INF
    var peak = hill.peak
    var top = hill.top
    var h = hill.spacing()
    comptime if TERM == LT_MIX_PEAK_CLIFF or TERM == LT_MIX_UPPER_CLIFF:
        h = dmin(h, _SIXTEENTH)  # (log V moves by up to 2 h a node: `_mix_cliff`)
    var total = D64_ONE
    for side in range(2):  # small-loop(right of the peak, then left)
        var nodes = _NODES
        var rate = D64_ZERO
        comptime if TERM == LT_GAUSS_LOWER or TERM == LT_MIX_UPPER or TERM == LT_MIX_UPPER_CLIFF:
            var end = _line_end[TERM](side == 0, p1, p2, p3, p4, p5)
            rate = end[1]
            if dgt(rate, D64_ZERO):
                var steps = ddiv(dsub(end[0], peak if side == 0 else dneg(peak)), h)
                nodes = 1 + dto_int(dmin(dfrom_int(_NODES - 1), dmax(D64_ZERO, steps)))
        for j in range(1, nodes):  # small-loop(the rule's nodes: until a term is lost)
            var off = dmul(h, dfrom_int(j))
            var value = _line_term[TERM](dadd(peak, off) if side == 0 else dsub(peak, off), p1, p2, p3, p4, p5)
            var fall = dsub(value, top)
            if not dgt(fall, dneg(_LEVEL)):
                rate = D64_ZERO
                break
            total = dadd(total, dexp(fall))
        comptime if TERM == LT_GAUSS_LOWER or TERM == LT_MIX_UPPER or TERM == LT_MIX_UPPER_CLIFF:
            if dgt(rate, D64_ZERO):  # the nodes from here on are a geometric series: its sum
                var off = dmul(h, dfrom_int(nodes))
                var value = _line_term[TERM](dadd(peak, off) if side == 0 else dsub(peak, off), p1, p2, p3, p4, p5)
                total = dadd(total, _slow_sum(dsub(value, top), rate, h))
    return dadd(top, dlog(dmul(h, total)))


# ================================================================ the integrals whose integrand is an integral


@always_inline
def _range_start(k: D64, w: D64) -> D64:
    """Where the largest of k values is looked for first: half the range, no further than sqrt(2 log k) + 1."""
    return dmin(dmul(D64_HALF, w), dadd(D64_ONE, dsqrt(dmul(D64_TWO, dlog(k)))))


def _range_term_of(term: Int) -> Int:
    """(compile time) The range's term that the integrand LT_STUDENT_CDF, _SF or _PDF integrates."""
    return LT_RANGE_CDF if term == LT_STUDENT_CDF else (LT_RANGE_SF if term == LT_STUDENT_SF else LT_RANGE_PDF)


def _nested_term[TERM: Int](u: D64, k: D64, p2: D64, q: D64) -> D64:
    """The logarithm of integrand LT_STUDENT_CDF, _SF, _PDF or LT_RANGE_MOMENT at u: one `line_log_integral` of a range's term."""
    comptime if TERM == LT_RANGE_MOMENT:
        var w = dexp(u)
        var density = line_log_integral[LT_RANGE_PDF](dmul(D64_HALF, w), k, w, D64_ZERO, D64_ZERO, D64_ZERO)
        return dadd(dmul(dadd(p2, D64_ONE), u), density)
    else:
        comptime INNER = _range_term_of(TERM)
        var alone = False  # (an Apple kernel's `range_log` at an infinite df: the range's own integral at w = q)
        comptime if is_apple_gpu():
            alone = deq(p2, D64_INF)
        var w = q if alone else dmul(q, dexp(u))
        var inner = line_log_integral[INNER](_range_start(k, w), k, w, D64_ZERO, D64_ZERO, D64_ZERO)
        if alone:
            return inner
        var r = dadd(chi_exponent(dmul(D64_HALF, p2), u), inner)
        return dadd(r, u) if TERM == LT_STUDENT_PDF else r


trait LineTeam:
    """Who forms the outer rule's nodes, WIDTH at a time: one worker, or the threads of a device block that share the values. Every
    worker reads all of a batch's values and folds them alike, in the nodes' order, so the word is the same at every WIDTH."""
    comptime WIDTH: Int

    def holds(self, j: Int) -> Bool: ...

    def put(mut self, j: Int, value: D64): ...

    def value_at(self, j: Int) -> D64: ...

    def meet(self): ...


struct LoneWorker(LineTeam):
    """One worker: a node at a time, up to the first lost one."""
    comptime WIDTH = 1
    var word: D64

    def __init__(out self):
        self.word = D64_ZERO

    @always_inline
    def holds(self, j: Int) -> Bool:
        return True

    @always_inline
    def put(mut self, j: Int, value: D64):
        self.word = value

    @always_inline
    def value_at(self, j: Int) -> D64:
        return self.word

    @always_inline
    def meet(self):
        pass


def nested_log_integral[TERM: Int, Team: LineTeam](start: D64, k: D64, p2: D64, q: D64, mut team: Team) -> D64:
    """`line_log_integral` of a `_nested_term`: the same search and the same rule, the nodes formed by `team` in batches (the search,
    some ten terms that wait on each other, by every worker alike)."""
    comptime if is_apple_gpu():
        return nested_log_integral_one[TERM](start, k, p2, q, team)
    else:
        return _nested_log_integral_sites[TERM](start, k, p2, q, team)


@always_inline
def nested_log_integral_one[TERM: Int, Team: LineTeam](start: D64, k: D64, p2: D64, q: D64, mut team: Team) -> D64:
    """`nested_log_integral` of an Apple kernel (ONE SITE A PART, above `line_log_integral`). `phase` as there; a node's turn is the
    j-th of a batch, taken by every worker and read by the one that holds it, so all of them reach every `meet`, which stand where
    the other columns' do: before a batch's nodes and before its fold. At an infinite p2 of LT_STUDENT_CDF, _SF and _PDF the first
    turn's value is the answer (`range_log`: an integral of the range alone, at the same site)."""
    var hill = LinePeak(start, D64_ZERO)
    var at = start
    var phase = 0
    var climbs = 0
    var right = D64_ZERO
    var h = D64_ZERO
    var total = D64_ONE
    var side = -1
    var first = 1
    var j = 0
    while True:  # small-loop(the readings of one scalar's integral)
        var value = D64_ZERO
        if phase < 3 or team.holds(j):
            value = _nested_term[TERM](at, k, p2, q)
        if phase == 0:
            comptime if TERM != LT_RANGE_MOMENT:
                if deq(p2, D64_INF):
                    return value
            if disnan(value):
                return D64_NAN
            hill.top = value
            phase = 1
        elif phase == 1:
            if not hill.climbs(at, value):
                right = value
                at = dsub(hill.peak, hill.step)
                phase = 2
                continue
        elif phase == 2:
            phase = 1
            if not hill.climbs(at, value) and hill.settled(right, value):
                phase = 3
        else:
            if team.holds(j):
                team.put(j, value)
            j += 1
            if j == Team.WIDTH:
                team.meet()
                var lost = False
                for i in range(Team.WIDTH):  # small-loop(the batch's fold, in the nodes' order)
                    var fall = dsub(team.value_at(i), hill.top)
                    if first + i >= _NODES or not dgt(fall, dneg(_LEVEL)):  # (the same end at every WIDTH)
                        lost = True
                        break
                    total = dadd(total, dexp(fall))
                j = 0
                first += Team.WIDTH
                if lost or first >= _NODES:
                    if side == 1:
                        return dadd(hill.top, dlog(dmul(h, total)))
                    side = 1
                    first = 1
                team.meet()  # (every worker has folded the batch before)
        if phase == 1:
            if climbs < _CLIMBS:
                climbs += 1
                at = dadd(hill.peak, hill.step)
                continue
            phase = 3
        if side < 0:
            if deq(hill.top, D64_NEG_INF):
                return D64_NEG_INF
            h = hill.spacing()
            side = 0
            team.meet()
        var off = dmul(h, dfrom_int(first + j))
        at = dadd(hill.peak, off) if side == 0 else dsub(hill.peak, off)


def _nested_log_integral_sites[TERM: Int, Team: LineTeam](start: D64, k: D64, p2: D64, q: D64, mut team: Team) -> D64:
    """`nested_log_integral` of every column but an Apple kernel."""
    var hill = LinePeak(start, _nested_term[TERM](start, k, p2, q))
    if disnan(hill.top):
        return D64_NAN
    for _ in range(_CLIMBS):  # small-loop(the search of one scalar's peak)
        var after = dadd(hill.peak, hill.step)
        var right = _nested_term[TERM](after, k, p2, q)
        if hill.climbs(after, right):
            continue
        var before = dsub(hill.peak, hill.step)
        var left = _nested_term[TERM](before, k, p2, q)
        if hill.climbs(before, left):
            continue
        if hill.settled(right, left):
            break
    if deq(hill.top, D64_NEG_INF):
        return D64_NEG_INF
    var peak = hill.peak
    var top = hill.top
    var h = hill.spacing()
    var total = D64_ONE
    for side in range(2):  # small-loop(right of the peak, then left)
        var first = 1
        var lost = False
        while not lost and first < _NODES:  # small-loop(the batches: until a term is lost)
            team.meet()  # (every worker has folded the batch before)
            for j in range(Team.WIDTH):  # small-loop(a batch's nodes, each its holder's)
                if team.holds(j):
                    var off = dmul(h, dfrom_int(first + j))
                    team.put(j, _nested_term[TERM](dadd(peak, off) if side == 0 else dsub(peak, off), k, p2, q))
            team.meet()
            for j in range(Team.WIDTH):  # small-loop(the batch's fold, in the nodes' order)
                var fall = dsub(team.value_at(j), top)
                if first + j >= _NODES or not dgt(fall, dneg(_LEVEL)):  # (the same end at every WIDTH)
                    lost = True
                    break
                total = dadd(total, dexp(fall))
            first += Team.WIDTH
    return dadd(top, dlog(dmul(h, total)))


# ================================================================ geninvgauss, norminvgauss, genhyperbolic


def log_two_ke(p: D64, b: D64) -> D64:
    """log(2 K_p(b) e^b), b > 0, at any order (e^b K_p(b) is scipy.special's kve; without the factor the logarithm is -b and little
    else at a large b): the peak of p u - b cosh u is asinh(p / b)."""
    var r = ddiv(dabs(p), b)
    # (the quotient of a far smaller b may leave the float64 range: its logarithm by parts)
    var u = (dlog(dadd(r, dsqrt(dadd(D64_ONE, dmul(r, r))))) if dlt(r, dfrom_int(1 << 60))
             else dadd(dsub(dlog(dabs(p)), dlog(b)), _LN2))
    return line_log_integral[LT_BESSEL](u, dabs(p), b, D64_ZERO, D64_ZERO, D64_ZERO)


@always_inline
def _orders(p: D64, z: D64) -> SIMD[DType.uint64, 4]:
    """C = sqrt(p^2 + z^2), C + |p|, z^2 over that (C - |p|), 0: what the peak of p u - z cosh u is made of (e^u0 = (C + p) / z)."""
    var c = _hypotenuse(dabs(p), z)
    var up = dadd(c, dabs(p))
    return SIMD[DType.uint64, 4](c, up, dmul(z, ddiv(z, up)), D64_ZERO)


def _bessel_rest(p: D64, z: D64) -> D64:
    """log(2 e^z K_p(z)) less the exponent's value at its peak: the logarithm of the integral of e^E (LT_BESSEL_PEAK)."""
    return line_log_integral[LT_BESSEL_PEAK](D64_ZERO, dabs(p), _orders(p, z)[2], D64_ZERO, D64_ZERO, D64_ZERO)


@always_inline
def _gig_at_peak(p: D64, b: D64) -> Bool:
    """geninvgauss is taken from its peak: an order above 1 (below it the exponent is of no size), its words inside the float64
    range."""
    var size = dabs(p)
    return dgt(size, D64_ONE) and dgt(b, _E_150) and dlt(ddiv(size, b), _E_300_UP)


@always_inline
def _gig_mode(p: D64, b: D64, up: D64) -> D64:
    """(C + p) / b, `up` = C + |p|."""
    return ddiv(up, b) if dgt(p, D64_ZERO) else ddiv(b, up)


def gig_log_shape(p: D64, b: D64) -> D64:
    """What `gig_logpdf` takes from the parameters alone."""
    return dneg(_bessel_rest(p, b) if _gig_at_peak(p, b) else log_two_ke(p, b))


def gig_log_upper(x: D64, p: D64, b: D64) -> D64:
    """log P(X > x) of geninvgauss, x > 0."""
    if _gig_at_peak(p, b):
        var c = _orders(p, b)
        var m = _gig_mode(p, b, c[1])
        var from_ = dlog(dmax(dsub(m, x), ddiv(m, dsqrt(dadd(D64_ONE, c[0])))))
        return dsub(line_log_integral[LT_GIG_PEAK](from_, p, c[2], x, m, D64_ZERO), _bessel_rest(p, b))
    var r = ddiv(dsub(p, D64_ONE), b)
    var mode = dadd(r, dsqrt(dadd(D64_ONE, dmul(r, r))))
    var start = dlog(dsub(mode, x)) if dgt(mode, x) else dneg(dlog(dadd(D64_ONE, b)))
    return dsub(line_log_integral[LT_GIG_UPPER](start, p, b, x, D64_ZERO, D64_ZERO), log_two_ke(p, b))


def gig_logpdf(x: D64, p: D64, b: D64, shape: D64) -> D64:
    """geninvgauss' log density at x > 0, `shape` its `gig_log_shape` (where that is -`log_two_ke`, its e^b is in `gig_away`);
    -inf at an infinite x, by either form (`_past_peak` takes a finite s; lane w836's end)."""
    if deq(x, D64_INF):
        return D64_NEG_INF
    if _gig_at_peak(p, b):
        var c = _orders(p, b)
        var m = _gig_mode(p, b, c[1])
        return dsub(dadd(shape, _past_peak(_log_quotient(x, dsub(x, m), m), p, c[2])), dlog(x))
    return dsub(dadd(shape, dmul(dsub(p, D64_ONE), dlog(x))), gig_away(dsub(x, D64_ONE), x, b))


@always_inline
def _mix_root(a: D64, b: D64) -> D64:
    """sqrt(a^2 - b^2)."""
    return dsqrt(dmul(dsub(a, b), dadd(a, b)))


def mix_log_norm(p: D64, a: D64, b: D64) -> D64:
    """log of the integral of v^(p - 1) e^(-(1 - r v)^2 / (2 v)), r = sqrt(a^2 - b^2): r^-p 2 e^r K_p(r), and Gamma(-p) 2^-p at r = 0.
    `mix_log_upper` and `mix_logpdf` hold the same e^r."""
    var root = _mix_root(a, b)
    if not dgt(root, D64_ZERO):
        return dsub(sd_gammaln(dneg(p)), dmul(p, _LN2))
    return dsub(log_two_ke(p, root), dmul(p, dlog(root)))


@always_inline
def _mix_at_peak(p: D64, root: D64) -> Bool:
    """genhyperbolic is taken from the peak of log V (`_gig_at_peak`'s rule; below 0 the order alone ends V's law, root may be 0)."""
    return dgt(dabs(p), D64_ONE) and (dlt(p, D64_ZERO) or dgt(root, _E_150))


def mix_log_shape(p: D64, a: D64, b: D64) -> D64:
    """What `mix_logpdf` takes from the parameters alone: `mix_log_norm`, or at the peak `_bessel_rest`."""
    var root = _mix_root(a, b)
    return _bessel_rest(p, root) if _mix_at_peak(p, root) else mix_log_norm(p, a, b)


@always_inline
def _mix_cliff(ratio: D64, bx: D64, c: D64) -> Bool:
    """The integral is taken over the variable that opens the normal factor's step (LT_MIX_PEAK_CLIFF's note) and not over log V: where
    the step's rate squared, `bx` = b x, is above both the curvature of the rest at its peak, `c` = C = sqrt(p^2 + r^2) (E is
    p u - r cosh u about the peak, in either form), and 16. False where the place itself, `ratio`, is outside the float64 range.
    Once per tail.

    WHY THERE (lane w870). The trapezoid rule of step h errs by twice the integral on the line moved by i y, less 2 pi y / h in the
    exponent, for any y that the integrand allows. h is at most 1 / 8 and at most 1 / (2 sqrt C) (`LinePeak.spacing`).
      over log V  the rest grows by at most C (-log cos y) there, and Phi(K sinh(t / 2)) by at most b x (1 - cos y). At b x <= max(C, 16)
                  the least gain is at C = b x = 16: 16 pi 1.15 - 16 (0.895 + 0.592) = 34.
      over q      K sinh(t / 2) = sinh q: Phi(sinh q) is of the size 1 for y <= pi / 4 whatever K is; log V moves by at most 2 y (|K| >= 8), so the
                  rest grows by at most C (-log cos 2 y). The step is at most 1 / 16 (`line_log_integral`): with 2 y for y the sum above
                  without the step's part, 38 and more.
    So the two are within 2 e^-34 + 2 e^-38 = 4e-15 of each other at the change, below their own rounding (1e-16 sqrt C of the
    tail and at least 1e-15), and the rows ask for 5e-11 to 1e-9. The change stood where sqrt(b x) is the rest's own slope and
    root curvature at the step. With the step 2.5 widths from the peak, 1 / sqrt C each, that is b x = 12 C, and the rule over
    log V erred there by e^(-2.9 - 6.0) of the step's share, some 1e-5 of the tail."""
    return dgt(bx, dmax(c, dfrom_int(16))) and dgt(ratio, D64_ZERO) and dlt(ratio, D64_INF)


@always_inline
def _mix_turn(x: D64, b: D64) -> D64:
    """K = 2 sqrt(b x) with b's sign, x of the same one: no product past the float64 range."""
    var turn = dmul(D64_TWO, dmul(dsqrt(dabs(b)), dsqrt(dabs(x))))
    return turn if dgt(b, D64_ZERO) else dneg(turn)


def mix_log_upper(x: D64, p: D64, a: D64, b: D64) -> D64:
    """log P(X > x) of genhyperbolic: the mean of Phi((b V - x) / sqrt V) over log V, or where b and x are of one sign and that
    factor is a narrow step (`_mix_cliff`) over the variable that opens the step (LT_MIX_PEAK_CLIFF's note)."""
    var root = _mix_root(a, b)
    var bx = dmul(b, x)  # above 0 where the step is there at all; +inf past the float64 range is above every C
    # which of the four integrands, and its words (the list at LT_BESSEL): chosen here and integrated at one place, so an Apple kernel
    # holds one integral (lane w1002)
    var at_peak = _mix_at_peak(p, root)
    var cliff = False
    var second = root
    var third = b
    var fourth = x
    var fifth = D64_ZERO
    var whole: D64
    var bend = D64_ZERO
    if at_peak:
        # log V = u0 - log root at the peak: V = (C + p) / root^2 = 1 / (C - p)
        var c = _orders(p, root)
        fifth = ddiv(D64_ONE, c[2] if dgt(p, D64_ZERO) else c[1])
        second = c[2]
        bend = c[0]
        whole = _bessel_rest(p, root)
    else:
        whole = mix_log_norm(p, a, b)
    if dgt(bx, D64_ZERO):
        var ratio = ddiv(x, b)
        if at_peak:
            ratio = ddiv(ratio, fifth)
        else:
            bend = _hypotenuse(dabs(p), root)
        if _mix_cliff(ratio, bx, bend):
            cliff = True
            third = dlog(ratio)
            fourth = _mix_turn(x, b)
            fifth = D64_ZERO
    var start = D64_ZERO
    if not at_peak and not cliff:
        # V's mode, moved to where a far x needs a wide V: v ~ sqrt(1 + x^2) / a
        start = dlog(ddiv(dadd(D64_ONE, dabs(x)), dadd(D64_ONE, a)))
    return dsub(_mix_integral(at_peak, cliff, start, p, second, third, fourth, fifth), whole)


@always_inline
def _mix_integral(peak: Bool, cliff: Bool, start: D64, p1: D64, p2: D64, p3: D64, p4: D64, p5: D64) -> D64:
    """`line_log_integral` of `_mix_term`: each pair of sides its own function, two compares a tail, or in an Apple kernel the one
    integral of LT_MIX_ANY."""
    comptime if is_apple_gpu():
        return line_log_integral_one[LT_MIX_ANY](start, p1, p2, p3, p4, p5, peak, cliff)
    else:
        if peak:
            if cliff:
                return line_log_integral[LT_MIX_PEAK_CLIFF](start, p1, p2, p3, p4, p5)
            return line_log_integral[LT_MIX_PEAK](start, p1, p2, p3, p4, p5)
        if cliff:
            return line_log_integral[LT_MIX_UPPER_CLIFF](start, p1, p2, p3, p4, p5)
        return line_log_integral[LT_MIX_UPPER](start, p1, p2, p3, p4, p5)


def _mix_logpdf_at_peak(x: D64, p: D64, a: D64, b: D64, root: D64, rest: D64) -> D64:
    """genhyperbolic's log density at an order above 1, `rest` = `_bessel_rest`(p, root) (lane w834). With q = p - 1/2, z = a d and C = sqrt(q^2 + z^2)
    the density's exponent but for `_bessel_rest`(q, z) is g(x) = b x + q log(q + C) - C and constants. Its peak is where a^2 x = b (q + C):
    x0 = b / T, q + C0 = a^2 / T, T = root^2 / (q + sqrt(q^2 + root^2)). There every constant of the size p cancels by hand and
      p log(Sq / Sp) + log(T) / 2 + (p - 1/4) / (Cp + Cq) - log(2 pi) / 2
    is left, S = q + sqrt(q^2 + root^2) (Sp at p). g(x) - g(x0) = q (log(1 + w) - w) + b (x - x0) - C0 w, w = (C - C0) / (q + C0), the last two
    together -a^2 (q^2 + a^2) (x - x0)^2 (x + x0) / ((q + C0) (C + C0) (x0 C + C0 x)): of one sign for q > 0; for q < 0 the first is
    at most half of the second near x0, and away from it b x - C is taken whole."""
    var q = dsub(p, D64_HALF)
    var up_order = dgt(p, D64_ZERO)
    var cp = _orders(p, root)
    var cq = _orders(q, root)
    var apart = ddiv(dsub(_QUARTER, p), dadd(cp[0], cq[0]))  # Cq - Cp
    var level = (dmul(p, sd_log1p(ddiv(dsub(apart, D64_HALF), cp[1]))) if up_order
                 else dneg(dmul(p, sd_log1p(ddiv(dadd(apart, D64_HALF), cp[1])))))
    var t = cq[2] if up_order else cq[1]
    level = dsub(dadd(level, dmul(D64_HALF, dlog(t))), dadd(apart, _LOG_SQRT_2PI))
    var x0 = ddiv(b, t)
    var scale = dmul(a, ddiv(a, t))  # q + C0
    var c0 = dsub(scale, q)
    var wide = _hypotenuse(dabs(q), a)
    var ax = dmul(a, dabs(x))
    var c = _hypotenuse(wide, ax)
    var step = dmul(a, dsub(x, x0))
    var change = D64_ZERO
    if not deq(step, D64_ZERO):
        var both = dadd(c, c0)
        var part = ddiv(step, both)
        var w = dmul(part, ddiv(dmul(a, dadd(x, x0)), scale))
        if not up_order and dgt(dabs(w), D64_HALF):
            var bx = dmul(b, x)
            var line = dsub(bx, c)  # b x - C
            if dgt(bx, D64_ZERO):
                var rx = dmul(root, dabs(x))
                var under = dadd(bx, c)
                line = dneg(dadd(dmul(wide, ddiv(wide, under)), dmul(rx, ddiv(rx, under))))
            change = dadd(dmul(q, sd_log1p(w)), dadd(line, cq[0]))
        else:
            var bend: D64
            if dlt(x, D64_ZERO) != dlt(x0, D64_ZERO) and not deq(x0, D64_ZERO) and not deq(x, D64_ZERO):
                bend = dmul(dmul(ddiv(step, scale), a), ddiv(dsub(dmul(x0, c), dmul(c0, x)), both))
            else:
                var turn = ddiv(dmul(wide, dadd(x, x0)), dadd(dmul(x0, c), dmul(c0, x)))
                bend = dneg(dmul(dmul(part, ddiv(step, scale)), dmul(wide, turn)))
            change = dadd(dmul(q, _d_log1pmx(w)), bend)
    var d = dsqrt(dadd(D64_ONE, dmul(x, x))) if dlt(dabs(x), dfrom_int(1 << 40)) else dabs(x)
    return dadd(dadd(change, level), dsub(_bessel_rest(q, dmul(a, d)), rest))


@always_inline
def _mix_sides(x: D64, ax: D64, d: D64, far: D64, a: D64, b: D64) -> SIMD[DType.uint64, 2]:
    """s = a d - b x and t = a |x| - |b| d or its negative (only its square is read), ax = |x|, far = a d: with b and x on one side
    from a - |b| and |b| (d - |x|) = |b| / (d + |x|), sums of terms of one sign that do not hold a d itself."""
    var ab = dabs(b)
    if dgt(b, D64_ZERO) == dgt(x, D64_ZERO):  # b and x on one side
        var near = ddiv(ab, dadd(d, ax))
        var gap = dsub(a, ab)
        return SIMD[DType.uint64, 2](dadd(dmul(gap, d), near), dsub(dmul(gap, ax), near))
    return SIMD[DType.uint64, 2](dadd(far, dmul(ab, ax)), dadd(dmul(a, ax), dmul(ab, d)))


def _mix_logpdf_far(x: D64, ax: D64, d: D64, p: D64, a: D64, b: D64, root: D64, norm: D64) -> D64:
    """`mix_logpdf` where z = a d is past the float64 range (lane w861; -inf was answered there, and before lanes w831 and w836
    too). The exponent b x - a d + r = -t^2 / (s + r) does not hold z: with b and x on one side s = (a - |b|) d + |b| / (d + |x|),
    which stays small where a - |b| is (at a = |b|, an order below 0, s = -t = |b| / (d + |x|): the density falls as a power of
    x, it is not 0). Where s itself is infinite the exponent is -inf. log(2 e^z K_q(z)) is log(2 pi) / 2 - log(z) / 2 there, its
    next term (4 q^2 - 1) / (8 z) below 1e-308 of it, and log z = log a + log d; so the density's logarithm is
      q (log d - log a) - t^2 / (s + r) - (log a + log d) / 2 - (the normalizer's logarithm).
    At an order above 1 `norm` is the peak's (`mix_log_shape`): the normalizer is `mix_log_norm` then, formed here, once an
    element of this far region alone. An infinite x has no density."""
    if deq(ax, D64_INF):
        return D64_NEG_INF
    var sides = _mix_sides(x, ax, d, D64_INF, a, b)
    var s = sides[0]
    var t = sides[1]
    if deq(s, D64_INF):
        return D64_NEG_INF
    var fall = D64_ZERO if deq(t, D64_ZERO) else dmul(t, ddiv(t, dadd(s, root)))
    var whole = norm
    if _mix_at_peak(p, root):
        whole = mix_log_norm(p, a, b)
    var size = dlog(a)
    var reach = dlog(d)
    var power = dmul(dsub(p, D64_HALF), dsub(reach, size))
    return dsub(dsub(dsub(power, fall), dmul(D64_HALF, dadd(size, reach))), whole)


def mix_logpdf(x: D64, p: D64, a: D64, b: D64, norm: D64) -> D64:
    """genhyperbolic's log density, `norm` its `mix_log_shape`: at an order above 1 from the peak (`_mix_logpdf_at_peak`), else
    e^(b x - a d + r) (d / a)^q 2 e^(a d) K_q(a d) / sqrt(2 pi), d = sqrt(1 + x^2), q = p - 1/2, r = sqrt(a^2 - b^2). With
    s = a d - b x and t = a x - b d, s^2 = r^2 + t^2, so the exponent is -t^2 / (s + r), and s and t are sums of terms of one sign
    over a - |b| (lane w831; the same square as lane w836's -(r x - b)^2 / (a d + r + b x), whose r x - b is taken from two
    terms of the size b where a - |b| is small). Where a d is past the float64 range both forms would divide inf by inf:
    `_mix_logpdf_far`."""
    var ax = dabs(x)
    var d = dsqrt(dadd(D64_ONE, dmul(x, x))) if dlt(ax, dfrom_int(1 << 40)) else ax
    var far = dmul(a, d)
    var root = _mix_root(a, b)
    if deq(far, D64_INF):
        return _mix_logpdf_far(x, ax, d, p, a, b, root, norm)
    if _mix_at_peak(p, root):
        return _mix_logpdf_at_peak(x, p, a, b, root, norm)
    var q = dsub(p, D64_HALF)
    var sides = _mix_sides(x, ax, d, far, a, b)
    var s = sides[0]
    var t = sides[1]
    var fall = D64_ZERO if deq(t, D64_ZERO) else dmul(t, ddiv(t, dadd(s, root)))
    var head = dsub(dmul(q, dlog(ddiv(d, a))), fall)
    return dsub(dsub(dadd(head, log_two_ke(q, far)), _LOG_SQRT_2PI), norm)


# ================================================================ gausshyper


def gauss_log_lower(x: D64, a: D64, b: D64, c: D64, z: D64) -> D64:
    """log of the integral of t^(a - 1) (1 - t)^(b - 1) (1 + z t)^-c over [0, x], 0 < x <= 1."""
    return line_log_integral[LT_GAUSS_LOWER](dlog(ddiv(a, b)), a, b, c, z, x)


@always_inline
def gauss_log_two_one(x: D64, a: D64, b: D64, c: D64, z: D64) -> SIMD[DType.uint64, 2]:
    """`gauss_log_lower` at x and at 1 in an Apple kernel, two turns at one site (above `line_log_integral`)."""
    var start = dlog(ddiv(a, b))
    var part = D64_ZERO
    var whole = D64_ZERO
    for leg in range(2):  # small-loop(two integrals)
        var v = line_log_integral_one[LT_GAUSS_LOWER](start, a, b, c, z, x if leg == 0 else D64_ONE)
        if leg == 0:
            part = v
        else:
            whole = v
    return SIMD[DType.uint64, 2](part, whole)


@always_inline
def gauss_mirror(z: D64) -> D64:
    """The z of 1 - X's law."""
    return dneg(ddiv(z, dadd(D64_ONE, z)))


# ================================================================ studentized_range


def range_log[TERM: Int, Team: LineTeam](q: D64, k: D64, df: D64, mut team: Team) -> D64:
    """The logarithm of studentized_range's cdf, sf or density at q > 0 (TERM LT_STUDENT_CDF, _SF or _PDF), its outer nodes formed by
    `team`."""
    var count = dlog(k)
    comptime if TERM == LT_STUDENT_PDF:
        count = dadd(count, dlog(dsub(k, D64_ONE)))
    var endless = deq(df, D64_INF)
    comptime if not is_apple_gpu():  # (there the range's own integral is the first turn of `nested_log_integral_one`)
        if endless:
            return dadd(count, line_log_integral[_range_term_of(TERM)](_range_start(k, q), k, q, D64_ZERO, D64_ZERO, D64_ZERO))
    # the density of log s is e^`chi_exponent` over its integral: no large df's terms of the size of df are left (lane w817)
    var scale = D64_ZERO if endless else chi_log_norm(dmul(D64_HALF, df))
    return dadd(dsub(count, scale), nested_log_integral[TERM](D64_ZERO, k, df, q, team))


def range_raw_moment(m: Int, k: D64, df: D64) -> D64:
    """E Q^m = E W^m E s^-m, m < df: the range's own moment and (df / 2)^(m / 2) Gamma((df - m) / 2) / Gamma(df / 2)."""
    if m == 0:
        return D64_ONE
    var order = dfrom_int(m)
    var alone = LoneWorker()
    var own = nested_log_integral[LT_RANGE_MOMENT](D64_ZERO, k, order, D64_ZERO, alone)
    own = dadd(own, dadd(dlog(k), dlog(dsub(k, D64_ONE))))
    if not deq(df, D64_INF):
        var half = dmul(D64_HALF, df)
        var less = dmul(D64_HALF, order)
        own = dadd(own, dsub(dmul(less, dlog(half)), d_log_gamma_ratio(dsub(half, less), less)))
    return dexp(own)


# ================================================================ the stable laws


@always_inline
def _stable_angle(slope: D64, size: D64, less: Bool) -> D64:
    """For `less` atan(slope) - atan(size slope) as one arc tangent, else pi / 2 - atan(size slope)."""
    var over = dsub(D64_ONE, size) if less else D64_ONE
    return datan_pos(ddiv(dmul(slope, over), dadd(D64_ONE, dmul(size, dmul(slope, slope)))) if less
                     else ddiv(over, dmul(size, slope)))


@always_inline
def _stable_angle_read(once: D64, slope: D64, size: D64, less: Bool) -> D64:
    """`_stable_angle`, in an Apple kernel the word `once` it was formed as ahead of the branches."""
    comptime if is_apple_gpu():
        return once
    else:
        return _stable_angle(slope, size, less)


struct StableShape(Copyable, Movable):
    """What alpha and beta alone put into Nolan's integrals, once per value: the range L, its rest `gap` (pi - L below alpha = 1,
    pi - alpha L above), the third sine's line (`base` + `rate` t, `_stable_log_v`) and the logarithm of
    (cos alpha t0)^(1 / (alpha - 1))."""
    var alpha: D64
    var beta: D64
    var length: D64
    var gap: D64
    var base: D64  # the gap, or pi less it where that is the smaller
    var rate: D64  # |alpha - 1|, below 0 beside pi less the gap
    var head: D64
    var power: D64  # alpha / (alpha - 1)

    def __init__(out self, alpha: D64, beta: D64):
        self.alpha = alpha
        self.beta = beta
        self.length = _PI
        self.gap = D64_ZERO
        self.base = D64_ZERO
        self.rate = D64_ZERO
        self.head = D64_ZERO
        self.power = D64_ZERO
        if deq(alpha, D64_ONE):
            return
        var slope = stable_tan(alpha)  # |tan(pi alpha / 2)|
        var below = dlt(alpha, D64_ONE)
        var less = dsub(alpha, D64_ONE)
        var size = dabs(beta)
        # the smaller of the gap and what it leaves of pi is formed by itself, the other one is pi less it (lane w870: the range was
        # always pi less the gap, which holds 1e-16 of pi and not of a short range: beside alpha = 1 at beta = 1, where it is
        # pi (alpha - 1), and beside beta = -1 below alpha = 1, 1e-7 of the mass above 0 at 1 + beta = 1e-9)
        var beside = dge(beta, D64_ZERO) == below or deq(beta, D64_ZERO)
        var once = D64_ZERO
        comptime if is_apple_gpu():  # (the arc tangent of the three branches at one site)
            once = _stable_angle(slope, size, beside or below)
        if beside:
            # atan(slope) - atan(size slope), whole where size is 1
            var angle = _stable_angle_read(once, slope, size, True)
            self.gap = ddiv(angle, alpha) if below else angle
            self.length = dsub(_PI, self.gap) if below else ddiv(dsub(_PI, self.gap), alpha)
            self.base = self.gap
            self.rate = dabs(less)
        else:
            if below:
                # alpha L = atan(slope) - atan(size slope), for atan(slope) is pi alpha / 2: 0 at beta = -1
                var rest = _stable_angle_read(once, slope, size, True)
                self.length = ddiv(rest, alpha)
                self.base = self.length
            else:
                # alpha L = pi - atan(slope) - atan(size slope), for atan(slope) is pi - pi alpha / 2
                self.base = dadd(dmul(_HALF_PI, less), _stable_angle_read(once, slope, size, False))
                self.length = ddiv(self.base, alpha)
            self.gap = dsub(_PI, self.base)
            self.rate = dneg(dabs(less))
        var t = dmul(beta, slope)
        self.head = dneg(ddiv(dmul(D64_HALF, sd_log1p(dmul(t, t))), less))
        self.power = ddiv(alpha, less)


@always_inline
def stable_tan(alpha: D64) -> D64:
    """|tan(pi alpha / 2)|, from the distance to alpha = 1 (exact) where the tangent is large."""
    var off = dabs(dsub(alpha, D64_ONE))
    comptime if is_apple_gpu():  # (the two tangents at one site)
        var near = dlt(off, D64_HALF)
        var t = dtanpi(dmul(D64_HALF, off if near else (alpha if dlt(alpha, D64_ONE) else dsub(D64_TWO, alpha))))
        return ddiv(D64_ONE, t) if near else t
    else:
        if dlt(off, D64_HALF):
            return ddiv(D64_ONE, dtanpi(dmul(D64_HALF, off)))
        return dtanpi(dmul(D64_HALF, alpha if dlt(alpha, D64_ONE) else dsub(D64_TWO, alpha)))


@always_inline
def stable_zeta(alpha: D64, beta: D64) -> D64:
    """-beta tan(pi alpha / 2), 0 at alpha = 1: what S0's variable is less S1's."""
    if deq(alpha, D64_ONE) or deq(beta, D64_ZERO):
        return D64_ZERO
    var t = dmul(beta, stable_tan(alpha))
    return dneg(t) if dlt(alpha, D64_ONE) else t


@always_inline
def _sin_of(x: D64) -> D64:
    return dsinpi(ddiv(x, _PI))


@always_inline
def _stable_log_v(a: D64, b: D64, s: StableShape) -> D64:
    """log V at the point a from the left end and b from the right one, a + b = L."""
    comptime if is_apple_gpu():
        return _stable_log_v_one(a, b, s)
    else:
        if deq(s.alpha, D64_ONE):
            # (2 / pi) (c + beta a) / sin a e^(-(c + beta a) cot(a) / beta), c = pi (1 - beta) / 2, beta > 0
            var left = dle(a, b)
            var sine = _sin_of(a if left else b)
            var cosine = dcospi(ddiv(a, _PI))
            var width = dadd(dmul(_HALF_PI, dsub(D64_ONE, s.beta)), dmul(s.beta, a))
            var tail = ddiv(dmul(ddiv(width, s.beta), cosine), sine)
            return dsub(dsub(dsub(dlog(width), dlog(sine)), _LOG_HALF_PI), tail)
        var sin_b: D64
        var sin_a: D64
        var both: D64
        if dlt(s.alpha, D64_ONE):
            sin_b = _sin_of(b) if dle(b, _HALF_PI) else _sin_of(dadd(a, s.gap))
            sin_a = _sin_of(dmul(s.alpha, a))
            both = _sin_of(dadd(s.base, dmul(s.rate, a)))  # sin(gap + (1 - alpha) a)
        else:
            sin_b = _sin_of(b)
            var turned = dmul(s.alpha, a)
            sin_a = _sin_of(turned) if dle(turned, _HALF_PI) else _sin_of(dadd(s.gap, dmul(s.alpha, b)))
            both = _sin_of(dadd(s.base, dmul(s.rate, b)))  # sin(gap + (alpha - 1) b)
        var lb = dlog(sin_b)
        return dsub(dadd(dadd(s.head, dmul(s.power, dsub(lb, dlog(sin_a)))), dlog(both)), lb)


@always_inline
def _stable_log_v_one(a: D64, b: D64, s: StableShape) -> D64:
    """`_stable_log_v` in an Apple kernel (ONE SITE A PART, above `line_log_integral`): its sines and their logarithms are turns at
    one site: sin b, sin(alpha a) and the third sine; at alpha = 1 the one sine and then the logarithm of the width."""
    var unit = deq(s.alpha, D64_ONE)
    var below = dlt(s.alpha, D64_ONE)
    var width = D64_ZERO
    if unit:
        width = dadd(dmul(_HALF_PI, dsub(D64_ONE, s.beta)), dmul(s.beta, a))
    var sine = D64_ZERO
    var l0 = D64_ZERO
    var l1 = D64_ZERO
    var l2 = D64_ZERO
    for leg in range(3):  # small-loop(the sines of one point)
        var v = width
        if not unit or leg == 0:
            var x = b
            if unit:
                if dle(a, b):
                    x = a
            elif leg == 0:
                if below and not dle(b, _HALF_PI):
                    x = dadd(a, s.gap)
            elif leg == 1:
                x = dmul(s.alpha, a)
                if not below and not dle(x, _HALF_PI):
                    x = dadd(s.gap, dmul(s.alpha, b))
            else:
                x = dadd(s.base, dmul(s.rate, a if below else b))
            v = _sin_of(x)
        var l = dlog(v)
        if leg == 0:
            sine = v
            l0 = l
        elif leg == 1:
            l1 = l
            if unit:
                break
        else:
            l2 = l
    if unit:
        var tail = ddiv(dmul(ddiv(width, s.beta), dcospi(ddiv(a, _PI))), sine)
        return dsub(dsub(dsub(l1, l0), _LOG_HALF_PI), tail)
    return dsub(dadd(dadd(s.head, dmul(s.power, dsub(l0, l1))), l2), l0)


comptime SI_FALL = 0     # e^-h
comptime SI_REST = 1     # 1 - e^-h
comptime SI_DENSITY = 2  # h e^-h


@always_inline
def _stable_value(what: Int, a: D64, b: D64, log_z: D64, s: StableShape) -> D64:
    """`what` (SI_FALL ..) of h at one point; a compile-time word but in an Apple kernel."""
    if not dgt(a, D64_ZERO) or not dgt(b, D64_ZERO):
        return D64_ZERO  # (a node rounded onto an end)
    var lh = dadd(log_z, _stable_log_v(a, b, s))
    if dgt(lh, dfrom_int(7)):  # e^-1096
        return D64_ONE if what == SI_REST else D64_ZERO
    var h = dexp(lh)
    if what == SI_REST:
        return dneg(sd_expm1(dneg(h)))
    var fall = dexp(dneg(h))
    return fall if what == SI_FALL else dmul(h, fall)


comptime _STABLE_END = 700  # e^-700: a point this far over the log odds is an end of (0, L)
comptime _STABLE_PROBE = bitcast[DType.uint64](Float64(6.103515625e-05))  # 2^-14
#: log h's rate from which its line and curve stand for the nodes: 2^18, where what they leave out (6 / rate^2) and the nodes' own
#: rounding (some 3e-16 times the rate) are both below 1e-10 of the density
comptime _STABLE_STEEP = bitcast[DType.uint64](Float64(262144.0))
#: and the rate below which log h is flat: over all 1400 units of log odds it moves by less than 2e-4, and two logarithms of the size
#: 700 differ by 2e-13, 8192 times which is 2e-9. Taken for a rate, that rounding set the nodes 1e-295 apart at landau's lower end, where
#: h never falls to 1: 1e-4 of the tail at x = -5.08 was left (lane w868)
comptime _STABLE_FLAT = bitcast[DType.uint64](Float64(1.0e-7))
comptime _EULER = bitcast[DType.uint64](Float64(0.5772156649015329))
comptime _HALF_LOG_SQUARE = bitcast[DType.uint64](Float64(0.9890559953279725))  # (gamma^2 + pi^2 / 6) / 2


@always_inline
def _stable_log_h(u: D64, log_z: D64, s: StableShape) -> D64:
    """log h at the point of (0, L) whose log odds are u."""
    return dadd(log_z, _stable_log_v(dmul(s.length, sd_expit(u)), dmul(s.length, sd_expit(dneg(u))), s))


@always_inline
def _stable_moved(cut: D64, step: D64, level: D64, goal: D64, rightwards: Bool, log_z: D64, s: StableShape) -> Bool:
    """Whether log h is `goal` or more from its `level` at the cut, `step` further on one side of it."""
    var u = dadd(cut, step) if rightwards else dsub(cut, step)
    return dge(dabs(dsub(_stable_log_h(u, log_z, s), level)), goal)


def _stable_reach(cut: D64, level: D64, slope: D64, goal: D64, rightwards: Bool, log_z: D64, s: StableShape) -> D64:
    """The log odds on one side of the cut at which log h, monotone, has moved by `goal`, a little further at most, or that side's
    end where it never does. log h is close to a line of the slope `slope` where a transition is narrow: the first step."""
    var most = dmax(D64_ZERO, dsub(dfrom_int(_STABLE_END), cut if rightwards else dneg(cut)))
    var far = _stable_far_step(most, slope, goal)
    var near = D64_ZERO
    if not _stable_moved(cut, far, level, goal, rightwards, log_z, s):
        for _ in range(60):  # small-loop(the doublings of one scalar)
            if not dlt(far, most):
                break
            near = far
            far = dmin(most, dmul(D64_TWO, far))
            if _stable_moved(cut, far, level, goal, rightwards, log_z, s):
                break
    for _ in range(14):  # small-loop(the bisection of one scalar: to a quarter of a unit)
        if not dgt(dsub(far, near), _QUARTER):
            break
        var mid = dmul(D64_HALF, dadd(near, far))
        if _stable_moved(cut, mid, level, goal, rightwards, log_z, s):
            far = mid
        else:
            near = mid
    return dadd(cut, far) if rightwards else dsub(cut, far)


@always_inline
def _stable_far_step(most: D64, slope: D64, goal: D64) -> D64:
    """The first step of a reach: where a line of the slope has moved by `goal`, no further than `most`."""
    return dmin(most, ddiv(goal, slope)) if dgt(slope, D64_ZERO) else most


@always_inline
def _stable_reach_one(cut: D64, level: D64, slope: D64, goal: D64, rightwards: Bool, log_z: D64, s: StableShape) -> D64:
    """`_stable_reach` in an Apple kernel (ONE SITE A PART, above `line_log_integral`): the first step, the doublings and the
    halvings are turns that read log h at one site."""
    var most = dmax(D64_ZERO, dsub(dfrom_int(_STABLE_END), cut if rightwards else dneg(cut)))
    var far = _stable_far_step(most, slope, goal)
    var near = D64_ZERO
    var at = far
    var doubled = 0
    var halved = 0
    var halving = False
    for _ in range(1 + 60 + 14):  # small-loop(the steps of one scalar)
        var moved = _stable_moved(cut, at, level, goal, rightwards, log_z, s)
        if halving:
            if moved:
                far = at
            else:
                near = at
            halved += 1
        elif moved or doubled >= 60 or not dlt(far, most):
            halving = True
        else:
            near = far
            far = dmin(most, dmul(D64_TWO, far))
            at = far
            doubled += 1
        if halving:
            if halved >= 14 or not dgt(dsub(far, near), _QUARTER):
                break
            at = dmul(D64_HALF, dadd(near, far))
    return dadd(cut, far) if rightwards else dsub(cut, far)


@always_inline
def _stable_slope(right_one: D64, left_one: D64) -> D64:
    """log h's rate over the log odds from its values a probe to either side (8192 = 1 / (2 probes))."""
    return dmul(dfrom_int(8192), dabs(dsub(right_one, left_one)))


def _stable_side[WHAT: Int](reach: D64, near_end: D64, far_cut: D64, leftwards: Bool, width: D64, log_z: D64,
                            s: StableShape) -> D64:
    """`_stable_side_arm` of a compile-time WHAT."""
    return _stable_side_arm(WHAT, reach, near_end, far_cut, leftwards, width, log_z, s)


@always_inline
def _stable_side_arm(what: Int, reach: D64, near_end: D64, far_cut: D64, leftwards: Bool, width: D64, log_z: D64,
                     s: StableShape) -> D64:
    """The integral of `what` from the cut over the length `reach`, to where the distance to that side's end of (0, L) has fallen to
    `near_end` (`far_cut`: the cut's distance to the other end). The distance t from the cut is width (e^v - 1), v the variable of
    the tanh-sinh rule: next to the cut the nodes stand by the width over which h changes there, further out by equal ratios.
    (Lane w866: the length was formed here as the difference of the two distances to this side's end, which is 0 where the cut
    stands within 1e-16 L of the other end: the side above the cut was lost from |x| = 3e10 on at alpha = 1.5, erfc(1) of the
    tail. `_stable_integral` hands it in from the distances that are small.)"""
    if not dgt(reach, D64_ZERO):
        return D64_ZERO
    var scale = dmin(reach, width)
    if not dgt(scale, D64_ZERO):
        scale = reach
    var whole = dadd(scale, reach)
    var span = sd_log1p(ddiv(reach, scale))
    var total = D64_ZERO
    var mass = D64_ZERO
    for j in range(-QUANTILE_HIGH, QUANTILE_HIGH + 1):  # small-loop(the rule's fixed nodes)
        var node = quantile_node(j)
        var rise = sd_expm1(dmul(span, node[0]))
        # the two distances, each a sum of positive terms
        var near = dsub(near_end, dmul(whole, sd_expm1(dneg(dmul(span, quantile_node(-j)[0])))))
        var far = dadd(far_cut, dmul(scale, rise))
        var value = _stable_value(what, near if leftwards else far, far if leftwards else near, log_z, s)
        total = dadd(total, dmul(dmul(node[1], dadd(D64_ONE, rise)), value))
        mass = dadd(mass, node[1])
    return ddiv(dmul(dmul(scale, span), total), mass)


def _stable_integral[WHAT: Int](log_z: D64, s: StableShape) -> D64:
    """The integral over (0, L) of WHAT, log h = log_z + log V, cut where h = 1 (at the end where h is nearest 1, when it never is).
    Each side runs to where nothing is left of e^-h (above the cut) or of h (below it); past that the tails' integrands are 0 or 1:
    the length on that side stands for them."""
    return _stable_integral_arm[WHAT](WHAT, log_z, s)


@always_inline
def _stable_integral_arm[KNOWN: Int](what: Int, log_z: D64, s: StableShape) -> D64:
    """`_stable_integral`'s statements for `what`, inlined (ONE SITE A PART, above `line_log_integral`; audit w953c). Everywhere but
    in an Apple kernel `what` is the compile-time word KNOWN; there it is a run-time one (KNOWN is not read), log h is read at one
    site, its readings turns of one loop: the 64 halvings, then at the cut and beside it (`probe`: a probe to the right and to the
    left, the cut, and for a steep h two probes to either side), and the two reaches and the two sides are turns of two."""
    if not dgt(s.length, D64_ZERO):
        return D64_ZERO
    var rising = dle(s.alpha, D64_ONE)
    # the cut over the log odds of a / L
    var lo = dneg(dfrom_int(_STABLE_END))
    var hi = dfrom_int(_STABLE_END)
    var cut = D64_ZERO
    var probe = Array[UInt64, 5](fill=D64_ZERO)
    var twice = dmul(D64_TWO, _STABLE_PROBE)
    comptime if is_apple_gpu():
        for turn in range(64 + 5):  # small-loop(the bisection of one scalar, then the probes)
            var i = turn - 64
            var u = dmul(D64_HALF, dadd(lo, hi))
            if i == 0:
                cut = u
            if i >= 0:
                if i == 3 and not dgt(_stable_slope(probe[0], probe[1]), _STABLE_STEEP):
                    break
                var off = twice if i > 2 else _STABLE_PROBE
                u = cut if i == 2 else (dadd(cut, off) if i == 0 or i == 3 else dsub(cut, off))
            var v = _stable_log_h(u, log_z, s)
            if i >= 0:
                probe[i] = v
            elif dgt(v, D64_ZERO) == rising:
                hi = u
            else:
                lo = u
    else:
        for _ in range(64):  # small-loop(the bisection of one scalar)
            var mid = dmul(D64_HALF, dadd(lo, hi))
            var above = dgt(_stable_log_h(mid, log_z, s), D64_ZERO)
            if above == rising:
                hi = mid
            else:
                lo = mid
        cut = dmul(D64_HALF, dadd(lo, hi))
        probe[0] = _stable_log_h(dadd(cut, _STABLE_PROBE), log_z, s)
        probe[1] = _stable_log_h(dsub(cut, _STABLE_PROBE), log_z, s)
        probe[2] = _stable_log_h(cut, log_z, s)
    var left = dmul(s.length, sd_expit(cut))
    var right = dmul(s.length, sd_expit(dneg(cut)))
    var above_cut = right if rising else left  # the length on which h is above 1
    var below_cut = left if rising else right
    # log h's rate over the log odds at the cut, and the distance in which h changes by a factor e
    var slope = _stable_slope(probe[0], probe[1])
    if dlt(slope, _STABLE_FLAT):
        slope = D64_ZERO  # (the probes' own rounding: the nodes then stand over the whole side)
    var width = ddiv(ddiv(dmul(left, right), s.length), slope)
    var level = probe[2]
    if dgt(slope, _STABLE_STEEP):
        # rounding of the size of `slope` would blur the nodes, and log h is nearly a line across the transition: the length A on which
        # h is below e^l is A0 + A1 l + A2 l^2 / 2. The integral of e^-h is the mean of A at l = log h for an exponential h, whose
        # logarithm has the mean -gamma and the mean square gamma^2 + pi^2 / 6; that of h e^-h the mean of A'. What is left out is
        # some 6 / slope^2 of A1 (lane w841: A2 was left out, 1 / slope of it)
        var right_one = probe[0]
        var left_one = probe[1]
        comptime if not is_apple_gpu():  # (there they are read already)
            probe[3] = _stable_log_h(dadd(cut, twice), log_z, s)
            probe[4] = _stable_log_h(dsub(cut, twice), log_z, s)
        var outer = dsub(probe[3], probe[4])
        # 16384 = 1 / probe: the five-point first difference and the second one
        var first = ddiv(dabs(dsub(dmul(dfrom_int(8), dsub(right_one, left_one)), outer)), dmul(_TWELVE, _STABLE_PROBE))
        var second = dmul(dfrom_int(1 << 28), dsub(dadd(right_one, left_one), dmul(D64_TWO, level)))
        var one = ddiv(ddiv(dmul(left, right), s.length), first)
        var two = dmul(ddiv(one, first), dsub(ddiv(dsub(above_cut, below_cut), s.length), ddiv(second, first)))
        if what == SI_DENSITY:
            return dsub(one, dmul(_EULER, two))
        else:
            var beyond = dsub(dmul(_EULER, one), dmul(_HALF_LOG_SQUARE, two))
            return dsub(below_cut, beyond) if what == SI_FALL else dadd(above_cut, beyond)
    if dgt(level, dfrom_int(7)):  # h is above e^7 everywhere
        return s.length if what == SI_REST else D64_ZERO
    # above the cut to e^-54 = 1e-23 of the largest e^-h. Below it h falls at least as the power p = 1 / |1 - 1 / alpha| or
    # 1 / (1 - alpha) of the distance, or faster: cut where h is e^(-42 p / (p - 1)), the integral has lost e^-42 of itself
    var more = dsub(dlog(dadd(dexp(level), dfrom_int(54))), level)
    var less = dmul(dfrom_int(42), dmax(s.alpha, ddiv(D64_ONE, s.alpha)))
    var high_end = D64_ZERO
    var low_end = D64_ZERO
    comptime if is_apple_gpu():
        for leg in range(2):  # small-loop(the side above the cut, then the one below it)
            var end = _stable_reach_one(cut, level, slope, more if leg == 0 else less, rising == (leg == 0), log_z, s)
            if leg == 0:
                high_end = end
            else:
                low_end = end
    else:
        high_end = _stable_reach(cut, level, slope, more, rising, log_z, s)
        low_end = _stable_reach(cut, level, slope, less, not rising, log_z, s)
    # what lies past the two ends
    var high_rest = dmul(s.length, sd_expit(dneg(high_end) if rising else high_end))
    var low_rest = dmul(s.length, sd_expit(low_end if rising else dneg(low_end)))
    # each side's length, from the distances to the end the cut stands nearer to (the others are L less them, to rounding)
    var high_reach = dsub(above_cut, high_rest)
    var low_reach = dsub(below_cut, low_rest)
    if dlt(below_cut, above_cut):
        high_reach = dsub(dmul(s.length, sd_expit(high_end if rising else dneg(high_end))), below_cut)
    else:
        low_reach = dsub(dmul(s.length, sd_expit(dneg(low_end) if rising else low_end)), above_cut)
    var high = D64_ZERO
    var low = D64_ZERO
    comptime if is_apple_gpu():
        for leg in range(2):  # small-loop(the side above the cut, then the one below it)
            var upon = leg == 0
            var word = SI_DENSITY if what == SI_DENSITY else (SI_FALL if upon else SI_REST)
            var part = _stable_side_arm(word, high_reach if upon else low_reach, high_rest if upon else low_rest,
                                        below_cut if upon else above_cut, rising != upon, width, log_z, s)
            if upon:
                high = part
            else:
                low = part
    elif KNOWN < 0:  # (the Apple kernel's `stable_ask` run on the host, checks/native_tests/one_site_forms.mojo: `what` a run-time word)
        var both = what == SI_DENSITY
        high = _stable_side_arm(SI_DENSITY if both else SI_FALL, high_reach, high_rest, below_cut, not rising, width, log_z, s)
        low = _stable_side_arm(SI_DENSITY if both else SI_REST, low_reach, low_rest, above_cut, rising, width, log_z, s)
    else:
        comptime ABOVE = SI_DENSITY if KNOWN == SI_DENSITY else SI_FALL
        comptime BELOW = SI_DENSITY if KNOWN == SI_DENSITY else SI_REST
        high = _stable_side[ABOVE](high_reach, high_rest, below_cut, not rising, width, log_z, s)
        low = _stable_side[BELOW](low_reach, low_rest, above_cut, rising, width, log_z, s)
    # WHERE h IS ON ONE SIDE OF 1 ON ALL OF (0, L) (lane w871) the bisection never moved the end it began from, the cut is the
    # last log odds on the side h is nearest 1 at, and the length past it, e^-700 L, is not a side of the cut: h stays what it is
    # at the cut there. It stood whole for e^-h = 1 (or for 1 - e^-h = 1): 3e-304 added to an integral of 3e-300, 1e-4 of landau's
    # lower tail at 1e-300 (box round r41: its quantile there was 9e-8 off). Two compares an integral; the exponentials only there.
    if what == SI_DENSITY:
        return dadd(high, low)
    elif what == SI_FALL:
        var standing = below_cut
        # (h above 1 everywhere: the bracket's end on the side of a small h is where it began)
        var all_above = deq(lo, dneg(dfrom_int(_STABLE_END)))
        if not rising:
            all_above = deq(hi, dfrom_int(_STABLE_END))
        if all_above:
            standing = dmul(below_cut, dexp(dneg(dexp(level))))
        return dadd(dsub(standing, low), high)
    else:
        var standing = above_cut
        # (h below 1 everywhere: the bracket's end on the side of a large h is where it began)
        var all_below = deq(hi, dfrom_int(_STABLE_END))
        if not rising:
            all_below = deq(lo, dneg(dfrom_int(_STABLE_END)))
        if all_below:
            standing = dneg(dmul(above_cut, sd_expm1(dneg(dexp(level)))))
        return dadd(dsub(standing, high), low)


@always_inline
def _is_levy(alpha: D64, beta: D64) -> Bool:
    return deq(alpha, D64_HALF) and deq(dabs(beta), D64_ONE)


#: alpha log x from which a stable law's upper tail is its leading power to rounding (the next term is some x^-alpha of it)
comptime _STABLE_FAR = bitcast[DType.uint64](Float64(45.0))
#: e^45, that bound on |x| at alpha = 1, where the tails are (1 + b) / (pi |x|), b = beta on the right and -beta on the left, and
#: what is left out is of the size log |x| / |x| of it, 1e-18 (lane w874). Nolan's integral has its cut some 1 / |x| from an end of
#: (0, L): its square, the density, leaves the float64 range at |x| = 1e154 (landau's log density was -inf from there on), and
#: from 1e304 on the cut would lie past the last log odds, and the tail with it
comptime _UNIT_FAR = bitcast[DType.uint64](Float64(3.4934271057485095e19))


@always_inline
def _unit_lean(x: D64, beta: D64) -> D64:
    """b of a far tail at alpha = 1 (`_UNIT_FAR`): beta on the side of x > 0, -beta on the other."""
    return dneg(beta) if dlt(x, D64_ZERO) else beta


@always_inline
def _stable_is_far(spread: D64, alpha: D64) -> Bool:
    """The leading power is the upper tail to rounding, `spread` = alpha log x being past `_STABLE_FAR` (so this is asked for a
    far x only). The tail's series has the terms -+ Gamma(n alpha) (1 + t^2)^(n / 2) sin(n h) x^(-n alpha) / (pi n!), t = beta tan(pi alpha / 2) and
    h = pi alpha / 2 + atan t; sin h has the factor 1 + beta, and with it every sin(n h), so beta leaves the quotient of the first two
    alone: it is below Gamma(2 alpha) / Gamma(alpha) x^-alpha / |cos(pi alpha / 2)|, six times e^-45 over that cosine. Beside
    alpha = 1, where S1's variable stands 1 / |cos| from the law's place, the bound moves out by the cosine's logarithm, 36 at the
    most, and Nolan's integral is taken before it. (Lane w870: it moved out by -log(1 + beta), where the integral has fewer
    digits than the power, and not beside alpha = 1: 7e-6 of the tail at 1e20 for alpha = 1 + 2^-50, beta = 1.)"""
    return dgt(dadd(spread, dlog(dabs(dcospi(dmul(D64_HALF, alpha))))), _STABLE_FAR)


@always_inline
def _stable_far_log(lx: D64, alpha: D64, beta: D64) -> D64:
    """log P(X > x) of levy_stable (S1's variable, x > 0) from lx = log x where alpha lx is past `_STABLE_FAR` (`_UNIT_FAR` at alpha = 1)
    (lane w866): Gamma(alpha) sin(pi alpha / 2) (1 + beta) x^-alpha / pi, the first term of the tail's series; -inf at
    beta = -1, whose upper tail is no power. (Nolan's integral has its cut e^(-alpha lx) from an end of (0, L) there, past
    the float64 range from x = 5e202 on at alpha = 1.5.)"""
    # (`dlgamma`, which `sd_gammaln` is above 0: its reflection is not compiled, lane w1002)
    var head = dsub(dadd(dlgamma(alpha), dlog(dsinpi(dmul(D64_HALF, alpha)))), _LOG_PI)
    return dsub(dadd(head, sd_log1p(beta)), dmul(alpha, lx))


def stable_far_log_tail(x_in: D64, own: D64, alpha: D64, beta_in: D64, zero_form: D64, upper: Bool) -> D64:
    """The logarithm of a tail `own` of levy_stable that is below 1e-300 (lane w866): the normal law's own at alpha = 2, the
    leading power where the tail is the far one (`_stable_far_log`), else log(own)."""
    comptime if is_apple_gpu():
        return stable_ask(x_in, alpha, beta_in, zero_form, upper, D_BETA_FAR)
    else:
        if deq(alpha, D64_TWO):
            var z = ddiv(x_in, _SQRT2)
            return d_log_ndtr(dneg(z) if upper else z)
        return _stable_far_log_tail_sites(x_in, own, alpha, beta_in, zero_form, upper)


@always_inline
def _stable_far_log_tail_sites(x_in: D64, own: D64, alpha: D64, beta_in: D64, zero_form: D64, upper: Bool) -> D64:
    """`stable_far_log_tail` below alpha = 2, in every column but an Apple kernel."""
    if deq(alpha, D64_ONE):
        # (past `_UNIT_FAR` a tail this small is the leading power, whose logarithm outlives it: a subnormal `own` has lost digits)
        if dgt(dabs(x_in), _UNIT_FAR):
            return _stable_far_log(dlog(dabs(x_in)), alpha, _unit_lean(x_in, beta_in))
        return dlog(own)
    var x = x_in
    if not deq(zero_form, D64_ZERO):
        x = dsub(x, stable_zeta(alpha, beta_in))
    var beta = beta_in
    var over = upper
    if dlt(x, D64_ZERO):
        x = dneg(x)
        beta = dneg(beta)
        over = not over
    if over and dgt(x, D64_ZERO):
        var lx = dlog(x)
        var spread = dmul(alpha, lx)
        if dgt(spread, _STABLE_FAR) and _stable_is_far(spread, alpha):
            return _stable_far_log(lx, alpha, beta)
    return dlog(own)


@always_inline
def _levy_low(x: D64) -> D64:
    """Levy's lower tail at x > 0, P(|N| > 1 / sqrt x): the statement of levy's own row (core/law_maps_more.mojo), so the one law has one
    answer under its two names."""
    return d_normal_sf2(ddiv(D64_ONE, dsqrt(x)))


def stable_tail(x_in: D64, alpha: D64, beta_in: D64, zero_form: D64, upper: Bool) -> D64:
    """P(X <= x) or P(X > x) (`upper`) of levy_stable, standardized; `zero_form` not 0: Nolan's S0 parameterization, else S1."""
    comptime if is_apple_gpu():
        return stable_ask(x_in, alpha, beta_in, zero_form, upper, D_BETA_VALUE)
    else:
        if deq(alpha, D64_TWO):
            var z = ddiv(x_in, _SQRT2)
            return sd_ndtr(dneg(z) if upper else z)
        if deq(alpha, D64_ONE) and deq(beta_in, D64_ZERO):
            return _cauchy_low(dneg(x_in) if upper else x_in)
        return _stable_tail_sites(x_in, alpha, beta_in, zero_form, upper)


@always_inline
def _stable_tail_sites(x_in: D64, alpha: D64, beta_in: D64, zero_form: D64, upper: Bool) -> D64:
    """`stable_tail` past its two closed laws, in every column but an Apple kernel."""
    var x = x_in
    if not deq(zero_form, D64_ZERO):
        x = dsub(x, stable_zeta(alpha, beta_in))
    var beta = beta_in
    var over = upper
    if deq(alpha, D64_ONE):
        if dlt(beta, D64_ZERO):  # -X is the law at -beta
            x = dneg(x)
            beta = dneg(beta)
            over = not over
        if dgt(dabs(x), _UNIT_FAR):  # (one compare per value: the far tail is its leading power, the other one its complement)
            var far = ddiv(ddiv(dadd(D64_ONE, _unit_lean(x, beta)), _PI), dabs(x))
            return far if dlt(x, D64_ZERO) != over else dsub(D64_ONE, far)
        var level = dneg(ddiv(dmul(_HALF_PI, x), beta))
        var s = StableShape(alpha, beta)
        var part = _stable_integral[SI_REST](level, s) if over else _stable_integral[SI_FALL](level, s)
        return dmin(D64_ONE, ddiv(part, _PI))
    if dlt(x, D64_ZERO):
        x = dneg(x)
        beta = dneg(beta)
        over = not over
    if _is_levy(alpha, beta):
        if dlt(beta, D64_ZERO):  # past the end of the support
            return D64_ZERO if over else D64_ONE
        if not dgt(x, D64_ZERO):
            return D64_ONE if over else D64_ZERO
        return sd_erf(ddiv(D64_HALF, dsqrt(dmul(D64_HALF, x)))) if over else _levy_low(x)
    var s = StableShape(alpha, beta)
    var below = dlt(alpha, D64_ONE)
    # the mass on the other side of 0 is (pi - L) / pi
    var beyond = s.gap if below else dsub(_PI, s.length)
    if not dgt(x, D64_ZERO):
        return ddiv(s.length if over else beyond, _PI)
    var lx = dlog(x)
    var spread = dmul(alpha, lx)
    if dgt(spread, _STABLE_FAR):  # (one compare per value: the far tail is its leading power)
        if _stable_is_far(spread, alpha):
            var far = dexp(_stable_far_log(lx, alpha, beta))
            return far if over else dsub(D64_ONE, far)
    var level = dmul(s.power, lx)
    if over:
        return dmin(D64_ONE, ddiv(_stable_integral[SI_REST](level, s) if below else _stable_integral[SI_FALL](level, s), _PI))
    var part = _stable_integral[SI_FALL](level, s) if below else _stable_integral[SI_REST](level, s)
    return dmin(D64_ONE, ddiv(dadd(beyond, part), _PI))


@always_inline
def stable_ask(x_in: D64, alpha: D64, beta_in: D64, zero_form: D64, upper: Bool, ask: Int) -> D64:
    """LEVY_STABLE (and landau, alpha = beta = 1) IN AN APPLE KERNEL (ONE SITE A PART, above `line_log_integral`; lane w1002), one call for
    what a caller reads of the law at a finite x:
      D_BETA_VALUE  `stable_tail`: the lower or `upper` tail;
      D_BETA_FAR    `stable_far_log_tail`: the logarithm of that tail where it is below 1e-300;
      D_BETA_FRONT  `stable_logpdf`: the log density (`upper` is not read).
    The three were functions of their own, each with its shape, its leading power and its copy of Nolan's integral, and a kernel
    that reads a tail and the density held all three (the censored one was 931,866 instructions of the million). Here the shape,
    the power and the integral stand once and `ask` says which integrand and what is made of it: the statements of the other
    columns' functions, on the same operands in the same order. Outside the support (alpha < 1, |beta| = 1) the range of the
    integral is empty and the tails are 0 and 1 and the logarithm of the density -inf without a test of the ends."""
    var density = ask == D_BETA_FRONT
    var logged = ask == D_BETA_FAR
    if deq(alpha, D64_TWO):
        var z = ddiv(x_in, _SQRT2)
        if density:
            return dsub(d_norm_logpdf(z), dmul(D64_HALF, _LN2))
        if upper:
            z = dneg(z)
        return d_log_ndtr(z) if logged else sd_ndtr(z)  # (plain, here and in `stable_tail`: z is a rounded quotient)
    var unit = deq(alpha, D64_ONE)
    var x = x_in
    if not unit and not deq(zero_form, D64_ZERO):
        x = dsub(x, stable_zeta(alpha, beta_in))
    var beta = beta_in
    var over = upper
    if dlt(beta if unit else x, D64_ZERO):  # -X is the law at -beta
        x = dneg(x)
        beta = dneg(beta)
        over = not over
    var levy = not unit and _is_levy(alpha, beta)
    # the far tail is its leading power (`_UNIT_FAR`, `_stable_is_far`)
    var far = unit and dgt(dabs(x), _UNIT_FAR)
    var lx = D64_ZERO
    if (far and ask != D_BETA_VALUE) or (not unit and dgt(x, D64_ZERO) and (logged or not levy)):
        lx = dlog(dabs(x))
        if not unit:
            var spread = dmul(alpha, lx)
            if dgt(spread, _STABLE_FAR):
                far = _stable_is_far(spread, alpha)
    var closed = D64_NAN  # the tail of a law that has it in closed form
    if unit and deq(beta, D64_ZERO) and not (far and logged):
        if density:
            return dneg(dadd(_LOG_PI, _log1p_square(x)))
        closed = _cauchy_low(dneg(x) if over else x)
    elif levy and not (far and logged and over):
        var outside = dlt(beta, D64_ZERO)
        if density:
            if outside or not dgt(x, D64_ZERO):
                return D64_NEG_INF
            return dsub(dneg(dadd(_LOG_SQRT_2PI, dmul(dmul(_THREE, D64_HALF), dlog(x)))), ddiv(D64_HALF, x))
        if outside:
            closed = D64_ZERO if over else D64_ONE
        elif not dgt(x, D64_ZERO):
            closed = D64_ONE if over else D64_ZERO
        else:
            closed = sd_erf(ddiv(D64_HALF, dsqrt(dmul(D64_HALF, x)))) if over else _levy_low(x)
    elif far:
        var share: D64
        var small = over
        if unit and not density and not logged:
            share = ddiv(ddiv(dadd(D64_ONE, _unit_lean(x, beta)), _PI), dabs(x))
            small = dlt(x, D64_ZERO) != over
        else:
            var power = _stable_far_log(lx, alpha, _unit_lean(x, beta))
            if density:  # its slope: 1 / |x| of the power, alpha / x past alpha = 1
                return dsub(power if unit else dadd(power, dlog(alpha)), lx)
            if logged and (unit or over):
                return power
            share = dexp(power)
        closed = share if small else dsub(D64_ONE, share)
    if not disnan(closed):
        return dlog(closed) if logged else closed
    var s = StableShape(alpha, beta)
    var below = dlt(alpha, D64_ONE)
    if density and not unit and not dgt(s.length, D64_ZERO):
        return D64_NEG_INF
    var beyond = D64_ZERO
    if not unit:
        # the mass on the other side of 0 is (pi - L) / pi
        beyond = s.gap if below else dsub(_PI, s.length)
        if not dgt(x, D64_ZERO):
            if density:
                # Gamma(1 + 1 / alpha) cos(t0) cos(alpha t0)^(1 / alpha) / pi, cos t0 = sin L
                var back = ddiv(D64_ONE, alpha)
                var sine = _sin_of(s.base if below else s.length)  # (below 1 the base is pi - L or L)
                var angle = dmul(s.head, dmul(dsub(alpha, D64_ONE), back))
                return dsub(dadd(dadd(dlgamma(dadd(D64_ONE, back)), dlog(sine)), angle), _LOG_PI)
            var side = ddiv(s.length if over else beyond, _PI)
            return dlog(side) if logged else side
    var level = dneg(ddiv(dmul(_HALF_PI, x), beta)) if unit else dmul(s.power, lx)
    var what = SI_REST if (unit or below) == over else SI_FALL
    if density:
        what = SI_DENSITY
    var part = _stable_integral_arm[-1](what, level, s)
    if density:
        var whole = dlog(part)
        var rest = dlog(dmul(D64_TWO, beta) if unit else dabs(s.power))
        if unit:
            return dsub(whole, rest)
        return dsub(dsub(dadd(whole, rest), lx), _LOG_PI)
    if not unit and not over:
        part = dadd(beyond, part)
    var tail = dmin(D64_ONE, ddiv(part, _PI))
    return dlog(tail) if logged else tail


def stable_logpdf(x_in: D64, alpha: D64, beta_in: D64, zero_form: D64) -> D64:
    """The log density of levy_stable, standardized."""
    comptime if is_apple_gpu():
        return stable_ask(x_in, alpha, beta_in, zero_form, False, D_BETA_FRONT)
    else:
        if deq(alpha, D64_TWO):
            return dsub(d_norm_logpdf(ddiv(x_in, _SQRT2)), dmul(D64_HALF, _LN2))
        if deq(alpha, D64_ONE) and deq(beta_in, D64_ZERO):
            return dneg(dadd(_LOG_PI, _log1p_square(x_in)))
        return _stable_logpdf_sites(x_in, alpha, beta_in, zero_form)


@always_inline
def _stable_logpdf_sites(x_in: D64, alpha: D64, beta_in: D64, zero_form: D64) -> D64:
    """`stable_logpdf` past its two closed laws, in every column but an Apple kernel."""
    var x = x_in
    if not deq(zero_form, D64_ZERO):
        x = dsub(x, stable_zeta(alpha, beta_in))
    var beta = beta_in
    if deq(alpha, D64_ONE):
        if dlt(beta, D64_ZERO):
            x = dneg(x)
            beta = dneg(beta)
        if dgt(dabs(x), _UNIT_FAR):  # the far tail's slope, 1 / |x| of its leading power
            var lx = dlog(dabs(x))
            return dsub(_stable_far_log(lx, alpha, _unit_lean(x, beta)), lx)
        var s = StableShape(alpha, beta)
        var part = _stable_integral[SI_DENSITY](dneg(ddiv(dmul(_HALF_PI, x), beta)), s)
        return dsub(dlog(part), dlog(dmul(D64_TWO, beta)))
    if dlt(x, D64_ZERO):
        x = dneg(x)
        beta = dneg(beta)
    if _is_levy(alpha, beta):
        if dlt(beta, D64_ZERO) or not dgt(x, D64_ZERO):
            return D64_NEG_INF
        return dsub(dneg(dadd(_LOG_SQRT_2PI, dmul(dmul(_THREE, D64_HALF), dlog(x)))), ddiv(D64_HALF, x))
    var s = StableShape(alpha, beta)
    if not dgt(s.length, D64_ZERO):
        return D64_NEG_INF
    if not dgt(x, D64_ZERO):
        # Gamma(1 + 1 / alpha) cos(t0) cos(alpha t0)^(1 / alpha) / pi, cos t0 = sin L
        var back = ddiv(D64_ONE, alpha)
        var sine = _sin_of(s.base if dlt(alpha, D64_ONE) else s.length)  # (below 1 the base is pi - L or L)
        var angle = dmul(s.head, dmul(dsub(alpha, D64_ONE), back))
        return dsub(dadd(dadd(dlgamma(dadd(D64_ONE, back)), dlog(sine)), angle), _LOG_PI)
    var lx = dlog(x)
    var spread = dmul(alpha, lx)
    if dgt(spread, _STABLE_FAR):  # the far tail's slope: alpha / x of its leading power
        if _stable_is_far(spread, alpha):
            return dsub(dadd(_stable_far_log(lx, alpha, beta), dlog(alpha)), lx)
    var part = _stable_integral[SI_DENSITY](dmul(s.power, lx), s)
    return dsub(dsub(dadd(dlog(part), dlog(dabs(s.power))), lx), _LOG_PI)


def landau_tail(x: D64, upper: Bool) -> D64:
    """landau as SciPy computes it, levy_stable's law at alpha = 1, beta = 1 (the characteristic function
    exp(-|t| - (2 i / pi) t log|t|), Boost's landau_distribution(0, 1)). Landau's own variable lambda, whose density is the integral
    SciPy's page prints, is pi x / 2 + log(pi / 2)."""
    return stable_tail(x, D64_ONE, D64_ONE, D64_ZERO, upper)


def landau_logpdf(x: D64) -> D64:
    return stable_logpdf(x, D64_ONE, D64_ONE, D64_ZERO)


# ================================================================ irwinhall

comptime _SPLINE_MOST = 64


def _spline(x: D64, order: Int, cell: Int, summed: Bool) -> D64:
    """The cardinal B-spline of `order` <= _SPLINE_MOST + 1 on the knots 0, 1, .. at x in [cell, cell + 1], or the sum of its values at
    x, x - 1, .. : all the values at x's place in each cell by the recurrence in the order, every term at least 0."""
    var at = Array[UInt64, _SPLINE_MOST + 2](fill=D64_ZERO)
    var f = dsub(x, dfrom_int(cell))
    at[0] = D64_ONE
    for m in range(2, order + 1):  # small-loop(the orders up to sixty-five)
        var back = ddiv(D64_ONE, dfrom_int(m - 1))
        for j in range(m - 1, -1, -1):  # small-loop(the cells of the spline)
            var here = dadd(f, dfrom_int(j))
            var one = dmul(here, at[j]) if j < m - 1 else D64_ZERO
            var two = dmul(dsub(dfrom_int(m), here), at[j - 1]) if j > 0 else D64_ZERO
            at[j] = dmul(back, dadd(one, two))
    if not summed:
        return at[cell]
    var total = D64_ZERO
    for j in range(cell + 1):  # small-loop(the cells below x)
        total = dadd(total, at[j])
    return total


#: log(sinh w / w) = sum c_k w^(2 k), c_k = 2^(2 k - 1) B_2k / (k (2 k)!) = (-1)^(k + 1) zeta(2 k) / (k pi^(2 k)): its first eleven
#: coefficients (the twelfth term is below 3e-18 of the first where |w| <= 1/2), each the decimal of its quotient of whole
#: numbers to seventeen digits, worked by long division: 1 / 6, -1 / 180, 1 / 2835, -1 / 37800, 1 / 467775,
#: -691 / 3831077250, 2 / 127702575, -3617 / 2605132530000, 43867 / 350813659321125, -174611 / 15313294652906250,
#: 1709026 / 1627190689817818125
comptime _SC1 = bitcast[DType.uint64](Float64(0.16666666666666667))
comptime _SC2 = bitcast[DType.uint64](Float64(-0.0055555555555555556))
comptime _SC3 = bitcast[DType.uint64](Float64(3.5273368606701940e-4))
comptime _SC4 = bitcast[DType.uint64](Float64(-2.6455026455026455e-5))
comptime _SC5 = bitcast[DType.uint64](Float64(2.1377799155576933e-6))
comptime _SC6 = bitcast[DType.uint64](Float64(-1.8036702340053310e-7))
comptime _SC7 = bitcast[DType.uint64](Float64(1.5661391322766984e-8))
comptime _SC8 = bitcast[DType.uint64](Float64(-1.3884130493737299e-9))
comptime _SC9 = bitcast[DType.uint64](Float64(1.2504359176004996e-10))
comptime _SC10 = bitcast[DType.uint64](Float64(-1.1402575602296091e-11))
comptime _SC11 = bitcast[DType.uint64](Float64(1.0502923908637557e-12))


@always_inline
def _sinhc_step(a: SIMD[DType.uint64, 2], wr: D64, wi: D64, c: D64) -> SIMD[DType.uint64, 2]:
    """a W + c: a and W complex (real part, imaginary part), c real."""
    return SIMD[DType.uint64, 2](dadd(dsub(dmul(a[0], wr), dmul(a[1], wi)), c), dadd(dmul(a[0], wi), dmul(a[1], wr)))


@always_inline
def _log_sinhc(wr: D64, wi: D64) -> SIMD[DType.uint64, 2]:
    """log(sinh w / w), real and imaginary part, at W = w^2 = wr + i wi with |W| <= 1/4: the series above by Horner's rule."""
    var a = SIMD[DType.uint64, 2](_SC11, D64_ZERO)
    a = _sinhc_step(a, wr, wi, _SC10)
    a = _sinhc_step(a, wr, wi, _SC9)
    a = _sinhc_step(a, wr, wi, _SC8)
    a = _sinhc_step(a, wr, wi, _SC7)
    a = _sinhc_step(a, wr, wi, _SC6)
    a = _sinhc_step(a, wr, wi, _SC5)
    a = _sinhc_step(a, wr, wi, _SC4)
    a = _sinhc_step(a, wr, wi, _SC3)
    a = _sinhc_step(a, wr, wi, _SC2)
    a = _sinhc_step(a, wr, wi, _SC1)
    return _sinhc_step(a, wr, wi, D64_ZERO)


def _irwin_near(x: D64, n: D64, r: D64, step: D64, cumulative: Bool) -> D64:
    """`_irwin_far`'s integral where the whole line of the rule lies within |r + i t| <= 1 (a count from some twenty thousand
    on; lane w866). The generating function is e^(-s / 2) sinh(s / 2) / (s / 2), so n times its logarithm is -n s / 2 +
    n G(w), G = log(sinh w / w) at w = s / 2 by its series: the modulus is n (Re G(w) - G(r / 2)), the angle
    t (x - n / 2) + n Im G(w), and the head r (x - n / 2) + n G(r / 2). (As the quotient of 1 - e^-s by s the modulus was n / 2
    times the difference of two logarithms, each of its own rounding, the angle n times the difference of two arctangents
    and the head n log((1 - e^-r) / r): 1e-16 n of the answer each, 5e-9 at n = 1e6.)"""
    var off = dsub(x, dmul(D64_HALF, n))
    var rr = dmul(r, r)
    var floor_ = _log_sinhc(dmul(_QUARTER, rr), D64_ZERO)[0]
    var total = ddiv(D64_HALF, r) if cumulative else D64_HALF
    for j in range(1, 240):  # small-loop(the rule's nodes: some ninety)
        var t = dmul(step, dfrom_int(j))
        var tt = dmul(t, t)
        var g = _log_sinhc(dmul(_QUARTER, dsub(rr, tt)), dmul(D64_HALF, dmul(r, t)))
        var fall = dmul(n, dsub(g[0], floor_))
        if dlt(fall, dneg(_LEVEL)):
            break
        var turn = ddiv(dadd(dmul(t, off), dmul(n, g[1])), _PI)
        var part = dcospi(turn)
        if cumulative:
            part = ddiv(dadd(dmul(r, part), dmul(t, dsinpi(turn))), dadd(rr, tt))
        total = dadd(total, dmul(dexp(fall), part))
    var head = dadd(dmul(r, off), dmul(n, floor_))
    return dmax(D64_ZERO, dmul(dexp(head), ddiv(dmul(step, total), _PI)))


def _irwin_far(x: D64, n: D64, cumulative: Bool) -> D64:
    """The density or the lower tail for a large n at 0 < x <= n / 2 (the module note): with z = -r + i t,
    ((1 - e^z) / -z)^n e^(-z x), over r - i t for the tail."""
    var goal = ddiv(x, n)
    var lo = D64_ZERO
    var hi = ddiv(D64_ONE, goal)
    for _ in range(40):  # small-loop(the saddle point, to a rough value: any line r > 0 gives the integral)
        var mid = dmul(D64_HALF, dadd(lo, hi))
        if dgt(dsub(ddiv(D64_ONE, mid), ddiv(D64_ONE, sd_expm1(mid))), goal):
            lo = mid
        else:
            hi = mid
    var r = dmax(hi, dsqrt(ddiv(_TWELVE, n)))
    var q = dexp(dneg(r))
    var less = dneg(sd_expm1(dneg(r)))  # 1 - e^-r
    var spread = ddiv(n, _TWELVE)
    if dgt(r, _TWENTIETH):
        spread = dmul(n, dsub(ddiv(D64_ONE, dmul(r, r)), ddiv(q, dmul(less, less))))
    var step = ddiv(_PI, dmul(dfrom_int(20), dsqrt(spread)))
    var last = dmul(step, dfrom_int(239))
    if dle(dadd(dmul(r, r), dmul(last, last)), D64_ONE):  # (once per value: every node of the rule is within the series)
        return _irwin_near(x, n, r, step, cumulative)
    var total = ddiv(D64_HALF, r) if cumulative else D64_HALF
    var square = dmul(less, less)
    for j in range(1, 240):  # small-loop(the rule's nodes: some ninety)
        var t = dmul(step, dfrom_int(j))
        var turn = ddiv(t, _PI)
        var half = dsinpi(dmul(D64_HALF, turn))
        var ratio = ddiv(t, r)
        var size = dsub(sd_log1p(ddiv(dmul(dmul(_FOUR, q), dmul(half, half)), square)), sd_log1p(dmul(ratio, ratio)))
        var fall = dmul(dmul(D64_HALF, n), size)
        if dlt(fall, dneg(_LEVEL)):
            break
        var sine = dsinpi(turn)
        var angle = dadd(datan2_words(dneg(dmul(q, sine)), dsub(D64_ONE, dmul(q, dcospi(turn)))), datan_pos(ratio))
        var phase = ddiv(dsub(dmul(n, angle), dmul(t, x)), _PI)
        var part = dcospi(phase)
        if cumulative:
            part = ddiv(dsub(dmul(r, part), dmul(t, dsinpi(phase))), dadd(dmul(r, r), dmul(t, t)))
        total = dadd(total, dmul(dexp(fall), part))
    var head = dadd(dmul(n, dlog(ddiv(less, r))), dmul(r, x))
    return dmax(D64_ZERO, dmul(dexp(head), ddiv(dmul(step, total), _PI)))


def irwin_low(x: D64, n: D64) -> D64:
    """irwinhall's lower tail inside the support; the upper one is that of n - x."""
    if dle(n, dfrom_int(_SPLINE_MOST)):
        var count = dto_int(n)
        return dmin(D64_ONE, _spline(x, count + 1, min(dto_int(dfloor(x)), count - 1), True))
    comptime if is_apple_gpu():  # (the two integrals at one site)
        var low = dle(dmul(D64_TWO, x), n)
        var part = _irwin_far(x if low else dsub(n, x), n, True)
        return part if low else dsub(D64_ONE, part)
    else:
        if dle(dmul(D64_TWO, x), n):
            return _irwin_far(x, n, True)
        return dsub(D64_ONE, _irwin_far(dsub(n, x), n, True))


def irwin_pdf(x: D64, n: D64) -> D64:
    if dle(n, dfrom_int(_SPLINE_MOST)):
        var count = dto_int(n)
        return _spline(x, count, min(dto_int(dfloor(x)), count - 1), False)
    var near = dmin(x, dsub(n, x))
    return _irwin_far(near, n, False) if dgt(near, D64_ZERO) else D64_ZERO


# ================================================================ ksone


def _smirnov_low(count: D64, x: D64, slope: Bool) -> D64:
    """ksone's lower tail at n x <= `_low_reach` (n = `count`, any), or its slope: Abel's identity leaves the terms j > n (1 - x) of
    Smirnov's sum, with m = n - j C(n, m) x (1 + x - m / n)^(n - m - 1) (m / n - x)^m, at most ten of them, of alternating sign (at
    n x = 10 the largest is five thousand times the sum)."""
    var total = D64_ZERO
    var level = D64_ZERO
    for m in range(11):  # small-loop(at most ten terms)
        if dgt(dfrom_int(m), count):
            break
        var at = ddiv(dfrom_int(m), count)
        var off = dsub(x, at)
        if m > 0:
            if not dgt(off, D64_ZERO):
                break
            level = dadd(level, dlog(ddiv(dsub(count, dfrom_int(m - 1)), dfrom_int(m))))
        var up = dadd(D64_ONE, off)
        var left = dsub(count, dfrom_int(m + 1))
        var e = dadd(dadd(level, dlog(x)), dmul(left, sd_log1p(off)))
        var bend = dadd(ddiv(D64_ONE, x), ddiv(left, up))
        if m > 0:
            e = dadd(e, dmul(dfrom_int(m), dlog(off)))
            bend = dadd(bend, ddiv(dfrom_int(m), off))
        var term = dexp(e)
        if slope:
            term = dmul(term, bend)
        total = dsub(total, term) if m % 2 == 1 else dadd(total, term)
    return total


@always_inline
def _is_long(n: D64) -> Bool:
    """Smirnov's sum has more terms than one element forms (SciPy's own bound, SMIRNOV_MAX_COMPUTE_N): `_smirnov_long`."""
    return dgt(n, dfrom_int(1000000))


@always_inline
def _low_reach(n: D64) -> D64:
    """The n x up to which ksone's lower tail is `_smirnov_low`'s: 3, and 10 above 10^4 samples, where 1 less the sum of all terms has
    lost the digits of a tail of the order 2 n x^2, and where past it the steps' trace in `_smirnov_long`, which falls as
    e^(-2.09 n x), is below 1e-10 of the tail (lane w834)."""
    return _TEN if dgt(n, dfrom_int(10000)) else _THREE


@always_inline
def _smirnov_long(n: D64, x: D64) -> D64:
    """The logarithm of ksone's upper tail for n above 10^6. With y = n x^2 up to 2 it is
    -2 y - 2 x / 3 + 4 (x^2 - y x^2) / 9 + 4 x / (45 n) - 88 x^3 / 405, Smirnov's expansion through n^(-3/2) as a logarithm: the next terms
    are of the order n^-2, below 1e-12. (Its coefficients were worked out again, lane w834, from the Laplace transform of the lower tail
    at a fixed n x: 1 / 45 and 88 / 405 from its poles' third order.) Above, where the powers of x have grown with y, the sum of
    Smirnov's terms is the integral of their continuation in j (the difference falls as e^(-2.09 n x), n x being above 1000):
    LT_SMIRNOV. (SciPy answers e^(-(6 n x + 1)^2 / (18 n)) there, the first two terms and an e^(-1 / (18 n)).)"""
    var square = dmul(x, x)
    var y = dmul(n, square)
    if dgt(y, D64_TWO):
        return dadd(line_log_integral[LT_SMIRNOV](D64_ZERO, n, x, D64_ZERO, D64_ZERO, D64_ZERO), _d_stirling_tail(n))
    var small = ddiv(dmul(_FOUR, dmul(square, dsub(D64_ONE, y))), dfrom_int(9))
    small = dadd(small, dsub(ddiv(dmul(_FOUR, x), dmul(dfrom_int(45), n)), ddiv(dmul(dfrom_int(88), dmul(x, square)), dfrom_int(405))))
    return dsub(small, dadd(dmul(D64_TWO, y), ddiv(dmul(D64_TWO, x), _THREE)))


@always_inline
def smirnov_upper[ONE_PEAK: Bool = False](n: D64, x: D64) -> D64:
    """ksone's upper tail at any n, 0 < x < 1 (the Kolmogorov-Smirnov tests' p-value too, x_prep/scorecard.mojo). ONE_PEAK:
    `smirnov_sum`'s early end. For n above 10^6 and n x up to `_low_reach` it is 1 less the lower tail, whose few terms are exact: the
    expansion leaves the steps' trace there, 1.2e-9 at n x = 2.9 (lane w868)."""
    if _is_long(n):
        if dle(dmul(n, x), _low_reach(n)):
            return dsub(D64_ONE, _smirnov_low(n, x, False))
        return dexp(_smirnov_long(n, x))
    return smirnov_sum[ONE_PEAK](dto_int(n), x)


def ksone_tail(x: D64, n: D64, upper: Bool) -> D64:
    comptime if is_apple_gpu():  # (the two sides' sums at one site each: audit w953c)
        var long = _is_long(n)
        if (long or not upper) and dle(dmul(n, x), _low_reach(n)):
            var low = _smirnov_low(n, x, False)
            return dsub(D64_ONE, low) if upper else dmax(D64_ZERO, dmin(D64_ONE, low))
        if long:
            var e = _smirnov_long(n, x)
            return dexp(e) if upper else dneg(sd_expm1(e))
        var high = smirnov_sum(dto_int(n), x)
        return high if upper else dsub(D64_ONE, high)
    else:
        if upper:
            return smirnov_upper(n, x)
        if dle(dmul(n, x), _low_reach(n)):
            return dmax(D64_ZERO, dmin(D64_ONE, _smirnov_low(n, x, False)))
        if _is_long(n):
            return dneg(sd_expm1(_smirnov_long(n, x)))
        return dsub(D64_ONE, smirnov_sum(dto_int(n), x))


def ksone_pdf(x: D64, n: D64) -> D64:
    """The density: minus the slope of Smirnov's sum, each term times its own logarithmic slope."""
    if deq(x, D64_ZERO):
        return D64_ONE  # x (1 + x)^(n - 1) near 0
    if deq(x, D64_ONE):
        return D64_ONE if deq(n, D64_ONE) else D64_ZERO
    if dle(dmul(n, x), _low_reach(n)):
        return dmax(D64_ZERO, _smirnov_low(n, x, True))
    if _is_long(n):
        var y = dmul(n, dmul(x, x))
        if dgt(y, D64_TWO):
            return dexp(dadd(line_log_integral[LT_SMIRNOV_SLOPE](D64_ZERO, n, x, D64_ZERO, D64_ZERO, D64_ZERO), _d_stirling_tail(n)))
        # minus the slope of `_smirnov_long`: 4 n x + 2 / 3 - 8 x (1 - 2 n x^2) / 9 - 4 / (45 n) + 88 x^2 / 135
        var lift = dsub(D64_ONE, dmul(D64_TWO, y))
        var bend = dadd(dmul(_FOUR, dmul(n, x)), ddiv(D64_TWO, _THREE))
        bend = dsub(bend, ddiv(dmul(dfrom_int(8), dmul(x, lift)), dfrom_int(9)))
        bend = dadd(bend, dsub(ddiv(dmul(dfrom_int(88), dmul(x, x)), dfrom_int(135)), ddiv(_FOUR, dmul(dfrom_int(45), n))))
        return dmul(bend, dexp(_smirnov_long(n, x)))
    return dmax(D64_ZERO, smirnov_sum[False, True](dto_int(n), x))


# ================================================================ kstwo

# (lane w841) THE LOWER TAIL IS EXACT AT EVERY n, with no expansion in 1 / sqrt n. n F_n(u) for u = s / n is a Poisson process N_s
# given N_n = n, and D_n < x says that N_s - s stays within t = n x of 0. With A_n the probability that the free process does so and has
# N_n = n, P(D_n < x) = c_n A_n, c_n = n! e^n / n^n, and the sum of e^(-q n) A_n over n >= 0 is the potential density at 0 of s - N_s
# killed on leaving (-t, t): W(t)^2 / W(2 t), W the process's scale function, whose Laplace transform is 1 / (b - 1 + e^-b - q)
# (t <= 1: W(u) is e^((1 + q) u) up to 1, and the coefficients are Durbin's (2 t - 1)^n e^-n). So A_n is the sum of e^(n q) (residue) over
# the zeros q of W(2 t). W is the sum of e^(b u) / (1 - e^-b) over the roots b of b - 1 + e^-b = q: two of them near 0, a +- i b for q < 0,
# and the others at a real part of -2.09 and less, 4 e^(-2.09 t) / (8 (2 t + 1/3)) of the answer: 1e-16 at t = 16. From there on the
# two alone (`_ks_modes`) are the law to rounding; below it Durbin's matrix is at most 31 wide (`_ks_matrix`).
# (Lane w834 came to the same zeros from the law's generating function, R_a(z)^2 / R_2a(z) with z = w e^-w and w = t cot t +- i t: its
# t is b here, its g = 1 / t - cot t is c / b, its f is c + log(b / sin b) and its 1 / (cos h P) the residue below. One body is kept,
# this one: its matrix does not leave the float64 range from n = 2000 on and serves every n where n x is at most 16, the slope is
# chosen at compile time, and the upper tail has the both-sided paths to four orders (lane w861).)

#: n x up to which the matrix is taken, and its width
comptime _KS_NARROW = 16
comptime _KS_WIDE = 2 * _KS_NARROW
comptime _KS_FALLING = 24  # 1 / 24! is below 1e-23
comptime _INVERSE_E = bitcast[DType.uint64](Float64(0.36787944117144233))
comptime _KS_DECAY = bitcast[DType.uint64](Float64(2.09))
# `_ks_angle`'s two series, as words made at compile time: its callers run in the tails' device kernels, and Metal has no
# float64 (lane w879: they were formed in the function's body). 1 - b cot b, the coefficient of b^(2 k):
comptime _KS_C1 = bitcast[DType.uint64](Float64(1.0 / 3.0))
comptime _KS_C2 = bitcast[DType.uint64](Float64(1.0 / 45.0))
comptime _KS_C3 = bitcast[DType.uint64](Float64(2.0 / 945.0))
comptime _KS_C4 = bitcast[DType.uint64](Float64(1.0 / 4725.0))
comptime _KS_C5 = bitcast[DType.uint64](Float64(2.0 / 93555.0))
comptime _KS_C6 = bitcast[DType.uint64](Float64(1382.0 / 638512875.0))
comptime _KS_C7 = bitcast[DType.uint64](Float64(4.0 / 18243225.0))
comptime _KS_C8 = bitcast[DType.uint64](Float64(3617.0 / 162820783125.0))
# log(b / sin b), the coefficient of b^(2 k): the one above over 2 k
comptime _KS_L1 = bitcast[DType.uint64](Float64(1.0 / 6.0))
comptime _KS_L2 = bitcast[DType.uint64](Float64(1.0 / 180.0))
comptime _KS_L3 = bitcast[DType.uint64](Float64(1.0 / 2835.0))
comptime _KS_L4 = bitcast[DType.uint64](Float64(1.0 / 37800.0))
comptime _KS_L5 = bitcast[DType.uint64](Float64(1.0 / 467775.0))
comptime _KS_L6 = bitcast[DType.uint64](Float64(691.0 / 3831077250.0))
comptime _KS_L7 = bitcast[DType.uint64](Float64(2.0 / 127702575.0))
comptime _KS_L8 = bitcast[DType.uint64](Float64(3617.0 / 2605132530000.0))


@always_inline
def _ks_head(n: D64) -> D64:
    """log(n! e^n / n^n)."""
    if dge(n, dfrom_int(10)):
        return dadd(dmul(D64_HALF, dlog(dmul(_TWO_PI, n))), _d_stirling_tail(n))
    return dadd(dsub(sd_gammaln(dadd(n, D64_ONE)), dmul(n, dlog(n))), n)


@always_inline
def _ks_least(t: D64, n: D64) -> D64:
    """n b^2 / 2 at b = pi / (2 t + 1 / 3): the logarithm of the lower tail is about minus this (`_ks_modes`' first term), t > 1."""
    var b = ddiv(_PI, dadd(dmul(D64_TWO, t), ddiv(D64_ONE, _THREE)))
    return dmul(dmul(D64_HALF, n), dmul(b, b))


def _ks_angle(b: D64) -> SIMD[DType.uint64, 2]:
    """1 - b cot b and log(b / sin b), 0 < b < pi: below 1 / 4 by their series, of positive terms (2^(2 k) |B_2k| / (2 k)! b^(2 k), and
    that over 2 k; the ninth is below 2e-18 of the first)."""
    if dlt(b, _QUARTER):
        var s = dmul(b, b)
        var c = d_horner[8, False](s, _KS_C8, _KS_C7, _KS_C6, _KS_C5, _KS_C4, _KS_C3, _KS_C2, _KS_C1)
        var l = d_horner[8, False](s, _KS_L8, _KS_L7, _KS_L6, _KS_L5, _KS_L4, _KS_L3, _KS_L2, _KS_L1)
        return SIMD[DType.uint64, 2](dmul(c, s), dmul(l, s))
    var turn = ddiv(b, _PI)
    var r = ddiv(b, dsinpi(turn))
    return SIMD[DType.uint64, 2](dsub(D64_ONE, dmul(r, dcospi(turn))), dlog(r))


def _ks_modes[SLOPE: Bool, LOG: Bool = False](t: D64, n: D64) -> D64:
    """kstwo's lower tail at x = t / n, or its slope in x, by the zeros of W(2 t) (`_ks_modes_parts`); LOG: its logarithm, below the
    float64 range too (lane w866)."""
    var parts = _ks_modes_parts[SLOPE](t, n)
    var lift = dsub(_ks_head(n), parts[1])
    comptime if LOG:
        return dadd(dlog(parts[0]), lift)
    else:
        return dmul(parts[0], dexp(lift))


@always_inline
def _ks_modes_parts[SLOPE: Bool](t: D64, n: D64) -> SIMD[DType.uint64, 2]:
    """The sum over the zeros of W(2 t) (the note above) in units of e^-first, and `first`: `_ks_modes` is the sum times
    e^(`_ks_head` - first). With c = 1 - b cot b, r^2 = b^2 + c^2 and
    a = log(sin b / b) the roots a +- i b belong to q = a - c, the k-th zero is where 2 t b + atan(c / b) = k pi, and its residue is
    (r + b) / (b D) for an odd k and -(r - b) / (b D) for an even one, D = 2 t + (b^2 / sin^2 b - 1) / r^2 the left side's slope."""
    var twice = dmul(D64_TWO, t)
    var guess = dadd(twice, ddiv(D64_ONE, _THREE))
    var first = D64_ZERO
    var total = D64_ZERO
    for k in range(1, 40):  # small-loop(the zeros: some twelve at n x^2 = 4, one at a small x)
        var goal = dmul(_PI, dfrom_int(k))
        var b = ddiv(goal, guess)
        if dgt(b, _THREE):  # (never while a term counts: e^(-25 n) there)
            break
        var angle = _ks_angle(b)
        for _ in range(3):  # small-loop(Newton steps of a nearly straight line: the start errs by 1e-2 b^3 / t)
            var near = dadd(dmul(b, b), dmul(angle[0], angle[0]))
            var steep = dadd(twice, ddiv(sd_expm1(dmul(D64_TWO, angle[1])), near))
            b = dsub(b, ddiv(dsub(dadd(dmul(twice, b), datan_pos(ddiv(angle[0], b))), goal), steep))
            angle = _ks_angle(b)
        var c = angle[0]
        var fall = dmul(n, dadd(c, angle[1]))
        if k == 1:
            first = fall
        elif dgt(dsub(fall, first), _LEVEL):
            break
        var square = dadd(dmul(b, b), dmul(c, c))
        var radius = dsqrt(square)
        var both = dadd(radius, b)
        var over = sd_expm1(dmul(D64_TWO, angle[1]))  # b^2 / sin^2 b - 1
        var lean = ddiv(over, square)
        var d = dadd(twice, lean)
        var odd = (k & 1) == 1
        var part = both if odd else dneg(ddiv(dmul(c, c), both))
        part = dmul(ddiv(part, dmul(b, d)), dexp(dsub(first, fall)))
        comptime if SLOPE:
            # the logarithmic slope in t of e^(n q) (r +- b) / (b D): b' = -2 b / D and dq / db = -r^2 / b
            var bend = ddiv(dadd(over, c), b)  # dc / db
            var turn = ddiv(dadd(b, dmul(c, bend)), radius)  # dr / db
            var rise = ddiv(dadd(turn, D64_ONE), both)
            if not odd:
                rise = dsub(ddiv(dmul(D64_TWO, bend), c), rise)
            var lift = dsub(ddiv(dmul(D64_TWO, dmul(dadd(D64_ONE, over), c)), dmul(b, square)),
                            dmul(D64_TWO, dmul(lean, ddiv(turn, radius))))  # d(lean) / db
            var step = dneg(ddiv(dmul(D64_TWO, b), d))
            var rate = dadd(ddiv(dmul(dmul(D64_TWO, n), square), d), dmul(step, dsub(rise, ddiv(D64_ONE, b))))
            rate = dsub(rate, ddiv(dadd(D64_TWO, dmul(lift, step)), d))
            part = dmul(part, rate)
        total = dadd(total, part)
    comptime if SLOPE:
        total = dmul(total, n)
    return SIMD[DType.uint64, 2](total, first)


def _ks_matrix[SLOPE: Bool, LOG: Bool = False](t: D64, n: Int) -> D64:
    """`_ks_matrix_of` with its own `_ks_head`."""
    return _ks_matrix_of[SLOPE, LOG](t, n, _ks_head(dfrom_int(n)))


@always_inline
def _ks_matrix_of[SLOPE: Bool, LOG: Bool](t: D64, n: Int, head: D64) -> D64:
    """kstwo's lower tail at x = t / n, 1 / 2 < t <= _KS_NARROW, or its slope in x: n! / n^n (H^n)[k - 1][k - 1], k = ceil(t), H the matrix
    1 / (i - j + 1)! less, with d = k - t, d^(i + 1) / (i + 1)! in its first column and the mirror in its last row. A row of H is taken
    to its 24th term: the rest is lost beside it. Every product is taken with H / e, whose powers fall as the law's lower tail does, and
    n! e^n / n^n at the end (lane w841: with s / n at step s the vector passed through e^(-n / e), below the float64 range from
    n = 2000 on).
    LOG (lane w866): the logarithm, for a tail or a density below the float64 range (from n = 140 (2 t + 1/3)^2 on; -inf was
    answered). The vector is brought back to 1 at its middle after every product and the logarithms of what it grew by are
    added. The powers of H / e settle on its largest eigenvalue: the next one is e^(-1.5 b^2) of it a product, b = pi / (2 t + 1/3)
    (`_ks_modes`' zeros), so after J = 16 + 4 (2 t + 1/3)^2 products, at most 4200, what is left of the others is below e^-59
    and each further product multiplies by that eigenvalue: the last growth, n - J times over (the slope's ratio moves by its
    last difference a product). No count of products grows with n."""
    var k = dto_int(dfloor(t))
    if dlt(dfrom_int(k), t):
        k += 1
    var m = 2 * k - 1
    var d = dsub(dfrom_int(k), t)
    var back = Array[UInt64, _KS_FALLING + 2](fill=D64_ZERO)  # 1 / i!
    var power = Array[UInt64, _KS_FALLING + 2](fill=D64_ZERO)  # d^i / i!
    back[0] = D64_ONE
    power[0] = D64_ONE
    for i in range(1, _KS_FALLING + 2):  # small-loop(the table of one scalar)
        back[i] = ddiv(back[i - 1], dfrom_int(i))
        power[i] = ddiv(dmul(power[i - 1], d), dfrom_int(i))
    # the corner has (max(0, 2 d - 1))^m / m! more
    var corner = D64_ZERO
    var corner_slope = D64_ZERO
    var twice = dsub(dmul(D64_TWO, d), D64_ONE)
    if dgt(twice, D64_ZERO) and m <= _KS_FALLING:
        corner_slope = dmul(D64_TWO, back[m - 1])
        for _ in range(m - 1):  # small-loop(a power below 24)
            corner_slope = dmul(corner_slope, twice)
        corner = ddiv(dmul(corner_slope, twice), dfrom_int(2 * m))
    var v = Array[UInt64, _KS_WIDE](fill=D64_ZERO)
    var g = Array[UInt64, _KS_WIDE](fill=D64_ZERO)
    v[k - 1] = D64_ONE
    var v2 = Array[UInt64, _KS_WIDE](fill=D64_ZERO)
    var g2 = Array[UInt64, _KS_WIDE](fill=D64_ZERO)
    var products = n
    var gathered = D64_ZERO  # LOG: the sum of the growths' logarithms
    var growth = D64_ZERO  # LOG: the last one
    var lean = D64_ZERO  # LOG and SLOPE: the slope over the value at the middle, and the one before
    var lean_before = D64_ZERO
    comptime if LOG:
        var wide = dadd(dmul(D64_TWO, t), ddiv(D64_ONE, _THREE))
        products = min(n, 16 + dto_int(dmul(_FOUR, dmul(wide, wide))))
    for _ in range(products):  # small-loop(one product a sample)
        for i in range(m):  # small-loop(the matrix's rows)
            var total = D64_ZERO
            var rise = D64_ZERO
            for j in range(max(0, i + 1 - _KS_FALLING), min(i + 2, m)):  # small-loop(a row's terms that count)
                var w = back[i - j + 1]
                total = dadd(total, dmul(w, v[j]))
                comptime if SLOPE:
                    rise = dadd(rise, dmul(w, g[j]))
            if i < _KS_FALLING:
                total = dsub(total, dmul(power[i + 1], v[0]))
                comptime if SLOPE:
                    rise = dsub(rise, dadd(dmul(power[i + 1], g[0]), dmul(power[i], v[0])))
            if i == m - 1:
                for j in range(max(0, m - _KS_FALLING), m):  # small-loop(the last row's terms that count)
                    total = dsub(total, dmul(power[m - j], v[j]))
                    comptime if SLOPE:
                        rise = dsub(rise, dadd(dmul(power[m - j], g[j]), dmul(power[m - j - 1], v[j])))
                total = dadd(total, dmul(corner, v[0]))
                comptime if SLOPE:
                    rise = dadd(rise, dadd(dmul(corner, g[0]), dmul(corner_slope, v[0])))
            v2[i] = dmul(_INVERSE_E, total)
            comptime if SLOPE:
                g2[i] = dmul(_INVERSE_E, rise)
        comptime if LOG:
            var scale = ddiv(D64_ONE, v2[k - 1])
            growth = dlog(v2[k - 1])
            gathered = dadd(gathered, growth)
            lean_before = lean
            for i in range(m):  # small-loop(the vector's words, the middle one brought to 1)
                v[i] = dmul(v2[i], scale)
                comptime if SLOPE:
                    g[i] = dmul(g2[i], scale)
            lean = g[k - 1]
        else:
            for i in range(m):  # small-loop(the vector's words)
                v[i] = v2[i]
                comptime if SLOPE:
                    g[i] = g2[i]
    var count = dfrom_int(n)
    comptime if LOG:
        var rest = dfrom_int(n - products)
        var level = dadd(head, dadd(gathered, dmul(rest, growth)))
        comptime if SLOPE:
            var ratio = dadd(lean, dmul(rest, dsub(lean, lean_before)))
            return dadd(level, dlog(dneg(dmul(count, ratio))))  # (the slope in d is -n times the one in x)
        else:
            return level
    else:
        var whole = dexp(head)
        comptime if SLOPE:
            return dneg(dmul(whole, dmul(count, g[k - 1])))  # (the slope in d is -n times the one in x)
        else:
            return dmul(whole, v[k - 1])


@always_inline
def _ks_low[SLOPE: Bool](t: D64, n: D64) -> D64:
    """The lower tail at t = n x > 1, or its slope in x, to its own digits; 0 where it is below the float64 range (so the matrix has at
    most 2e5 products)."""
    if dgt(t, dfrom_int(_KS_NARROW)):
        return _ks_modes[SLOPE](t, n)
    if dgt(_ks_least(t, n), dfrom_int(850)):
        return D64_ZERO
    return _ks_matrix[SLOPE](t, dto_int(n))


@always_inline
def _ks_far(n: D64, x: D64) -> Int:
    """1: twice Smirnov's sum is the upper tail to rounding (y = n x^2 >= 6.5, or no path can leave both ways: x >= 1/2); 2: beside it the
    paths that do leave both ways (`_ks_both`); 0: neither, one less the lower tail. That difference leaves 1e-15 of 1, e^(2 y) / 2 times
    as much of the tail, 1e-12 of it at y = 3.7; `_ks_both` leaves 6 x^4 e^(-6 y) of the tail: 2 is taken from y = 4 on, and from
    y = 5/2 on where 6 y - 4 log x is 30 (6e-13), but for a sample too long for Smirnov's sum (its expansion held nine digits when
    this was set; `_smirnov_long` has twelve since lane w834, and the rule is left as it was)."""
    var y = dmul(n, dmul(x, x))
    if dge(x, D64_HALF) or dge(y, ddiv(dfrom_int(13), D64_TWO)):
        return 1
    if dge(y, _FOUR):
        return 2
    if dlt(y, ddiv(dfrom_int(5), D64_TWO)) or _is_long(n):
        return 0
    return 2 if dge(dsub(dmul(dfrom_int(6), y), dmul(_FOUR, dlog(x))), _THIRTY) else 0


@always_inline
def _ks_both(x: D64, n: D64, slope: Bool) -> D64:
    """The probability that the path leaves on both sides, or minus its slope in x: the second term of W(t)^2 / W(2 t) in
    e^(-2 t sqrt(2 q)) about its saddle point sqrt(2 q) = 4 x, twice e^-E with y = n x^2 and
      E = 8 y + 8 x / 3 - 8 x^2 / 3 + 64 y x^2 / 9 + 2 / (9 n) + 1408 x^3 / 405 - 88 x / (135 n) + 2048 y x^4 / 135,
    to a relative 6 x^4 of itself: 1.4e-4 at n = 500, x = 0.07 and 8e-5 at n = 1000, x = 0.06 by the exact law less Smirnov's sum.
    (lane w841: 2 e^(-8 y) alone erred by 8 x / 3 of itself, from y = 2.2 on: 2e-7 of the tail at n = 1000.)"""
    var square = dmul(x, x)
    var y = dmul(n, square)
    var third = ddiv(dfrom_int(8), _THREE)
    var c3 = ddiv(dfrom_int(1408), dfrom_int(405))
    var c1 = ddiv(ddiv(dfrom_int(88), dfrom_int(135)), n)
    var big = ddiv(dfrom_int(64), dfrom_int(9))
    var last = ddiv(dfrom_int(2048), dfrom_int(135))
    var e = dmul(y, dadd(dfrom_int(8), dmul(square, dadd(big, dmul(last, square)))))
    e = dadd(e, dmul(x, dsub(dadd(third, dmul(x, dsub(dmul(c3, x), third))), c1)))
    var both = dmul(D64_TWO, dexp(dneg(dadd(e, ddiv(D64_TWO, dmul(dfrom_int(9), n))))))
    if not slope:
        return both
    # E' = 16 n x + 256 n x^3 / 9 + 4096 n x^5 / 45 + 8 / 3 - 16 x / 3 + 1408 x^2 / 135 - 88 / (135 n)
    var rate = dadd(dfrom_int(16), dmul(square, dadd(dmul(_FOUR, big), dmul(dmul(dfrom_int(6), last), square))))
    rate = dadd(dmul(dmul(n, x), rate), dadd(third, dmul(x, dsub(dmul(dmul(_THREE, c3), x), dmul(D64_TWO, third)))))
    return dmul(both, dsub(rate, c1))


@always_inline
def _ks_first(t: D64, n: D64, head: D64) -> D64:
    """The logarithm of n! ((2 n x - 1) / n)^n, the lower tail up to t = n x = 1, `head` = `_ks_head`(n)."""
    return dadd(head, dmul(n, dsub(dlog(dsub(dmul(D64_TWO, t), D64_ONE)), D64_ONE)))


@always_inline
def kstwo_ask(x: D64, n: D64, upper: Bool, log: Bool) -> D64:
    """`kstwo_tail`, or for `log` `kstwo_far_log`, in an Apple kernel (ONE SITE A PART, above `line_log_integral`; audit w953c): the
    head, the zeros' sum and Smirnov's sums stand once for both. (Where a sample too long for the sum takes the upper tail's
    route, n x^2 is at least 4 and n above 10^6: n x is past `_low_reach`, so `smirnov_upper`'s few terms are not reached.)"""
    var t = dmul(n, x)
    var first = dle(t, D64_ONE) and not (log and upper)
    var far = 0
    if log:
        far = 1 if upper else 0
    elif not first:
        far = _ks_far(n, x)
    if far != 0:
        var one: D64
        if _is_long(n):
            var e = _smirnov_long(n, x)
            if log:
                return _ks_twice(e)
            one = dexp(e)
        else:
            if log:
                return _ks_twice(_smirnov_far_log[False](dto_int(n), x))
            one = smirnov_sum[True](dto_int(n), x)
        var high = dmul(D64_TWO, one)
        if far == 2:
            high = dsub(high, _ks_both(x, n, False))
        high = dmin(D64_ONE, high)
        return high if upper else dsub(D64_ONE, high)
    var head = _ks_head(n)
    var low = D64_ZERO
    if first:
        low = _ks_first(t, n, head)
        if log:
            return low
        low = dexp(low)
    else:
        var least = _ks_least(t, n)
        if dgt(t, dfrom_int(_KS_NARROW)) or (not log and upper and dgt(dadd(dmul(_KS_DECAY, t), least), _FORTY)):
            var parts = _ks_modes_parts[False](t, n)
            var lift = dsub(head, parts[1])
            if log:
                return dadd(dlog(parts[0]), lift)
            low = dmul(parts[0], dexp(lift))
        elif log:
            return _ks_matrix_of[False, True](t, dto_int(n), head)
        elif not dgt(least, dfrom_int(850)):
            low = _ks_matrix_of[False, False](t, dto_int(n), head)
    low = dmax(D64_ZERO, dmin(D64_ONE, low))
    return dsub(D64_ONE, low) if upper else low


@always_inline
def _ks_twice(e: D64) -> D64:
    """The logarithm of twice e^e: a far tail that leaves on either side."""
    return dadd(_LN2, e)


def kstwo_tail(x: D64, n: D64, upper: Bool) -> D64:
    """P(D_n < x) or P(D_n >= x) (`upper`), x inside the support (1 / (2 n), 1)."""
    comptime if is_apple_gpu():
        return kstwo_ask(x, n, upper, False)
    else:
        return _kstwo_tail_sites(x, n, upper)


@always_inline
def _kstwo_tail_sites(x: D64, n: D64, upper: Bool) -> D64:
    """`kstwo_tail` in every column but an Apple kernel."""
    var t = dmul(n, x)
    var low: D64
    if dle(t, D64_ONE):
        low = dexp(_ks_first(t, n, _ks_head(n)))
    else:
        var far = _ks_far(n, x)
        if far != 0:
            var high = dmul(D64_TWO, smirnov_upper[True](n, x))
            if far == 2:
                high = dsub(high, _ks_both(x, n, False))
            high = dmin(D64_ONE, high)
            return high if upper else dsub(D64_ONE, high)
        # the upper tail needs the lower one's digits below 1 alone: the other roots' e^(-2.09 t) of a lower tail e^-`_ks_least` is lost there
        if upper and dgt(dadd(dmul(_KS_DECAY, t), _ks_least(t, n)), _FORTY):
            low = _ks_modes[False](t, n)
        else:
            low = _ks_low[False](t, n)
    low = dmax(D64_ZERO, dmin(D64_ONE, low))
    return dsub(D64_ONE, low) if upper else low


def _smirnov_far_log[SLOPE: Bool](n: Int, x: D64) -> D64:
    """The logarithm of Smirnov's sum, or of minus its slope in x (SLOPE), where the sum has left the float64 range (lane w866):
    core/special_dist_d64.mojo `smirnov_sum`'s terms, each by its logarithm and in units of the largest so far. In a far tail
    they rise once and fall: the sum ends where what is left could not add 1e-17 of it. At n (1 - x) < 1 it is the first
    term alone, (1 - x)^n."""
    var count = dfrom_int(n)
    var reach = dmul(count, x)
    var fall = sd_log1p(dneg(x))
    var own = dlog(x)
    var top = dmul(count, fall)  # j = 0
    comptime if SLOPE:
        top = dadd(dmul(dfrom_int(n - 1), fall), dlog(count))
    var total = D64_ONE
    var level = D64_ZERO  # log C(n, j)
    for j in range(1, n + 1):  # small-loop(one term a sample, to where they are lost)
        var at = dfrom_int(j)
        level = dadd(level, dlog(ddiv(dfrom_int(n - j + 1), at)))
        var up = dadd(x, ddiv(at, count))
        var down = dsub(D64_ONE, up)
        if not dgt(down, D64_ZERO):
            break
        var e = dadd(dadd(level, own), dadd(dmul(dfrom_int(j - 1), dlog(up)), dmul(dfrom_int(n - j), dlog(down))))
        var weight = D64_ONE
        comptime if SLOPE:
            weight = dsub(ddiv(dadd(D64_ONE, ddiv(reach, down)), up), ddiv(D64_ONE, x))
        if dgt(e, top):
            total = dadd(dmul(total, dexp(dsub(top, e))), weight)
            top = e
        else:
            var term = dmul(weight, dexp(dsub(e, top)))
            total = dadd(total, term)
            if dle(dmul(dabs(term), dfrom_int(n - j)), dmul(_E_17_LOW, dabs(total))):
                break
    return dadd(top, dlog(total))


def kstwo_far_log(x: D64, n: D64, upper: Bool) -> D64:
    """The logarithm of a tail of kstwo that `kstwo_tail` answers below 1e-300 (lane w866: -inf was answered from 1e-308 on).
    The lower one up to x = 1 / n is n! (2 x - 1 / n)^n, past n x = 16 the zeros' sum (`_ks_modes`); the upper one twice
    Smirnov's sum (the paths that leave both ways are e^(-6 n x^2) of it there). Between n x = 1 and 16 the lower tail is the
    matrix's by its logarithm (`_ks_matrix` LOG)."""
    comptime if is_apple_gpu():
        return kstwo_ask(x, n, upper, True)
    else:
        return _kstwo_far_log_sites(x, n, upper)


@always_inline
def _kstwo_far_log_sites(x: D64, n: D64, upper: Bool) -> D64:
    """`kstwo_far_log` in every column but an Apple kernel."""
    var t = dmul(n, x)
    if upper:
        if _is_long(n):
            return _ks_twice(_smirnov_long(n, x))
        return _ks_twice(_smirnov_far_log[False](dto_int(n), x))
    if dle(t, D64_ONE):
        return _ks_first(t, n, _ks_head(n))
    if dgt(t, dfrom_int(_KS_NARROW)):
        return _ks_modes[False, True](t, n)
    return _ks_matrix[False, True](t, dto_int(n))


@always_inline
def _kstwo_logpdf_one(x: D64, n: D64) -> D64:
    """`kstwo_logpdf` in an Apple kernel (ONE SITE A PART, above `line_log_integral`; audit w953c): the density and, where that is
    below 1e-300, its logarithm's own form, from one evaluation of each part both read. (Where a sample above 10^6 is on the route
    of the upper tail, n x^2 is at least 4: `ksone_pdf` is its integral there, the other branches are not reached.)"""
    var t = dmul(n, x)
    var first = dle(t, D64_ONE)
    var far = 0 if first else _ks_far(n, x)
    var pdf = D64_ZERO
    if far != 0:
        var one = D64_ZERO
        var e = D64_NEG_INF
        if deq(x, D64_ONE):
            one = D64_ONE if deq(n, D64_ONE) else D64_ZERO
        elif _is_long(n):
            e = dadd(line_log_integral[LT_SMIRNOV_SLOPE](D64_ZERO, n, x, D64_ZERO, D64_ZERO, D64_ZERO), _d_stirling_tail(n))
            one = dexp(e)
        elif dle(dmul(n, x), _low_reach(n)):
            one = dmax(D64_ZERO, _smirnov_low(n, x, True))
        else:
            one = dmax(D64_ZERO, smirnov_sum[False, True](dto_int(n), x))
        var r = dmul(D64_TWO, one)
        if far == 2:
            r = dsub(r, _ks_both(x, n, True))
        pdf = dmax(D64_ZERO, r)
        if not dgt(pdf, _E_300_LOW) and far == 1:
            return dadd(_LN2, e if _is_long(n) else _smirnov_far_log[True](dto_int(n), x))
        return dlog(pdf)
    if first and deq(n, D64_ONE):
        return dlog(D64_TWO)
    var u = dsub(dmul(D64_TWO, t), D64_ONE)
    if first and not dgt(u, D64_ZERO):
        return dlog(D64_ZERO)
    var head = _ks_head(n)
    if first:
        # 2 n^2 times the lower tail over u
        var fall = dsub(dmul(dsub(n, D64_ONE), dlog(u)), n)
        var size = dmul(D64_TWO, dmul(n, n))
        var e = dadd(head, fall)
        pdf = dmul(size, dexp(e))
        return dlog(pdf) if dgt(pdf, _E_300_LOW) else dadd(dlog(size), e)
    if dgt(t, dfrom_int(_KS_NARROW)):
        var parts = _ks_modes_parts[True](t, n)
        var lift = dsub(head, parts[1])
        pdf = dmax(D64_ZERO, dmul(parts[0], dexp(lift)))
        return dlog(pdf) if dgt(pdf, _E_300_LOW) else dadd(dlog(parts[0]), lift)
    if not dgt(_ks_least(t, n), dfrom_int(850)):
        pdf = dmax(D64_ZERO, _ks_matrix_of[True, False](t, dto_int(n), head))
    return dlog(pdf) if dgt(pdf, _E_300_LOW) else _ks_matrix_of[True, True](t, dto_int(n), head)


def kstwo_logpdf(x: D64, n: D64) -> D64:
    """The log density of kstwo: `kstwo_pdf`'s logarithm, and where that is below 1e-300 the logarithm's own form (lane w866;
    one compare per value): up to x = 1 / n the power 2 n n! (2 x - 1 / n)^(n - 1), where twice Smirnov's sum is the upper tail
    that sum's slope by its logarithms, on the lower side the zeros' sum past n x = 16 and the matrix's logarithm up to it."""
    comptime if is_apple_gpu():
        return _kstwo_logpdf_one(x, n)
    else:
        return _kstwo_logpdf_sites(x, n)


@always_inline
def _kstwo_logpdf_sites(x: D64, n: D64) -> D64:
    """`kstwo_logpdf` in every column but an Apple kernel."""
    var pdf = kstwo_pdf(x, n)
    if dgt(pdf, _E_300_LOW):
        return dlog(pdf)
    var t = dmul(n, x)
    if dle(t, D64_ONE):
        var u = dsub(dmul(D64_TWO, t), D64_ONE)
        if not dgt(u, D64_ZERO) or deq(n, D64_ONE):
            return dlog(pdf)
        var fall = dsub(dmul(dsub(n, D64_ONE), dlog(u)), n)
        return dadd(dlog(dmul(D64_TWO, dmul(n, n))), dadd(_ks_head(n), fall))
    var far = _ks_far(n, x)
    if far == 1:
        if _is_long(n):  # (a density this small has n x^2 past 2: `ksone_pdf`'s integral, its logarithm)
            var terms = line_log_integral[LT_SMIRNOV_SLOPE](D64_ZERO, n, x, D64_ZERO, D64_ZERO, D64_ZERO)
            return dadd(_LN2, dadd(terms, _d_stirling_tail(n)))
        return dadd(_LN2, _smirnov_far_log[True](dto_int(n), x))
    if far == 0:
        if dgt(t, dfrom_int(_KS_NARROW)):
            return _ks_modes[True, True](t, n)
        return _ks_matrix[True, True](t, dto_int(n))
    return dlog(pdf)


def kstwo_pdf(x: D64, n: D64) -> D64:
    var t = dmul(n, x)
    if dle(t, D64_ONE):
        var u = dsub(dmul(D64_TWO, t), D64_ONE)
        if deq(n, D64_ONE):
            return D64_TWO
        if not dgt(u, D64_ZERO):
            return D64_ZERO
        # 2 n^2 times the lower tail over u
        var fall = dsub(dmul(dsub(n, D64_ONE), dlog(u)), n)
        return dmul(dmul(D64_TWO, dmul(n, n)), dexp(dadd(_ks_head(n), fall)))
    var far = _ks_far(n, x)
    if far != 0:
        var r = dmul(D64_TWO, ksone_pdf(x, n))
        if far == 2:
            r = dsub(r, _ks_both(x, n, True))
        return dmax(D64_ZERO, r)
    return dmax(D64_ZERO, _ks_low[True](t, n))


# ================================================================ dpareto_lognorm


@always_inline
def _log_mills(t: D64) -> D64:
    """log((1 - Phi(t)) / phi(t))."""
    if dgt(t, _THIRTY):
        return dsub(dlog(d_mills_series(t)), dlog(t))
    return dsub(d_log_ndtr(dneg(t)), d_norm_logpdf(t))


@always_inline
def _mills_terms(z: D64, s: D64, a: D64, b: D64) -> SIMD[DType.uint64, 2]:
    """log(phi(z) R(a s - z)) and log(phi(z) R(b s + z)), R Mills' ratio: phi(z) / phi(a s - z) = e^(a s (a s - 2 z) / 2)."""
    var up = dmul(a, s)
    var down = dmul(b, s)
    var one: D64
    var two: D64
    if dgt(dsub(up, z), _THIRTY):
        one = dadd(d_norm_logpdf(z), _log_mills(dsub(up, z)))
    else:
        one = dadd(dmul(dmul(D64_HALF, up), dsub(up, dmul(D64_TWO, z))), d_log_ndtr(dsub(z, up)))
    if dgt(dadd(down, z), _THIRTY):
        two = dadd(d_norm_logpdf(z), _log_mills(dadd(down, z)))
    else:
        two = dadd(dmul(dmul(D64_HALF, down), dadd(down, dmul(D64_TWO, z))), d_log_ndtr(dneg(dadd(down, z))))
    return SIMD[DType.uint64, 2](one, two)


def pareto_lognorm_log_tail(lx: D64, u: D64, s: D64, a: D64, b: D64, upper: Bool) -> D64:
    """The log of a tail of dpareto_lognorm at x = e^lx, z = (lx - u) / s: above, (1 - Phi(z)) - a / (a + b) phi(z) R(b s + z) + b / (a + b)
    phi(z) R(a s - z), where R falls, so the difference keeps b / (a + b) of its first term; below, the mirror. From log x, for at
    a small b most of the law lies where x has left the float64 range (lane w867)."""
    var z = ddiv(dsub(lx, u), s)
    var m = _mills_terms(z, s, a, b)
    var both = dadd(a, b)
    var lost = m[1] if upper else m[0]
    var more = m[0] if upper else m[1]
    var share = ddiv(a if upper else b, both)
    var head = d_log_ndtr(dneg(z) if upper else z)
    var kept = dadd(head, sd_log1p(dneg(dmul(share, dexp(dmin(D64_ZERO, dsub(lost, head)))))))
    return dmin(D64_ZERO, sd_logaddexp(kept, dadd(more, dlog(ddiv(b if upper else a, both)))))


@always_inline
def _pareto_lognorm_head(a: D64, b: D64) -> D64:
    """log(a b / (a + b))."""
    return dsub(dadd(dlog(a), dlog(b)), dlog(dadd(a, b)))


def pareto_lognorm_log_density(lx: D64, u: D64, s: D64, a: D64, b: D64) -> D64:
    """The log density of log X at lx."""
    var m = _mills_terms(ddiv(dsub(lx, u), s), s, a, b)
    return dadd(_pareto_lognorm_head(a, b), sd_logaddexp(m[0], m[1]))


def pareto_lognorm_logpdf(x: D64, u: D64, s: D64, a: D64, b: D64) -> D64:
    if deq(x, D64_ZERO):
        # x^(b - 1) a b / (a + b) e^(b^2 s^2 / 2 - b u)
        var bs = dmul(b, s)
        var at_one = dadd(_pareto_lognorm_head(a, b), dsub(dmul(D64_HALF, dmul(bs, bs)), dmul(b, u)))
        return _power_end(dsub(b, D64_ONE), at_one)
    var lx = dlog(x)
    return dsub(pareto_lognorm_log_density(lx, u, s, a, b), lx)
