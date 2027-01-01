# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SECOND HALF OF THE MAPS, kappa3 .. wrapcauchy (codes 77 .. 104 of core/law_codes.mojo; out of core/contin_laws.mojo unchanged,
lane w969, 2026-12-27, whose module note THE LAWS ARE MAPS says what each is): the domain, the support, the hazards of kappa3,
kappa4, lomax, mielke, powerlognorm and powernorm; the hazards cut to an interval (truncexpon, truncpareto, truncweibull_min), the
powers of 1 - x^2 (rdist, semicircular), laplace_asymmetric, skewcauchy, tukeylambda and wrapcauchy by their sides, rel_breitwigner,
kstwobign and the rest; `MoreMaps`, the arms that core/law_maps.mojo's chains take from here. The stages and kernels of these laws'
rows compile this file (units launchlawsmore and launchcensoredmaps, stagetests and stagelast), and none of the other groups' rows
does.

No state, no allocation, no launch: bodies that inline into the host loop and every kernel."""
from std.sys.info import is_apple_gpu
from core.atan_d64 import datan_pos
from core.contin_d64 import (
    CONT_INVGAUSS, CONT_NCX2, CONT_VONMISES, _cauchy_low, _finite, _gev_log, _log1p_square, _log_of_tail, _ndtri_log, _positive,
    _power_end, _sin_half_square, cont_log_shape, cont_log_tail, cont_logpdf_at, cont_quantile, cont_tail, cont_tail_side,
    normal_outside_log, vm_ask, vm_far_log, vm_log_side, vm_whole,
)
from core.d64_math import dcospi, dsinpi, dtanpi
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfma, dfrom_int, dge, dgt,
    dle, dlog, dlt, dmax, dmin, dmul, dneg, dsqrt, dsub,
)
from core.law_codes import (
    LAW_KAPPA3, LAW_KAPPA4, LAW_KSTWOBIGN, LAW_LAPLACE_ASYMMETRIC, LAW_LEVY, LAW_LEVY_L, LAW_LOGUNIFORM, LAW_LOMAX, LAW_MIELKE,
    LAW_MOYAL, LAW_NAKAGAMI, LAW_PEARSON3, LAW_POWERLOGNORM, LAW_POWERNORM, LAW_RDIST, LAW_RECIPINVGAUSS, LAW_REL_BREITWIGNER,
    LAW_RICE, LAW_SEMICIRCULAR, LAW_SKEWCAUCHY, LAW_TRAPEZOID, LAW_TRUNCEXPON, LAW_TRUNCPARETO, LAW_TRUNCWEIBULL_MIN, LAW_TUKEYLAMBDA,
    LAW_VONMISES_LINE, LAW_WALD, LAW_WRAPCAUCHY, ST_DISC_MORE, ST_MAPS_MORE,
)
from core.law_kinds import _is_cut, _is_plain_law, _is_round
from core.law_gamma import _gamma_value, _law_gamma_shape
from core.law_maps import MapBodies
from core.law_words import (
    _DOUBLINGS, _E_8, _E_9, _E_150, _E_300, _FOUR, _HALF_E_300, _HALF_PI, _LN2, _LOG_PI, _LOG_SQRT_2PI, _PEARSON_NORMAL, _PI, _PI_LOW,
    _SIX_HUNDRED, _SQRT2, _SQRT_2PI, _STEPS, _TEN, _THETA, _THIRTY, _THREE_HALVES, _TWO_PI, _arc, _burr_shapes, _log_expm1, _log_ratio,
    _rate,
)
from core.special_bessel_d64 import sx_i0_scaled
from core.special_d64 import (
    sd_erf, sd_expit, sd_expm1, sd_gammaln, sd_log1mexp, sd_log1p, sd_logaddexp, sd_logit, sd_ndtri, sd_softplus,
)
from core.special_dist_d64 import gl16_at, sx_kolmogorov
from core.tails_d64 import (
    D_BETA_FAR, D_BETA_VALUE, _d_gamma_log_front, _d_log1pmx, _d_stirling_tail, d_beta_half_ask, d_betaincinv, d_gammaincinv,
    d_log_gamma_ratio, d_log_ndtr, d_norm_logpdf, d_normal_past_30, d_normal_sf2,
)


# ================================================================ the domain and the support


@always_inline
def _more_ok[DIST: Int](s1: D64, s2: D64, s3: D64) -> Bool:
    """The shape parameters are in their domain (SciPy's `_argcheck`, an infinite one refused; False for NaN)."""
    comptime assert DIST >= LAW_KAPPA3 and DIST <= LAW_WRAPCAUCHY, "core/law_maps_more.mojo: another group's law"
    comptime if _is_plain_law(DIST):
        return True
    elif DIST == LAW_RICE or DIST == LAW_VONMISES_LINE:
        return dge(s1, D64_ZERO) and not deq(s1, D64_INF)
    elif DIST == LAW_PEARSON3 or DIST == LAW_TUKEYLAMBDA:
        return _finite(s1)
    elif DIST == LAW_KAPPA4:
        return _finite(s1) and _finite(s2)
    elif DIST == LAW_LOGUNIFORM:
        return _positive(s1) and dgt(s2, s1) and not deq(s2, D64_INF)
    elif DIST == LAW_SKEWCAUCHY:
        return dlt(dabs(s1), D64_ONE)
    elif DIST == LAW_WRAPCAUCHY:
        return dgt(s1, D64_ZERO) and dlt(s1, D64_ONE)
    elif DIST == LAW_TRAPEZOID:
        return dge(s1, D64_ZERO) and dge(s2, s1) and dle(s2, D64_ONE)
    elif DIST == LAW_TRUNCPARETO:
        return _finite(s1) and not deq(s1, D64_ZERO) and dgt(s2, D64_ONE) and not deq(s2, D64_INF)
    elif DIST == LAW_TRUNCWEIBULL_MIN:
        return _positive(s1) and dge(s2, D64_ZERO) and dgt(s3, s2) and not deq(s3, D64_INF)
    elif DIST == LAW_MIELKE or DIST == LAW_POWERLOGNORM:
        return _positive(s1) and _positive(s2)
    else:
        return _positive(s1)


@always_inline
def _more_lower[DIST: Int](s1: D64, s2: D64) -> D64:
    """The lower end of the standardized support."""
    comptime if (DIST == LAW_LAPLACE_ASYMMETRIC or DIST == LAW_LEVY_L or DIST == LAW_MOYAL or DIST == LAW_PEARSON3
                 or DIST == LAW_POWERNORM or DIST == LAW_SKEWCAUCHY):
        return D64_NEG_INF
    elif DIST == LAW_VONMISES_LINE:
        return dneg(_PI)
    elif DIST == LAW_RDIST or DIST == LAW_SEMICIRCULAR:
        return dneg(D64_ONE)
    elif DIST == LAW_LOGUNIFORM:
        return s1
    elif DIST == LAW_TRUNCPARETO:
        return D64_ONE
    elif DIST == LAW_TRUNCWEIBULL_MIN:
        return s2
    elif DIST == LAW_TUKEYLAMBDA:
        return dneg(ddiv(D64_ONE, s1)) if dgt(s1, D64_ZERO) else D64_NEG_INF
    elif DIST == LAW_KAPPA4:
        if dgt(s1, D64_ZERO):
            # where h t = 1: (1 - h^-k) / k, log h at k = 0
            var l = dlog(s1)
            return l if deq(s2, D64_ZERO) else dneg(ddiv(sd_expm1(dneg(dmul(s2, l))), s2))
        return ddiv(D64_ONE, s2) if dlt(s2, D64_ZERO) else D64_NEG_INF
    else:
        return D64_ZERO


@always_inline
def _more_upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The upper end of the standardized support."""
    comptime if DIST == LAW_RDIST or DIST == LAW_SEMICIRCULAR or DIST == LAW_TRAPEZOID:
        return D64_ONE
    elif DIST == LAW_VONMISES_LINE:
        return _PI
    elif DIST == LAW_LEVY_L:
        return D64_ZERO
    elif DIST == LAW_LOGUNIFORM or DIST == LAW_TRUNCPARETO:
        return s2
    elif DIST == LAW_TRUNCEXPON:
        return s1
    elif DIST == LAW_TRUNCWEIBULL_MIN:
        return s3
    elif DIST == LAW_WRAPCAUCHY:
        return _TWO_PI
    elif DIST == LAW_TUKEYLAMBDA:
        return ddiv(D64_ONE, s1) if dgt(s1, D64_ZERO) else D64_INF
    elif DIST == LAW_KAPPA4:
        return ddiv(D64_ONE, s2) if dgt(s2, D64_ZERO) else D64_INF
    else:
        return D64_INF


# ================================================================ the hazards


@always_inline
def _normal_power_hazard(z: D64, c: D64) -> D64:
    """-c log(1 - Phi(z)). Below z = -30 it is c Phi(z) to rounding, c taken into the product: Phi alone has few digits, or none, where
    a large c brings it back into the float64 range (lane w868: powernorm(1e6).cdf(-38) = 2.9e-310). The two forms are 2e-15 apart
    there and one step of z is 1.1e-13 (lane w870: from the logarithms' sum it was 2e-13 off)."""
    if dlt(z, dneg(_THIRTY)):
        return d_normal_past_30(dneg(z), c)
    return dneg(dmul(c, d_log_ndtr(dneg(z))))


@always_inline
def _more_hazard[DIST: Int](x: D64, s1: D64, s2: D64) -> D64:
    """E(x) inside the support (core/contin_laws.mojo's module note)."""
    comptime if DIST == LAW_LOMAX:
        return dmul(s1, sd_log1p(x))
    elif DIST == LAW_POWERNORM:
        return _normal_power_hazard(x, s1)
    elif DIST == LAW_POWERLOGNORM:
        return _normal_power_hazard(ddiv(dlog(x), s2), s1)
    elif DIST == LAW_MIELKE:
        var cd = _burr_shapes[DIST](s1, s2)
        return dmul(cd[1], sd_softplus(dneg(dmul(cd[0], dlog(x)))))
    elif DIST == LAW_KAPPA3:
        return ddiv(sd_softplus(dsub(dlog(s1), dmul(s1, dlog(x)))), s1)
    else:
        comptime assert DIST == LAW_KAPPA4, "a law without a hazard"
        var w = _gev_log(x, s2)
        if dlt(s1, D64_ZERO):  # log(1 + |h| t) / |h| from log t, which stays where t has left the float64 range (lane w831)
            return ddiv(sd_softplus(dadd(dlog(dneg(s1)), w)), dneg(s1))
        var t = dexp(w)
        return t if deq(s1, D64_ZERO) else dneg(ddiv(sd_log1p(dneg(dmul(s1, t))), s1))


@always_inline
def _more_hazard_log_of[DIST: Int](x: D64, e: D64, s1: D64, s2: D64) -> D64:
    """log E(x) where E = e is below 1e-300 (core/contin_d64.mojo `_hazard_log_of`, lane w831): each hazard's leading term."""
    comptime if DIST == LAW_POWERNORM:
        return dadd(dlog(s1), d_log_ndtr(x))
    elif DIST == LAW_POWERLOGNORM:
        return dadd(dlog(s1), d_log_ndtr(ddiv(dlog(x), s2)))
    elif DIST == LAW_MIELKE:
        var cd = _burr_shapes[DIST](s1, s2)
        return dsub(dlog(cd[1]), dmul(cd[0], dlog(x)))
    elif DIST == LAW_KAPPA3:
        return dneg(dmul(s1, dlog(x)))
    elif DIST == LAW_KAPPA4:
        return _gev_log(x, s2)
    else:
        return dlog(e)


@always_inline
def _more_hazard_inverse[DIST: Int](w: D64, e: D64, s1: D64, s2: D64) -> D64:
    """x with E(x) = e, w = log e given beside it."""
    comptime if DIST == LAW_LOMAX:
        return sd_expm1(ddiv(e, s1))
    elif DIST == LAW_POWERNORM:
        return dneg(_ndtri_log(dneg(ddiv(e, s1))))
    elif DIST == LAW_POWERLOGNORM:
        return dexp(dneg(dmul(s2, _ndtri_log(dneg(ddiv(e, s1))))))
    elif DIST == LAW_MIELKE:
        var cd = _burr_shapes[DIST](s1, s2)
        return dexp(dneg(ddiv(_log_expm1(ddiv(e, cd[1])), cd[0])))
    elif DIST == LAW_KAPPA3:
        return dexp(ddiv(dsub(dlog(s1), _log_expm1(dmul(s1, e))), s1))
    else:
        comptime assert DIST == LAW_KAPPA4, "a law without a hazard"
        var lt = w
        if dgt(s1, D64_ZERO):
            lt = dsub(sd_log1mexp(dmul(s1, e)), dlog(s1))
        elif dlt(s1, D64_ZERO):
            var g = dneg(s1)
            lt = dsub(_log_expm1(dmul(g, e)), dlog(g))
        return dneg(lt) if deq(s2, D64_ZERO) else dneg(ddiv(sd_expm1(dmul(s2, lt)), s2))


# ================================================================ the hazards cut to an interval


@always_inline
def _power_gap(c: D64, low: D64, high: D64) -> D64:
    """high^c - low^c, 0 <= low <= high, high > 0, over the larger power (lane w831: over the smaller one it was 0 times +inf where
    low^c is below the float64 range and high^c / low^c above it)."""
    if deq(low, D64_ZERO):
        return _rate(c, high)
    return dneg(dmul(_rate(c, high), sd_expm1(dneg(dmul(c, _log_ratio(high, low))))))


@always_inline
def _power_gap_log(c: D64, low: D64, high: D64) -> D64:
    """log(high^c - low^c)."""
    var top = dmul(c, dlog(high))
    return top if deq(low, D64_ZERO) else dadd(top, sd_log1mexp(dmul(c, _log_ratio(high, low))))


@always_inline
def _gap_log_mass(gap: D64, c: D64, low: D64, high: D64) -> D64:
    """log(1 - e^-gap), gap = `_power_gap`(c, low, high), also where the gap has left the float64 range (lane w831: a
    truncweibull_min whose whole hazard is below it answered NaN)."""
    return sd_log1mexp(gap) if dgt(gap, _E_300) else _power_gap_log(c, low, high)


@always_inline
def _cut_parts[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64) -> SIMD[DType.uint64, 4]:
    """e(x) and T - e(x), each from its own end, and T (truncpareto at b > 0)."""
    comptime if DIST == LAW_TRUNCEXPON:
        return SIMD[DType.uint64, 4](x, dsub(s1, x), s1, D64_ZERO)
    elif DIST == LAW_TRUNCPARETO:
        return SIMD[DType.uint64, 4](dmul(s1, dlog(x)), dmul(s1, _log_ratio(s2, x)), dmul(s1, dlog(s2)), D64_ZERO)
    else:
        return SIMD[DType.uint64, 4](_power_gap(s1, s2, x), _power_gap(s1, x, s3), _power_gap(s1, s2, s3), D64_ZERO)


@always_inline
def _cut_log_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The logarithm of a tail of a cut hazard: log expm1(-e) - log expm1(-T), or -e + log expm1(-(T - e)) - log expm1(-T).
    truncpareto at b < 0 is its mirror c / x at -b."""
    return _cut_log_side[DIST](x, s1, s2, s3, UPPER)


@always_inline
def _cut_turned[DIST: Int](s1: D64) -> Bool:
    """truncpareto at b < 0, the mirror: its tails change places."""
    comptime if DIST == LAW_TRUNCPARETO:
        return dlt(s1, D64_ZERO)
    else:
        return False


@always_inline
def _cut_parts_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64) -> SIMD[DType.uint64, 4]:
    """`_cut_parts` at x, truncpareto's mirror taken."""
    comptime if DIST == LAW_TRUNCPARETO:
        return _cut_parts[DIST](ddiv(s2, x) if dlt(s1, D64_ZERO) else x, dabs(s1), s2, s3)
    else:
        return _cut_parts[DIST](x, s1, s2, s3)


@always_inline
def _cut_whole[DIST: Int](v: SIMD[DType.uint64, 4], s1: D64, s2: D64, s3: D64) -> D64:
    """log(1 - e^-T), T = v[2] of `_cut_parts`."""
    comptime if DIST == LAW_TRUNCWEIBULL_MIN:
        return _gap_log_mass(v[2], s1, s2, s3)
    else:
        return sd_log1mexp(v[2])


@always_inline
def _cut_log_of[DIST: Int](v: SIMD[DType.uint64, 4], whole: D64, x: D64, s1: D64, s2: D64, s3: D64, high: Bool) -> D64:
    """The logarithm of the hazard's tail above e (`high`) or below it, from `_cut_parts`' v and `_cut_whole`. The one logarithm
    of a mass is at one site with its operands chosen by `high` (the note at `_cut_log_side`); a compile-time `high` folds to the
    statement of that side."""
    comptime if DIST == LAW_TRUNCPARETO and not is_apple_gpu():
        # (its side is a run-time word on every column, the mirror's: the one branch it always took)
        if high:
            return dsub(dsub(sd_log1mexp(v[1]), v[0]), whole)
        return dsub(sd_log1mexp(v[0]), whole)
    else:
        var gap = v[1] if high else v[0]
        var mass: D64
        comptime if DIST == LAW_TRUNCWEIBULL_MIN:
            mass = _gap_log_mass(gap, s1, x if high else s2, s3 if high else x)
        else:
            mass = sd_log1mexp(gap)
        return dsub(dsub(mass, v[0]), whole) if high else dsub(mass, whole)


@always_inline
def _cut_log_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`_cut_log_tail` with the side a word (core/contin_d64.mojo's module note, ONE SITE; lane w953 round 5): a compile-time one
    everywhere but in an Apple kernel, where a run-time side holds the hazard's parts once for both tails (truncweibull_min's
    are three differences of powers: its censored kernel held them six times)."""
    var v = _cut_parts_at[DIST](x, s1, s2, s3)
    var whole = _cut_whole[DIST](v, s1, s2, s3)
    return _cut_log_of[DIST](v, whole, x, s1, s2, s3, _cut_turned[DIST](s1) != upper)


@always_inline
def _cut_log_both[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`law_log_tail`'s row of a cut hazard: the tail's own logarithm, or near 1 (above log 1/2, where the two logarithms agree
    and the other tail has the digits: lane w868) log1p of less the other tail. Both from the hazard's parts formed ONCE: the
    same statements on the same operands as two calls of `_cut_log_tail`, which formed the parts again."""
    var v = _cut_parts_at[DIST](x, s1, s2, s3)
    var whole = _cut_whole[DIST](v, s1, s2, s3)
    var high = _cut_turned[DIST](s1) != upper
    var r = _cut_log_of[DIST](v, whole, x, s1, s2, s3, high)
    if dgt(r, dneg(_LN2)):
        r = sd_log1p(dneg(dexp(_cut_log_of[DIST](v, whole, x, s1, s2, s3, not high))))
    return r


@always_inline
def _cut_hazard(q: D64, whole: D64, upper: Bool) -> D64:
    """e with lower (or `upper`) tail q of a hazard cut to [0, whole]."""
    var span = sd_expm1(dneg(whole))  # -(1 - e^-T)
    if not upper:
        return dneg(sd_log1p(dmul(q, span)))
    if dgt(q, D64_HALF):
        return dneg(sd_log1p(dmul(dsub(D64_ONE, q), span)))
    if dlt(whole, D64_ONE):
        # e^(T - e) = 1 + q (e^T - 1): the sum below is next to 1 for a small T, and its logarithm keeps 1e-16 / T of e (lane w868)
        return dsub(whole, sd_log1p(dmul(q, sd_expm1(whole))))
    return dneg(dlog(dsub(dexp(dneg(whole)), dmul(q, span))))


@always_inline
def _cut_quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The quantile of a cut hazard, held to its support."""
    comptime if DIST == LAW_TRUNCEXPON:
        return dmin(s1, dmax(D64_ZERO, _cut_hazard(q, s1, UPPER)))
    elif DIST == LAW_TRUNCPARETO:
        var turned = dlt(s1, D64_ZERO)
        var b = dabs(s1)
        var x = dexp(ddiv(_cut_hazard(q, dmul(b, dlog(s2)), turned != UPPER), b))
        x = dmin(s2, dmax(D64_ONE, x))
        return ddiv(s2, x) if turned else x
    else:
        var whole = _power_gap(s1, s2, s3)
        if not dgt(whole, _E_300):
            # the hazard is lost beside 1: the tail is linear in x^c, x^c = b^c (q + (1 - q) (a / b)^c)
            var low = dsub(D64_ONE, q) if UPPER else q
            var share = D64_ZERO if deq(s2, D64_ZERO) else dexp(dneg(dmul(s1, _log_ratio(s3, s2))))
            var level = dlog(dadd(low, dmul(q if UPPER else dsub(D64_ONE, q), share)))
            return dmin(s3, dmax(s2, dmul(s3, dexp(ddiv(level, s1)))))
        var e = _cut_hazard(q, whole, UPPER)
        var from_ = D64_ZERO if deq(s2, D64_ZERO) else _rate(s1, s2)
        return dmin(s3, dmax(s2, _rate(ddiv(D64_ONE, s1), dadd(from_, e))))


# ================================================================ the powers of 1 - x^2


@always_inline
def _round_ask[DIST: Int](x: D64, s1: D64, ask: Int) -> D64:
    """P(|X| > |x|) of a law of `_is_round` (D_BETA_VALUE), or its logarithm where it is below 1e-300 (D_BETA_FAR). Beyond |x| on one
    side I_u(a, a), u = (1 - |x|) / 2, is half of I_(1 - x^2)(a, 1/2). (Lane w868: u's own rounding was c / 2 last places of a far
    tail: 6e-11 of it at c = 1e6)"""
    var a = dmul(D64_HALF, s1) if DIST == LAW_RDIST else _THREE_HALVES
    return d_beta_half_ask(a, dmul(dsub(D64_ONE, x), dadd(D64_ONE, x)), dmul(x, x), ask)


@always_inline
def _round_log_tail[DIST: Int](x: D64, s1: D64, upper: Bool) -> D64:
    """The logarithm of the lower or `upper` tail of a law of `_is_round` inside its support, from the one tail beyond |x|: its own
    logarithm where that is the tail asked for (below 5e-301 half of `_round_ask`'s far one), else log1p of less it.
    BITS CHANGE (audit w953b, every column and the host together) in the last place: rdist's own tail was the logarithm of the
    two-sided one less log 2, with a second incomplete beta where that one is above 1/2, and semicircular's other tail was formed
    first as 1 less this one. One incomplete beta a value now, and one rounding less."""
    var own = dgt(x, D64_ZERO) == upper
    comptime if is_apple_gpu():
        var ask = D_BETA_VALUE
        for _ in range(2):  # small-loop(the tail, and its far logarithm at the same site)
            var word = _round_ask[DIST](x, s1, ask)
            if ask == D_BETA_FAR:
                return dsub(word, _LN2)
            var side = dmul(D64_HALF, word)
            if not own:
                return sd_log1p(dneg(side))
            if not dlt(side, _HALF_E_300):
                return dlog(side)
            ask = D_BETA_FAR
        return D64_NEG_INF  # (every path has answered)
    else:
        var side = dmul(D64_HALF, _round_ask[DIST](x, s1, D_BETA_VALUE))
        if not own:
            return sd_log1p(dneg(side))
        if not dlt(side, _HALF_E_300):
            return dlog(side)
        return dsub(_round_ask[DIST](x, s1, D_BETA_FAR), _LN2)


@always_inline
def _more_beta_ask[DIST: Int](x: D64, s1: D64, side: Bool, ask: Int) -> D64:
    """`law_beta_ask` of rdist and semicircular, inside the support."""
    comptime assert _is_round(DIST), "core/law_maps_more.mojo: a law without the incomplete beta"
    var word = _round_ask[DIST](x, s1, ask)
    if ask == D_BETA_FAR:
        return dsub(word, _LN2)
    var beyond = dmul(D64_HALF, word)
    return beyond if dgt(x, D64_ZERO) == side else dsub(D64_ONE, beyond)


# ================================================================ laws with tails of their own


@always_inline
def _wrap_ratio(c: D64) -> D64:
    """(1 + c) / (1 - c)."""
    return ddiv(dadd(D64_ONE, c), dsub(D64_ONE, c))


@always_inline
def _wrapcauchy_low(x: D64, c: D64) -> D64:
    """wrapcauchy's P(X <= x) for 0 <= x <= pi."""
    var t = ddiv(x, _TWO_PI)
    var s = dsinpi(t)
    return ddiv(_arc(dmul(_wrap_ratio(c), s), dmax(D64_ZERO, dcospi(t))), _PI)


@always_inline
def _breit_g(rho: D64) -> D64:
    """rho sqrt(rho^2 + 1), the square root of the product of the density's four poles."""
    return dmul(rho, dsqrt(dadd(D64_ONE, dmul(rho, rho))))


@always_inline
def _breit_s(rho: D64) -> D64:
    """sqrt(2 (g - rho^2)), g - rho^2 = rho / (sqrt(rho^2 + 1) + rho)."""
    return dsqrt(ddiv(dmul(D64_TWO, rho), dadd(dsqrt(dadd(D64_ONE, dmul(rho, rho))), rho)))


def breit_mean(rho: D64) -> D64:
    """rel_breitwigner's mean, closed (lane w866): over x^2 the density is a Cauchy law's about rho^2, so
    E x = k rho (pi / 2 + atan rho) / 2 with the density's constant k = 2 g s / (pi rho^2): sqrt(1 + rho^2) s (1 - atan(1 / rho) / pi)."""
    var h = dsqrt(dadd(D64_ONE, dmul(rho, rho)))
    var share = ddiv(datan_pos(ddiv(D64_ONE, rho)), _PI)
    return dmul(dmul(h, _breit_s(rho)), dsub(D64_ONE, share))


def breit_var(rho: D64) -> D64:
    """rel_breitwigner's variance, closed (lane w866): E x^2 = g = rho h, h = sqrt(1 + rho^2), by the residues of x^2 over the
    quartic at its two roots above the line; less the mean's square, with e = atan(1 / rho) / pi and s^2 = 2 rho / (h + rho),
    it is h rho (2 h e (2 - e) - 1 / (h + rho)) / (h + rho), whose two terms are 3/2 and 1 at a small rho and 4 / pi and
    1 / (2 rho) at a large one: no difference of two numbers near rho^2."""
    var h = dsqrt(dadd(D64_ONE, dmul(rho, rho)))
    var e = ddiv(datan_pos(ddiv(D64_ONE, rho)), _PI)
    var wide = dadd(h, rho)
    var inner = dsub(dmul(dmul(D64_TWO, dmul(h, e)), dsub(D64_TWO, e)), ddiv(D64_ONE, wide))
    return ddiv(dmul(dmul(h, rho), inner), wide)


def breit_entropy(rho: D64) -> D64:
    """rel_breitwigner's entropy, closed (lane w866): log(2 pi s) - 2 (s / p) atan(p / s), p = sqrt(2 (rho^2 + g)). The density is
    k rho^2 over the quartic Q, whose roots are +-a and their conjugates, a = (p + i s) / 2; the mean of log |x - conj a| under
    the law carried to the whole line is the sum of the residues at a and -conj a of log(x - conj a) / Q, which is analytic
    above the line: log(2 s sqrt g) / 2 - (s / (2 p)) atan(p / s), and log Q's mean is four times it. (The rule over the
    quantiles read the density at x(p) rounded to float64: 1e-10 of a peak one wide at rho = 1e6, 4e-11 of the entropy.)"""
    var s = _breit_s(rho)
    var p = dsqrt(dmul(D64_TWO, dadd(dmul(rho, rho), _breit_g(rho))))
    var turn = dmul(ddiv(s, p), datan_pos(ddiv(p, s)))
    return dsub(dlog(dmul(_TWO_PI, s)), dmul(D64_TWO, turn))


@always_inline
def _breit_rule[UPPER: Bool](x: D64, rho: D64) -> D64:
    """The mean of 1 / ((t^2 - rho^2)^2 + rho^2) over [0, x] (the integral is x times it), or for UPPER x^3 times the integral
    over [x, inf] (t = x / u), by 16 Gauss-Legendre nodes: the poles are at least twice the interval's half length from its
    middle where this is taken. (Lane w866: the upper one was divided by x^3 here, which is +inf from x = 5.6e102 on, and that
    tail 0 there. Lane w871: the lower one was multiplied by x here, before the law's constant: at rho = 1e6 the mean is 1e-24,
    the product a subnormal number from x = 2e-284 down, and the tail at 1e-300 held 1e-12 of itself; box round r41, its
    quantile there 8e-14 off.)"""
    var total = D64_ZERO
    for k in range(8):  # small-loop(the rule's pairs of nodes)
        var gx = D64_ZERO
        var gw = D64_ZERO
        gl16_at(k, gx, gw)
        for side in range(2):  # small-loop(the node above and below the middle)
            var u = dmul(D64_HALF, dadd(D64_ONE, gx if side == 0 else dneg(gx)))
            comptime if UPPER:
                var s = ddiv(dmul(rho, u), x)
                var one = dsub(D64_ONE, dmul(s, s))
                var two = ddiv(dmul(s, u), x)
                total = dadd(total, dmul(gw, ddiv(dmul(u, u), dadd(dmul(one, one), dmul(two, two)))))
            else:
                var t = dmul(x, u)
                var a = dmul(dsub(t, rho), dadd(t, rho))
                total = dadd(total, ddiv(gw, dadd(dmul(a, a), dmul(rho, rho))))
    var half = dmul(D64_HALF, total)
    return half


@always_inline
def _breit_tail[UPPER: Bool](x: D64, rho: D64) -> D64:
    """rel_breitwigner's tails at x > 0. With p = sqrt(2 (rho^2 + g)), g and s as `_breit_g` and `_breit_s`, the quartic is
    (x^2 + p x + g) (x^2 - p x + g) and
      F = (atan((2 x + p) / s) + atan((2 x - p) / s)) / pi + s log((x^2 + p x + g) / (x^2 - p x + g)) / (2 pi p),
    of which the tail on x's side of p / 2 is formed from the angles' complements. The poles stand at the distance sqrt(g) from 0:
    below half of it and from twice it up, where these terms cancel, that tail by `_breit_rule` (lane w831: the bounds were
    rho / 2 and 2 max(rho, 1), so at a small rho the upper tail between sqrt(rho) and 2 was one less a number next to 1)."""
    var g = _breit_g(rho)
    var s = _breit_s(rho)
    var whole = ddiv(dmul(D64_TWO, dmul(g, s)), _PI)  # one over the integral over [0, inf]
    var pole = dsqrt(g)
    if dge(x, dmul(D64_TWO, pole)):
        # whole times the rule over x^3, a factor 1 / x at a time: no partial product leaves the float64 range before the tail
        var back = ddiv(D64_ONE, x)
        var up = dmul(dmul(dmul(whole, back), dmul(_breit_rule[True](x, rho), back)), back)
        return up if UPPER else dsub(D64_ONE, up)
    if dle(x, dmul(D64_HALF, pole)):
        # the law's constant times the mean of the rule first, the density's size, then x: no partial product below the tail
        var low = dmul(x, dmul(whole, _breit_rule[False](x, rho)))
        return dsub(D64_ONE, low) if UPPER else low
    var p = dsqrt(dmul(D64_TWO, dadd(dmul(rho, rho), g)))
    var plus = dadd(dmul(D64_TWO, x), p)
    # 2 x - p from x - rho, p - 2 rho = s^2 / (p + 2 rho): beside a narrow peak their difference is the whole answer
    var square = dmul(s, s)
    var gap = dsub(dmul(D64_TWO, dsub(x, rho)), ddiv(square, dadd(p, dmul(D64_TWO, rho))))
    var far = _arc(s, plus)
    var near = _arc(s, dabs(gap))
    # x^2 + p x + g and x^2 - p x + g are ((2 x + p)^2 + s^2) / 4 and ((2 x - p)^2 + s^2) / 4
    var ratio = ddiv(dadd(dmul(plus, plus), square), dadd(dmul(gap, gap), square))
    var level = ddiv(dmul(s, dlog(ratio)), dmul(D64_TWO, p))
    if dlt(gap, D64_ZERO):
        var low = ddiv(dadd(dsub(near, far), level), _PI)
        return dsub(D64_ONE, low) if UPPER else low
    var up = ddiv(dsub(dadd(near, far), level), _PI)
    return up if UPPER else dsub(D64_ONE, up)


def _kolmogorov_low(x: D64) -> D64:
    """The limit law's P(X <= x) by its theta series sqrt(2 pi) / x sum e^(-(2 k - 1)^2 pi^2 / (8 x^2)) below 1, else the
    complement."""
    if dge(x, D64_ONE):
        return dsub(D64_ONE, sx_kolmogorov(x))
    var e = dneg(ddiv(ddiv(_THETA, x), x))
    var total = D64_ZERO
    for k in range(1, 6):  # small-loop(the series: its fifth term is below e^-90)
        var odd = 2 * k - 1
        total = dadd(total, dexp(dmul(dfrom_int(odd * odd), e)))
    return ddiv(dmul(_SQRT_2PI, total), x)


def _kolmogorov_log_density(x: D64) -> D64:
    """The derivative of `_kolmogorov_low`, its logarithm: from 1 up 8 x sum (-1)^(k-1) k^2 e^(-2 k^2 x^2); below, with
    c_k = (2 k - 1)^2 pi^2 / 8, sqrt(2 pi) / x^2 sum (2 c_k / x^2 - 1) e^(-c_k / x^2), its first exponential taken out."""
    var square = dmul(x, x)
    var total = D64_ZERO
    if dge(x, D64_ONE):
        for k in range(1, 7):  # small-loop(the series: its sixth term is below e^-70 of the first)
            var term = dmul(dfrom_int(k * k), dexp(dmul(dfrom_int(2 - 2 * k * k), square)))
            total = dadd(total, term) if (k & 1) != 0 else dsub(total, term)
        return dadd(dlog(dmul(dmul(dfrom_int(8), x), total)), dneg(dmul(D64_TWO, square)))
    var e = ddiv(ddiv(_THETA, x), x)
    if deq(e, D64_INF):
        return D64_NEG_INF
    for k in range(1, 6):  # small-loop(the series: its fifth term is below e^-98 of the first)
        var odd = 2 * k - 1
        var weight = dsub(dmul(D64_TWO, dmul(dfrom_int(odd * odd), e)), D64_ONE)
        total = dadd(total, dmul(weight, dexp(dmul(dfrom_int(1 - odd * odd), e))))
    return dsub(dadd(dlog(dmul(_SQRT_2PI, total)), dneg(e)), dmul(D64_TWO, dlog(x)))


@always_inline
def _tukey_ppf(p: D64, lam: D64) -> D64:
    """The quantile (p^lam - (1 - p)^lam) / lam, log(p / (1 - p)) at 0, p <= 1/2: (1 - p)^lam expm1(lam logit p) / lam."""
    var l = sd_logit(p)
    if deq(lam, D64_ZERO):
        return l
    var head = ddiv(sd_expm1(dmul(lam, l)), lam)
    return dmul(dexp(dmul(lam, sd_log1p(dneg(p)))), head)


@always_inline
def _tukey_log_sparsity(l: D64, lam: D64) -> D64:
    """log(p^(lam - 1) + (1 - p)^(lam - 1)) at p = e^l <= 1/2, the logarithm of the quantile's slope: from l, so a p below
    the float64 range keeps it."""
    var r = dsub(lam, D64_ONE)
    return sd_logaddexp(dmul(r, l), dmul(r, sd_log1p(dneg(dexp(l)))))


@always_inline
def _tukey_gap[END: Bool](l: D64, lam: D64) -> D64:
    """The quantile at p = e^l <= 1/2, lam not 0: (1 - p)^lam expm1(lam logit p) / lam; for END what it stands above the lower
    end -1 / lam of a positive lam, (p^lam - expm1(lam log(1 - p))) / lam, two terms above 0. Both from l: e^l may be 0."""
    var rest = sd_log1p(dneg(dexp(l)))
    comptime if END:
        return ddiv(dsub(dexp(dmul(lam, l)), sd_expm1(dmul(lam, rest))), lam)
    else:
        return dmul(dexp(dmul(lam, rest)), ddiv(sd_expm1(dmul(lam, dsub(l, rest))), lam))


def _tukey_solve[END: Bool](goal: D64, lam: D64) -> D64:
    """l = log p with `_tukey_gap`[END](l) = goal (x < 0 itself, or for END x less the lower end, above 0): Newton's steps over
    l on log(1 + lam Q), Q the quantile, which is next to a line in l in a far tail (p^lam leads it) and next to lam Q at a
    small lam, held in a bracket that grows downwards from log(1/2) with no floor: the tail below e^-690 has its logarithm
    (lane w866: it was answered 0, and the steps on Q itself moved 1 / |lam| each from below a far root, 200 of them not
    reaching it at lam = -10). For END 1 + lam Q is lam times the gap."""
    var hi = dneg(_LN2)
    var step = D64_ONE
    var lo = dsub(hi, step)
    var level = D64_ZERO
    comptime if not END:
        level = sd_log1p(dmul(lam, goal))
    for _ in range(_DOUBLINGS):  # small-loop(the bracket's doublings: ten to the end of the float64 range of p)
        if dlt(_tukey_gap[END](lo, lam), goal):
            break
        hi = lo
        step = dmul(D64_TWO, step)
        lo = dsub(lo, step)
    var l = dmul(D64_HALF, dadd(lo, hi))
    for _ in range(_STEPS):  # small-loop(the Newton steps of one scalar)
        var value = _tukey_gap[END](l, lam)
        if dgt(value, goal):
            hi = l
        else:
            lo = l
        # one over the quantile's slope in l, p (p^(lam - 1) + (1 - p)^(lam - 1))
        var flat = dexp(dneg(dadd(l, _tukey_log_sparsity(l, lam))))
        var next_: D64
        comptime if END:
            next_ = dsub(l, dmul(dmul(value, flat), dlog(ddiv(value, goal))))
        else:
            var turned = dmul(lam, value)
            next_ = dsub(l, dmul(dsub(sd_log1p(turned), level), ddiv(dmul(dadd(D64_ONE, turned), flat), lam)))
        if not (dgt(next_, lo) and dlt(next_, hi)):
            next_ = dmul(D64_HALF, dadd(lo, hi))
            if not (dgt(next_, lo) and dlt(next_, hi)):
                break
            l = next_
            continue
        var d = dabs(dsub(next_, l))
        l = next_
        if dle(d, _E_9):
            break
    return l


def _tukey_log_low(ax: D64, lam: D64) -> D64:
    """log P(X <= -ax) of tukeylambda, lam not 0, ax >= 0: log(1/2) at 0, -inf at the support's end and past it. In the
    half of a positive lam's support beside its end the tail hangs on the gap 1 / lam - ax, which is formed there without
    rounding (lane w866: from x itself the uniform law's tail a millionth from its end held 1e-10 of itself). One compare
    per call chooses; a lam below 0 has no end and never takes it."""
    if dge(dmul(lam, ax), D64_HALF):
        var gap = dsub(ddiv(D64_ONE, lam), ax)
        if not dgt(gap, D64_ZERO):
            return D64_NEG_INF
        return _tukey_solve[True](gap, lam)
    if deq(ax, D64_ZERO):
        return dneg(_LN2)
    return _tukey_solve[False](dneg(ax), lam)


@always_inline
def _trapezoid_height(c: D64, d: D64) -> D64:
    """2 / (1 + d - c)."""
    return ddiv(D64_TWO, dadd(dsub(d, c), D64_ONE))


def _trapezoid_low(x: D64, c: D64, d: D64) -> D64:
    """The lower tail inside [0, 1]; the upper one is the lower one of 1 - x at 1 - d, 1 - c."""
    var h = _trapezoid_height(c, d)
    if dlt(x, c):
        return ddiv(dmul(dmul(D64_HALF, h), dmul(x, x)), c)
    if dle(x, d):
        return dmul(h, dsub(x, dmul(D64_HALF, c)))
    var y = dsub(D64_ONE, x)
    return dsub(D64_ONE, ddiv(dmul(dmul(D64_HALF, h), dmul(y, y)), dsub(D64_ONE, d)))


def _trapezoid_quantile[UPPER: Bool](q: D64, c: D64, d: D64) -> D64:
    """x with the lower (or UPPER) tail q, from the end x is beside: over the upper tail's own mirror, 1 less a quantile near 1, the
    corner at 0 had lost its digits (lane w868)."""
    var h = _trapezoid_height(c, d)
    var other = dsub(D64_ONE, q)
    var below = other if UPPER else q
    var above = q if UPPER else other
    if dlt(below, dmul(dmul(D64_HALF, h), c)):
        return dsqrt(ddiv(dmul(D64_TWO, dmul(below, c)), h))
    var e = dsub(D64_ONE, d)
    if dlt(above, dmul(dmul(D64_HALF, h), e)):
        return dsub(D64_ONE, dsqrt(ddiv(dmul(D64_TWO, dmul(above, e)), h)))
    return dadd(ddiv(below, h), dmul(D64_HALF, c))


@always_inline
def _rice_low_log(x: D64, b: D64) -> D64:
    """log of rice's lower tail at an x below 1e-150, where it is x^2 / 2 e^(-b^2 / 2) to rounding: ncx2's at x^2, from x itself."""
    return dsub(dsub(dmul(D64_TWO, dlog(x)), _LN2), dmul(D64_HALF, dmul(b, b)))


# ================================================================ the tails


@always_inline
def _more_inside[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The lower or UPPER tail inside the support of a row of this file that has no hazard and is no map of the gamma law."""
    comptime if DIST == LAW_WALD:
        return cont_tail[CONT_INVGAUSS, UPPER](x, D64_ONE, s2, s3)
    elif DIST == LAW_RECIPINVGAUSS:
        return cont_tail[CONT_INVGAUSS, not UPPER](ddiv(D64_ONE, x), s1, s2, s3)
    elif DIST == LAW_VONMISES_LINE:
        return cont_tail[CONT_VONMISES, UPPER](x, s1, s2, s3)
    elif DIST == LAW_RICE:
        comptime if not UPPER:
            if dlt(x, _E_150):  # (x^2 is at the end of the float64 range or below it: lane w868)
                return dexp(_rice_low_log(x, s1))
        return cont_tail[CONT_NCX2, UPPER](dmul(x, x), D64_TWO, dmul(s1, s1), s3)
    elif _is_cut(DIST):
        return dexp(_cut_log_tail[DIST, UPPER](x, s1, s2, s3))
    elif DIST == LAW_KSTWOBIGN:
        return sx_kolmogorov(x) if UPPER else _kolmogorov_low(x)
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        var square = dmul(s1, s1)
        var below = ddiv(square, dadd(D64_ONE, square))
        var above = ddiv(D64_ONE, dadd(D64_ONE, square))
        # the side of 0 that x is on, and the mass between 0 and x: each tail a sum of positive terms (lane w868: at kappa = 1e-3
        # the lower tail at 0 is 1e-6, and 1 less the upper one had ten digits)
        if dlt(x, D64_ZERO):
            var t = ddiv(x, s1)
            return dadd(above, dmul(below, dneg(sd_expm1(t)))) if UPPER else dmul(below, dexp(t))
        var t = dneg(dmul(s1, x))
        return dmul(above, dexp(t)) if UPPER else dadd(below, dmul(above, dneg(sd_expm1(t))))
    elif DIST == LAW_LEVY or DIST == LAW_LEVY_L:
        var y = dneg(x) if DIST == LAW_LEVY_L else x
        comptime if UPPER == (DIST == LAW_LEVY):
            # (1 / sqrt(2 y) from sqrt(y / 2): the same word, and 2 y past the float64 range answered 0 for 6e-155 at 1.7e308)
            return sd_erf(ddiv(D64_HALF, dsqrt(dmul(D64_HALF, y))))
        else:
            return d_normal_sf2(ddiv(D64_ONE, dsqrt(y)))
    elif DIST == LAW_LOGUNIFORM:
        return ddiv(_log_ratio(s2, x) if UPPER else _log_ratio(x, s1), _log_ratio(s2, s1))
    elif DIST == LAW_MOYAL:
        if dlt(x, dneg(_SIX_HUNDRED)):
            return D64_ONE if UPPER else D64_ZERO
        var z = dexp(dneg(dmul(D64_HALF, x)))
        return sd_erf(ddiv(z, _SQRT2)) if UPPER else d_normal_sf2(z)
    elif _is_round(DIST):
        var side = dmul(D64_HALF, _round_ask[DIST](x, s1, D_BETA_VALUE))
        return side if dgt(x, D64_ZERO) == UPPER else dsub(D64_ONE, side)
    elif DIST == LAW_REL_BREITWIGNER:
        return _breit_tail[UPPER](x, s1)
    elif DIST == LAW_SKEWCAUCHY:
        var wide = dadd(D64_ONE, s1) if dgt(x, D64_ZERO) else dsub(D64_ONE, s1)
        var far = dmul(wide, _cauchy_low(dneg(ddiv(dabs(x), wide))))
        return far if dgt(x, D64_ZERO) == UPPER else dsub(D64_ONE, far)
    elif DIST == LAW_TRAPEZOID:
        comptime if UPPER:
            return _trapezoid_low(dsub(D64_ONE, x), dsub(D64_ONE, s2), dsub(D64_ONE, s1))
        else:
            return _trapezoid_low(x, s1, s2)
    elif DIST == LAW_TUKEYLAMBDA:
        if deq(s1, D64_ZERO):  # the logistic law
            return sd_expit(dneg(x) if UPPER else x)
        var far = dexp(_tukey_log_low(dabs(x), s1))
        return far if dgt(x, D64_ZERO) == UPPER else dsub(D64_ONE, far)
    else:
        comptime assert DIST == LAW_WRAPCAUCHY, "a law without a tail"
        var y = dadd(dsub(_TWO_PI, x), dmul(D64_TWO, _PI_LOW))
        var high = dgt(x, y)
        var side = _wrapcauchy_low(y if high else x, s1)
        return side if high == UPPER else dsub(D64_ONE, side)


@always_inline
def _more_inside_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`_more_inside` of rice and of a cut hazard in an Apple kernel, the side a word."""
    comptime if _is_cut(DIST):
        return dexp(_cut_log_side[DIST](x, s1, s2, s3, upper))
    else:
        comptime assert DIST == LAW_RICE, "a law without a one-site tail"
        if not upper and dlt(x, _E_150):  # (`_more_inside`'s first case)
            return dexp(_rice_low_log(x, s1))
        return cont_tail_side[CONT_NCX2](dmul(x, x), D64_TWO, dmul(s1, s1), s3, upper)


@always_inline
def _more_log_inside[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """`maps_log_tail`'s rows of this file (`_log_by_row`)."""
    comptime if _is_round(DIST):
        return _round_log_tail[DIST](x, s1, UPPER)
    elif DIST == LAW_WALD:
        return cont_log_tail[CONT_INVGAUSS, UPPER](x, D64_ONE, s2, s3)
    elif DIST == LAW_RECIPINVGAUSS:
        return cont_log_tail[CONT_INVGAUSS, not UPPER](ddiv(D64_ONE, x), s1, s2, s3)
    elif _is_cut(DIST):
        return _cut_log_both[DIST](x, s1, s2, s3, UPPER)
    elif DIST == LAW_LEVY and not UPPER:
        return normal_outside_log(ddiv(D64_ONE, dsqrt(x)))
    elif DIST == LAW_LEVY_L and UPPER:
        return normal_outside_log(ddiv(D64_ONE, dsqrt(dneg(x))))
    elif DIST == LAW_MOYAL and not UPPER:
        if dlt(x, dneg(_SIX_HUNDRED)):
            # Phi(-z)'s head at z = e^(-x / 2): 1 / z^2 is below 1e-260
            return dadd(dsub(dmul(D64_HALF, dsub(x, dexp(dneg(x)))), _LOG_SQRT_2PI), _LN2)
        return normal_outside_log(dexp(dneg(dmul(D64_HALF, x))))
    else:
        comptime assert DIST == LAW_VONMISES_LINE, "a law without a logarithm of its own"
        return vm_log_side(x, s1, vm_whole(s1), UPPER, True)  # (every column's: `cont_log_tail`'s row of the wrapped law)


@always_inline
def _more_log_inside_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`_more_log_inside` of a cut hazard and of von Mises on a line in an Apple kernel, the side a word."""
    comptime if DIST == LAW_VONMISES_LINE:
        return vm_log_side(x, s1, vm_whole(s1), upper, True)
    else:
        comptime assert _is_cut(DIST), "a law whose logarithm has two forms"
        return _cut_log_both[DIST](x, s1, s2, s3, upper)


def _more_far_log[DIST: Int, UPPER: Bool](x: D64, own: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The logarithm of a tail `own` that has left the float64 range (below 1e-300: lane w831), from the law's own logarithm there."""
    comptime if DIST == LAW_LAPLACE_ASYMMETRIC:
        var level = dneg(sd_log1p(dmul(s1, s1)))
        return dsub(level, dmul(s1, x)) if UPPER else dadd(dadd(level, dmul(D64_TWO, dlog(s1))), ddiv(x, s1))
    elif DIST == LAW_MOYAL and UPPER:
        return dneg(dmul(D64_HALF, dadd(x, dlog(_HALF_PI))))
    elif DIST == LAW_KSTWOBIGN:
        return (dsub(_LN2, dmul(D64_TWO, dmul(x, x))) if UPPER
                else dsub(dlog(ddiv(_SQRT_2PI, x)), ddiv(ddiv(_THETA, x), x)))
    elif DIST == LAW_RICE:
        if not UPPER and dlt(x, _E_150):
            return _rice_low_log(x, s1)
        return cont_log_tail[CONT_NCX2, UPPER](dmul(x, x), D64_TWO, dmul(s1, s1), D64_ZERO)
    elif DIST == LAW_VONMISES_LINE:
        return vm_far_log(dabs(x), s1)
    elif DIST == LAW_TUKEYLAMBDA:
        # (the logistic law's tail below 1e-300 is e^-|x| to rounding)
        return dneg(dabs(x)) if deq(s1, D64_ZERO) else _tukey_log_low(dabs(x), s1)
    else:
        return dlog(own)


@always_inline
def _rice_log_of(v: D64, x: D64, s1: D64, side: Bool) -> D64:
    """rice's logarithm of the tail v of `side`, below 1e-300."""
    if not side and dlt(x, _E_150):  # (`_more_far_log`'s row)
        return _rice_low_log(x, s1)
    # (ncx2's logarithm at x^2 from the tail it is of, which is v: `cont_log_tail` would form it again)
    var square = dmul(x, x)
    if deq(square, D64_INF):
        return D64_NEG_INF
    return _log_of_tail[CONT_NCX2](v, False, square, D64_TWO, dmul(s1, s1), D64_ZERO, side)


# ================================================================ the density


@always_inline
def _more_log_shape[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """What the shape parameters alone put into the log density (`cont_log_shape`), 0 for a law that has no such word."""
    comptime if DIST == LAW_LOMAX or DIST == LAW_MIELKE or DIST == LAW_POWERNORM or DIST == LAW_KAPPA3:
        return dlog(s1)
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        return dneg(dlog(dadd(s1, ddiv(D64_ONE, s1))))
    elif DIST == LAW_LOGUNIFORM:
        return dneg(dlog(_log_ratio(s2, s1)))
    elif DIST == LAW_POWERLOGNORM:
        return dsub(dlog(s1), dlog(s2))
    elif DIST == LAW_RDIST:
        # -log B(1/2, c / 2)
        return dsub(d_log_gamma_ratio(dmul(D64_HALF, s1), D64_HALF), dmul(D64_HALF, _LOG_PI))
    elif DIST == LAW_RECIPINVGAUSS:
        return dneg(_LOG_SQRT_2PI)
    elif DIST == LAW_REL_BREITWIGNER:
        # 2 g s / (pi rho^2)
        return dlog(ddiv(ddiv(dmul(D64_TWO, dmul(_breit_g(s1), _breit_s(s1))), dmul(_PI, s1)), s1))
    elif DIST == LAW_TRAPEZOID:
        return dlog(_trapezoid_height(s1, s2))
    elif DIST == LAW_TRUNCEXPON:
        return dneg(sd_log1mexp(s1))
    elif DIST == LAW_TRUNCPARETO:
        var b = dabs(s1)
        var whole = dmul(b, dlog(s2))
        var r = dsub(dlog(b), sd_log1mexp(whole))
        return dsub(r, whole) if dlt(s1, D64_ZERO) else r
    elif DIST == LAW_TRUNCWEIBULL_MIN:
        return dsub(dlog(s1), _gap_log_mass(_power_gap(s1, s2, s3), s1, s2, s3))
    elif DIST == LAW_VONMISES_LINE:
        return cont_log_shape[CONT_VONMISES](s1, s2)
    elif DIST == LAW_WRAPCAUCHY:
        # (1 - c^2) / (2 pi)
        return dlog(ddiv(dmul(dsub(D64_ONE, s1), dadd(D64_ONE, s1)), _TWO_PI))
    else:
        return D64_ZERO


def _more_density[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64:
    """The log density at a finite x of the closed support."""
    comptime if DIST == LAW_MIELKE:
        var cd = _burr_shapes[DIST](s1, s2)
        if deq(x, D64_ZERO):
            return _power_end(dsub(dmul(cd[0], cd[1]), D64_ONE), shape)
        var lx = dlog(x)
        var w = dneg(dmul(cd[0], lx))
        return dsub(dsub(dadd(shape, w), lx), dmul(dadd(cd[1], D64_ONE), sd_softplus(w)))
    elif DIST == LAW_NAKAGAMI:
        # front(a, y) times the slope of log y, 2 over x
        var y = D64_ZERO if deq(x, D64_ZERO) else _gamma_value[DIST](x, s1, s2)
        if deq(x, D64_ZERO):
            return _power_end(dsub(dmul(D64_TWO, s1), D64_ONE), dsub(_LN2, _LOG_SQRT_2PI))
        if deq(y, D64_INF):
            return D64_NEG_INF
        if deq(y, D64_ZERO):  # x^2 leaves the float64 range: the power alone
            var lead = dadd(dadd(_LN2, dmul(s1, dlog(s1))), dmul(dsub(dmul(D64_TWO, s1), D64_ONE), dlog(x)))
            return dsub(lead, sd_gammaln(s1))
        return dsub(dadd(_LN2, _d_gamma_log_front(s1, y)), dlog(x))
    elif DIST == LAW_PEARSON3:
        if dlt(dabs(s1), _PEARSON_NORMAL):
            return d_norm_logpdf(x)
        var a = _law_gamma_shape[DIST](s1)
        var off = dmul(D64_HALF, dmul(s1, x))
        if dgt(a, _TEN) and dgt(off, dneg(D64_ONE)):
            # y = a (1 + off): the gamma law's front from off itself, whose digits x + 2 / skew loses at a small skew (lane w831)
            var main = dsub(dsub(dmul(a, _d_log1pmx(off)), sd_log1p(off)), _d_stirling_tail(a))
            return dsub(main, _LOG_SQRT_2PI)
        var y = _gamma_value[DIST](x, s1, s2)
        var slope = dsub(_LN2, dlog(dabs(s1)))
        if not dgt(y, D64_ZERO):
            # the end of the support is a density's end: the gamma law's at 0; past it, where skew x + 2 < 0, nothing. That sign in
            # one rounding: -2 / skew is no float64 as a rule, and the one beside it is inside or outside (lane w868)
            var past = dlt(dfma(s1, x, D64_TWO), D64_ZERO)
            return D64_NEG_INF if past else _power_end(dsub(a, D64_ONE), slope)
        return dsub(dadd(slope, _d_gamma_log_front(a, y)), dlog(y))
    elif DIST == LAW_WALD:
        return cont_logpdf_at[CONT_INVGAUSS](x, D64_ONE, s2, s3, D64_ZERO)
    elif DIST == LAW_VONMISES_LINE:
        return cont_logpdf_at[CONT_VONMISES](x, s1, s2, s3, shape)
    elif DIST == LAW_KAPPA3:
        # a (a + x^a)^(-(a + 1) / a)
        var up = ddiv(dadd(s1, D64_ONE), s1)
        var base = shape
        if dgt(x, D64_ZERO):
            base = dadd(base, sd_softplus(dsub(dmul(s1, dlog(x)), shape)))
        return dsub(shape, dmul(up, base))
    elif DIST == LAW_KAPPA4:
        if not deq(s2, D64_ZERO) and not dlt(dmul(s2, x), D64_ONE):
            # where t is 0 (k > 0, the density goes as t^(1 - k)) or infinite (k < 0: as distance^(1 / (h k) - 1) for h < 0)
            if dgt(s2, D64_ZERO):
                return _power_end(dsub(D64_ONE, s2), D64_ZERO)
            if not dlt(s1, D64_ZERO):
                return D64_NEG_INF
            return _power_end(dsub(ddiv(D64_ONE, dmul(s1, s2)), D64_ONE),
                              dmul(dsub(ddiv(D64_ONE, s1), D64_ONE), dlog(dneg(s1))))
        var w = _gev_log(x, s2)
        var head = dmul(w, dsub(D64_ONE, s2))
        if dlt(s1, D64_ZERO):
            var back = ddiv(D64_ONE, s1)
            var up = dsub(D64_ONE, back)
            var log_h = dlog(dneg(s1))
            var l = dadd(log_h, w)
            if dgt(l, D64_ZERO):
                # w (1 - k) - (1 - 1 / h) (l + log(1 + e^-l)) with the two w taken together: far out each is the size of x, and their
                # difference is w / |h| (lane w868: 1e-10 of the density at h = -1000, x = -690000)
                return dsub(dmul(w, dsub(back, s2)), dmul(up, dadd(log_h, sd_softplus(dneg(l)))))
            return dsub(head, dmul(up, sd_softplus(l)))
        var t = dexp(w)
        if deq(s1, D64_ZERO):
            return dsub(head, t)
        var rest = dsub(D64_ONE, dmul(s1, t))
        if not dgt(rest, D64_ZERO):  # the lower end of h > 0: the density goes as (1 - h t)^(1 / h - 1)
            return _power_end(dsub(ddiv(D64_ONE, s1), D64_ONE), head)
        return dadd(head, dmul(dsub(ddiv(D64_ONE, s1), D64_ONE), sd_log1p(dneg(dmul(s1, t)))))
    elif DIST == LAW_KSTWOBIGN:
        return _kolmogorov_log_density(x) if dgt(x, D64_ZERO) else D64_NEG_INF
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        return dadd(shape, ddiv(x, s1) if dlt(x, D64_ZERO) else dneg(dmul(s1, x)))
    elif DIST == LAW_LEVY or DIST == LAW_LEVY_L:
        var y = dneg(x) if DIST == LAW_LEVY_L else x
        if not dgt(y, D64_ZERO):
            return D64_NEG_INF
        return dsub(dneg(dadd(_LOG_SQRT_2PI, dmul(_THREE_HALVES, dlog(y)))), ddiv(D64_HALF, y))
    elif DIST == LAW_LOGUNIFORM:
        return dsub(shape, dlog(x))
    elif DIST == LAW_LOMAX:
        return dsub(shape, dmul(dadd(s1, D64_ONE), sd_log1p(x)))
    elif DIST == LAW_MOYAL:
        return dsub(dmul(dneg(D64_HALF), dadd(x, dexp(dneg(x)))), _LOG_SQRT_2PI)
    elif DIST == LAW_POWERNORM:
        return dadd(dadd(shape, d_norm_logpdf(x)), dmul(dsub(s1, D64_ONE), d_log_ndtr(dneg(x))))
    elif DIST == LAW_POWERLOGNORM:
        if deq(x, D64_ZERO):
            return D64_NEG_INF
        var lx = dlog(x)
        var z = ddiv(lx, s2)
        return dsub(dadd(dadd(shape, d_norm_logpdf(z)), dmul(dsub(s1, D64_ONE), d_log_ndtr(dneg(z)))), lx)
    elif DIST == LAW_RDIST or DIST == LAW_SEMICIRCULAR:
        var power = dsub(dmul(D64_HALF, s1), D64_ONE) if DIST == LAW_RDIST else D64_HALF
        var head = shape if DIST == LAW_RDIST else dsub(_LN2, _LOG_PI)
        if deq(dabs(x), D64_ONE):
            return _power_end(power, head)
        return dadd(head, dmul(power, dadd(sd_log1p(x), sd_log1p(dneg(x)))))
    elif DIST == LAW_RECIPINVGAUSS:
        # e^(-(1 - mu x)^2 / (2 mu^2 x)) / sqrt(2 pi x)
        if deq(x, D64_ZERO):
            return D64_NEG_INF
        var r = dsub(ddiv(D64_ONE, s1), x)
        return dsub(dsub(shape, dmul(D64_HALF, dlog(x))), ddiv(dmul(r, r), dmul(D64_TWO, x)))
    elif DIST == LAW_REL_BREITWIGNER:
        var down = dsub(x, s1)
        var up = dadd(x, s1)
        var odd = ddiv(dmul(down, up), s1)
        if deq(odd, D64_INF):
            # (lane w866) the product past the float64 range (x past 1.3e154): its square's logarithm by parts
            return dsub(shape, dmul(D64_TWO, dsub(dadd(dlog(down), dlog(up)), dlog(s1))))
        return dsub(shape, _log1p_square(odd))
    elif DIST == LAW_RICE:
        if deq(x, D64_ZERO):
            return D64_NEG_INF
        var off = dsub(x, s1)
        return dadd(dsub(dlog(x), dmul(D64_HALF, dmul(off, off))), dlog(sx_i0_scaled(dmul(x, s1))))
    elif DIST == LAW_SKEWCAUCHY:
        var wide = dadd(D64_ONE, s1) if dgt(x, D64_ZERO) else dsub(D64_ONE, s1)
        return dneg(dadd(_LOG_PI, _log1p_square(ddiv(x, wide))))
    elif DIST == LAW_TRAPEZOID:
        if dlt(x, s1):
            return dadd(shape, dlog(ddiv(x, s1)))
        if dle(x, s2):
            return shape
        return dadd(shape, dlog(ddiv(dsub(D64_ONE, x), dsub(D64_ONE, s2))))
    elif DIST == LAW_TRUNCEXPON:
        return dsub(shape, x)
    elif DIST == LAW_TRUNCPARETO:
        return dsub(shape, dmul(dadd(s1, D64_ONE), dlog(x)))
    elif DIST == LAW_TRUNCWEIBULL_MIN:
        if deq(x, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), shape)
        return dsub(dadd(shape, dmul(dsub(s1, D64_ONE), dlog(x))), _power_gap(s1, s2, x))
    elif DIST == LAW_TUKEYLAMBDA:
        var ax = dabs(x)
        if deq(s1, D64_ZERO):
            return dneg(dadd(ax, dmul(D64_TWO, sd_log1p(dexp(dneg(ax))))))
        var l = _tukey_log_low(ax, s1)
        if deq(l, D64_NEG_INF):
            # AN END OF A POSITIVE lam's SUPPORT, p = 0 (lane w871; the callers have x inside the closed support, so the tail
            # is 0 only there): the density is its limit from inside, one over the quantile's slope p^(lam - 1) + 1: 0 below
            # lam = 1, 1/2 at 1 (the uniform law on [-1, 1], which is 1/2 on its closed support) and 1 above (lam = 2 is the
            # uniform law on [-1/2, 1/2]). Every other law of this file with a closed end answers its limit there, and so
            # does SciPy's own uniform law; SciPy's tukeylambda alone masks its ends to 0 (`abs(x) < 1 / lam`), which is
            # not copied. Lane w866 had taken that mask (box round r41: 0 for 1/2 at x = -1 of lam = 1).
            return _power_end(dsub(D64_ONE, s1), dneg(_LN2)) if dle(s1, D64_ONE) else D64_ZERO
        return dneg(_tukey_log_sparsity(l, s1))
    else:
        comptime assert DIST == LAW_WRAPCAUCHY, "a law without a density"
        # 1 + c^2 - 2 c cos x = (1 - c)^2 + 4 c sin^2(x / 2)
        var gap = dsub(D64_ONE, s1)
        return dsub(shape, dlog(dadd(dmul(gap, gap), dmul(dmul(_FOUR, s1), _sin_half_square(x)))))


# ================================================================ the quantiles


@always_inline
def _log_near_one(ratio: D64, less_one: D64) -> D64:
    """log(ratio), 0 < ratio <= 1, from ratio - 1 where that has the digits."""
    return sd_log1p(less_one) if dgt(less_one, dneg(D64_HALF)) else dlog(ratio)


@always_inline
def _more_by_lower[DIST: Int](q: D64, s1: D64, s2: D64) -> D64:
    """The quantile at a lower tail q <= 1/2 of a law of its own."""
    comptime if DIST == LAW_LAPLACE_ASYMMETRIC:
        # below = kappa^2 / (1 + kappa^2) is the tail at 0; over it, less 1, q is d / kappa^2 and 1 - q is -d over its own there
        var square = dmul(s1, s1)
        var d = dfma(square, q, dsub(q, square))
        if dle(d, D64_ZERO):
            return dmul(s1, _log_near_one(ddiv(q, ddiv(square, dadd(D64_ONE, square))), ddiv(d, square)))
        return dneg(ddiv(sd_log1p(dneg(d)), s1))
    elif DIST == LAW_SKEWCAUCHY:
        var wide = dsub(D64_ONE, s1)
        var share = ddiv(q, wide)
        if dle(share, D64_HALF):
            return dneg(ddiv(wide, dtanpi(share))) if dlt(share, D64_HALF) else D64_ZERO
        wide = dadd(D64_ONE, s1)
        return ddiv(wide, dtanpi(ddiv(dsub(D64_ONE, q), wide)))
    elif DIST == LAW_TUKEYLAMBDA:
        return _tukey_ppf(q, s1)
    else:
        comptime assert DIST == LAW_WRAPCAUCHY, "a law without a quantile"
        if deq(q, D64_HALF):
            return _PI
        return dmul(D64_TWO, datan_pos(ddiv(dtanpi(q), _wrap_ratio(s1))))


@always_inline
def _more_by_upper[DIST: Int](q: D64, s1: D64, s2: D64) -> D64:
    """The quantile at an upper tail q <= 1/2 of a law of its own."""
    comptime if DIST == LAW_TUKEYLAMBDA:
        return dneg(_more_by_lower[DIST](q, s1, s2))
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        # its mirror is the law at 1 / kappa, taken from kappa itself: beside x = 0 the last place of 1 / kappa^2 is the answer
        var square = dmul(s1, s1)
        var d = dadd(dfma(q, square, dneg(D64_ONE)), q)  # q (1 + kappa^2) - 1
        if dle(d, D64_ZERO):
            return dneg(ddiv(_log_near_one(dmul(q, dadd(D64_ONE, square)), d), s1))
        return dmul(s1, sd_log1p(dneg(ddiv(d, square))))
    elif DIST == LAW_SKEWCAUCHY:
        return dneg(_more_by_lower[DIST](q, dneg(s1), s2))  # its mirror is the law at -a
    else:
        return dsub(_TWO_PI, _more_by_lower[DIST](q, s1, s2))


@always_inline
def _more_quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """`maps_quantile`'s rows of this file."""
    comptime if _is_cut(DIST):
        return _cut_quantile[DIST, UPPER](q, s1, s2, s3)
    elif DIST == LAW_WALD:
        return cont_quantile[CONT_INVGAUSS, UPPER](q, D64_ONE, s2, s3)
    elif DIST == LAW_RECIPINVGAUSS:
        return ddiv(D64_ONE, cont_quantile[CONT_INVGAUSS, not UPPER](q, s1, s2, s3))
    elif DIST == LAW_VONMISES_LINE:
        return cont_quantile[CONT_VONMISES, UPPER](q, s1, s2, s3)
    elif DIST == LAW_RICE:
        return dsqrt(cont_quantile[CONT_NCX2, UPPER](q, D64_TWO, dmul(s1, s1), s3))
    elif DIST == LAW_LEVY or DIST == LAW_LEVY_L:
        var x: D64
        comptime if UPPER == (DIST == LAW_LEVY):
            x = ddiv(D64_HALF, d_gammaincinv(D64_HALF, q))
        else:
            var z = sd_ndtri(dmul(D64_HALF, q))
            x = ddiv(D64_ONE, dmul(z, z))
        return dneg(x) if DIST == LAW_LEVY_L else x
    elif DIST == LAW_LOGUNIFORM:
        # from the end the smaller tail is at, by the root of the ratio twice: the ratio of a wide law's ends, e^921 at 1e-200 .. 1e200,
        # is above the float64 range (lane w868: its quantiles from 0.77 on were its upper end)
        var low = dle(q, D64_HALF)
        var part = dmul(D64_HALF, dmul(q if low else dsub(D64_ONE, q), _log_ratio(s2, s1)))
        var from_top = low == UPPER
        var root = dexp(dneg(part) if from_top else part)
        return dmin(s2, dmax(s1, dmul(dmul(s2 if from_top else s1, root), root)))
    elif DIST == LAW_MOYAL:
        comptime if UPPER:
            if dlt(q, _E_8):
                # sqrt(2 / pi) z (1 - z^2 / 6) = q, z = e^(-x / 2)
                var z = dmul(q, dsqrt(_HALF_PI))
                return dneg(dmul(D64_TWO, dlog(z)))
            return dneg(dlog(dmul(D64_TWO, d_gammaincinv(D64_HALF, q))))
        else:
            return dneg(dmul(D64_TWO, dlog(dneg(sd_ndtri(dmul(D64_HALF, q))))))
    elif DIST == LAW_RDIST or DIST == LAW_SEMICIRCULAR:
        var a = dmul(D64_HALF, s1) if DIST == LAW_RDIST else _THREE_HALVES
        if deq(q, D64_HALF):
            return D64_ZERO
        var low = dle(q, D64_HALF)
        var u = d_betaincinv(a, a, q if low else dsub(D64_ONE, q))
        var x = dsub(D64_ONE, dmul(D64_TWO, u))
        return x if low == UPPER else dneg(x)
    else:
        comptime assert DIST == LAW_TRAPEZOID, "a law without a quantile"
        return _trapezoid_quantile[UPPER](q, s1, s2)


# ================================================================ the half


struct MoreMaps(MapBodies):
    """kappa3 .. wrapcauchy (core/law_maps.mojo `MapBodies`)."""
    comptime FIRST = ST_MAPS_MORE
    comptime END = ST_DISC_MORE

    @staticmethod
    @always_inline
    def ok[DIST: Int](s1: D64, s2: D64, s3: D64) -> Bool:
        return _more_ok[DIST](s1, s2, s3)

    @staticmethod
    @always_inline
    def lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return _more_lower[DIST](s1, s2)

    @staticmethod
    @always_inline
    def upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return _more_upper[DIST](s1, s2, s3)

    @staticmethod
    @always_inline
    def hazard[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
        return _more_hazard[DIST](x, s1, s2)

    @staticmethod
    @always_inline
    def hazard_log_of[DIST: Int](x: D64, e: D64, s1: D64, s2: D64) -> D64:
        return _more_hazard_log_of[DIST](x, e, s1, s2)

    @staticmethod
    @always_inline
    def hazard_inverse[DIST: Int](w: D64, e: D64, s1: D64, s2: D64, s3: D64) -> D64:
        return _more_hazard_inverse[DIST](w, e, s1, s2)

    @staticmethod
    @always_inline
    def inside[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
        return _more_inside[DIST, UPPER](x, s1, s2, s3)

    @staticmethod
    @always_inline
    def inside_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
        return _more_inside_side[DIST](x, s1, s2, s3, upper)

    @staticmethod
    @always_inline
    def log_inside[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
        return _more_log_inside[DIST, UPPER](x, s1, s2, s3)

    @staticmethod
    @always_inline
    def log_inside_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
        return _more_log_inside_side[DIST](x, s1, s2, s3, upper)

    @staticmethod
    @always_inline
    def far_log[DIST: Int, UPPER: Bool](x: D64, own: D64, s1: D64, s2: D64, s3: D64) -> D64:
        return _more_far_log[DIST, UPPER](x, own, s1, s2, s3)

    @staticmethod
    @always_inline
    def rice_log_of[DIST: Int](v: D64, x: D64, s1: D64, side: Bool) -> D64:
        return _rice_log_of(v, x, s1, side)

    @staticmethod
    @always_inline
    def beta_ask[DIST: Int](x: D64, s1: D64, s2: D64, side: Bool, asked: Bool, log: Bool, ask: Int, mut done: Bool) -> D64:
        return _more_beta_ask[DIST](x, s1, side, ask)

    @staticmethod
    @always_inline
    def site_ask[DIST: Int](x: D64, s1: D64, word: D64, side: Bool, asked: Bool, log: Bool, far: Bool, mut done: Bool) -> D64:
        comptime assert DIST == LAW_VONMISES_LINE, "core/law_maps_more.mojo: a law without this site"
        return vm_ask(x, s1, word, side, far)

    @staticmethod
    @always_inline
    def log_shape[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return _more_log_shape[DIST](s1, s2, s3)

    @staticmethod
    @always_inline
    def density[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64:
        return _more_density[DIST](x, s1, s2, s3, shape)

    @staticmethod
    @always_inline
    def quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64) -> D64:
        return _more_quantile[DIST, UPPER](q, s1, s2, s3)

    @staticmethod
    @always_inline
    def by_lower[DIST: Int](q: D64, s1: D64, s2: D64) -> D64:
        return _more_by_lower[DIST](q, s1, s2)

    @staticmethod
    @always_inline
    def by_upper[DIST: Int](q: D64, s1: D64, s2: D64) -> D64:
        return _more_by_upper[DIST](q, s1, s2)
