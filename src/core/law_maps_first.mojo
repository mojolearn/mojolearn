# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FIRST HALF OF THE MAPS, alpha .. jf_skew_t (codes 49 .. 76 of core/law_codes.mojo; out of core/contin_laws.mojo unchanged, lane
w969, 2026-12-27, whose module note THE LAWS ARE MAPS says what each is): the domain, the support, the hazards of burr, burr12,
genexpon, genhalflogistic, genlogistic, halflogistic and invweibull; argus, the odds (betaprime, jf_skew_t), the two-sided laws
(dgamma, dweibull, gennorm), alpha, crystalball, cosine and hypsecant by their sides, exponnorm and the rest; `FirstMaps`, the arms
that core/law_maps.mojo's chains take from here. The stages and kernels of these laws' rows compile this file (units launchlaws and
launchcensoredmaps, stagetests and stagelast), and none of the other groups' rows does.

No state, no allocation, no launch: bodies that inline into the host loop and every kernel."""
from std.sys.info import is_apple_gpu
from core.atan_d64 import datan_pos
from core.contin_d64 import (
    CONT_LOGNORM, _cauchy_low, _finite, _is_narrow, _log1p_square, _log_narrow_mass, _log_normal_mass, _narrow_excess,
    _ndtri_log, _positive, _power_end, _sin_half_square, cont_log_tail, cont_logpdf_at, cont_quantile, cont_tail,
)
from core.d64_math import dcospi, dsinpi, dtanpi
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfma, dfrom_int, dge, dgt,
    dle, dlog, dlt, dmax, dmin, dmul, dneg, dsqrt, dsub,
)
from core.hyperbolic_d64 import _asinh, _sinh
from core.law_codes import (
    LAW_ALPHA, LAW_ANGLIT, LAW_ARCSINE, LAW_ARGUS, LAW_BETAPRIME, LAW_BRADFORD, LAW_BURR, LAW_BURR12, LAW_COSINE, LAW_CRYSTALBALL,
    LAW_DGAMMA, LAW_DWEIBULL, LAW_ERLANG, LAW_EXPONNORM, LAW_FATIGUELIFE, LAW_FOLDCAUCHY, LAW_FOLDNORM, LAW_GENEXPON, LAW_GENGAMMA,
    LAW_GENHALFLOGISTIC, LAW_GENLOGISTIC, LAW_GENNORM, LAW_GIBRAT, LAW_HALFGENNORM, LAW_HALFLOGISTIC, LAW_HYPSECANT, LAW_INVWEIBULL,
    LAW_JF_SKEW_T, ST_MAPS, ST_MAPS_MORE,
)
from core.law_kinds import _is_plain_law, _is_two_sided
from core.law_gamma import _gamma_quantile, _gamma_tail_side, _gamma_value
from core.law_maps import MapBodies, maps_tail
from core.law_words import (
    _EIGHTH, _E_3, _E_8, _E_15, _FOUR, _LN2, _LOG_PI, _LOG_SQRT_2PI, _PI, _PI_LOW, _QUARTER, _QUARTER_PI, _SIX, _SIX_HUNDRED, _SQRT_2PI,
    _STEPS, _TENTH, _THIRTY, _THREE, _THREE_HALVES, _TWO_PI, _arc, _burr_shapes, _log_expm1, _rate,
)
from core.special_d64 import (
    sd_expm1, sd_gammaln, sd_gammaln_pub, sd_log1mexp, sd_log1p, sd_logaddexp, sd_ndtr, sd_ndtr_held, sd_ndtri, sd_softplus,
)
from core.special_dist_d64 import gl16_at
from core.tails_d64 import (
    _d_gamma_log_front, d_beta_ask, d_beta_log_front, d_beta_low_log, d_beta_odds_inv, d_betainc, d_betaincc, d_gamma_inv_of,
    d_gamma_side, d_gammainc, d_gammainccinv, d_log_beta_lower, d_log_gamma_tail, d_log_ndtr, d_mills_series, d_norm_logpdf,
)


# ================================================================ small pieces


@always_inline
def _less_line(y: D64) -> D64:
    """y - (1 - e^-y), y >= 0: its series y^2 / 2 - y^3 / 6 + .. up to a tenth (the term y^12 / 12! is below 1e-18 of it)."""
    if dgt(y, _TENTH):
        return dadd(y, sd_expm1(dneg(y)))
    var term = dmul(D64_HALF, dmul(y, y))
    var total = term
    for k in range(3, 12):  # small-loop(the series' terms of one scalar)
        term = dneg(ddiv(dmul(term, y), dfrom_int(k)))
        total = dadd(total, term)
    return total


@always_inline
def _less_sine(y: D64) -> D64:
    """y - sin y, 0 <= y <= pi: its series y^3 / 6 - y^5 / 120 + .. up to 1 (the term y^21 / 21! is below 1e-18 of it)."""
    if dgt(y, D64_ONE):
        return dsub(y, dsinpi(ddiv(y, _PI)))
    var square = dmul(y, y)
    var term = ddiv(dmul(square, y), _SIX)
    var total = term
    for k in range(2, 11):  # small-loop(the series' terms of one scalar)
        term = dneg(ddiv(dmul(term, square), dfrom_int((2 * k) * (2 * k + 1))))
        total = dadd(total, term)
    return total


# ================================================================ the domain and the support


@always_inline
def _first_ok[DIST: Int](s1: D64, s2: D64, s3: D64) -> Bool:
    """The shape parameters are in their domain (SciPy's `_argcheck`, an infinite one refused; False for NaN)."""
    comptime assert DIST >= LAW_ALPHA and DIST <= LAW_JF_SKEW_T, "core/law_maps_first.mojo: another group's law"
    comptime if _is_plain_law(DIST):
        return True
    elif DIST == LAW_FOLDCAUCHY or DIST == LAW_FOLDNORM:
        return dge(s1, D64_ZERO) and not deq(s1, D64_INF)
    elif DIST == LAW_GENGAMMA:
        return _positive(s1) and _finite(s2) and not deq(s2, D64_ZERO)
    elif DIST == LAW_CRYSTALBALL:
        return _positive(s1) and dgt(s2, D64_ONE) and not deq(s2, D64_INF)
    elif DIST == LAW_GENEXPON:
        return _positive(s1) and _positive(s2) and _positive(s3)
    elif DIST == LAW_BETAPRIME or DIST == LAW_BURR or DIST == LAW_BURR12 or DIST == LAW_JF_SKEW_T:
        return _positive(s1) and _positive(s2)
    else:
        return _positive(s1)


@always_inline
def _first_lower[DIST: Int]() -> D64:
    """The lower end of the standardized support."""
    comptime if (DIST == LAW_CRYSTALBALL or DIST == LAW_DGAMMA or DIST == LAW_DWEIBULL or DIST == LAW_EXPONNORM
                 or DIST == LAW_GENLOGISTIC or DIST == LAW_GENNORM or DIST == LAW_HYPSECANT or DIST == LAW_JF_SKEW_T):
        return D64_NEG_INF
    elif DIST == LAW_ANGLIT:
        return dneg(_QUARTER_PI)
    elif DIST == LAW_COSINE:
        return dneg(_PI)
    else:
        return D64_ZERO


@always_inline
def _first_upper[DIST: Int](s1: D64) -> D64:
    """The upper end of the standardized support."""
    comptime if DIST == LAW_ARCSINE or DIST == LAW_ARGUS or DIST == LAW_BRADFORD:
        return D64_ONE
    elif DIST == LAW_ANGLIT:
        return _QUARTER_PI
    elif DIST == LAW_COSINE:
        return _PI
    elif DIST == LAW_GENHALFLOGISTIC:
        return ddiv(D64_ONE, s1)
    else:
        return D64_INF


# ================================================================ the hazards


@always_inline
def _half_logistic_hazard(x: D64) -> D64:
    """log((1 + e^x) / 2), x >= 0."""
    if dgt(x, D64_ONE):
        return dadd(dsub(x, _LN2), sd_log1p(dexp(dneg(x))))
    return sd_log1p(dmul(D64_HALF, sd_expm1(x)))


@always_inline
def _half_logistic_inverse(e: D64) -> D64:
    """x with log((1 + e^x) / 2) = e: log(2 e^e - 1) = e + log(2 - e^-e)."""
    return dadd(e, sd_log1p(dneg(sd_expm1(dneg(e)))))


@always_inline
def _bent_log(x: D64, c: D64) -> D64:
    """-log(1 - c x) / c."""
    return dneg(ddiv(sd_log1p(dneg(dmul(c, x))), c))


@always_inline
def _first_hazard[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """E(x) inside the support (core/contin_laws.mojo's module note)."""
    comptime if DIST == LAW_BURR12:
        return dmul(s2, sd_softplus(dmul(s1, dlog(x))))
    elif DIST == LAW_HALFLOGISTIC:
        return _half_logistic_hazard(x)
    elif DIST == LAW_GENHALFLOGISTIC:
        return _half_logistic_hazard(_bent_log(x, s1))
    elif DIST == LAW_GENEXPON:
        return dadd(dmul(s1, x), dmul(ddiv(s2, s3), _less_line(dmul(s3, x))))
    elif DIST == LAW_BURR:
        var cd = _burr_shapes[DIST](s1, s2)
        return dmul(cd[1], sd_softplus(dneg(dmul(cd[0], dlog(x)))))
    elif DIST == LAW_GENLOGISTIC:
        return dmul(s1, sd_softplus(dneg(x)))
    else:
        comptime assert DIST == LAW_INVWEIBULL, "a law without a hazard"
        return _rate(dneg(s1), x)


@always_inline
def _first_hazard_log_of[DIST: Int](x: D64, e: D64, s1: D64, s2: D64) -> D64:
    """log E(x) where E = e is below 1e-300 (core/contin_d64.mojo `_hazard_log_of`, lane w831): each hazard's leading term."""
    comptime if DIST == LAW_BURR12:
        return dadd(dlog(s2), dmul(s1, dlog(x)))
    elif DIST == LAW_BURR:
        var cd = _burr_shapes[DIST](s1, s2)
        return dsub(dlog(cd[1]), dmul(cd[0], dlog(x)))
    elif DIST == LAW_GENLOGISTIC:
        return dsub(dlog(s1), x)
    elif DIST == LAW_INVWEIBULL:
        return dneg(dmul(s1, dlog(x)))
    else:
        return dlog(e)


@always_inline
def _genexpon_inverse(e: D64, a: D64, b: D64, c: D64) -> D64:
    """x with a x + (b / c) (c x - 1 + e^(-c x)) = e: the left side is convex and rises, so Newton's steps from e / a, which
    is past the root, fall to it."""
    var x = ddiv(e, a)
    for _ in range(_STEPS):  # small-loop(the Newton steps of one scalar)
        var over = dsub(_first_hazard[LAW_GENEXPON](x, a, b, c), e)
        var step = ddiv(over, dsub(a, dmul(b, sd_expm1(dneg(dmul(c, x))))))
        x = dsub(x, step)
        if dle(step, dmul(_E_15, x)):
            break
    return x


@always_inline
def _first_hazard_inverse[DIST: Int](w: D64, e: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """x with E(x) = e, w = log e given beside it."""
    comptime if DIST == LAW_BURR12:
        return dexp(ddiv(_log_expm1(ddiv(e, s2)), s1))
    elif DIST == LAW_HALFLOGISTIC:
        return _half_logistic_inverse(e)
    elif DIST == LAW_GENHALFLOGISTIC:
        return dneg(ddiv(sd_expm1(dneg(dmul(s1, _half_logistic_inverse(e)))), s1))
    elif DIST == LAW_GENEXPON:
        return _genexpon_inverse(e, s1, s2, s3)
    elif DIST == LAW_BURR:
        var cd = _burr_shapes[DIST](s1, s2)
        return dexp(dneg(ddiv(_log_expm1(ddiv(e, cd[1])), cd[0])))
    elif DIST == LAW_GENLOGISTIC:
        return dneg(_log_expm1(ddiv(e, s1)))
    else:
        comptime assert DIST == LAW_INVWEIBULL, "a law without a hazard"
        return dexp(dneg(ddiv(w, s1)))


# ================================================================ argus

#: 3/4: above it T (1 - x^2) is T (1 - x) (1 + x), whose 1 - x is exact; at or below it T - T x^2, there the closer of the two
#: (audit w980a: T - T x^2 is rounded to T's last place, which beside x = 1 was 3e-11 of the lower tail at chi = 1000)
comptime _ARGUS_NEAR = UInt64(0x3FE8000000000000)


@always_inline
def _argus_rule(top: D64, width: D64) -> D64:
    """argus' mass over a short interval [T - width, T] (`_argus_tail_arm`): the gamma law's density by 16 Gauss-Legendre nodes."""
    var half = dmul(D64_HALF, width)
    var middle = dsub(top, half)
    var total = D64_ZERO
    for k in range(8):  # small-loop(the rule's pairs of nodes)
        var gx = D64_ZERO
        var gw = D64_ZERO
        gl16_at(k, gx, gw)
        var off = dmul(half, gx)
        var one = dadd(middle, off)
        var two = dsub(middle, off)
        var pair = dadd(dmul(dsqrt(one), dexp(dneg(one))), dmul(dsqrt(two), dexp(dneg(two))))
        total = dadd(total, dmul(gw, pair))
    return ddiv(dmul(dmul(D64_TWO, half), total), dsqrt(_PI))  # 1 / Gamma(3/2) = 2 / sqrt(pi)


@always_inline
def _argus_shape_of(whole: D64, chi: D64) -> D64:
    """argus' `law_log_shape` from `whole` = P(3/2, chi^2 / 2): 3 log chi - log(2 pi) / 2 - log Psi, Psi = whole / 2."""
    var psi = dmul(D64_HALF, whole)
    return dsub(dsub(dmul(_THREE, dlog(chi)), _LOG_SQRT_2PI), dlog(psi))


@always_inline
def _argus_side(x: D64, chi: D64, upper: Bool) -> D64:
    """argus' lower or `upper` tail inside the support, as an Apple kernel calls it (`_argus_tail_form`: the side and the case
    run-time words)."""
    return _argus_tail_form[True](x, chi, upper)


@always_inline
def _argus_tail_form[ONE_SITE: Bool](x: D64, chi: D64, upper: Bool) -> D64:
    """argus' tail inside the support, `_argus_tail_arm`, called as an Apple kernel calls it (ONE_SITE: once, the case's words read
    at run time) or as every other column does (once a case with the words written out). With T = chi^2 / 2 and
    Y = T (1 - x^2) the lower tail is P(Y < Y' < T) of the gamma law 3/2 over P(3/2, T): where the interval is over 1 long
    the difference of the upper tails (`far`; Y by `_ARGUS_NEAR`'s rule); else from x^2 = 0.6 on the difference of the lower
    ones (`mid`); else the density by 16 Gauss-Legendre nodes (its one singular point, 0, is at least two thirds of the
    interval's length below it there). The same words both ways: checks/native_tests/one_site_forms.mojo."""
    var top = dmul(D64_HALF, dmul(chi, chi))
    var share = dmul(x, x)
    var width = dmul(top, share)
    var far = not upper and dgt(width, D64_ONE)  # Q(T - width) - Q(T)
    var mid = not upper and not far and dgt(dmul(dfrom_int(5), share), _THREE)  # P(T) - P(T (1 - x) (1 + x))
    comptime if ONE_SITE:
        return _argus_tail_arm(x, top, width, upper, far, mid)
    else:
        if upper:
            return _argus_tail_arm(x, top, width, True, False, False)
        if far:
            return _argus_tail_arm(x, top, width, False, True, False)
        if mid:
            return _argus_tail_arm(x, top, width, False, False, True)
        return _argus_tail_arm(x, top, width, False, False, False)


@always_inline
def _argus_tail_arm(x: D64, top: D64, width: D64, upper: Bool, far: Bool, mid: Bool) -> D64:
    """argus' tail, ONE BODY (lane w961; `_own`'s row and `_argus_mass` were the other columns' statements beside this one for an
    Apple kernel, and are deleted). The incomplete gamma function at 3/2 stands at one site (those statements named it up to
    six times; its censored kernel held it eight times, some 144,000 to 184,000 instructions each), and its turns are the
    reads: P(3/2, T), the law's whole mass, first; then the tail's own one or two. FEWER READS ON EVERY COLUMN, the same
    bits: the `mid` case read P(3/2, T) a second time, which is the first turn's word. `upper`, `far` and `mid` are
    compile-time words everywhere but in an Apple kernel: each call folds to its case, the turns' count with it."""
    var whole = D64_ZERO
    var one = D64_ZERO
    var two = D64_ZERO
    var turns = 3 if far else (2 if upper or mid else 1)
    for turn in range(turns):  # small-loop(the whole mass, then the tail's own reads)
        var at = top
        var high = False
        if turn == 1:
            at = dsub(top, width) if far and not dgt(x, _ARGUS_NEAR) else dmul(top, dmul(dsub(D64_ONE, x), dadd(D64_ONE, x)))
            high = far
        elif turn == 2:
            high = True
        var g = d_gamma_side(_THREE_HALVES, at, high)
        if turn == 0:
            whole = g
        elif turn == 1:
            one = g
        else:
            two = g
    if upper:
        return ddiv(one, whole)
    if far:
        return ddiv(dsub(one, two), whole)
    if mid:
        return ddiv(dsub(whole, one), whole)
    return ddiv(_argus_rule(top, width), whole)


@always_inline
def _argus_quantile_form[ONE_SITE: Bool](q: D64, s1: D64, s2: D64, s3: D64, asked_upper: Bool) -> D64:
    """argus' quantile, `_argus_quantile_arm`, called as an Apple kernel calls it (ONE_SITE: once, `small` a run-time word) or as
    every other column does (once a case with the word written out). On the smaller of the two tails, p, 1 - q exact above
    1/2 (lane w867: x at the upper tail 1 - 1e-9 is 1 less a number next to 1 under a square root, and kept five digits).
    The same words both ways: checks/native_tests/one_site_forms.mojo."""
    var other = dgt(q, D64_HALF)
    var p = dsub(D64_ONE, q) if other else q
    var upper = other != asked_upper
    var top = dmul(D64_HALF, dmul(s1, s1))
    var small = not upper and dlt(p, _TENTH)
    comptime if ONE_SITE:
        return _argus_quantile_arm(p, s1, s2, s3, top, upper, small)
    else:
        if small:
            return _argus_quantile_arm(p, s1, s2, s3, top, False, True)  # (a small LOWER tail)
        return _argus_quantile_arm(p, s1, s2, s3, top, upper, False)


@always_inline
def _argus_quantile_arm(p: D64, s1: D64, s2: D64, s3: D64, top: D64, upper: Bool, small: Bool) -> D64:
    """x whose lower (or `upper`) tail is p <= 1/2, ONE BODY (lane w961; `law_quantile`'s argus row was the other columns'
    statements beside this one for an Apple kernel, and is deleted). The incomplete gamma function at 3/2 stands at one site
    and its inverse at one site (the row named the first seven times and the second twice: its two kernels were 2.37 million
    instructions). The site's turns: P(3/2, T), the law's whole mass; Q(3/2, T) where a small lower tail reads it; then,
    for a small lower tail (`small`), the read of each of Newton's three steps on the mass itself.
    FEWER READS ON EVERY COLUMN, the same bits: each Newton step read P(3/2, T) or Q(3/2, T) again, and the law's
    `law_log_shape` read P(3/2, T) once more; they are the first two turns' words. Q(3/2, T) is read only where it is used
    (T > 1: the sum `summed`, and every step over an interval above 1 long). `small` is a compile-time word everywhere but
    in an Apple kernel."""
    var summed = small and dgt(top, D64_ONE)  # the gamma law's own upper tail at y, a sum of two positive parts (lane w817)
    var whole = D64_ZERO
    var beyond = D64_ZERO
    var x = D64_ZERO
    var shape = D64_ZERO
    var turns = 5 if small else 2
    for turn in range(turns):  # small-loop(the whole mass, the tail beyond T, Newton's three steps)
        var at = top
        var high = False
        var reads = True
        var width = D64_ZERO
        if turn == 1:
            high = True
            reads = summed
        elif turn >= 2:  # (the mass over [T (1 - x^2), T] at x: `_argus_tail_arm`'s three cases)
            var share = dmul(x, x)
            width = dmul(top, share)
            high = dgt(width, D64_ONE)
            reads = high or dgt(dmul(dfrom_int(5), share), _THREE)
            if reads:  # (`_argus_tail_arm`'s words)
                at = dsub(top, width) if high and not dgt(x, _ARGUS_NEAR) else dmul(top, dmul(dsub(D64_ONE, x), dadd(D64_ONE, x)))
        var g = D64_ZERO
        if reads:
            g = d_gamma_side(_THREE_HALVES, at, high)
        if turn == 0:
            whole = g
        elif turn == 1:
            beyond = g
            var y = d_gamma_inv_of(
                _THREE_HALVES, dadd(dmul(p, whole), beyond) if summed else dmul(p if upper else dsub(D64_ONE, p), whole), summed,
            )
            x = dsqrt(dmax(D64_ZERO, dsub(D64_ONE, ddiv(y, top))))
            if small:
                # a small lower tail: x from its head p P = 2 top^(3/2) e^-top x^2 / sqrt(pi) where the square lost its digits,
                # then Newton steps on the mass itself
                if dlt(x, _E_3):
                    var head = ddiv(dmul(dmul(p, whole), dsqrt(_PI)), dmul(D64_TWO, dmul(top, dsqrt(top))))
                    x = dsqrt(dmul(head, dexp(top)))
                shape = _argus_shape_of(whole, s1)
        else:
            var mass = (dsub(g, beyond) if high else dsub(whole, g)) if reads else _argus_rule(top, width)
            var over = dsub(ddiv(mass, whole), p)
            x = dsub(x, dmul(over, dexp(dneg(_first_density[LAW_ARGUS](x, s1, s2, s3, shape)))))
    return x


# ================================================================ the maps of the beta law's odds


@always_inline
def _odds_of[DIST: Int](x: D64, s1: D64, s2: D64, mut u: D64, mut v: D64, mut level: D64, mut below: Bool) -> Bool:
    """The beta law's u and v = 1 - u of betaprime (odds x) and jf_skew_t (odds e^(2 asinh(x / sqrt(a + b)))): u = r / (1 + r). Or
    True where the odds near an end of the float64 range and the leading power of the tail there is the whole of it (lane w831:
    a small shape still has mass there): `level` is that power's logarithm, of the lower tail for `below`, else of the upper."""
    var r = x
    comptime if DIST == LAW_JF_SKEW_T:
        var l = dmul(D64_TWO, _asinh(ddiv(x, dsqrt(dadd(s1, s2)))))
        if dgt(dabs(l), _SIX_HUNDRED):
            below = dlt(l, D64_ZERO)
            level = d_beta_low_log(s1 if below else s2, s2 if below else s1, l if below else dneg(l))
            return True
        r = dexp(l)
    v = ddiv(D64_ONE, dadd(D64_ONE, r))
    u = ddiv(r, dadd(D64_ONE, r))
    return False


@always_inline
def _odds_end(level: D64, own: Bool, log: Bool) -> D64:
    """A tail, or for `log` its logarithm, from the leading power's logarithm `level` of itself (`own`) or of the other tail."""
    if own:
        return level if log else dexp(level)
    return sd_log1mexp(dneg(level)) if log else dneg(sd_expm1(level))


@always_inline
def _odds_tail[DIST: Int, UPPER: Bool, LOG: Bool](x: D64, s1: D64, s2: D64) -> D64:
    """A tail, or for LOG its logarithm, of betaprime and jf_skew_t: I_u(a, b) at `_odds_of`'s u."""
    var u = D64_ZERO
    var v = D64_ZERO
    var level = D64_ZERO
    var below = False
    if _odds_of[DIST](x, s1, s2, u, v, level, below):
        return _odds_end(level, below != UPPER, LOG)
    comptime if LOG:
        return d_log_beta_lower(s2, s1, v, u) if UPPER else d_log_beta_lower(s1, s2, u, v)
    else:
        return d_betaincc(s1, s2, u, v) if UPPER else d_betainc(s1, s2, u, v)


@always_inline
def _first_beta_ask[DIST: Int](x: D64, s1: D64, s2: D64, side: Bool, asked: Bool, log: Bool, ask: Int, mut done: Bool) -> D64:
    """`law_beta_ask` of betaprime and jf_skew_t, inside the support."""
    comptime assert DIST == LAW_BETAPRIME or DIST == LAW_JF_SKEW_T, "core/law_maps_first.mojo: a law without the incomplete beta"
    var u = D64_ZERO
    var v = D64_ZERO
    var level = D64_ZERO
    var below = False
    if _odds_of[DIST](x, s1, s2, u, v, level, below):
        done = log
        return _odds_end(level, below != (asked if log else side), log)
    var turned = log and asked
    return d_beta_ask(s2 if turned else s1, s1 if turned else s2, v if turned else u, u if turned else v,
                      side != turned, ask)


# ================================================================ the two-sided laws


@always_inline
def _two_sided_side[DIST: Int](x: D64, s1: D64, upper: Bool) -> D64:
    """The lower or `upper` tail of a two-sided law: half of P(|X| > |x|) beyond x, else half of 1 + P(|X| <= |x|)
    (`_two_sided_arm`)."""
    comptime if is_apple_gpu():
        return _two_sided_form[DIST, True](x, s1, upper)
    else:
        return _two_sided_form[DIST, False](x, s1, upper)


@always_inline
def _two_sided_form[DIST: Int, ONE_SITE: Bool](x: D64, s1: D64, upper: Bool) -> D64:
    """`_two_sided_side`'s body, `_two_sided_arm`, called as an Apple kernel calls it (ONE_SITE: once, the half a run-time word) or
    as every other column does (once a half with the word written out); the same words
    (checks/native_tests/one_site_forms.mojo)."""
    var r = dabs(x)
    var beyond = dgt(x, D64_ZERO) == upper or deq(x, D64_ZERO)
    comptime if ONE_SITE:
        return _two_sided_arm[DIST](r, s1, beyond)
    else:
        if beyond:
            return _two_sided_arm[DIST](r, s1, True)
        return _two_sided_arm[DIST](r, s1, False)


@always_inline
def _two_sided_arm[DIST: Int](r: D64, s1: D64, beyond: Bool) -> D64:
    """Half of P(|X| > r), r >= 0 (`beyond`), or half of 1 + P(|X| <= r), r > 0: ONE BODY (lane w961; `_side_tail` and
    `_side_rest` were the other columns' statements beside this one for an Apple kernel, and are deleted). The gamma law's P
    and Q, or the power, stand at one site with the half a word (core/contin_d64.mojo's module note, ONE SITE): a
    compile-time one everywhere but in an Apple kernel."""
    if beyond and deq(r, D64_ZERO):
        return dmul(D64_HALF, D64_ONE)  # (P(|X| > 0) is 1)
    var g: D64
    comptime if DIST == LAW_DGAMMA:
        g = d_gamma_side(s1, r, beyond)
    elif DIST == LAW_DWEIBULL:
        var e = dneg(_rate(s1, r))
        g = dexp(e) if beyond else dneg(sd_expm1(e))
    else:
        g = _gamma_tail_side[LAW_HALFGENNORM](r, s1, D64_ZERO, beyond)
    return dmul(D64_HALF, g) if beyond else dmul(D64_HALF, dadd(D64_ONE, g))


@always_inline
def _side_quantile[DIST: Int](p: D64, s1: D64) -> D64:
    """r with P(|X| > r) = 2 p, 0 < p <= 1/2."""
    var both = dmul(D64_TWO, p)
    comptime if DIST == LAW_DGAMMA:
        return d_gammainccinv(s1, both)
    elif DIST == LAW_DWEIBULL:
        var e = dneg(dlog(both))
        return _rate(ddiv(D64_ONE, s1), e) if dgt(e, D64_ZERO) else D64_ZERO
    else:
        return D64_ZERO if dge(both, D64_ONE) else _gamma_quantile[LAW_HALFGENNORM, True](both, s1, D64_ZERO)


# ================================================================ laws with tails of their own


@always_inline
def _alpha_upper(y: D64, a: D64) -> D64:
    """alpha's P(X > 1 / y): the normal mass of [a - y, a] over Phi(a). Where that interval is narrow the mass is formed from its
    width y itself, y phi(a - y / 2) (1 + ..): a - y holds y to 1e-16 of a only, 3e-11 of the tail at 1e-6, and the tail then
    stood still over some words of x (lane w1154; until then the width itself was read below 1e-8 alone)."""
    var half = dmul(D64_HALF, y)
    var middle = dsub(a, half)
    if _is_narrow(middle, half):
        return dmul(dmul(y, dadd(D64_ONE, _narrow_excess(middle, half))), dexp(dsub(d_norm_logpdf(middle), d_log_ndtr(a))))
    return dexp(dsub(_log_normal_mass(dsub(a, y), a), d_log_ndtr(a)))


@always_inline
def _alpha_isf(p: D64, a: D64) -> D64:
    """x with P(X > x) = p <= 1/2: y = 1 / x from the normal quantile, or from the density at a where that is below 1e-8, then
    three Newton steps on the mass, whose relative error each squares."""
    var log_phi = d_log_ndtr(a)
    var y = dsub(a, _ndtri_log(dadd(sd_log1p(dneg(p)), log_phi)))
    if dlt(y, _E_8):
        y = dmul(p, dexp(dsub(log_phi, d_norm_logpdf(a))))
    for _ in range(3):  # small-loop(Newton steps of one scalar)
        y = dsub(y, dmul(dsub(_alpha_upper(y, a), p), dexp(dsub(log_phi, d_norm_logpdf(dsub(a, y))))))
    return ddiv(D64_ONE, y)


@always_inline
def _crystal_tail_mass(beta: D64, m: D64) -> D64:
    """The integral of crystalball's unnormalized density below -beta: (m / beta) e^(-beta^2 / 2) / (m - 1)."""
    return ddiv(dmul(ddiv(m, beta), dexp(dneg(dmul(D64_HALF, dmul(beta, beta))))), dsub(m, D64_ONE))


@always_inline
def _crystal_whole(beta: D64, m: D64) -> D64:
    """crystalball's normalizer: the tail's integral and sqrt(2 pi) Phi(beta)."""
    # (beta > 0, so Phi(beta) is above 1/2 and has no far tail: the plain one, wherever this law and its moments read it)
    return dadd(_crystal_tail_mass(beta, m), dmul(_SQRT_2PI, sd_ndtr(beta)))


@always_inline
def _crystal_tail[UPPER: Bool](x: D64, beta: D64, m: D64) -> D64:
    var whole = _crystal_whole(beta, m)
    if dle(x, dneg(beta)):
        var u = ddiv(dmul(beta, dsub(dneg(beta), x)), m)
        var fall = dneg(dmul(dsub(m, D64_ONE), sd_log1p(u)))
        var tail = _crystal_tail_mass(beta, m)
        comptime if UPPER:
            # the normal part, and what of the power's lies above x: 1 less the lower tail had lost the digits of a law that is
            # nearly all below (lane w867)
            return ddiv(dadd(dmul(_SQRT_2PI, sd_ndtr(beta)), dmul(tail, dneg(sd_expm1(fall)))), whole)
        else:
            return dmul(ddiv(tail, whole), dexp(fall))
    comptime if UPPER:  # (x is the datum: a far tail with its last places, lane w1002)
        return ddiv(dmul(_SQRT_2PI, sd_ndtr_held(dneg(x))), whole)
    else:
        if dgt(x, D64_ZERO):
            return dsub(D64_ONE, ddiv(dmul(_SQRT_2PI, sd_ndtr(dneg(x))), whole))  # (plain: 1 is taken less it)
        var mass = dexp(_log_normal_mass(dneg(beta), x))
        return ddiv(dadd(_crystal_tail_mass(beta, m), dmul(_SQRT_2PI, mass)), whole)


@always_inline
def _crystal_ppf(q: D64, beta: D64, m: D64) -> D64:
    """x with lower tail q <= 1/2."""
    var whole = _crystal_whole(beta, m)
    var tail = _crystal_tail_mass(beta, m)
    var target = dmul(q, whole)
    if dle(target, tail):
        var u = sd_expm1(ddiv(dlog(ddiv(tail, target)), dsub(m, D64_ONE)))
        return dneg(dadd(beta, ddiv(dmul(m, u), beta)))
    # (beta is the caller's, and at a large one this is all of a quantile beside -beta: with its last places)
    return sd_ndtri(dadd(sd_ndtr_held(dneg(beta)), ddiv(dsub(target, tail), _SQRT_2PI)))


@always_inline
def _crystal_isf(p: D64, beta: D64, m: D64) -> D64:
    """x with upper tail p <= 1/2: in the normal part, or, where the power's part holds more than 1 - p, from the share of that part
    above x (lane w867: from 1 - p it lost p's digits)."""
    var whole = _crystal_whole(beta, m)
    var z = ddiv(dmul(p, whole), _SQRT_2PI)
    var core = sd_ndtr(beta)
    if dlt(z, core):
        return dneg(sd_ndtri(z))
    var above = ddiv(dsub(dmul(p, whole), dmul(_SQRT_2PI, core)), _crystal_tail_mass(beta, m))
    var u = sd_expm1(dneg(ddiv(sd_log1p(dneg(above)), dsub(m, D64_ONE))))
    return dneg(dadd(beta, ddiv(dmul(m, u), beta)))


@always_inline
def _exponnorm_part(x: D64, h: D64) -> D64:
    """log(e^(h^2 / 2 - h x) Phi(x - h)), h = 1 / K: far below h by Mills' series, whose squares cancel by hand."""
    var t = dsub(x, h)
    if dlt(t, dneg(_THIRTY)):
        var w = dneg(t)
        return dadd(d_norm_logpdf(x), dsub(dlog(d_mills_series(w)), dlog(w)))
    return dadd(dmul(h, dsub(dmul(D64_HALF, h), x)), d_log_ndtr(t))


def _exponnorm_log_lower(x: D64, h: D64) -> D64:
    """log P(X <= x) of exponnorm, h = 1 / K. Phi(x) - e^(h^2 / 2 - h x) Phi(x - h) loses a factor K (1 + |x|) where that
    is large (above 4 here), so there it is formed of positive parts. Past x = h / 2, where the exponent is below 0:
    (Phi(x) - Phi(x - h)) + (1 - e^(..)) Phi(x - h). Up to it: P(X <= x) = int_0^inf phi(x - s) (1 - e^(-h s)) ds (by parts
    from the convolution) = phi(x) int e^(x s - s^2 / 2) (1 - e^(-h s)) s du at s = e^u: with |Im u| < pi / 4 the integrand
    is analytic and bounded, so the trapezoid rule of step 1 / 8 errs by e^(-2 pi 8 pi / 4) < 1e-17 of it; it falls as s^2
    to the left (e^-38 at 19 below the integrand's place 1 / (1 + |x|)) and doubly exponentially to the right."""
    return _exponnorm_log_lower_inlined(x, h)


@always_inline
def _exponnorm_log_lower_inlined(x: D64, h: D64) -> D64:
    """`_exponnorm_log_lower`'s body, for a loop's turns in an Apple kernel (`law_site_ask`; core/contin_d64.mojo's module note, ONE
    SITE)."""
    var span = dadd(D64_ONE, dabs(x))
    if dle(span, dmul(_FOUR, h)):
        var part = _exponnorm_part(x, h)
        if dlt(x, D64_ZERO):
            var head = d_log_ndtr(x)
            return dadd(head, sd_log1mexp(dsub(head, part)))
        return dlog(dmax(D64_ZERO, dsub(sd_ndtr(x), dexp(part))))  # (plain: x >= 0 here, no far tail)
    if dgt(x, dmul(D64_HALF, h)):
        var below = dsub(x, h)  # (rounded, so its plain tail below)
        var rest = dneg(sd_expm1(dmul(h, dsub(dmul(D64_HALF, h), x))))
        return dlog(dadd(dexp(_log_normal_mass(below, x)), dmul(rest, sd_ndtr(below))))
    var total = D64_ZERO
    for j in range(-152, 33):  # small-loop(the rule's fixed nodes)
        var s = ddiv(dexp(dmul(_EIGHTH, dfrom_int(j))), span)
        var fall = dexp(dmul(s, dsub(x, dmul(D64_HALF, s))))
        total = dadd(total, dmul(dmul(fall, dneg(sd_expm1(dneg(dmul(h, s))))), s))
    return dadd(d_norm_logpdf(x), dlog(dmul(_EIGHTH, total)))


@always_inline
def _first_site_ask[DIST: Int](x: D64, s1: D64, side: Bool, asked: Bool, log: Bool, far: Bool, mut done: Bool) -> D64:
    """`law_site_ask` of exponnorm, inside the support."""
    comptime assert DIST == LAW_EXPONNORM, "core/law_maps_first.mojo: a law without this site"
    var h = ddiv(D64_ONE, s1)
    if side:
        var part = _exponnorm_part(x, h)
        if far:
            return sd_logaddexp(d_log_ndtr(dneg(x)), part)
        return dadd(sd_ndtr_held(dneg(x)), dexp(part))  # (the statement of the other columns' tail)
    var r = _exponnorm_log_lower_inlined(x, h)
    if log and not asked:
        if dgt(r, dneg(_LN2)):
            return D64_ONE
        done = True
        return dadd(r, D64_ZERO)
    return dexp(r)


# ================================================================ the tails


@always_inline
def _first_inside[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The lower or UPPER tail inside the support of a row of this file that has no hazard and is no map of the gamma law."""
    comptime if DIST == LAW_GIBRAT:
        return cont_tail[CONT_LOGNORM, UPPER](x, D64_ONE, s2, s3)
    elif _is_two_sided(DIST):
        return _two_sided_side[DIST](x, s1, UPPER)
    elif DIST == LAW_ALPHA:
        var y = ddiv(D64_ONE, x)
        if deq(y, D64_INF):
            return D64_ONE if UPPER else D64_ZERO
        comptime if UPPER:
            return _alpha_upper(y, s1)
        else:
            # a - 1 / x with the rounding of the quotient given back, whose last place a steep tail multiplies by a - 1 / x and by 1 / x
            # (lane w867: 3e-12 of it at a = 1000)
            var at = dsub(dsub(s1, y), ddiv(dfma(dneg(y), x, D64_ONE), x))
            return dexp(dsub(d_log_ndtr(at), d_log_ndtr(s1)))
    elif DIST == LAW_ANGLIT:
        var t = ddiv(x, _PI)
        var s = dsinpi(dsub(_QUARTER, t) if UPPER else dadd(_QUARTER, t))
        return dmul(s, s)
    elif DIST == LAW_ARCSINE:
        var y = dsub(D64_ONE, x)
        return ddiv(dmul(D64_TWO, _arc(dsqrt(y if UPPER else x), dsqrt(x if UPPER else y))), _PI)
    elif DIST == LAW_ARGUS and is_apple_gpu():
        return _argus_tail_form[True](x, s1, UPPER)
    elif DIST == LAW_ARGUS:
        return _argus_tail_form[False](x, s1, UPPER)  # (the one body, `_argus_tail_arm`, its case a compile-time word)
    elif DIST == LAW_BETAPRIME or DIST == LAW_JF_SKEW_T:
        return _odds_tail[DIST, UPPER, False](x, s1, s2)
    elif DIST == LAW_BRADFORD:
        var whole = sd_log1p(s1)
        comptime if UPPER:
            return ddiv(sd_log1p(ddiv(dmul(s1, dsub(D64_ONE, x)), dadd(D64_ONE, dmul(s1, x)))), whole)
        else:
            return ddiv(sd_log1p(dmul(s1, x)), whole)
    elif DIST == LAW_COSINE:
        var t = dneg(x) if UPPER else x
        if dgt(t, D64_ZERO):
            return dsub(D64_ONE, ddiv(_less_sine(dadd(dsub(_PI, t), _PI_LOW)), _TWO_PI))
        return ddiv(_less_sine(dadd(dadd(_PI, t), _PI_LOW)), _TWO_PI)
    elif DIST == LAW_CRYSTALBALL:
        return _crystal_tail[UPPER](x, s1, s2)
    elif DIST == LAW_EXPONNORM:
        comptime if UPPER:
            # (x is the datum, and at a small shape this is nearly all of a far tail: with its last places, audit w1002a)
            return dadd(sd_ndtr_held(dneg(x)), dexp(_exponnorm_part(x, ddiv(D64_ONE, s1))))
        else:
            return dexp(_exponnorm_log_lower(x, ddiv(D64_ONE, s1)))
    elif DIST == LAW_FATIGUELIFE:
        var z = ddiv(dmul(D64_TWO, _sinh(dmul(D64_HALF, dlog(x)))), s1)
        return sd_ndtr(dneg(z) if UPPER else z)  # (plain: z is a rounded quotient, and its rounding moves the tail as much)
    elif DIST == LAW_FOLDCAUCHY:
        # the angles of x - c and x + c add to the angle of 2 x beside 1 + c^2 - x^2
        var down = dadd(D64_ONE, dmul(dsub(s1, x), dadd(s1, x)))
        var up = dadd(_cauchy_low(dsub(s1, x)), _cauchy_low(dneg(dadd(x, s1))))
        comptime if UPPER:
            return up
        else:
            if dgt(down, D64_ZERO):
                return ddiv(datan_pos(ddiv(dmul(D64_TWO, x), down)), _PI)
            return dsub(D64_ONE, up)
    elif DIST == LAW_FOLDNORM:
        comptime if UPPER:  # (plain tails: their arguments are rounded sums)
            return dadd(sd_ndtr(dsub(s1, x)), sd_ndtr(dneg(dadd(x, s1))))
        else:
            # near 0 by the middle and half the width themselves: x + c and x - c round x away (an x of 1e-10 to 6e-7)
            if _is_narrow(s1, x):
                return dexp(_log_narrow_mass(s1, x))
            return dexp(_log_normal_mass(dneg(dadd(x, s1)), dsub(x, s1)))
    else:
        comptime assert DIST == LAW_HYPSECANT, "a law without a tail"
        var a = datan_pos(dexp(dneg(dabs(x))))
        var far = ddiv(dmul(D64_TWO, a), _PI)
        return far if dgt(x, D64_ZERO) == UPPER else dsub(D64_ONE, far)


@always_inline
def _first_inside_side[DIST: Int](x: D64, s1: D64, upper: Bool) -> D64:
    """`_first_inside` of a law of `_one_site` in an Apple kernel, the side a word."""
    comptime if _is_two_sided(DIST):
        return _two_sided_side[DIST](x, s1, upper)
    else:
        comptime assert DIST == LAW_ARGUS, "a law without a one-site tail"
        return _argus_side(x, s1, upper)


@always_inline
def _first_log_inside[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """`maps_log_tail`'s rows of this file (`_log_by_row`)."""
    comptime if DIST == LAW_BETAPRIME or DIST == LAW_JF_SKEW_T:
        return _odds_tail[DIST, UPPER, True](x, s1, s2)
    elif DIST == LAW_GIBRAT:
        return cont_log_tail[CONT_LOGNORM, UPPER](x, D64_ONE, s2, s3)
    elif DIST == LAW_FATIGUELIFE:
        var z = ddiv(dmul(D64_TWO, _sinh(dmul(D64_HALF, dlog(x)))), s1)
        return d_log_ndtr(dneg(z) if UPPER else z)
    else:
        comptime assert DIST == LAW_EXPONNORM and not UPPER, "a law without a logarithm of its own"
        var r = _exponnorm_log_lower(x, ddiv(D64_ONE, s1))
        if dgt(r, dneg(_LN2)):
            r = sd_log1p(dneg(maps_tail[FirstMaps, DIST, True](x, s1, s2, s3)))
        return r


def _first_far_log[DIST: Int, UPPER: Bool](x: D64, own: D64, s1: D64, s2: D64) -> D64:
    """The logarithm of a tail `own` that has left the float64 range (below 1e-300: lane w831), from the law's own logarithm there."""
    comptime if DIST == LAW_FOLDNORM and UPPER:
        return sd_logaddexp(d_log_ndtr(dsub(s1, x)), d_log_ndtr(dneg(dadd(x, s1))))
    elif DIST == LAW_EXPONNORM and UPPER:
        return sd_logaddexp(d_log_ndtr(dneg(x)), _exponnorm_part(x, ddiv(D64_ONE, s1)))
    elif DIST == LAW_HYPSECANT:
        return dsub(dsub(_LN2, _LOG_PI), dabs(x))
    elif DIST == LAW_CRYSTALBALL:
        var whole = dlog(_crystal_whole(s1, s2))
        comptime if UPPER:
            return dsub(dadd(d_log_ndtr(dneg(x)), _LOG_SQRT_2PI), whole)
        else:
            var u = ddiv(dmul(s1, dsub(dneg(s1), x)), s2)
            var m1 = dsub(s2, D64_ONE)
            var mass = dsub(dlog(ddiv(ddiv(s2, s1), m1)), dmul(D64_HALF, dmul(s1, s1)))
            return dsub(dsub(mass, whole), dmul(m1, sd_log1p(u)))
    elif DIST == LAW_DGAMMA:
        return dsub(d_log_gamma_tail[True](s1, dabs(x)), _LN2)
    elif DIST == LAW_GENNORM:
        return dsub(d_log_gamma_tail[True](ddiv(D64_ONE, s1), _rate(s1, dabs(x))), _LN2)
    else:
        return dlog(own)


# ================================================================ the density


@always_inline
def _first_log_shape[DIST: Int](s1: D64, s2: D64) -> D64:
    """What the shape parameters alone put into the log density (`cont_log_shape`), 0 for a law that has no such word."""
    comptime if DIST == LAW_ALPHA:
        return dneg(d_log_ndtr(s1))
    elif DIST == LAW_ARGUS:
        # 3 log chi - log(2 pi) / 2 - log Psi, Psi = P(3/2, chi^2 / 2) / 2
        return _argus_shape_of(d_gammainc(_THREE_HALVES, dmul(D64_HALF, dmul(s1, s1))), s1)
    elif DIST == LAW_BRADFORD:
        return dsub(dlog(s1), dlog(sd_log1p(s1)))
    elif DIST == LAW_BURR or DIST == LAW_BURR12:
        return dadd(dlog(s1), dlog(s2))
    elif DIST == LAW_CRYSTALBALL:
        return dneg(dlog(_crystal_whole(s1, s2)))
    elif DIST == LAW_DWEIBULL:
        return dsub(dlog(s1), _LN2)
    elif DIST == LAW_EXPONNORM:
        return dneg(dlog(s1))
    elif DIST == LAW_FATIGUELIFE:
        return dneg(dadd(dlog(s1), _LN2))
    elif DIST == LAW_GENGAMMA:
        return dlog(dabs(s2))
    elif DIST == LAW_GENNORM:
        # (`sd_gammaln_pub`: 0 at 1 and 2 as SciPy's, so the Laplace law's density at 0 is 1/2 to rounding)
        return dsub(dsub(dlog(s1), _LN2), sd_gammaln_pub(ddiv(D64_ONE, s1)))
    elif DIST == LAW_HALFGENNORM:
        return dsub(dlog(s1), sd_gammaln_pub(ddiv(D64_ONE, s1)))
    elif DIST == LAW_GENLOGISTIC or DIST == LAW_INVWEIBULL:
        return dlog(s1)
    else:
        return D64_ZERO


def _first_density[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64:
    """The log density at a finite x of the closed support."""
    comptime if DIST == LAW_ALPHA:
        var y = ddiv(D64_ONE, x)
        if deq(y, D64_INF) or not dgt(x, D64_ZERO):
            return D64_NEG_INF
        return dadd(dsub(d_norm_logpdf(dsub(s1, y)), dmul(D64_TWO, dlog(x))), shape)
    elif DIST == LAW_ANGLIT:
        # cos 2 x = 2 sin(pi / 4 + x) sin(pi / 4 - x)
        var t = ddiv(x, _PI)
        return dlog(dmul(D64_TWO, dmul(dsinpi(dadd(_QUARTER, t)), dsinpi(dsub(_QUARTER, t)))))
    elif DIST == LAW_ARCSINE:
        if deq(x, D64_ZERO) or deq(x, D64_ONE):
            return D64_INF
        return dneg(dadd(_LOG_PI, dmul(D64_HALF, dadd(dlog(x), sd_log1p(dneg(x))))))
    elif DIST == LAW_ARGUS:
        if deq(x, D64_ZERO) or deq(x, D64_ONE):
            return D64_NEG_INF
        var rest = dmul(dsub(D64_ONE, x), dadd(D64_ONE, x))
        var quad = dmul(D64_HALF, dmul(dmul(s1, s1), rest))
        return dsub(dadd(dadd(shape, dlog(x)), dmul(D64_HALF, dlog(rest))), quad)
    elif DIST == LAW_BETAPRIME or DIST == LAW_JF_SKEW_T:
        # u^a v^b / B(a, b) with u / v = r, times the slope of log r
        var r = x
        var back = x
        comptime if DIST == LAW_JF_SKEW_T:
            var n = dsqrt(dadd(s1, s2))
            var t = _asinh(ddiv(x, n))
            r = dexp(dmul(D64_TWO, t))
            # d log r / dx = 2 / sqrt(a + b + x^2) = 4 / (n (e^t + e^-t))
            var e = dexp(dabs(t))
            back = dmul(dmul(_QUARTER, n), dadd(e, ddiv(D64_ONE, e)))
            var l = dmul(D64_TWO, t)
            if dgt(dabs(l), _SIX_HUNDRED):  # u^a / B(a, b), or v^b / B(a, b)
                var below = dlt(l, D64_ZERO)
                var own = s1 if below else s2
                var end = dadd(d_beta_low_log(own, s2 if below else s1, l if below else dneg(l)), dlog(own))
                return dsub(end, dlog(back))
        else:
            if deq(x, D64_ZERO):
                return _power_end(dsub(s1, D64_ONE), dlog(s2))
        var v = ddiv(D64_ONE, dadd(D64_ONE, r))
        var u = dmul(r, v)
        if not dgt(u, D64_ZERO) or not dgt(v, D64_ZERO):
            return D64_NEG_INF
        return dsub(d_beta_log_front(s1, s2, u, v), dlog(back))
    elif DIST == LAW_BRADFORD:
        return dsub(shape, sd_log1p(dmul(s1, x)))
    elif DIST == LAW_BURR:
        var cd = _burr_shapes[DIST](s1, s2)
        if deq(x, D64_ZERO):
            return _power_end(dsub(dmul(cd[0], cd[1]), D64_ONE), shape)
        var lx = dlog(x)
        var w = dneg(dmul(cd[0], lx))
        return dsub(dsub(dadd(shape, w), lx), dmul(dadd(cd[1], D64_ONE), sd_softplus(w)))
    elif DIST == LAW_BURR12:
        if deq(x, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), shape)
        var lx = dlog(x)
        return dsub(dadd(shape, dmul(dsub(s1, D64_ONE), lx)), dmul(dadd(s2, D64_ONE), sd_softplus(dmul(s1, lx))))
    elif DIST == LAW_COSINE:
        # (1 + cos x) / (2 pi) = sin^2((pi - |x|) / 2) / pi, the distance to the end to its own digits
        return dsub(dlog(_sin_half_square(dadd(dsub(_PI, dabs(x)), _PI_LOW))), _LOG_PI)
    elif DIST == LAW_CRYSTALBALL:
        if dgt(x, dneg(s1)):
            return dsub(shape, dmul(D64_HALF, dmul(x, x)))
        var u = ddiv(dmul(s1, dsub(dneg(s1), x)), s2)
        return dsub(dsub(shape, dmul(D64_HALF, dmul(s1, s1))), dmul(s2, sd_log1p(u)))
    elif DIST == LAW_DGAMMA:
        var r = dabs(x)
        if deq(r, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), dneg(_LN2))
        return dsub(dsub(_d_gamma_log_front(s1, r), dlog(r)), _LN2)
    elif DIST == LAW_DWEIBULL:
        var r = dabs(x)
        if deq(r, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), shape)
        var lx = dlog(r)
        return dsub(dadd(shape, dmul(dsub(s1, D64_ONE), lx)), dexp(dmul(s1, lx)))
    elif DIST == LAW_GENNORM:
        var r = dabs(x)
        return shape if deq(r, D64_ZERO) else dsub(shape, _rate(s1, r))
    elif DIST == LAW_HALFGENNORM:
        return shape if deq(x, D64_ZERO) else dsub(shape, _rate(s1, x))
    elif DIST == LAW_ERLANG or DIST == LAW_GENGAMMA:
        # front(a, y) times the slope of log y: 1 or |c|, over x
        var y = D64_ZERO if deq(x, D64_ZERO) else _gamma_value[DIST](x, s1, s2)
        comptime if DIST == LAW_ERLANG:
            if deq(x, D64_ZERO):
                return _power_end(dsub(s1, D64_ONE), D64_ZERO)
            return dsub(_d_gamma_log_front(s1, y), dlog(x))
        else:
            if deq(x, D64_ZERO):
                if dlt(s2, D64_ZERO):
                    return D64_NEG_INF
                return _power_end(dsub(dmul(s1, s2), D64_ONE), dsub(shape, sd_gammaln(s1)))
            if deq(y, D64_INF):
                return D64_NEG_INF
            # a c log x - y - log Gamma(a), the front's own form where y is 0 or a is large
            if deq(y, D64_ZERO):
                return dsub(dadd(shape, dmul(dsub(dmul(s1, s2), D64_ONE), dlog(x))), sd_gammaln(s1))
            return dsub(dadd(shape, _d_gamma_log_front(s1, y)), dlog(x))
    elif DIST == LAW_EXPONNORM:
        return dadd(shape, _exponnorm_part(x, ddiv(D64_ONE, s1)))
    elif DIST == LAW_FATIGUELIFE:
        if deq(x, D64_ZERO):
            return D64_NEG_INF
        var lx = dlog(x)
        var z = ddiv(dmul(D64_TWO, _sinh(dmul(D64_HALF, lx))), s1)
        return dsub(dadd(dadd(shape, d_norm_logpdf(z)), sd_log1p(x)), dmul(_THREE_HALVES, lx))
    elif DIST == LAW_FOLDCAUCHY:
        return dsub(sd_logaddexp(dneg(_log1p_square(dsub(x, s1))), dneg(_log1p_square(dadd(x, s1)))), _LOG_PI)
    elif DIST == LAW_FOLDNORM:
        return dadd(d_norm_logpdf(dsub(x, s1)), sd_log1p(dexp(dneg(dmul(D64_TWO, dmul(s1, x))))))
    elif DIST == LAW_GENEXPON:
        var slope = dsub(s1, dmul(s2, sd_expm1(dneg(dmul(s3, x)))))
        return dsub(dlog(slope), _first_hazard[DIST](x, s1, s2, s3))
    elif DIST == LAW_HALFLOGISTIC:
        return dsub(dsub(_LN2, x), dmul(D64_TWO, sd_log1p(dexp(dneg(x)))))
    elif DIST == LAW_GENHALFLOGISTIC:
        if not dlt(dmul(s1, x), D64_ONE):
            return _power_end(dsub(ddiv(D64_ONE, s1), D64_ONE), _LN2)
        var w = _bent_log(x, s1)
        return dsub(dsub(_LN2, dmul(w, dsub(D64_ONE, s1))), dmul(D64_TWO, sd_log1p(dexp(dneg(w)))))
    elif DIST == LAW_GENLOGISTIC:
        var head = dmul(s1, x) if dlt(x, D64_ZERO) else dneg(x)
        return dsub(dadd(shape, head), dmul(dadd(s1, D64_ONE), sd_softplus(dneg(dabs(x)))))
    elif DIST == LAW_GIBRAT:
        return cont_logpdf_at[CONT_LOGNORM](x, D64_ONE, s2, s3, D64_ZERO)
    elif DIST == LAW_HYPSECANT:
        var ax = dabs(x)
        return dsub(dsub(dsub(_LN2, _LOG_PI), ax), sd_log1p(dexp(dneg(dmul(D64_TWO, ax)))))
    else:
        comptime assert DIST == LAW_INVWEIBULL, "a law without a density"
        if deq(x, D64_ZERO):
            return D64_NEG_INF
        var lx = dlog(x)
        return dsub(dsub(shape, dmul(dadd(s1, D64_ONE), lx)), dexp(dneg(dmul(s1, lx))))


# ================================================================ the quantiles


def _cosine_ppf(p: D64) -> D64:
    """x with lower tail p <= 1/2: y = pi + x with y - sin y = 2 pi p, whose left side is convex on [0, pi] and below y^3 / 6:
    the first Newton step from (12 pi p)^(1/3) passes the root, the later ones fall to it."""
    if deq(p, D64_HALF):
        return D64_ZERO
    var goal = dmul(_TWO_PI, p)
    var y = dexp(ddiv(dlog(dmul(_SIX, goal)), _THREE))
    for k in range(_STEPS):  # small-loop(the Newton steps of one scalar)
        var half = dsinpi(ddiv(dmin(y, _PI), _TWO_PI))
        var step = ddiv(dsub(_less_sine(dmin(y, _PI)), goal), dmul(D64_TWO, dmul(half, half)))
        y = dmin(_PI, dsub(y, step))
        if k > 0 and dle(step, dmul(_E_15, y)):
            break
    return dsub(dsub(y, _PI), _PI_LOW)


@always_inline
def _arc_of(q: D64) -> D64:
    """asin(sqrt q), 0 < q < 1."""
    return _arc(dsqrt(q), dsqrt(dsub(D64_ONE, q)))


@always_inline
def _first_by_lower[DIST: Int](q: D64, s1: D64, s2: D64) -> D64:
    """The quantile at a lower tail q <= 1/2 of a law of its own."""
    comptime if DIST == LAW_ALPHA:
        return ddiv(D64_ONE, dsub(s1, _ndtri_log(dadd(dlog(q), d_log_ndtr(s1)))))
    elif DIST == LAW_CRYSTALBALL:
        return _crystal_ppf(q, s1, s2)
    elif DIST == LAW_COSINE:
        return _cosine_ppf(q)
    else:
        comptime assert DIST == LAW_HYPSECANT, "a law without a quantile"
        # log tan(pi q / 2) = -asinh(cot(pi q)), from the distance to the centre (exact here) where that is the smaller (lane w867:
        # the median was 1.1e-16, tan(pi / 4) rounded)
        if dgt(q, _QUARTER):
            return dsub(D64_ZERO, _asinh(dtanpi(dsub(D64_HALF, q))))
        return dlog(dtanpi(dmul(D64_HALF, q)))


@always_inline
def _first_by_upper[DIST: Int](q: D64, s1: D64, s2: D64) -> D64:
    """The quantile at an upper tail q <= 1/2 of a law of its own."""
    comptime if DIST == LAW_ALPHA:
        return _alpha_isf(q, s1)
    elif DIST == LAW_CRYSTALBALL:
        return _crystal_isf(q, s1, s2)
    else:  # (cosine and hypsecant are even)
        return dneg(_first_by_lower[DIST](q, s1, s2))


@always_inline
def _first_quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """`maps_quantile`'s rows of this file."""
    comptime if _is_two_sided(DIST):
        var low = dle(q, D64_HALF)
        var r = _side_quantile[DIST](q if low else dsub(D64_ONE, q), s1)
        return r if low == UPPER else dneg(r)
    elif DIST == LAW_GIBRAT:
        return cont_quantile[CONT_LOGNORM, UPPER](q, D64_ONE, s2, s3)
    elif DIST == LAW_ANGLIT:
        var x = dsub(_arc_of(q), _QUARTER_PI)
        return dneg(x) if UPPER else x
    elif DIST == LAW_ARCSINE:
        var t = dmul(D64_HALF, q)
        var s = dcospi(t) if UPPER else dsinpi(t)
        return dmul(s, s)
    elif DIST == LAW_ARGUS and is_apple_gpu():
        return _argus_quantile_form[True](q, s1, s2, s3, UPPER)
    elif DIST == LAW_ARGUS:
        return _argus_quantile_form[False](q, s1, s2, s3, UPPER)  # (the one body, `_argus_quantile_arm`)
    elif DIST == LAW_BETAPRIME or DIST == LAW_JF_SKEW_T:
        # the log odds of the beta law: log x, or 2 asinh(x / sqrt(a + b)), whose e^l may leave the float64 range at a small shape
        var rest = dsub(D64_ONE, q)
        var l = d_beta_odds_inv(s1, s2, rest if UPPER else q, q if UPPER else rest)
        comptime if DIST == LAW_JF_SKEW_T:
            return dmul(dsqrt(dadd(s1, s2)), _sinh(dmul(D64_HALF, l)))
        else:
            return dexp(l)
    elif DIST == LAW_BRADFORD:
        var whole = sd_log1p(s1)
        comptime if UPPER:
            # from the end it is near: 1 less the distance to the upper one cancelled where that is most of 1 (lane w867)
            if dgt(q, D64_HALF) or dgt(dmul(q, whole), D64_ONE):
                return ddiv(sd_expm1(dmul(dsub(D64_ONE, q), whole)), s1)
            return dadd(D64_ONE, ddiv(dmul(dadd(D64_ONE, s1), sd_expm1(dneg(dmul(q, whole)))), s1))
        else:
            return ddiv(sd_expm1(dmul(q, whole)), s1)
    elif DIST == LAW_FATIGUELIFE:
        var z = sd_ndtri(q)
        return dexp(dmul(D64_TWO, _asinh(dmul(dmul(D64_HALF, s1), dneg(z) if UPPER else z))))
    else:
        comptime assert DIST == LAW_FOLDCAUCHY, "a law without a quantile"
        # tan(pi F) = 2 x / (1 + c^2 - x^2)
        var square = dadd(D64_ONE, dmul(s1, s1))
        if deq(q, D64_HALF):
            return dsqrt(square)
        var small = dlt(q, D64_HALF)
        var t = dtanpi(q if small else dsub(D64_ONE, q))
        var root = dadd(D64_ONE, dsqrt(dadd(D64_ONE, dmul(dmul(t, t), square))))
        return ddiv(root, t) if small == UPPER else ddiv(dmul(t, square), root)


# ================================================================ the half


struct FirstMaps(MapBodies):
    """alpha .. jf_skew_t (core/law_maps.mojo `MapBodies`)."""
    comptime FIRST = ST_MAPS
    comptime END = ST_MAPS_MORE

    @staticmethod
    @always_inline
    def ok[DIST: Int](s1: D64, s2: D64, s3: D64) -> Bool:
        return _first_ok[DIST](s1, s2, s3)

    @staticmethod
    @always_inline
    def lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return _first_lower[DIST]()

    @staticmethod
    @always_inline
    def upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return _first_upper[DIST](s1)

    @staticmethod
    @always_inline
    def hazard[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
        return _first_hazard[DIST](x, s1, s2, s3)

    @staticmethod
    @always_inline
    def hazard_log_of[DIST: Int](x: D64, e: D64, s1: D64, s2: D64) -> D64:
        return _first_hazard_log_of[DIST](x, e, s1, s2)

    @staticmethod
    @always_inline
    def hazard_inverse[DIST: Int](w: D64, e: D64, s1: D64, s2: D64, s3: D64) -> D64:
        return _first_hazard_inverse[DIST](w, e, s1, s2, s3)

    @staticmethod
    @always_inline
    def inside[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
        return _first_inside[DIST, UPPER](x, s1, s2, s3)

    @staticmethod
    @always_inline
    def inside_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
        return _first_inside_side[DIST](x, s1, upper)

    @staticmethod
    @always_inline
    def log_inside[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
        return _first_log_inside[DIST, UPPER](x, s1, s2, s3)

    @staticmethod
    @always_inline
    def log_inside_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
        comptime assert DIST < LAW_ALPHA, "core/law_maps_first.mojo: no cut hazard and no von Mises law here"
        return D64_NAN

    @staticmethod
    @always_inline
    def far_log[DIST: Int, UPPER: Bool](x: D64, own: D64, s1: D64, s2: D64, s3: D64) -> D64:
        return _first_far_log[DIST, UPPER](x, own, s1, s2)

    @staticmethod
    @always_inline
    def rice_log_of[DIST: Int](v: D64, x: D64, s1: D64, side: Bool) -> D64:
        comptime assert DIST < LAW_ALPHA, "core/law_maps_first.mojo: rice is the other half's"
        return D64_NAN

    @staticmethod
    @always_inline
    def beta_ask[DIST: Int](x: D64, s1: D64, s2: D64, side: Bool, asked: Bool, log: Bool, ask: Int, mut done: Bool) -> D64:
        return _first_beta_ask[DIST](x, s1, s2, side, asked, log, ask, done)

    @staticmethod
    @always_inline
    def site_ask[DIST: Int](x: D64, s1: D64, word: D64, side: Bool, asked: Bool, log: Bool, far: Bool, mut done: Bool) -> D64:
        return _first_site_ask[DIST](x, s1, side, asked, log, far, done)

    @staticmethod
    @always_inline
    def log_shape[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return _first_log_shape[DIST](s1, s2)

    @staticmethod
    @always_inline
    def density[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64:
        return _first_density[DIST](x, s1, s2, s3, shape)

    @staticmethod
    @always_inline
    def quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64) -> D64:
        return _first_quantile[DIST, UPPER](q, s1, s2, s3)

    @staticmethod
    @always_inline
    def by_lower[DIST: Int](q: D64, s1: D64, s2: D64) -> D64:
        return _first_by_lower[DIST](q, s1, s2)

    @staticmethod
    @always_inline
    def by_upper[DIST: Int](q: D64, s1: D64, s2: D64) -> D64:
        return _first_by_upper[DIST](q, s1, s2)
