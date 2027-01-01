# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAST LAWS (codes 105 .. 129 of core/law_codes.mojo; out of core/contin_laws.mojo unchanged, lane w969, 2026-12-27): irwinhall ..
levy_stable, whose tails are an integral or a finite sum, over core/contin_laws_integral.mojo's bodies: the domain, the support, both
tails and their logarithms, the density, the quantile solved from the tail, and studentized_range by a team of workers; and
`LastLaws`, the table of them that a row reads (core/law_table.mojo). The further laws on whole numbers are core/discrete_d64.mojo's,
by its own rows; poisson_binom and the two noncentral hypergeometric laws have no row.

No state, no allocation, no launch: bodies that inline into the host loop and every kernel."""
from std.sys.info import is_apple_gpu
from core.contin_d64 import _finite, _positive, _power_end
from core.hyperbolic_d64 import _sinh
from core.contin_laws_integral import (
    LT_STUDENT_CDF, LT_STUDENT_PDF, LT_STUDENT_SF, LineTeam, LoneWorker, gauss_log_lower, gauss_log_two_one, gauss_mirror, gig_log_shape, gig_log_upper,
    gig_logpdf, irwin_low, irwin_pdf, ksone_pdf, ksone_tail, kstwo_far_log, kstwo_logpdf, kstwo_tail, landau_logpdf, landau_tail,
    mix_log_norm, mix_log_shape, mix_log_upper, mix_logpdf, pareto_lognorm_log_density, pareto_lognorm_log_tail,
    pareto_lognorm_logpdf, range_log, stable_logpdf, stable_tail, stable_zeta,
)
from core.contin_laws_integral import kstwo_ask, stable_ask, stable_far_log_tail  # lane w866, w1002
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfloor, dge, dgt, disnan,
    dle, dlog, dlt, dmin, dmul, dneg, dsub,
)
from core.discrete_d64 import DISC_COUNT, DISC_FIRST, disc_eval, disc_eval_inlined, disc_lower, disc_ok, disc_upper
from core.law_codes import (
    COUNT_FIRST, COUNT_ROWS, LAW_DPARETO_LOGNORM, LAW_GAUSSHYPER, LAW_GENHYPERBOLIC, LAW_GENINVGAUSS, LAW_INTEGRAL_FIRST, LAW_IRWINHALL, LAW_KSONE, LAW_KSTWO,
    LAW_LANDAU, LAW_LEVY_STABLE, LAW_NORMINVGAUSS, LAW_STUDENTIZED_RANGE, ST_DISC_MORE, ST_DIST_COUNT, ST_LAWS_LAST, ST_MORE,
)
from core.law_kinds import _PLACE_EXP, _PLACE_SINH, _by_log, _place_of, _tail_is_a_logarithm, disc_row, law_is_stable, law_row
from core.law_table import LawTable, law_log_beside, law_log_is_high, law_tail_is_lost
from core.law_words import _E_300, _E_8, _E_9, _GAUSS_NEAR, _LN2, _STEPS
from core.special_d64 import sd_expit, sd_log1mexp, sd_log1p
from core.tails_d64 import D_BETA_FAR, D_BETA_FRONT, D_BETA_VALUE


# ================================================================ the domain and the support


@always_inline
def _is_count(n: D64) -> Bool:
    """A whole number from 1 on, finite."""
    return dge(n, D64_ONE) and not deq(n, D64_INF) and deq(dfloor(n), n)


@always_inline
def last_ok[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> Bool:
    """The shape parameters are in their domain (SciPy's `_argcheck`, an infinite one refused; False for NaN)."""
    comptime assert DIST >= LAW_INTEGRAL_FIRST, "core/law_last.mojo: another group's law"
    comptime if DIST == LAW_LANDAU:
        return True
    elif DIST == LAW_IRWINHALL or DIST == LAW_KSONE or DIST == LAW_KSTWO:
        return _is_count(s1)
    elif DIST == LAW_NORMINVGAUSS:
        return _positive(s1) and dlt(dabs(s2), s1)
    elif DIST == LAW_GENINVGAUSS:
        return _finite(s1) and _positive(s2)
    elif DIST == LAW_GENHYPERBOLIC:
        return _finite(s1) and _positive(s2) and (dlt(dabs(s3), s2) or (deq(dabs(s3), s2) and dlt(s1, D64_ZERO)))
    elif DIST == LAW_GAUSSHYPER:
        return _positive(s1) and _positive(s2) and _finite(s3) and dgt(s4, dneg(D64_ONE)) and not deq(s4, D64_INF)
    elif DIST == LAW_DPARETO_LOGNORM:
        return _finite(s1) and _positive(s2) and _positive(s3) and _positive(s4)
    elif DIST == LAW_STUDENTIZED_RANGE:
        return dgt(s1, D64_ONE) and not deq(s1, D64_INF) and dgt(s2, D64_ZERO)
    else:
        comptime assert DIST == LAW_LEVY_STABLE, "a law without a domain"
        return dgt(s1, D64_ZERO) and dle(s1, D64_TWO) and dle(dabs(s2), D64_ONE)


@always_inline
def last_lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The lower end of the standardized support."""
    comptime if DIST == LAW_LANDAU or DIST == LAW_NORMINVGAUSS or DIST == LAW_GENHYPERBOLIC:
        return D64_NEG_INF
    elif DIST == LAW_KSTWO:
        return ddiv(D64_HALF, s1)
    elif DIST == LAW_LEVY_STABLE:
        if dlt(s1, D64_ONE) and deq(s2, D64_ONE):
            return D64_ZERO if deq(s3, D64_ZERO) else stable_zeta(s1, s2)
        return D64_NEG_INF
    else:
        return D64_ZERO


@always_inline
def last_upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The upper end of the standardized support."""
    comptime if DIST == LAW_KSONE or DIST == LAW_KSTWO or DIST == LAW_GAUSSHYPER:
        return D64_ONE
    elif DIST == LAW_IRWINHALL:
        return s1
    elif DIST == LAW_LEVY_STABLE:
        if dlt(s1, D64_ONE) and deq(s2, dneg(D64_ONE)):
            return D64_ZERO if deq(s3, D64_ZERO) else stable_zeta(s1, s2)
        return D64_INF
    else:
        return D64_INF


# ================================================================ the tails


@always_inline
def _gauss_beside_zero(x: D64, a: D64) -> Bool:
    """gausshyper's upper tail is one less the lower one. (Lane w866) beside 0 the mirror's 1 - x has rounded x away: below a / 1024
    that costs 1e-13 of the lower tail and from 1e-16 down all of it (a small a piles the law there: the upper tail at 1e-300 was
    1 for 0.57); one less the lower tail holds 1e-16 of it. One compare per value."""
    return dlt(x, dmul(a, _GAUSS_NEAR))


def _integral_log_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """The logarithm of a tail inside the support (core/contin_laws_integral.mojo): each lower tail that is a mirror's upper one is
    taken there."""
    return _integral_log_side[DIST](x, s1, s2, s3, s4, UPPER)


@always_inline
def _integral_log_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
    """`_integral_log_tail` with the side a word (core/contin_d64.mojo's module note, ONE SITE): a compile-time one but in an Apple
    kernel."""
    comptime if DIST == LAW_NORMINVGAUSS:
        # genhyperbolic at p = -1/2
        return mix_log_upper(x if upper else dneg(x), dneg(D64_HALF), s1, s2 if upper else dneg(s2))
    elif DIST == LAW_GENHYPERBOLIC:
        return mix_log_upper(x if upper else dneg(x), s1, s2, s3 if upper else dneg(s3))
    elif DIST == LAW_GENINVGAUSS:
        return gig_log_upper(x if upper else ddiv(D64_ONE, x), s1 if upper else dneg(s1), s2)
    elif DIST == LAW_GAUSSHYPER:
        comptime if is_apple_gpu():
            # (audit w953c: the integral up to the point and the whole one, of the law or of its mirror, are turns at one site)
            var near = upper and _gauss_beside_zero(x, s1)
            var turned = upper and not near
            var two = gauss_log_two_one(dsub(D64_ONE, x) if turned else x, s2 if turned else s1, s1 if turned else s2, s3,
                                        gauss_mirror(s4) if turned else s4)
            return sd_log1mexp(dsub(two[1], two[0])) if near else dsub(two[0], two[1])
        else:
            if upper:
                if _gauss_beside_zero(x, s1):
                    var whole = gauss_log_lower(D64_ONE, s1, s2, s3, s4)
                    return sd_log1mexp(dsub(whole, gauss_log_lower(x, s1, s2, s3, s4)))
                var z = gauss_mirror(s4)
                return dsub(gauss_log_lower(dsub(D64_ONE, x), s2, s1, s3, z), gauss_log_lower(D64_ONE, s2, s1, s3, z))
            else:
                return dsub(gauss_log_lower(x, s1, s2, s3, s4), gauss_log_lower(D64_ONE, s1, s2, s3, s4))
    elif DIST == LAW_DPARETO_LOGNORM:
        return pareto_lognorm_log_tail(dlog(x), s1, s2, s3, s4, upper)
    else:
        comptime assert DIST == LAW_STUDENTIZED_RANGE, "a law without a tail"
        var alone = LoneWorker()
        if upper:
            return range_log[LT_STUDENT_SF](x, s1, s2, alone)
        return range_log[LT_STUDENT_CDF](x, s1, s2, alone)


def _integral_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """A tail inside the support of a row from LAW_INTEGRAL_FIRST on."""
    return _integral_side[DIST](x, s1, s2, s3, s4, UPPER)


@always_inline
def _integral_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
    """`_integral_tail` with the side a word, as `_integral_log_side`."""
    comptime if _tail_is_a_logarithm(DIST):
        return dmin(D64_ONE, dexp(_integral_log_side[DIST](x, s1, s2, s3, s4, upper)))
    elif DIST == LAW_IRWINHALL:
        return irwin_low(dsub(s1, x) if upper else x, s1)
    elif DIST == LAW_KSONE:
        return ksone_tail(x, s1, upper)
    elif DIST == LAW_KSTWO:
        return kstwo_tail(x, s1, upper)
    elif DIST == LAW_LANDAU:
        return landau_tail(x, upper)
    else:
        return stable_tail(x, s1, s2, s3, upper)


@always_inline
def last_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
    """`last_tail` with the side a word: every law but in an Apple kernel is the call of that side (a compile-time side folds to
    it)."""
    comptime if is_apple_gpu():
        if not dgt(x, last_lower[DIST](s1, s2, s3)):
            return D64_ONE if upper else D64_ZERO
        if not dlt(x, last_upper[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_ONE
        return _integral_side[DIST](x, s1, s2, s3, s4, upper)
    else:
        return last_tail[DIST, True](x, s1, s2, s3, s4) if upper else last_tail[DIST, False](x, s1, s2, s3, s4)


@always_inline
def last_tail_or_log[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool, log: Bool) -> D64:
    """Of a law of `law_tail_is_log`, in an Apple kernel, at one site: `last_tail_side` at any x, or for `log` the logarithm of that
    tail inside the support as its integral gives it (`law_log_is_high` says when the other tail has the digits)."""
    if not log:
        if not dgt(x, last_lower[DIST](s1, s2, s3)):
            return D64_ONE if upper else D64_ZERO
        if not dlt(x, last_upper[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_ONE
    var v = _integral_log_side[DIST](x, s1, s2, s3, s4, upper)
    return v if log else dmin(D64_ONE, dexp(v))


@always_inline
def last_tail_far[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool, far: Bool) -> D64:
    """Of kstwo (`law_far_is_tail`), in an Apple kernel, at one site: `last_tail_side` at any x, or for `far` the logarithm of that tail
    where `law_tail_is_lost` says that it has left the float64 range (`_last_far_log`)."""
    comptime assert DIST == LAW_KSTWO, "a law whose far logarithm is its own"
    if not far:
        if not dgt(x, last_lower[DIST](s1, s2, s3)):
            return D64_ONE if upper else D64_ZERO
        if not dlt(x, last_upper[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_ONE
    return kstwo_ask(x, s1, upper, far)


@always_inline
def last_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool, ask: Int) -> D64:
    """Of levy_stable and landau (`law_is_stable`), in an Apple kernel, at one site (lane w1002; core/contin_laws_integral.mojo `stable_ask`):
      D_BETA_VALUE  `last_tail_side` at any x;
      D_BETA_FAR    the logarithm of that tail below 1e-300, inside the support (`_last_far_log`);
      D_BETA_FRONT  `last_logpdf_at` at any x.
    Only the infinite ends are asked for here: past a finite end `stable_ask` answers 0, 1 and -inf by itself, and the end's own
    word is a tangent, some 25,000 instructions each time it is named."""
    comptime assert law_is_stable(DIST), "core/law_last.mojo: a law without this site"
    if ask == D_BETA_FRONT:
        if disnan(x):
            return D64_NAN
        if deq(dabs(x), D64_INF):
            return D64_NEG_INF
    elif ask == D_BETA_VALUE:
        if not dgt(x, D64_NEG_INF):
            return D64_ONE if upper else D64_ZERO
        if deq(x, D64_INF):
            return D64_ZERO if upper else D64_ONE
    comptime if DIST == LAW_LANDAU:
        return stable_ask(x, D64_ONE, D64_ONE, D64_ZERO, upper, ask)
    else:
        return stable_ask(x, s1, s2, s3, upper, ask)


@always_inline
def _last_log_inside_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
    """`last_log_tail` inside the support, in an Apple kernel: the tail asked for, and where it is above 1/2 the other one, are two
    turns at one site (of the stable laws the far logarithm is a further one)."""
    var side = upper
    var other = False
    var v = D64_ZERO
    comptime if law_is_stable(DIST):
        var ask = D_BETA_VALUE
        for _ in range(3):  # small-loop(two tails of one value, or the first one and its far logarithm)
            v = last_ask[DIST](x, s1, s2, s3, side, ask)
            if other or ask == D_BETA_FAR:
                break
            if dgt(v, D64_HALF):
                other = True
                side = not upper
                continue
            if dgt(v, _E_300):
                break
            ask = D_BETA_FAR
        if ask == D_BETA_FAR:
            return v
        return sd_log1p(dneg(v)) if other else dlog(v)
    elif _tail_is_a_logarithm(DIST):
        for _ in range(2):  # small-loop(two tails of one value)
            v = _integral_log_side[DIST](x, s1, s2, s3, s4, side)
            if other or not law_log_is_high(v):
                break
            other = True
            side = not upper
        return law_log_beside(v) if other else v
    else:
        for _ in range(2):  # small-loop(two tails of one value)
            v = _integral_side[DIST](x, s1, s2, s3, s4, side)
            if other or not dgt(v, D64_HALF):
                break
            other = True
            side = not upper
        return last_log_of_tail[DIST](v, other, x, s1, s2, s3, side)


@always_inline
def last_log_of_tail[DIST: Int](v: D64, other: Bool, x: D64, s1: D64, s2: D64, s3: D64, side: Bool) -> D64:
    """The logarithm asked for, of a law of `law_log_is_of_tail` inside its support, from the tail v of `side` that was read last:
    that tail's own, or for `other` log1p of less it."""
    if other:
        return sd_log1p(dneg(v))
    if dgt(v, _E_300):
        return dlog(v)
    return _last_far_log[DIST, True](x, v, s1, s2, s3) if side else _last_far_log[DIST, False](x, v, s1, s2, s3)


@always_inline
def last_log_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
    """`last_log_tail` with the side a word, as `last_tail_side`."""
    comptime if is_apple_gpu():
        if not dgt(x, last_lower[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_NEG_INF
        if not dlt(x, last_upper[DIST](s1, s2, s3)):
            return D64_NEG_INF if upper else D64_ZERO
        return dadd(_last_log_inside_side[DIST](x, s1, s2, s3, s4, upper), D64_ZERO)  # (-0 as +0)
    else:
        return last_log_tail[DIST, True](x, s1, s2, s3, s4) if upper else last_log_tail[DIST, False](x, s1, s2, s3, s4)


def last_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """P(X <= x), or P(X > x) for UPPER, at any x, each formed on its own side."""
    if not dgt(x, last_lower[DIST](s1, s2, s3)):
        return D64_ONE if UPPER else D64_ZERO
    if not dlt(x, last_upper[DIST](s1, s2, s3)):
        return D64_ZERO if UPPER else D64_ONE
    return _integral_tail[DIST, UPPER](x, s1, s2, s3, s4)


def last_log_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """log P(X <= x) or log P(X > x): the integral's own logarithm where it has one, else the logarithm of the tail up to one half
    and log1p of the other tail above."""
    if not dgt(x, last_lower[DIST](s1, s2, s3)):
        return D64_ZERO if UPPER else D64_NEG_INF
    if not dlt(x, last_upper[DIST](s1, s2, s3)):
        return D64_NEG_INF if UPPER else D64_ZERO
    var r: D64
    comptime if is_apple_gpu():
        r = _last_log_inside_side[DIST](x, s1, s2, s3, s4, UPPER)
    elif _tail_is_a_logarithm(DIST):
        r = _integral_log_tail[DIST, UPPER](x, s1, s2, s3, s4)
        if dgt(r, dneg(_LN2)):
            r = sd_log1p(dneg(last_tail[DIST, not UPPER](x, s1, s2, s3, s4)))
    else:
        var own = last_tail[DIST, UPPER](x, s1, s2, s3, D64_ZERO)
        if dgt(own, D64_HALF):
            r = sd_log1p(dneg(last_tail[DIST, not UPPER](x, s1, s2, s3, D64_ZERO)))
        else:
            r = dlog(own) if dgt(own, _E_300) else _last_far_log[DIST, UPPER](x, own, s1, s2, s3)
    return dadd(r, D64_ZERO)  # (-0 as +0)


def _last_far_log[DIST: Int, UPPER: Bool](x: D64, own: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The logarithm of a tail `own` that has left the float64 range (below 1e-300: lane w831), from the law's own logarithm there."""
    comptime if DIST == LAW_KSTWO:
        return kstwo_far_log(x, s1, UPPER)
    elif DIST == LAW_LEVY_STABLE:
        return stable_far_log_tail(x, own, s1, s2, s3, UPPER)
    elif DIST == LAW_LANDAU:
        return stable_far_log_tail(x, own, D64_ONE, D64_ONE, D64_ZERO, UPPER)
    else:
        return dlog(own)


# ================================================================ the density


@always_inline
def last_log_shape[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """What the shape parameters alone put into the log density (`cont_log_shape`), 0 for a law that has no such word."""
    comptime if DIST == LAW_NORMINVGAUSS:
        return mix_log_norm(dneg(D64_HALF), s1, s2)
    elif DIST == LAW_GENHYPERBOLIC:
        return mix_log_shape(s1, s2, s3)
    elif DIST == LAW_GENINVGAUSS:
        return gig_log_shape(s1, s2)
    elif DIST == LAW_GAUSSHYPER:
        return dneg(gauss_log_lower(D64_ONE, s1, s2, s3, s4))
    else:
        return D64_ZERO


@always_inline
def last_logpdf_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64, s4: D64) -> D64:
    """`last_logpdf` with `last_log_shape` of the parameters given."""
    if disnan(x):
        return D64_NAN
    if (dlt(x, last_lower[DIST](s1, s2, s3)) or dgt(x, last_upper[DIST](s1, s2, s3)) or deq(dabs(x), D64_INF)):
        return D64_NEG_INF
    return _integral_density[DIST](x, s1, s2, s3, s4, shape)


def last_logpdf[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """The log density of the standardized law; -inf outside the support and at an infinite x."""
    return last_logpdf_at[DIST](x, s1, s2, s3, last_log_shape[DIST](s1, s2, s3, s4), s4)


def _integral_density[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, shape: D64) -> D64:
    """The log density at a finite x of the closed support of a row from LAW_INTEGRAL_FIRST on."""
    comptime if DIST == LAW_IRWINHALL:
        return dlog(irwin_pdf(x, s1))
    elif DIST == LAW_KSONE:
        return dlog(ksone_pdf(x, s1))
    elif DIST == LAW_KSTWO:
        return kstwo_logpdf(x, s1)
    elif DIST == LAW_LANDAU:
        return landau_logpdf(x)
    elif DIST == LAW_NORMINVGAUSS:
        return mix_logpdf(x, dneg(D64_HALF), s1, s2, shape)
    elif DIST == LAW_GENHYPERBOLIC:
        return mix_logpdf(x, s1, s2, s3, shape)
    elif DIST == LAW_GENINVGAUSS:
        if not dgt(x, D64_ZERO):
            return D64_NEG_INF
        return gig_logpdf(x, s1, s2, shape)
    elif DIST == LAW_GAUSSHYPER:
        if deq(x, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), shape)
        var rest = dsub(D64_ONE, x)
        var turned = dneg(dmul(s3, dlog(dadd(rest, dmul(dadd(D64_ONE, s4), x)))))
        if deq(rest, D64_ZERO):
            return _power_end(dsub(s2, D64_ONE), dadd(shape, turned))
        var r = dadd(shape, dmul(dsub(s1, D64_ONE), dlog(x)))
        return dadd(dadd(r, dmul(dsub(s2, D64_ONE), sd_log1p(dneg(x)))), turned)
    elif DIST == LAW_DPARETO_LOGNORM:
        return pareto_lognorm_logpdf(x, s1, s2, s3, s4)
    elif DIST == LAW_STUDENTIZED_RANGE:
        var alone = LoneWorker()
        return range_logpdf(x, s1, s2, alone)
    else:
        return stable_logpdf(x, s1, s2, s3)


# ---------------------------------------------------------------- studentized_range by a team (lane w810)
# Its tail is an integral whose every node is an integral. `team` (core/contin_laws_integral.mojo LineTeam) forms the outer nodes:
# the one worker of the host and of a full device, or a device block's threads together (core/special_tails_device.mojo). The
# words are the same whoever does.


def range_logpdf[Team: LineTeam](x: D64, k: D64, df: D64, mut team: Team) -> D64:
    """The log density at a finite x >= 0."""
    comptime if is_apple_gpu():
        # (audit w953c: the two integrals below at one site, core/contin_laws_integral.mojo's note above `line_log_integral`)
        var at_zero = deq(x, D64_ZERO)
        var word = D64_ZERO
        if not at_zero or deq(k, D64_TWO):
            word = range_log[LT_STUDENT_PDF](_E_8 if at_zero else x, k, df, team)
        return _power_end(dsub(k, D64_TWO), word) if at_zero else word
    else:
        if deq(x, D64_ZERO):  # as x^(k - 2)
            var least = range_log[LT_STUDENT_PDF](_E_8, k, df, team) if deq(k, D64_TWO) else D64_ZERO
            return _power_end(dsub(k, D64_TWO), least)
        return range_log[LT_STUDENT_PDF](x, k, df, team)


def range_tail[UPPER: Bool, Team: LineTeam](x: D64, k: D64, df: D64, mut team: Team) -> D64:
    """`law_tail` of studentized_range at any x."""
    if not dgt(x, D64_ZERO):
        return D64_ONE if UPPER else D64_ZERO
    if deq(x, D64_INF):
        return D64_ZERO if UPPER else D64_ONE
    return dmin(D64_ONE, dexp(range_log[LT_STUDENT_SF if UPPER else LT_STUDENT_CDF](x, k, df, team)))


def range_log_tail[UPPER: Bool, Team: LineTeam](x: D64, k: D64, df: D64, mut team: Team) -> D64:
    """`law_log_tail` of studentized_range at any x."""
    if not dgt(x, D64_ZERO):
        return D64_ZERO if UPPER else D64_NEG_INF
    if deq(x, D64_INF):
        return D64_NEG_INF if UPPER else D64_ZERO
    var r = range_log[LT_STUDENT_SF if UPPER else LT_STUDENT_CDF](x, k, df, team)
    if dgt(r, dneg(_LN2)):
        r = sd_log1p(dneg(range_tail[not UPPER](x, k, df, team)))
    return dadd(r, D64_ZERO)


def range_quantile[UPPER: Bool, Team: LineTeam](q: D64, k: D64, df: D64, mut team: Team) -> D64:
    """`law_quantile` of studentized_range, 0 < q < 1."""
    return _integral_quantile_of[LAW_STUDENTIZED_RANGE, UPPER](q, k, df, D64_ZERO, D64_ZERO, team)


# ================================================================ the quantiles


@always_inline
def _integral_quantile_of[DIST: Int, UPPER: Bool, Team: LineTeam](q: D64, s1: D64, s2: D64, s3: D64, s4: D64,
                                                                  mut team: Team) -> D64:
    """`_integral_quantile` on the smaller of q and 1 - q: a call a half, at one site in an Apple kernel (core/contin_d64.mojo's
    module note, ONE SITE)."""
    comptime if is_apple_gpu():
        var asked = dle(q, D64_HALF)
        return _integral_quantile_side[DIST](q if asked else dsub(D64_ONE, q), s1, s2, s3, s4, asked == UPPER, team)
    else:
        if dle(q, D64_HALF):
            return _integral_quantile[DIST, UPPER](q, s1, s2, s3, s4, team)
        return _integral_quantile[DIST, not UPPER](dsub(D64_ONE, q), s1, s2, s3, s4, team)


@always_inline
def _tail_by[DIST: Int, Team: LineTeam](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, above: Bool, mut team: Team) -> D64:
    """The lower tail, or for `above` the upper one, as `_integral_quantile` reads it."""
    comptime if DIST == LAW_STUDENTIZED_RANGE:
        if above:
            return range_tail[True](x, s1, s2, team)
        return range_tail[False](x, s1, s2, team)
    elif _by_log(DIST):
        return dexp(pareto_lognorm_log_tail(x, s1, s2, s3, s4, above))
    else:
        return last_tail_side[DIST](x, s1, s2, s3, s4, above)


@always_inline
def _logpdf_by[DIST: Int, Team: LineTeam](x: D64, s1: D64, s2: D64, s3: D64, shape: D64, s4: D64, mut team: Team) -> D64:
    comptime if DIST == LAW_STUDENTIZED_RANGE:
        return D64_NEG_INF if deq(x, D64_INF) else range_logpdf(x, s1, s2, team)
    elif _by_log(DIST):
        return pareto_lognorm_log_density(x, s1, s2, s3, s4)
    else:
        return last_logpdf_at[DIST](x, s1, s2, s3, shape, s4)


@always_inline
def integral_place[DIST: Int](w: D64, lower: D64, upper: D64) -> SIMD[DType.uint64, 2]:
    """x at the variable w, and the logarithm of dx / dw: the one variable in which the quantiles are solved and the moments'
    rule (core/contin_laws_moments.mojo) steps, so a tail that falls as a power of x falls as e^(-c |w|)."""
    comptime PLACE = _place_of(DIST)
    comptime if PLACE == _PLACE_SINH:
        var a = dabs(w)
        return SIMD[DType.uint64, 2](_sinh(w), dadd(dsub(a, _LN2), sd_log1p(dexp(dmul(dneg(D64_TWO), a)))))
    elif PLACE == _PLACE_EXP:
        return SIMD[DType.uint64, 2](dexp(w), w)
    else:
        var width = dsub(upper, lower)
        var x = dadd(lower, dmul(width, sd_expit(w)))
        var a = dabs(w)
        return SIMD[DType.uint64, 2](x, dsub(dsub(dlog(width), a), dmul(D64_TWO, sd_log1p(dexp(dneg(a))))))


@always_inline
def _solve_place[DIST: Int](w: D64, lower: D64, upper: D64) -> SIMD[DType.uint64, 2]:
    """What `_tail_by` and `_logpdf_by` read at w, and the logarithm the density over w has beside the latter: `integral_place`'s, but
    log x = w itself for dpareto_lognorm (`_by_log`)."""
    comptime if _by_log(DIST):
        return SIMD[DType.uint64, 2](w, D64_ZERO)
    else:
        return integral_place[DIST](w, lower, upper)


def _integral_quantile[DIST: Int, UPPER: Bool, Team: LineTeam](p: D64, s1: D64, s2: D64, s3: D64, s4: D64, mut team: Team) -> D64:
    """x whose lower (or UPPER) tail is p, 0 < p <= 1/2, of a row from LAW_INTEGRAL_FIRST on: core/contin_d64.mojo `quantile_solve`'s
    iteration over `integral_place`'s variable (a bracket grown by doubling steps, Newton steps on the tail's logarithm held
    in it, the last one from within 1e-9 of it), with the law's fourth shape. `team` forms studentized_range's integrals; the other laws read
    none of it."""
    return _integral_quantile_side[DIST](p, s1, s2, s3, s4, UPPER, team)


@always_inline
def _integral_quantile_side[DIST: Int, Team: LineTeam](p: D64, s1: D64, s2: D64, s3: D64, s4: D64, above: Bool,
                                                       mut team: Team) -> D64:
    """`_integral_quantile` with the side a word: the upper tail's for `above`."""
    comptime if is_apple_gpu():
        return _integral_quantile_one[DIST](p, s1, s2, s3, s4, above, team)
    else:
        return _integral_quantile_sites[DIST](p, s1, s2, s3, s4, above, team)


@always_inline
def _solve_slope(lp: D64, slant: D64, level: D64) -> D64:
    """The slope of the tail's logarithm `level` over the solver's variable, the sign apart: from the log density `lp` at x and the
    logarithm of dx / dw, `slant`."""
    return dsub(dadd(lp, slant), level)


@always_inline
def _solve_last[DIST: Int](x: D64, r: D64, p: D64, slant: D64, slope: D64, above: Bool) -> D64:
    """The last step of `_integral_quantile`, taken on x itself (lane w980; core/contin_d64.mojo `_newton_step`'s rule, lane
    w866, which these laws' solver did not have): from the tail r at x, within 1e-9 of p, by the tails' own difference
    (r - p) / p (their logarithms hold 1e-16 of 690, which is 1e-13 of a tail of 1e-300) over the slope of the tail's
    logarithm in x, e^(`slope` - `slant`). The solver's variable w holds x only to 1e-16 of |w|: read back from the last w, a
    quantile x = e^w or sinh w stood |w| / 2 rounding errors off, 8e-14 of it at |w| = 690 (a far quantile of geninvgauss,
    landau, levy_stable; the same of log x for dpareto_lognorm, whose x here is log x and whose step is a factor). The
    slope is `_solve_slope`'s word, so a wrong one still shows in the answer. Once a quantile, outside the steps' loop's
    reads: a quotient, an exponential, a product and a sum in place of `integral_place`'s exponential."""
    var step = dmul(ddiv(dsub(r, p), p), dexp(dsub(slant, slope)))
    if not above:
        step = dneg(step)
    comptime if _by_log(DIST):
        return dmul(dexp(x), dexp(step))
    else:
        return dadd(x, step)


@always_inline
def _integral_quantile_one[DIST: Int, Team: LineTeam](p: D64, s1: D64, s2: D64, s3: D64, s4: D64, above: Bool,
                                                      mut team: Team) -> D64:
    """`_integral_quantile_side` in an Apple kernel (audit w953c; core/contin_laws_integral.mojo's note above `line_log_integral`): the
    bracket's doublings and the Newton steps are turns that read the tail at one site, at the same places in the same order."""
    var lower = last_lower[DIST](s1, s2, s3)
    var upper = last_upper[DIST](s1, s2, s3)
    var w = D64_ZERO
    comptime if DIST == LAW_DPARETO_LOGNORM:
        w = s1
    var step = D64_ONE
    var lo = D64_NEG_INF
    var hi = D64_INF
    var goal = D64_ZERO
    var shape = D64_ZERO
    var closing = True  # the bracket is not closed yet
    var tries = 0
    var steps = 0
    var last = D64_NAN
    while closing or steps < _STEPS:  # small-loop(the readings of one scalar's quantile)
        var place = _solve_place[DIST](w, lower, upper)
        var r = D64_NAN
        var lp = D64_NAN
        comptime if law_is_stable(DIST):
            for leg in range(2):  # small-loop(the tail, and for a Newton step the density at its site: lane w1002)
                var v = last_ask[DIST](place[0], s1, s2, s3, above, D_BETA_FRONT if leg == 1 else D_BETA_VALUE)
                if leg == 1:
                    lp = v
                else:
                    r = v
                    if closing or not dgt(r, D64_ZERO) or deq(r, p):  # (no step reads the density there)
                        break
        else:
            r = _tail_by[DIST](place[0], s1, s2, s3, s4, above, team)
        if closing:
            if disnan(r):
                return D64_NAN
            var closed: Bool
            if (dgt(r, p) if above else dlt(r, p)):
                lo = w
                closed = not deq(hi, D64_INF)
                w = dadd(w, step)
            else:
                hi = w
                closed = not deq(lo, D64_NEG_INF)
                w = dsub(w, step)
            step = dmul(D64_TWO, step)
            tries += 1
            if not closed and tries < (64 if _by_log(DIST) else 12):
                continue
            if deq(hi, D64_INF):
                return integral_place[DIST](lo, lower, upper)[0]
            if deq(lo, D64_NEG_INF):
                return integral_place[DIST](hi, lower, upper)[0]
            goal = dlog(p)
            shape = last_log_shape[DIST](s1, s2, s3, s4)
            w = dmul(D64_HALF, dadd(lo, hi))
            closing = False
            continue
        steps += 1
        if deq(r, p):
            break
        if (dgt(r, p) if above else dlt(r, p)):
            lo = w
        else:
            hi = w
        var next_ = D64_NAN
        if dgt(r, D64_ZERO):
            var level = dlog(r)
            comptime if not law_is_stable(DIST):
                lp = _logpdf_by[DIST](place[0], s1, s2, s3, shape, s4, team)
            var slope = _solve_slope(lp, place[1], level)
            var move = dmul(dsub(level, goal), dexp(dneg(slope)))
            next_ = dadd(w, move) if above else dsub(w, move)
            if not dgt(dabs(dsub(level, goal)), _E_9) and _finite(next_):  # (the one stop: `_integral_quantile_sites`)
                last = _solve_last[DIST](place[0], r, p, place[1], slope, above)
                w = next_
                break
        if not (dgt(next_, lo) and dlt(next_, hi)):
            w = dmul(D64_HALF, dadd(lo, hi))
            if not (dgt(w, lo) and dlt(w, hi)):
                break
            continue
        w = next_
    if _finite(last):  # (the last step on x itself, `_solve_last`; where it left the float64 range, the last w's x)
        return last
    return integral_place[DIST](w, lower, upper)[0]


@always_inline
def _integral_quantile_sites[DIST: Int, Team: LineTeam](p: D64, s1: D64, s2: D64, s3: D64, s4: D64, above: Bool,
                                                        mut team: Team) -> D64:
    """`_integral_quantile_side` in every column but an Apple kernel."""
    var lower = last_lower[DIST](s1, s2, s3)
    var upper = last_upper[DIST](s1, s2, s3)
    var w = D64_ZERO
    comptime if DIST == LAW_DPARETO_LOGNORM:
        w = s1
    var step = D64_ONE
    var lo = D64_NEG_INF
    var hi = D64_INF
    for _ in range(64 if _by_log(DIST) else 12):  # small-loop(the bracket's doublings: past +-4095 no double is left, but log x goes on)
        var r = _tail_by[DIST](_solve_place[DIST](w, lower, upper)[0], s1, s2, s3, s4, above, team)
        if disnan(r):
            return D64_NAN
        if (dgt(r, p) if above else dlt(r, p)):
            lo = w
            if not deq(hi, D64_INF):
                break
            w = dadd(w, step)
        else:
            hi = w
            if not deq(lo, D64_NEG_INF):
                break
            w = dsub(w, step)
        step = dmul(D64_TWO, step)
    if deq(hi, D64_INF):
        return integral_place[DIST](lo, lower, upper)[0]
    if deq(lo, D64_NEG_INF):
        return integral_place[DIST](hi, lower, upper)[0]
    var goal = dlog(p)
    var shape = last_log_shape[DIST](s1, s2, s3, s4)
    var last = D64_NAN
    w = dmul(D64_HALF, dadd(lo, hi))
    for _ in range(_STEPS):  # small-loop(the Newton steps of one scalar)
        var place = _solve_place[DIST](w, lower, upper)
        var r = _tail_by[DIST](place[0], s1, s2, s3, s4, above, team)
        if deq(r, p):
            break
        if (dgt(r, p) if above else dlt(r, p)):
            lo = w
        else:
            hi = w
        var next_ = D64_NAN
        if dgt(r, D64_ZERO):
            var level = dlog(r)
            var slope = _solve_slope(_logpdf_by[DIST](place[0], s1, s2, s3, shape, s4, team), place[1], level)
            var move = dmul(dsub(level, goal), dexp(dneg(slope)))
            next_ = dadd(w, move) if above else dsub(w, move)
            # (the one stop is the tail's: within 1e-9 of the goal, and the step taken from there squares it. A step in w below
            # 1e-9 ends nothing: a law far narrower than 1 moves that little while its tail is still off, lanes w831 and w836.
            # Where the density has left the float64 range before the tail the step is infinite, and the bracket is halved to its
            # end: landau.isf(1e-300) was inf, lane w868)
            if not dgt(dabs(dsub(level, goal)), _E_9) and _finite(next_):
                last = _solve_last[DIST](place[0], r, p, place[1], slope, above)
                w = next_
                break
        if not (dgt(next_, lo) and dlt(next_, hi)):
            w = dmul(D64_HALF, dadd(lo, hi))
            if not (dgt(w, lo) and dlt(w, hi)):
                break
            continue
        w = next_
    if _finite(last):  # (the last step on x itself, `_solve_last`; where it left the float64 range, the last w's x)
        return last
    return integral_place[DIST](w, lower, upper)[0]


def last_quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """x whose lower tail (or, for UPPER, whose upper tail) is q, 0 < q < 1."""
    var alone = LoneWorker()
    return _integral_quantile_of[DIST, UPPER](q, s1, s2, s3, s4, alone)


# ================================================================ the table


struct LastLaws(LawTable):
    """Codes ST_DISC_MORE .. ST_DIST_COUNT - 1: the laws on whole numbers by `disc_row`(DIST), the others by `law_row`(DIST)."""
    comptime FIRST = ST_DISC_MORE
    comptime END = ST_DIST_COUNT

    @staticmethod
    @always_inline
    def ok[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> Bool:
        return last_ok[law_row(DIST)](s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return last_lower[law_row(DIST)](s1, s2, s3)

    @staticmethod
    @always_inline
    def upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return last_upper[law_row(DIST)](s1, s2, s3)

    @staticmethod
    @always_inline
    def cdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return last_tail[law_row(DIST), False](z, s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def sf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return last_tail[law_row(DIST), True](z, s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def ppf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return last_quantile[law_row(DIST), False](q, s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def isf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return last_quantile[law_row(DIST), True](q, s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def logpdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return last_logpdf[law_row(DIST)](z, s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def log_tail[DIST: Int, LOWER: Bool](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return last_log_tail[law_row(DIST), not LOWER](z, s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def tail_ask[DIST: Int](z: D64, s1: D64, s2: D64, upper: Bool, ask: Int) -> D64:
        comptime assert DIST < ST_MORE, "core/law_last.mojo: a standard law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
        return last_tail_side[law_row(DIST)](x, s1, s2, s3, s4, upper)

    @staticmethod
    @always_inline
    def log_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
        return last_log_tail_side[law_row(DIST)](x, s1, s2, s3, s4, upper)

    @staticmethod
    @always_inline
    def log_shape[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return last_log_shape[law_row(DIST)](s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def logpdf_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64, s4: D64) -> D64:
        return last_logpdf_at[law_row(DIST)](x, s1, s2, s3, shape, s4)

    @staticmethod
    @always_inline
    def log_of_tail[DIST: Int](v: D64, other: Bool, x: D64, s1: D64, s2: D64, s3: D64, side: Bool) -> D64:
        return last_log_of_tail[law_row(DIST)](v, other, x, s1, s2, s3, side)

    @staticmethod
    @always_inline
    def tail_or_log[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool, log: Bool) -> D64:
        return last_tail_or_log[law_row(DIST)](x, s1, s2, s3, s4, upper, log)

    @staticmethod
    @always_inline
    def tail_far[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool, far: Bool) -> D64:
        return last_tail_far[law_row(DIST)](x, s1, s2, s3, upper, far)

    @staticmethod
    @always_inline
    def beta_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, norm: D64, side: Bool, asked: Bool, log: Bool, ask: Int,
                            mut done: Bool) -> D64:
        # (of the stable laws: `last_ask`)
        return last_ask[law_row(DIST)](x, s1, s2, s3, side, ask)

    @staticmethod
    @always_inline
    def beta_other[DIST: Int](x: D64, asked: Bool) -> Bool:
        return False

    @staticmethod
    @always_inline
    def beta_is_far[DIST: Int](v: D64, other: Bool) -> Bool:
        return not other and law_tail_is_lost(v)  # (`last_log_of_tail`'s rule)

    @staticmethod
    @always_inline
    def word[DIST: Int](s1: D64, s2: D64) -> D64:
        comptime assert DIST < ST_MORE, "core/law_last.mojo: no law here has a word of its shapes"
        return D64_NAN

    @staticmethod
    @always_inline
    def shape_of_word[DIST: Int](word: D64) -> D64:
        comptime assert DIST < ST_MORE, "core/law_last.mojo: no law here has a word of its shapes"
        return D64_NAN

    @staticmethod
    @always_inline
    def site_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, word: D64, side: Bool, asked: Bool, log: Bool, far: Bool,
                            mut done: Bool) -> D64:
        comptime assert DIST < ST_MORE, "core/law_last.mojo: no law here is asked at this site"
        return D64_NAN

    @staticmethod
    @always_inline
    def site_is_far[DIST: Int](v: D64, other: Bool, x: D64) -> Bool:
        comptime assert DIST < ST_MORE, "core/law_last.mojo: no law here is asked at this site"
        return False

    @staticmethod
    @always_inline
    def count_ok[DIST: Int](s1: D64, s2: D64, s3: D64) -> Bool:
        comptime assert COUNT_FIRST == DISC_FIRST and COUNT_ROWS == DISC_COUNT, (
            "core/law_codes.mojo: COUNT_FIRST and COUNT_ROWS are core/discrete_d64.mojo's DISC_FIRST and DISC_COUNT")
        comptime assert DIST < ST_LAWS_LAST, "core/law_last.mojo: no row on whole numbers"
        return disc_ok[disc_row(DIST)](s1, s2, s3)

    @staticmethod
    @always_inline
    def count_end[DIST: Int, UPPER: Bool](s1: D64, s2: D64, s3: D64) -> D64:
        comptime if UPPER:
            return disc_upper[disc_row(DIST)](s1, s2, s3)
        else:
            return disc_lower[disc_row(DIST)](s1, s2, s3)

    @staticmethod
    @always_inline
    def count_eval[DIST: Int, METHOD: Int, INLINED: Bool](x: D64, s1: D64, s2: D64, s3: D64, loc: D64) -> D64:
        comptime if INLINED:
            return disc_eval_inlined[disc_row(DIST), METHOD](x, s1, s2, s3, loc)
        else:
            return disc_eval[disc_row(DIST), METHOD](x, s1, s2, s3, loc)
