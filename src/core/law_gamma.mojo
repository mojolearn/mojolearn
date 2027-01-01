# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MAPS OF THE GAMMA LAW (out of core/contin_laws.mojo unchanged, lane w969, 2026-12-27): erlang x, gengamma x^c, nakagami nu x^2,
halfgennorm x^beta and pearson3 4 / skew^2 + 2 x / skew, the value at which each reads the gamma law's tails, their logarithms and
its quantile. Laws of both halves of the maps stand here (core/law_maps_first.mojo has erlang, gengamma, halfgennorm and, two-sided,
gennorm; core/law_maps_more.mojo nakagami and pearson3), so an edit rebuilds the units of both.

No state, no allocation, no launch: bodies that inline into the host loop and every kernel."""
from core.contin_d64 import gamma_low_log_tail, gamma_low_quantile, gamma_low_tail
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dexp, dfrom_int, dgt, dlog, dlt, dmax, dmul, dneg, dsqrt, dsub,
)
from core.law_codes import (
    LAW_GENGAMMA, LAW_GENNORM, LAW_HALFGENNORM, LAW_NAKAGAMI, LAW_PEARSON3,
)
from core.law_kinds import _is_gamma_power
from core.law_words import (
    _E_300, _FOUR, _PEARSON_NORMAL, _PEARSON_REACH, _PEARSON_SERIES, _SIX, _THREE, _THREE_TENTHS, _TWENTY, _rate,
)
from core.special_d64 import sd_log1p, sd_ndtr_held, sd_ndtri
from core.tails_d64 import (
    d_gamma_inv_of, d_gamma_side, d_gamma_side_or_log, d_gamma_temme_at, d_log_gamma_tail_of, d_log_gamma_temme_at, d_log_ndtr,
)


@always_inline
def _law_gamma_shape[DIST: Int](s1: D64) -> D64:
    comptime if DIST == LAW_HALFGENNORM or DIST == LAW_GENNORM:
        return ddiv(D64_ONE, s1)
    elif DIST == LAW_PEARSON3:
        return ddiv(_FOUR, dmul(s1, s1))
    else:
        return s1


@always_inline
def _gamma_value[DIST: Int](x: D64, s1: D64, s2: D64) -> D64:
    """The gamma law's value of x (not below 0)."""
    comptime if DIST == LAW_GENGAMMA:
        return _rate(s2, x)
    elif DIST == LAW_NAKAGAMI:
        return dmul(s1, dmul(x, x))
    elif DIST == LAW_HALFGENNORM:
        return _rate(s1, x)
    elif DIST == LAW_PEARSON3:
        # alpha + beta x = (2 / skew) (x + 2 / skew)
        var beta = ddiv(D64_TWO, s1)
        return dmax(D64_ZERO, dmul(beta, dadd(x, beta)))
    else:
        return x


@always_inline
def _gamma_falls[DIST: Int](s1: D64, s2: D64) -> Bool:
    """The gamma law's value falls as x rises: the tails change places."""
    comptime if DIST == LAW_GENGAMMA:
        return dlt(s2, D64_ZERO)
    elif DIST == LAW_PEARSON3:
        return dlt(s1, D64_ZERO)
    else:
        return False


@always_inline
def _gamma_log_value[DIST: Int](x: D64, s1: D64, s2: D64) -> D64:
    """log `_gamma_value` of a `_is_gamma_power` law at x > 0."""
    comptime if DIST == LAW_GENGAMMA:
        return dmul(s2, dlog(x))
    elif DIST == LAW_NAKAGAMI:
        return dadd(dlog(s1), dmul(D64_TWO, dlog(x)))
    else:
        return dmul(s1, dlog(x))


@always_inline
def _gamma_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64) -> D64:
    return _gamma_tail_side[DIST](x, s1, s2, UPPER)


@always_inline
def _gamma_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, upper: Bool) -> D64:
    """`_gamma_tail`, the side a run-time word in an Apple kernel (core/contin_d64.mojo's module note, ONE SITE)."""
    var high = _gamma_falls[DIST](s1, s2) != upper  # the gamma law's upper tail is the one asked for
    comptime if DIST == LAW_PEARSON3:
        if dlt(dabs(s1), _PEARSON_NORMAL):
            return sd_ndtr_held(dneg(x) if upper else x)
    var a = _law_gamma_shape[DIST](s1)
    comptime if DIST == LAW_PEARSON3:
        var off = dmul(D64_HALF, dmul(s1, x))  # y = a (1 + off)
        if dgt(a, _TWENTY) and dlt(dabs(off), _THREE_TENTHS):
            return d_gamma_temme_at(a, off, high)
    var y = _gamma_value[DIST](x, s1, s2)
    comptime if _is_gamma_power(DIST):
        if dlt(y, _E_300):
            var ly = _gamma_log_value[DIST](x, s1, s2)
            return gamma_low_tail[True](a, ly) if high else gamma_low_tail[False](a, ly)
    return d_gamma_side(a, y, high)


@always_inline
def _gamma_log_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64) -> D64:
    """`_gamma_tail`'s logarithm, below the float64 range too."""
    comptime if DIST == LAW_PEARSON3:
        var own = _gamma_tail[DIST, UPPER](x, s1, s2)
        if dgt(own, D64_HALF):
            return sd_log1p(dneg(_gamma_tail[DIST, not UPPER](x, s1, s2)))
        if dgt(own, _E_300):
            return dlog(own)
    return _gamma_own_log[DIST](x, s1, s2, UPPER)


@always_inline
def _gamma_own_log[DIST: Int](x: D64, s1: D64, s2: D64, upper: Bool) -> D64:
    """The gamma law's own logarithm of `_gamma_tail_side`'s tail (for pearson3 asked below 1e-300 only)."""
    var high = _gamma_falls[DIST](s1, s2) != upper
    comptime if DIST == LAW_PEARSON3:
        if dlt(dabs(s1), _PEARSON_NORMAL):
            return d_log_ndtr(dneg(x) if upper else x)
    var a = _law_gamma_shape[DIST](s1)
    comptime if DIST == LAW_PEARSON3:
        var off = dmul(D64_HALF, dmul(s1, x))
        if dgt(a, _TWENTY) and dlt(dabs(off), _THREE_TENTHS):  # `_gamma_tail`'s own expansion, in logarithms (lane w834)
            return d_log_gamma_temme_at(a, off, high)
    var y = _gamma_value[DIST](x, s1, s2)
    comptime if _is_gamma_power(DIST):
        if dlt(y, _E_300):
            var ly = _gamma_log_value[DIST](x, s1, s2)
            return gamma_low_log_tail[True](a, ly) if high else gamma_low_log_tail[False](a, ly)
    return d_log_gamma_tail_of(a, y, high)


@always_inline
def _gamma_tail_far[DIST: Int](x: D64, s1: D64, s2: D64, upper: Bool, far: Bool) -> D64:
    """pearson3 IN AN APPLE KERNEL (lane w961; core/contin_d64.mojo's module note, ONE SITE): `_gamma_tail_side` (far False), or
    for `far` `_gamma_own_log`, the logarithm of that tail where it has left the float64 range, at ONE site of the gamma law,
    the point given by its offset from the mean at a small skew (`d_gamma_side_or_log`'s `given`; audit w982a: that was a second
    site of Temme's expansion). A censored fit reads both of a row; its kernel held the incomplete gamma function twice and Temme's
    expansion four times (725,000 instructions). The statements of the two functions, `far` choosing the word of each."""
    comptime assert DIST == LAW_PEARSON3, "a law whose far logarithm is read with its tail"
    var high = _gamma_falls[DIST](s1, s2) != upper
    if dlt(dabs(s1), _PEARSON_NORMAL):
        var z = dneg(x) if upper else x
        return d_log_ndtr(z) if far else sd_ndtr_held(z)
    var a = _law_gamma_shape[DIST](s1)
    var off = dmul(D64_HALF, dmul(s1, x))  # y = a (1 + off)
    var given = dgt(a, _TWENTY) and dlt(dabs(off), _THREE_TENTHS)
    return d_gamma_side_or_log(a, _gamma_value[DIST](x, s1, s2), high, far, given, off)


@always_inline
def _pearson_near(z: D64, s: D64) -> D64:
    """pearson3's quantile at a small skew s from the normal one z: the Cornish-Fisher series of the gamma law through s^5 (Goldberg
    and Levine's of the chi-squared law, 1946, nu = 8 / s^2),
    z + s (z^2 - 1) / 6 + s^2 z (z^2 - 7) / 144 - s^3 (3 z^4 + 7 z^2 - 16) / 6480 + s^4 z (9 z^4 + 256 z^2 - 433) / 622080
    + s^5 (12 z^6 - 243 z^4 - 923 z^2 + 1472) / 6531840; at z = 0 it is the median's own -s / 6 + s^3 / 405 + .. (a - 1/3 + 8 / (405 a)
    + 184 / (25515 a^2) of the gamma law a = 4 / s^2)."""
    var y = dmul(z, z)
    var c5 = dadd(dmul(dsub(dmul(dsub(dmul(dfrom_int(12), y), dfrom_int(243)), y), dfrom_int(923)), y), dfrom_int(1472))
    var c4 = dmul(z, dsub(dmul(dadd(dmul(dfrom_int(9), y), dfrom_int(256)), y), dfrom_int(433)))
    var c3 = dsub(dmul(dadd(dmul(_THREE, y), dfrom_int(7)), y), dfrom_int(16))
    var total = dmul(s, ddiv(c5, dfrom_int(6531840)))
    total = dmul(s, dadd(ddiv(c4, dfrom_int(622080)), total))
    total = dmul(s, dsub(total, ddiv(c3, dfrom_int(6480))))
    total = dmul(s, dadd(ddiv(dmul(z, dsub(y, dfrom_int(7))), dfrom_int(144)), total))
    total = dmul(s, dadd(ddiv(dsub(y, D64_ONE), _SIX), total))
    return dadd(z, total)


@always_inline
def _gamma_quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64) -> D64:
    comptime if DIST == LAW_PEARSON3:
        if dlt(dabs(s1), _PEARSON_SERIES):
            var z = dneg(sd_ndtri(q)) if UPPER else sd_ndtri(q)
            if dlt(dabs(dmul(s1, z)), _PEARSON_REACH):
                return _pearson_near(z, s1)
    var a = _law_gamma_shape[DIST](s1)
    var high = _gamma_falls[DIST](s1, s2) != UPPER
    var y = d_gamma_inv_of(a, q, high)
    comptime if _is_gamma_power(DIST):
        if dlt(y, _E_300):
            var ly = gamma_low_quantile[True](a, q) if high else gamma_low_quantile[False](a, q)
            comptime if DIST == LAW_GENGAMMA:
                return dexp(ddiv(ly, s2))
            elif DIST == LAW_NAKAGAMI:
                return dexp(dmul(D64_HALF, dsub(ly, dlog(s1))))
            else:
                return dexp(dmul(a, ly))
    comptime if DIST == LAW_GENGAMMA:
        return _rate(ddiv(D64_ONE, s2), y)
    elif DIST == LAW_NAKAGAMI:
        return dsqrt(ddiv(y, s1))
    elif DIST == LAW_HALFGENNORM:
        return _rate(a, y)
    elif DIST == LAW_PEARSON3:
        # (y - alpha) / beta
        return dmul(D64_HALF, dmul(s1, dsub(y, a)))
    else:
        return y
