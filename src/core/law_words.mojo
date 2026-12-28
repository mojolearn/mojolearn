# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NUMBERS AND THE SMALL PIECES THAT THE GROUPS OF THE LAWS SHARE (out of core/contin_laws.mojo unchanged, lane w969, 2026-12-27):
binary64 constants, the bounds of the forms, and five one-line functions of two or more groups' files (core/law_codes.mojo THE
GROUPS). No law's body, no state."""
from std.memory import bitcast
from core.atan_d64 import datan_pos
from core.d64_words import D64, D64_HALF, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dlog, dlt, dmul, dsub
from core.law_codes import LAW_MIELKE
from core.special_d64 import sd_log1mexp, sd_log1p

comptime _PI = UInt64(0x400921FB54442D18)
comptime _PI_LOW = UInt64(0x3CA1A62633145C07)
comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)
comptime _LOG_SQRT_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.91893853320467274178
comptime _LOG_PI = bitcast[DType.uint64](Float64(1.1447298858494002))
comptime _SQRT_2PI = bitcast[DType.uint64](Float64(2.5066282746310002))
comptime _SQRT2 = bitcast[DType.uint64](Float64(1.4142135623730951))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime _QUARTER_PI = bitcast[DType.uint64](Float64(0.7853981633974483))
comptime _TWO_PI = bitcast[DType.uint64](Float64(6.283185307179586))
comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _EIGHTH = bitcast[DType.uint64](Float64(0.125))
comptime _TENTH = bitcast[DType.uint64](Float64(0.1))
comptime _THREE_HALVES = bitcast[DType.uint64](Float64(1.5))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _SIX = bitcast[DType.uint64](Float64(6.0))
comptime _THIRTY = bitcast[DType.uint64](Float64(30.0))
comptime _SIX_HUNDRED = bitcast[DType.uint64](Float64(600.0))
comptime _E_8 = bitcast[DType.uint64](Float64(1.0e-8))
comptime _E_9 = bitcast[DType.uint64](Float64(1.0e-9))
comptime _E_15 = bitcast[DType.uint64](Float64(1.0e-15))
comptime _E_3 = bitcast[DType.uint64](Float64(1.0e-3))
#: gausshyper's upper tail at x below this times a is one less the lower one (2^-10)
comptime _GAUSS_NEAR = bitcast[DType.uint64](Float64(0.0009765625))
#: pi^2 / 8, the exponent of the Kolmogorov law's theta series
comptime _THETA = bitcast[DType.uint64](Float64(1.2337005501361697))
comptime _E_300 = bitcast[DType.uint64](Float64(1.0e-300))
comptime _HALF_E_300 = bitcast[DType.uint64](Float64(5.0e-301))
comptime _E_150 = bitcast[DType.uint64](Float64(1.0e-150))
#: pearson3's skew below which it is the normal law to rounding and 4 / skew^2 nears the end of the float64 range. (SciPy takes the
#: normal law below 0.000016, where a tail z deviations out is still skew z^3 / 6 of itself away from it: lane w831)
comptime _PEARSON_NORMAL = bitcast[DType.uint64](Float64(1.0e-100))
#: the skew s and the s |z| below which its quantile is the series in s about the normal one z (`_pearson_near`): (y - a) / beta of
#: the gamma law's has lost the digits of a / sqrt a there, its error 2e-16 / s beside a median of s / 6. At the bounds the series
#: lacks its next term, s^6 z (289717 + 289517 z^2 - 4353 z^4 - 3753 z^6) / 9405849600: 8e-14 at s = 0.03, z = 1.33, 6e-14 of x, of z's
#: sign (so x still rises with q where the forms change over), and past them that difference has kept 1e-12 (lane w868: a root of the tail keeps 1e-16 / phi of x
#: itself, a tenth of a billionth of the median at s = 1e-5)
comptime _PEARSON_SERIES = bitcast[DType.uint64](Float64(0.03))
comptime _PEARSON_REACH = bitcast[DType.uint64](Float64(0.04))
comptime _TWENTY = bitcast[DType.uint64](Float64(20.0))
comptime _THREE_TENTHS = bitcast[DType.uint64](Float64(0.3))
comptime _TEN = bitcast[DType.uint64](Float64(10.0))
#: caps of loops that end by their own rule: the bracket's doublings, the Newton steps
comptime _DOUBLINGS = 1100
comptime _STEPS = 200


@always_inline
def _log_expm1(t: D64) -> D64:
    """log(e^t - 1) for t > 0, without overflow."""
    return dadd(t, sd_log1mexp(t))


@always_inline
def _log_ratio(x: D64, a: D64) -> D64:
    """log(x / a), x and a above 0, through log1p where they are near."""
    var r = ddiv(dsub(x, a), a)
    return sd_log1p(r) if dlt(dabs(r), D64_HALF) else dsub(dlog(x), dlog(a))


@always_inline
def _arc(up: D64, down: D64) -> D64:
    """The angle in [0, pi / 2] whose tangent is up / down, both at least 0 and not both 0."""
    return _HALF_PI if deq(down, D64_ZERO) else datan_pos(ddiv(up, down))


@always_inline
def _rate(c: D64, x: D64) -> D64:
    """x^c, x > 0."""
    return dexp(dmul(c, dlog(x)))


@always_inline
def _burr_shapes[DIST: Int](s1: D64, s2: D64) -> SIMD[DType.uint64, 2]:
    """burr's c and d: mielke is burr at c = s, d = k / s."""
    comptime if DIST == LAW_MIELKE:
        return SIMD[DType.uint64, 2](s2, ddiv(s1, s2))
    else:
        return SIMD[DType.uint64, 2](s1, s2)
