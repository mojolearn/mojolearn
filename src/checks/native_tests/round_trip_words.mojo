# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHEN THE TAIL AT A QUANTILE IS THE LEVEL IT WAS ASKED AT (lane w980, 2026-12-28), written once for the native checks that
round-trip a law (checks/native_tests/law_round_trips.mojo, checks/native_tests/one_site_forms.mojo).

THE PLAIN RULE, asked first: the tail read at the quantile is the level to `trip_slack`, TRIP_SLACK (1e-13) plus sixteen
rounding errors of the level's logarithm, because a tail that is the exponential of a logarithm (a gamma or beta prefix, a
normal tail) holds 1e-16 of that logarithm. Of the level it admits, whatever the law:

    level       1/2        1e-6       1e-12      1e-100     1e-300
    admitted    1.03e-13   1.50e-13   1.99e-13   9.2e-13    2.6e-12

(for a tail that is a quadrature or a long sum, whose nodes move with x, TRIP_SLACK_SUMMED in place of TRIP_SLACK: 9e-13 more).
THE LAWS THAT HOLD THEIR FAR LOGARITHM (lane w982: t, chi2, f, beta and gamma, whose far prefix is carried in two words,
core/tails_d64.mojo's note at its imports) are asked without the logarithm's term: 1e-13 at every level, 1e-300 too
(`held`). What they hold there to their last places is asked by hand in checks/native_tests/law_round_trips.mojo.

THE WORDS' RULE, only where the plain one fails: no word of x may have the level. argus' upper tail of 1e-12 at chi = 30 is at
x = 1 - 1.34e-11; there the words are 1.1e-16 apart, 8.3e-6 of 1 - x, and the tail goes as (1 - x)^(3/2), so one word of x is
1.24e-5 of the tail and the nearest word, 0.107 of a word off, reads 1.32e-6 short (round r51's failing row). Then the level must
lie between the tails read a few words of x below the quantile and above it: the quantile is within that many words of the true
one. It admits what those words move the tail by, x's own spacing and nothing else: for a law whose tail is well conditioned,
some 1e-15 beside the slack.

THE END'S RULE is the words' rule where the tail read at the quantile is 0: the level's quantile is the support's end (or its
infinity) to the last place, and the level lies between 0 and the tail a few words inside. It says where the quantile is and
nothing of its digits, so a check counts these apart.

No `main()`: a module of helpers, so no file's discovery picks it up."""
from core.contin_d64 import CONT_TRIANG
from core.d64_words import D64, D64_INF, D64_SIGN, dabs, dlog, dv, dw
from core.law_codes import (
    LAW_IRWINHALL, LAW_KSONE, LAW_KSTWO, LAW_LEVY_STABLE, LAW_NORMINVGAUSS, LAW_SKEWCAUCHY, LAW_STUDENTIZED_RANGE, LAW_TRAPEZOID,
    LAW_TRUNCWEIBULL_MIN, LAW_WRAPCAUCHY,
)
from core.law_kinds import law_code

#: the words of x to either side between whose tails the level must lie
comptime TRIP_ULPS = 4
#: the relative slack of a tail read back at its quantile, at every level
comptime TRIP_SLACK = Float64(1.0e-13)
#: the same of a tail that is a quadrature or a long sum
comptime TRIP_SLACK_SUMMED = Float64(1.0e-12)
#: 2^-52
comptime _ROUNDING = Float64(2.220446049250313e-16)

#: `trip_rule`'s answers: the rule the round trip passed by
comptime TRIP_NONE = 0
comptime TRIP_PLAIN = 1
comptime TRIP_WORDS = 2
comptime TRIP_END = 3


def law_shapes(dist: Int) -> List[Float64]:
    """Shape parameters inside the domain of the continuous law of code `dist` (a law reads as many as it has): 1.5, 2.5, 1.5 and 0.3
    wherever those are in it, which is most laws (a positive shape or two; a < b for truncnorm and loguniform; |b| < a for
    genhyperbolic, whose shapes are p, a, b; z > -1 for gausshyper), and for the others the row below."""
    var s: List[Float64] = [1.5, 2.5, 1.5, 0.3]
    if dist == law_code(CONT_TRIANG) or dist == law_code(LAW_SKEWCAUCHY) or dist == law_code(LAW_WRAPCAUCHY):
        s[0] = 0.3  # a share of [0, 1], or of (-1, 1)
    elif dist == law_code(LAW_TRAPEZOID):
        s[0] = 0.3  # 0 <= c <= d <= 1
        s[1] = 0.7
    elif dist == law_code(LAW_TRUNCWEIBULL_MIN):
        s[1] = 0.5  # c, then 0 <= a < b
        s[2] = 3.0
    elif dist == law_code(LAW_IRWINHALL):
        s[0] = 3.0  # a whole number
    elif dist == law_code(LAW_KSONE) or dist == law_code(LAW_KSTWO):
        s[0] = 5.0  # a whole number
    elif dist == law_code(LAW_NORMINVGAUSS):
        s[1] = 0.5  # |b| < a
    elif dist == law_code(LAW_STUDENTIZED_RANGE):
        s[0] = 3.0  # k > 1 groups
        s[1] = 10.0
    elif dist == law_code(LAW_LEVY_STABLE):
        s[1] = 0.5  # |beta| <= 1
        s[2] = 0.0  # Nolan's S1
    return s^


def beside(w: D64, k: Int) -> D64:
    """The float64 word k words above w (below for k < 0) in the order of the numbers: across 0 from one sign to the other, and
    no further than an infinity. Not for a NaN."""
    var size = Int(dabs(w))
    var place = size if (w >> 63) == UInt64(0) else -size
    place += k
    var most = Int(D64_INF)
    if place > most:
        place = most
    if place < -most:
        place = -most
    if place >= 0:
        return UInt64(place)
    return UInt64(-place) | D64_SIGN


def trip_slack(q: Float64, flat: Float64, held: Bool = False) -> Float64:
    """The relative slack of a tail read back at the quantile of level q, 0 < q < 1 (the module note). `held`: the law's far
    tails carry their logarithm in two words (lane w982), so the logarithm's term goes: the flat slack at every level."""
    if held:
        return flat
    return flat + 16.0 * _ROUNDING * abs(dv(dlog(dw(q))))


def trip_rule(below: Float64, at: Float64, above: Float64, q: Float64, flat: Float64, held: Bool = False) -> Int:
    """The rule by which the tail `at` at the quantile of level q is that level, or TRIP_NONE: `below` and `above` are the tails a
    few words of x to either side, `flat` the law's TRIP_SLACK, `held` `trip_slack`'s. A NaN beside the quantile is no reading (a
    word outside what the tail's own form takes); a NaN at it holds nothing."""
    if at != at:
        return TRIP_NONE
    var slack = trip_slack(q, flat, held)
    if abs(at - q) <= slack * q:
        return TRIP_PLAIN
    var least = at
    var most = at
    if below == below:
        if below < least:
            least = below
        if below > most:
            most = below
    if above == above:
        if above < least:
            least = above
        if above > most:
            most = above
    if least <= q * (1.0 + slack) and most >= q * (1.0 - slack):
        return TRIP_END if at == 0.0 else TRIP_WORDS
    return TRIP_NONE
