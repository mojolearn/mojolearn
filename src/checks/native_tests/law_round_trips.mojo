# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""EVERY CONTINUOUS LAW'S TAIL AT ITS QUANTILE IS THE LEVEL IT WAS ASKED AT (lane w980, 2026-12-28).

For each of the 109 continuous laws of the one table (core/law_all.mojo `AllLaws`; the codes of core/law_codes.mojo that are
not a law on whole numbers), at shapes inside its domain, and each level q of 1e-300, 1e-100, 1e-12, 1e-6 and 1/2:

    cdf(ppf(q)) is q        sf(isf(q)) is q

as far as a float64 quantile can make them so (checks/native_tests/round_trip_words.mojo: q lies between the tails read four
words of x below the quantile and above it, to 1e-11 and sixteen rounding errors of log q). Round r51 found one such row by
a tolerance that was the row's own conditioning (argus, checks/native_tests/one_site_forms.mojo); this is the same question
asked of every law, at the levels where an inverse's last step shows: the far tails, both of them.

NO LEVEL IS SKIPPED. Where a support ends before the level's quantile has a word of its own (the uniform law's upper tail of
1e-300 is at 1 - 1e-300, which is the word 1), or the quantile has left the float64 range (levy's upper tail of 1e-300 is past
1e600), the answer is the end or the infinity, the tail read there is 0, and the level lies between that and the tail four
words inside: the same rule, with nothing written for the case.

A round trip alone would pass a quantile and a tail that are wrong together, so two quantiles stand here by hand as well.

The rows are the laws, independent, across the host cores (`check_cases`); a failing row names the law's code, the level, the
side and the three tails read. Its fault arms are in tools/identity_lanes/one_body.checks (w980)."""
from std.testing import TestSuite
from checks.native_tests.round_trip_words import TRIP_ULPS, beside, trip_holds
from checks.native_tests.testsuite_cases import check_cases, require
from core.contin_d64 import CONT_EXPON, CONT_LOGISTIC, CONT_TRIANG
from core.d64_words import D64, D64_INF, D64_NAN, D64_NEG_INF, D64_SIGN, D64_ZERO, disnan, dv, dw
from core.law_all import AllLaws
from core.law_codes import (
    LAW_IRWINHALL, LAW_KSONE, LAW_KSTWO, LAW_LEVY_STABLE, LAW_NORMINVGAUSS, LAW_SKEWCAUCHY, LAW_STUDENTIZED_RANGE,
    LAW_TRAPEZOID, LAW_TRUNCWEIBULL_MIN, LAW_WRAPCAUCHY, ST_DIST_COUNT, dist_discrete, law_code,
)


def _shapes(dist: Int) -> List[Float64]:
    """Shape parameters inside the domain of the law of code `dist` (a law reads as many as it has): 1.5, 2.5, 1.5 and 0.3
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
    return s


def _trip[DIST: Int]() raises:
    """The module note's two round trips of the law of code DIST at every level."""
    var s = _shapes(DIST)
    var s1 = dw(s[0])
    var s2 = dw(s[1])
    var s3 = dw(s[2])
    var s4 = dw(s[3])
    require(AllLaws.ok[DIST](s1, s2, s3, s4), "law " + String(DIST) + ": the check's own shapes are outside its domain")
    var levels: List[Float64] = [1e-300, 1e-100, 1e-12, 1e-6, 0.5]
    for i in range(len(levels)):  # small-loop(the levels)
        var q = dw(levels[i])
        for side in range(2):  # small-loop(the two tails)
            var upper = side == 1
            var tail_name = String("upper") if upper else String("lower")
            var what = "law " + String(DIST) + ": the " + tail_name + " tail at its quantile of " + String(levels[i])
            var x = AllLaws.isf[DIST](q, s1, s2, s3, s4) if upper else AllLaws.ppf[DIST](q, s1, s2, s3, s4)
            require(not disnan(x), what + ": the quantile is NaN")
            var read = List[Float64](length=3, fill=Float64(0.0))
            for j in range(3):  # small-loop(the words below the quantile, at it and above it)
                var at = beside(x, (j - 1) * TRIP_ULPS)
                read[j] = dv(AllLaws.sf[DIST](at, s1, s2, s3, s4) if upper else AllLaws.cdf[DIST](at, s1, s2, s3, s4))
            require(trip_holds(read[0], read[1], read[2], levels[i]),
                    what + " " + String(dv(x)) + ": " + String(read[1]) + " (" + String(read[0]) + " and " + String(read[2])
                    + " four words of x to either side)")


def _law_case(unit: Int) raises:
    comptime for d in range(ST_DIST_COUNT):
        comptime if not dist_discrete(d):
            if unit == d:
                _trip[d]()
                return


def test_every_law_round_trips() raises:
    # (a row a code; the codes of the laws on whole numbers are rows with nothing in them)
    check_cases("a tail at its quantile, every continuous law", ST_DIST_COUNT, _law_case)


def _hand(got: D64, want: Float64, what: String) raises:
    require(abs(dv(got) - want) <= 1e-14 * abs(want), what + ": " + String(dv(got)) + ", not " + String(want))


def test_quantiles_by_hand() raises:
    # the exponential law's upper tail is e^-x: 1e-300 at 300 log 10 = 300 * 2.302585092994046 = 690.7755278982137
    _hand(AllLaws.isf[law_code(CONT_EXPON)](dw(1e-300), D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO), 690.7755278982137,
          "expon's upper quantile of 1e-300")
    # the logistic law's lower tail is 1 / (1 + e^-x): 1e-6 at log(1e-6) - log(1 - 1e-6) = -13.815510557964274 + 1.0000005e-6
    _hand(AllLaws.ppf[law_code(CONT_LOGISTIC)](dw(1e-6), D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO), -13.815509557963774,
          "logistic's lower quantile of 1e-6")


def test_the_words_beside() raises:
    # `beside` in the order of the numbers: beside 1 the words are 2^-52 above and 2^-53 below; across 0; no further than inf
    require(beside(dw(1.0), 1) == UInt64(0x3FF0000000000001), "the word above 1")
    require(beside(dw(1.0), -1) == UInt64(0x3FEFFFFFFFFFFFFF), "the word below 1")
    require(beside(dw(-1.0), 1) == UInt64(0xBFEFFFFFFFFFFFFF), "the word above -1")
    require(beside(D64_ZERO, -2) == (UInt64(2) | D64_SIGN), "two words below 0")
    require(beside(UInt64(1) | D64_SIGN, 3) == UInt64(2), "three words above the last word below 0")
    require(beside(D64_INF, TRIP_ULPS) == D64_INF, "no word above +inf")
    require(beside(D64_INF, -1) == UInt64(0x7FEFFFFFFFFFFFFF), "the greatest finite word")
    require(beside(D64_NEG_INF, -TRIP_ULPS) == D64_NEG_INF, "no word below -inf")
    # `trip_holds`: the level between the tails beside the quantile holds, whatever the tail at it; outside them it does not
    require(trip_holds(1.01e-12, 0.9999987e-12, 0.98e-12, 1e-12), "a level between the tails beside its quantile")
    require(not trip_holds(0.9999e-12, 0.9998e-12, 0.9997e-12, 1e-12), "a level above every tail read")
    require(not trip_holds(1.0003e-12, 1.0002e-12, 1.0001e-12, 1e-12), "a level below every tail read")
    require(trip_holds(0.5, 0.5 + 2e-12, 0.5 + 3e-12, 0.5), "a tail at the level itself")
    require(not trip_holds(0.5, dv(D64_NAN), 0.5, 0.5), "a NaN at the quantile")
    require(trip_holds(dv(D64_NAN), 0.5, dv(D64_NAN), 0.5), "a NaN beside the quantile is no reading")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
