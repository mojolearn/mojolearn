# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""EVERY CONTINUOUS LAW'S TAIL AT ITS QUANTILE IS THE LEVEL IT WAS ASKED AT (lane w980, 2026-12-28).

For each of the 109 continuous laws of the one table (core/law_all.mojo `AllLaws`; the codes of core/law_codes.mojo that are
not a law on whole numbers), at shapes inside its domain, and each level q of 1e-300, 1e-100, 1e-12, 1e-6 and 1/2:

    cdf(ppf(q)) is q        sf(isf(q)) is q

by the rules of checks/native_tests/round_trip_words.mojo: the PLAIN one (the tail is the level to 1e-13 and the rounding of its
logarithm); where no word of x may have the level, the WORDS' (the level lies between the tails read four words of x to either
side); and where the level's quantile is the support's end or an infinity to the last place, the END'S (the uniform law's upper
tail of 1e-300 is at 1 - 1e-300, which is the word 1; levy's is past 1e600).

The last rule says where the quantile is and nothing of its digits. So no pass is silent: the run prints how many of the 1090
round trips passed by each rule, and a law FAILS that has not one plain pass on each of its sides (at 1/2 every law has one: its
quantile there is inside the support, where a word of x moves the tail by some 1e-16).

A round trip alone would pass a quantile and a tail that are wrong together, so two quantiles stand here by hand as well.

The rows are the laws, independent, across the host cores (`check_cases`); a failing row names the law's code and every level and
side that failed with the three tails read. Its fault arms are in tools/identity_lanes/one_body.checks (w980)."""
from std.testing import TestSuite
from checks.native_tests.round_trip_words import (
    TRIP_END, TRIP_NONE, TRIP_PLAIN, TRIP_SLACK, TRIP_SLACK_SUMMED, TRIP_ULPS, TRIP_WORDS, beside, trip_rule,
)
from checks.native_tests.testsuite_cases import check_cases, require
from core.contin_d64 import (
    CONT_EXPON, CONT_LOGISTIC, CONT_NCF, CONT_NCT, CONT_NCX2, CONT_SKEWNORM, CONT_TRIANG, CONT_VONMISES,
)
from core.d64_words import D64, D64_INF, D64_NAN, D64_NEG_INF, D64_SIGN, D64_ZERO, dv, dw
from core.law_all import AllLaws
from core.law_codes import (
    LAW_INTEGRAL_FIRST, LAW_IRWINHALL, LAW_KSONE, LAW_KSTWO, LAW_LEVY_STABLE, LAW_NORMINVGAUSS, LAW_RICE, LAW_SKEWCAUCHY,
    LAW_STUDENTIZED_RANGE, LAW_TRAPEZOID, LAW_TRUNCWEIBULL_MIN, LAW_VONMISES_LINE, LAW_WRAPCAUCHY, ST_DIST_COUNT, dist_discrete,
    law_code, law_row,
)

#: the continuous laws, and the round trips of one: five levels on two sides
comptime _LAWS = 109
comptime _TRIPS = 10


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


def _slack(dist: Int) -> Float64:
    """The law's flat slack: the wider one where its tail is a quadrature or a sum of many terms."""
    var row = law_row(dist)
    var summed = (row >= LAW_INTEGRAL_FIRST or row == CONT_VONMISES or row == LAW_VONMISES_LINE or row == CONT_NCT
                  or row == CONT_NCX2 or row == CONT_NCF or row == LAW_RICE or row == CONT_SKEWNORM)
    return TRIP_SLACK_SUMMED if summed else TRIP_SLACK


def _trip[DIST: Int]() raises -> List[Int]:
    """The module note's two round trips of the law of code DIST at every level: how many passed by each rule, by its number."""
    var s = _shapes(DIST)
    var s1 = dw(s[0])
    var s2 = dw(s[1])
    var s3 = dw(s[2])
    var s4 = dw(s[3])
    var law = "law " + String(DIST)
    require(AllLaws.ok[DIST](s1, s2, s3, s4), law + ": the check's own shapes are outside its domain")
    var flat = _slack(DIST)
    var levels: List[Float64] = [1e-300, 1e-100, 1e-12, 1e-6, 0.5]
    var passed = List[Int](length=4, fill=0)
    var wrong = String("")
    for side in range(2):  # small-loop(the two tails)
        var upper = side == 1
        var tail_name = String("upper") if upper else String("lower")
        var plain_before = passed[TRIP_PLAIN]
        for i in range(len(levels)):  # small-loop(the levels)
            var q = dw(levels[i])
            var x = AllLaws.isf[DIST](q, s1, s2, s3, s4) if upper else AllLaws.ppf[DIST](q, s1, s2, s3, s4)
            var read = List[Float64](length=3, fill=dv(D64_NAN))
            if dv(x) == dv(x):  # (a NaN has no words beside it: its three tails stay NaN, and no rule holds)
                for j in range(3):  # small-loop(the words below the quantile, at it and above it)
                    var at = beside(x, (j - 1) * TRIP_ULPS)
                    read[j] = dv(AllLaws.sf[DIST](at, s1, s2, s3, s4) if upper else AllLaws.cdf[DIST](at, s1, s2, s3, s4))
            var rule = trip_rule(read[0], read[1], read[2], levels[i], flat)
            passed[rule] += 1
            if rule == TRIP_NONE:
                wrong += ("; the " + tail_name + " tail at its quantile of " + String(levels[i]) + ", " + String(dv(x)) + ": "
                          + String(read[1]) + " (" + String(read[0]) + " and " + String(read[2])
                          + " four words of x to either side)")
        if passed[TRIP_PLAIN] == plain_before:
            wrong += "; no level of the " + tail_name + " tail passed by the plain rule"
    require(wrong.byte_length() == 0, law + wrong)
    return passed^


def _law_case(unit: Int) raises -> List[Int]:
    """`_trip` of the law of code `unit`; nothing passed for a law on whole numbers."""
    comptime for d in range(ST_DIST_COUNT):
        comptime if not dist_discrete(d):
            if unit == d:
                return _trip[d]()
    return List[Int](length=4, fill=0)


def test_every_law_round_trips() raises:
    # (a row a code; the codes of the laws on whole numbers are rows with nothing in them)
    var tally = List[Int](length=4 * ST_DIST_COUNT, fill=0)  # (a code's own four places: no two rows write one)
    var tp = tally.unsafe_ptr()

    def row(unit: Int) raises {imm tp}:
        var passed = _law_case(unit)
        for k in range(4):  # small-loop(the rules)
            tp.unsafe_store(4 * unit + k, passed[k])

    var failure = String("")
    try:
        check_cases("a tail at its quantile, every continuous law", ST_DIST_COUNT, row)
    except problem:
        failure = String(problem)
    var total = List[Int](length=4, fill=0)
    for i in range(len(tally)):  # small-loop(the rows' counts)
        total[i % 4] += tally[i]
    print("law_round_trips:", total[TRIP_PLAIN], "round trips by the plain rule,", total[TRIP_WORDS],
          "between the words beside the quantile,", total[TRIP_END], "at the support's end or an infinity; of", _LAWS * _TRIPS,
          "(a failing law's are not counted)")
    require(failure.byte_length() == 0, failure)
    require(total[TRIP_PLAIN] + total[TRIP_WORDS] + total[TRIP_END] == _LAWS * _TRIPS, "a continuous law was not asked")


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


def test_the_rules() raises:
    # the plain rule at 1/2 admits 1e-13 + 16 * 2^-52 * 0.693 = 1.025e-13 of the level, at 1e-12 1e-13 + 16 * 2^-52 * 27.6 =
    # 1.98e-13: a tail 9e-14 off passes by it, and one 2e-12 off with no level between the words beside it by none
    require(trip_rule(0.4, 0.5 * (1.0 + 9e-14), 0.6, 0.5, TRIP_SLACK) == TRIP_PLAIN, "9e-14 of 1/2")
    require(trip_rule(0.5 * (1.0 + 1e-12), 0.5 * (1.0 + 2e-12), 0.5 * (1.0 + 3e-12), 0.5, TRIP_SLACK) == TRIP_NONE, "2e-12 of 1/2")
    require(trip_rule(1e-12 * (1.0 + 4e-13), 1e-12 * (1.0 + 3e-13), 1e-12 * (1.0 + 2.5e-13), 1e-12, TRIP_SLACK) == TRIP_NONE,
            "3e-13 of 1e-12")
    # the words' rule: the level between the tails beside the quantile, whatever the tail at it; outside them it does not hold
    require(trip_rule(1.01e-12, 0.9999987e-12, 0.98e-12, 1e-12, TRIP_SLACK) == TRIP_WORDS, "a level between the tails beside")
    require(trip_rule(0.9999e-12, 0.9998e-12, 0.9997e-12, 1e-12, TRIP_SLACK) == TRIP_NONE, "a level above every tail read")
    require(trip_rule(1.0003e-12, 1.0002e-12, 1.0001e-12, 1e-12, TRIP_SLACK) == TRIP_NONE, "a level below every tail read")
    # the end's: the uniform law's upper tail of 1e-300, four words of 2^-53 below 1 and at 1
    require(trip_rule(4.440892098500626e-16, 0.0, 0.0, 1e-300, TRIP_SLACK) == TRIP_END, "a level past the last word of the support")
    require(trip_rule(0.0, 0.0, 0.0, 1e-300, TRIP_SLACK) == TRIP_NONE, "a quantile far past the support's end")
    require(trip_rule(0.5, dv(D64_NAN), 0.5, 0.5, TRIP_SLACK) == TRIP_NONE, "a NaN at the quantile")
    require(trip_rule(dv(D64_NAN), 0.5, dv(D64_NAN), 0.5, TRIP_SLACK) == TRIP_PLAIN, "a NaN beside the quantile is no reading")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
