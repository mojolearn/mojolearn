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

The rows are the round trips, independent, across the host cores (`check_cases`); a failing row names the law's code, the level and
the side with the three tails read. Each prints a line as it begins and one as it ends. Its fault arms are in tools/identity_lanes/one_body.checks (w980)."""
from std.testing import TestSuite
from checks.native_tests.round_trip_words import (
    TRIP_END, TRIP_NONE, TRIP_PLAIN, TRIP_SLACK, TRIP_SLACK_SUMMED, TRIP_ULPS, TRIP_WORDS, beside, law_shapes, trip_rule,
)
from checks.native_tests.testsuite_cases import check_cases, require
from core.contin_d64 import (
    CONT_EXPON, CONT_LOGISTIC, CONT_NCF, CONT_NCT, CONT_NCX2, CONT_SKEWNORM, CONT_VONMISES,
)
from core.d64_pairs import pair_log, pair_log_coefficient, pair_log_core, pair_product, pair_sum
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_SIGN, D64_TWO, D64_ZERO, dadd, ddiv, dexp, dfrom_int, dlog, dmul,
    dneg, dsub, dv, dw,
)
from core.discrete_d64 import DISC_BINOM, DISC_POISSON, DISC_SF, disc_eval
from core.special_d64 import sd_ndtr_held
from core.special_dist_d64 import sx_owens_t
from core.tails_d64 import (
    d_beta_power, d_betainc, d_betaincc, d_betaincinv, d_chdtrc, d_fdtrc, d_fdtri_c, d_gamma_power, d_gamma_temme_at, d_gammainc,
    d_gammaincc, d_gammaincinv, d_log_gamma_tail, d_log_ndtr, d_normal_past_30, d_normal_sf2, d_stdtr, d_stdtrit, d_student_sf2,
)
from core.law_all import AllLaws
from core.law_codes import (
    LAW_EXPONNORM, LAW_INTEGRAL_FIRST, LAW_RICE, LAW_VONMISES_LINE, ST_DIST_COUNT, ST_GAMMA, ST_T,
)
from core.law_kinds import dist_discrete, law_code, law_row

#: the continuous laws, and the round trips of one: five levels on two sides
comptime _LAWS = 109
comptime _LEVELS = 5
comptime _TRIPS = 2 * _LEVELS


def _slack(dist: Int) -> Float64:
    """The law's flat slack: the wider one where its tail is a quadrature or a sum of many terms."""
    var row = law_row(dist)
    var summed = (row >= LAW_INTEGRAL_FIRST or row == CONT_VONMISES or row == LAW_VONMISES_LINE or row == CONT_NCT
                  or row == CONT_NCX2 or row == CONT_NCF or row == LAW_RICE or row == CONT_SKEWNORM)
    return TRIP_SLACK_SUMMED if summed else TRIP_SLACK


def _held(dist: Int) -> Bool:
    """The laws whose far tails carry their logarithm in two words (lane w982; round_trip_words.mojo `trip_slack`'s `held`): the
    standard t, chi2, f, beta and gamma laws, codes 1 to 5 (core/law_codes.mojo ST_T .. ST_GAMMA), and nct (lane w1002)."""
    return (dist >= ST_T and dist <= ST_GAMMA) or dist == law_code(CONT_NCT)


def _trip[DIST: Int](side: Int, i: Int) raises -> Int:
    """The module note's round trip of the law of code DIST on one side (1 the upper tail) at level i: the rule it passed by."""
    var s = law_shapes(DIST)
    var s1 = dw(s[0])
    var s2 = dw(s[1])
    var s3 = dw(s[2])
    var s4 = dw(s[3])
    var law = "law " + String(DIST)
    require(AllLaws.ok[DIST](s1, s2, s3, s4), law + ": the check's own shapes are outside its domain")
    var levels: List[Float64] = [1e-300, 1e-100, 1e-12, 1e-6, 0.5]
    var upper = side == 1
    var name = law + "'s " + (String("upper") if upper else String("lower")) + " tail at its quantile of " + String(levels[i])
    print("begun:", name, flush=True)  # (a line begun and not ended names the round trip that a timeout stopped)
    var q = dw(levels[i])
    var x = AllLaws.isf[DIST](q, s1, s2, s3, s4) if upper else AllLaws.ppf[DIST](q, s1, s2, s3, s4)
    var tails = List[Float64](length=3, fill=dv(D64_NAN))
    if dv(x) == dv(x):  # (a NaN has no words beside it: its three tails stay NaN, and no rule holds)
        for j in range(3):  # small-loop(the words below the quantile, at it and above it)
            var at = beside(x, (j - 1) * TRIP_ULPS)
            tails[j] = dv(AllLaws.sf[DIST](at, s1, s2, s3, s4) if upper else AllLaws.cdf[DIST](at, s1, s2, s3, s4))
    print("ended:", name, flush=True)
    var rule = trip_rule(tails[0], tails[1], tails[2], levels[i], _slack(DIST), _held(DIST))
    require(rule != TRIP_NONE, name + ", " + String(dv(x)) + ": " + String(tails[1]) + " (" + String(tails[0]) + " and "
            + String(tails[2]) + " four words of x to either side)")
    return rule


def _law_case(unit: Int) raises -> Int:
    """`_trip` of round trip `unit`: law, side and level by the place in their product; TRIP_NONE for a law on whole numbers."""
    var law = unit // _TRIPS
    var side = (unit % _TRIPS) // _LEVELS
    var level = unit % _LEVELS
    comptime for d in range(ST_DIST_COUNT):
        comptime if not dist_discrete(d):
            if law == d:
                return _trip[d](side, level)
    return TRIP_NONE


def test_every_law_round_trips() raises:
    # (a row a round trip, each on whatever core is free: one slow quantile holds back no other law's; the codes of the laws on
    # whole numbers are rows with nothing in them)
    var rules = List[Int](length=_TRIPS * ST_DIST_COUNT, fill=TRIP_NONE)  # (a row's own place: no two rows write one)
    var rp = rules.unsafe_ptr()

    def row(unit: Int) raises {imm rp}:
        rp.unsafe_store(unit, _law_case(unit))

    var failure = String("")
    try:
        check_cases("a tail at its quantile, every continuous law", _TRIPS * ST_DIST_COUNT, row)
    except problem:
        failure = String(problem)
    var total = List[Int](length=4, fill=0)
    var never_plain = String("")
    for part in range(2 * ST_DIST_COUNT):  # small-loop(the laws' two sides)
        var plain = 0
        for i in range(_LEVELS):  # small-loop(the levels)
            var rule = rules[part * _LEVELS + i]
            total[rule] += 1
            if rule == TRIP_PLAIN:
                plain += 1
        if plain == 0 and not dist_discrete(part // 2):
            never_plain += "; law " + String(part // 2) + (String(", upper") if part % 2 == 1 else String(", lower"))
    print("law_round_trips:", total[TRIP_PLAIN], "round trips by the plain rule,", total[TRIP_WORDS],
          "between the words beside the quantile,", total[TRIP_END], "at the support's end or an infinity; of", _LAWS * _TRIPS,
          "(a failing one is not counted)")
    if never_plain.byte_length() > 0:
        failure += "\n no level of a tail passed by the plain rule" + never_plain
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


# ================================================================ the far tails by hand (lane w982, audit w982a)
# A FAR TAIL HOLDS ITS LAST PLACES. Each row below is a tail of the gamma or beta family or of the normal law at about 1e-300 that
# elementary mathematics gives in closed form, read at sixteen points, against that form in a few float64 operations.
#   THE TWO BOUNDS OF A ROW, in last places (2^-52 of the value). A tail is e^L times a series or a fraction, and L holds log-gammas of
#   the shapes, one word each: the same at every point of a row, whatever the level. So a row asks
#     how far the points' errors are from the first one's (NEAR_PLACES 16: at either point the exponential one place, the series or the
#     fraction two, the product and the correction's sum one and a half, the closed form's own operations three: 8 a point);
#     how far any is from the closed form (FULL_PLACES 88: 8, and three log-gammas. core/d64_math.mojo `dlgamma` is a sum rounded in
#     steps of 2^-48, 16 places, less a logarithm rounded in the same: worked by hand at 1, 2 and 3, 16, 16 and 8 places off; at any
#     whole shape up to 14 the sum is the same word at 15, so no more than 25; at a half one they meet two at a time at 15.5).
#   A quantile read back has x's word in it and more operations of its own: BACK_PLACES 32 between the points. Its two log-gamma sums
#   are of two formulas: 5 x 25 and 32, 160 in all.
#   WHAT THE ONE-WORD LOGARITHM ANSWERED: L is some -690, whose words are 1.14e-13 apart, so each of its roundings is anywhere within 256
#   places, another at every point: one point can fall within 16 of the first one's by chance (one in sixteen), fifteen do not. (128
#   places for the Cauchy tail at 2^600, whose logarithm is -416.) Where only the last sum of L was rounded (the arm w982a-far-join)
#   the error is one constant, 248 places by hand for beta(2, 1): the second bound's.
# The fault arms: tools/identity_lanes/one_body.checks (w982, w982a).

comptime NEAR_PLACES = Float64(16.0)
comptime BACK_PLACES = Float64(32.0)
comptime FULL_PLACES = Float64(88.0)
comptime BACK_FULL_PLACES = Float64(160.0)
#: 2^-52
comptime _PLACE = Float64(2.220446049250313e-16)


def _places_off(got: D64, want: D64) -> Float64:
    """How many last places of `want` (2^-52 of it each) `got` is above it."""
    return (dv(got) - dv(want)) / dv(want) / _PLACE


def _row(got: List[D64], want: List[D64], near: Float64, full: Float64, what: String) raises:
    """The two bounds of a row (the note above). A NaN is in neither."""
    var first = _places_off(got[0], want[0])
    for j in range(len(got)):  # small-loop(a row's sixteen points)
        var off = _places_off(got[j], want[j])
        require(abs(off) <= full and abs(off - first) <= near,
                what + ", point " + String(j) + ": " + String(dv(got[j])) + ", " + String(off) + " last places from the closed form "
                + String(dv(want[j])) + " (" + String(full) + " allowed) and " + String(off - first) + " from the first point's error ("
                + String(near) + " allowed)")


def _two_to(k: Int) -> D64:
    """2^k, -1022 <= k <= 1023: the word itself."""
    return UInt64(1023 + k) << 52


def _step(base: D64, j: Int) -> D64:
    """base (1 + j / 16), exact for a power of two."""
    return dmul(base, dadd(D64_ONE, ddiv(dfrom_int(j), dfrom_int(16))))


def _last_places(got: D64, want: D64, places: Float64, what: String, j: Int) raises:
    """got is want to `places` of its last places (2^-52 of it each)."""
    require(abs(_places_off(got, want)) <= places,
            what + ", point " + String(j) + ": " + String(dv(got)) + ", not " + String(dv(want)) + " to " + String(places)
            + " last places (" + String(_places_off(got, want)) + " off)")


def test_pair_words() raises:
    # the series' coefficients of the two-word logarithm are 2 / 3, 2 / 5, .., 2 / 25, each one division
    for i in range(12):  # small-loop(the coefficients)
        require(pair_log_coefficient(i) == ddiv(D64_TWO, dfrom_int(2 * i + 3)), "pair_log's coefficient " + String(i))
    # the exact sum and product: 1 + 2^-60 is the words 1 and 2^-60; (1 + 2^-30)^2 = 1 + 2^-29 + 2^-60 is 1 + 2^-29 and 2^-60
    var low = D64_ZERO
    require(pair_sum(D64_ONE, _two_to(-60), low) == D64_ONE and low == _two_to(-60), "1 + 2^-60 in two words")
    var w = dadd(D64_ONE, _two_to(-30))
    require(pair_product(w, w, low) == dadd(D64_ONE, _two_to(-29)) and low == _two_to(-60), "(1 + 2^-30)^2 in two words")
    # log 1 is 0 and 0; the top word of a logarithm is the float64 logarithm to a last place
    require(pair_log(D64_ONE, low) == D64_ZERO and low == D64_ZERO, "log 1 in two words")
    var x15 = dfrom_int(15)
    var l15_low = D64_ZERO
    var l15 = pair_log(x15, l15_low)
    _last_places(l15, dlog(x15), 2.0, "the top word of log 15", 0)
    # log 15 = log 3 + log 5 (3 * 5 is exact), in two words: the three logarithms take three different reductions (15 = 2^4
    # 0.9375, 3 = 2^2 0.75, 5 = 2^2 1.25), so a wrong series, quotient or log 2 does not cancel. The three rests of the series are
    # 2.2e-5, 2.0e-3 and 9.2e-4 long, and the logarithm holds 1e-15 of each (core/d64_pairs.mojo's bound, 9.1 roundings): 3e-18, where
    # the one-word logarithms hold 2.2e-16 each
    var l3_low = D64_ZERO
    var l3 = pair_log(dfrom_int(3), l3_low)
    var l5_low = D64_ZERO
    var l5 = pair_log(dfrom_int(5), l5_low)
    var gap = dv(dadd(dsub(dsub(l15, l3), l5), dsub(dsub(l15_low, l3_low), l5_low)))
    require(abs(gap) <= 3e-18, "log 15 - log 3 - log 5 in two words: " + String(gap))
    # log(2^-1060) = -1060 log 2, a subnormal argument: its top word is -1060 * 0.6931471805599453 = -734.7360113935420 to a last place
    # (1.14e-13); and log(2^-1060) + log(2^1000) - log(2^-60) is 0, k alone read, to the roundings of k times log 2's low word, 2e-7:
    # 1.3e-23 each of two. (In this order the top words' sums are exact.)
    var deep = pair_log(UInt64(1) << 14, low)  # (the subnormal word 2^-1074 2^14)
    require(abs(dv(deep) + 734.736011393542) <= 1.2e-13, "log 2^-1060: " + String(dv(deep)))
    var up_low = D64_ZERO
    var up = pair_log(_two_to(1000), up_low)
    var small_low = D64_ZERO
    var small = pair_log(_two_to(-60), small_low)
    gap = dv(dadd(dsub(dadd(deep, up), small), dsub(dadd(low, up_low), small_low)))
    require(abs(gap) <= 5e-23, "log 2^-1060 + log 2^1000 - log 2^-60 in two words: " + String(gap))
    # log(1 + s) - s with its own digits at any s: -s^2 / 2 + s^3 / 3 at s = 2^-60 is the words -2^-121 and 2^-180 / 3, and at
    # s = 2^-300 the first alone; at s = 1/4 it is log 5 - log 4 less 1/4, from the two-word logarithms above
    require(pair_log_core(0, _two_to(-60), D64_ZERO, True, low) == dneg(_two_to(-121)), "log(1 + s) - s at 2^-60")
    _last_places(low, ddiv(_two_to(-180), dfrom_int(3)), 8.0, "what its word lacks at 2^-60", 0)
    require(pair_log_core(0, _two_to(-300), D64_ZERO, True, low) == dneg(_two_to(-601)), "log(1 + s) - s at 2^-300")
    var part_low = D64_ZERO
    var part = pair_log_core(0, _two_to(-2), D64_ZERO, True, part_low)
    var l4_low = D64_ZERO
    var l4 = pair_log(dfrom_int(4), l4_low)
    gap = dv(dadd(dsub(dsub(dsub(l5, l4), _two_to(-2)), part), dsub(dsub(l5_low, l4_low), part_low)))
    require(abs(gap) <= 3e-18, "log(5 / 4) - 1 / 4 two ways: " + String(gap))


def test_far_gamma_tails_by_hand() raises:
    print("begun: far gamma tails by hand", flush=True)  # (the suite's own lines come at its end; a timeout then names no test)
    var chi = List[D64]()
    var chi_hand = List[D64]()
    var upper = List[D64]()
    var upper_hand = List[D64]()
    var lower = List[D64]()
    var poisson = List[D64]()
    var lower_hand = List[D64]()
    var back = List[D64]()
    var levels = List[D64]()
    var power = List[D64]()
    var weight = List[D64]()
    var weight_hand = List[D64]()
    var square = List[D64]()
    for j in range(16):  # small-loop(the points)
        # chi2 with 2 degrees of freedom: sf(x) = Q(1, x / 2) = e^(-x / 2). At x = 1381.5 - j: e^-690.75 = 1.0259e-300 and up
        var x = dsub(dw(1381.5), dfrom_int(j))
        chi.append(d_chdtrc(D64_TWO, x))
        chi_hand.append(dexp(dneg(dmul(D64_HALF, x))))
        # gamma, a = 2: Q(2, x) = (1 + x) e^-x (one integration by parts). At x = 697.25 - j / 2: 698.25 e^-697.25 = 1.08e-300
        var g = dsub(dw(697.25), dmul(D64_HALF, dfrom_int(j)))
        upper.append(d_gammaincc(D64_TWO, g))
        upper_hand.append(dmul(dadd(D64_ONE, g), dexp(dneg(g))))
        # gamma, a = 2, the lower tail: P(2, x) = 1 - (1 + x) e^-x = x^2 / 2 - x^3 / 3 + ..; at x = 2^-498 (1 + j / 16) the second
        # term is 2e-150 of the first: x^2 / 2, 2^-997 = 7.5e-301 and up. (The Poisson law's P(X > 1) at mu = x is this.)
        var s = _step(_two_to(-498), j)
        lower.append(d_gammainc(D64_TWO, s))
        poisson.append(disc_eval[DISC_POISSON, DISC_SF](D64_ONE, s, D64_ZERO, D64_ZERO, D64_ZERO))
        lower_hand.append(dmul(D64_HALF, dmul(s, s)))
        # the prefix itself, x^2 e^-x / Gamma(2) = x^2 there, and a Poisson weight, over x: x (a noncentral mixture's walk starts from
        # the two; at the weight's own shape, 1, it is e^-x = 1)
        power.append(d_gamma_power(D64_TWO, s, D64_ONE))
        square.append(dmul(s, s))
        weight.append(d_gamma_power(D64_TWO, s, s))
        weight_hand.append(s)
        _last_places(d_gamma_power(D64_ONE, s, s), D64_ONE, FULL_PLACES, "the weight of no event at 2^-498 (1 + j / 16)", j)
        # the quantile and back: gamma(1.5)'s lower tail of 1e-300 (1 + j / 16) is at x = 1.2e-200, where one word of x is
        # 0.75 of a last place of the tail
        var q = _step(dw(1e-300), j)
        levels.append(q)
        back.append(d_gammainc(dw(1.5), d_gammaincinv(dw(1.5), q)))
    _row(chi, chi_hand, NEAR_PLACES, FULL_PLACES, "chi2(2).sf at 1381.5 - j")
    _row(upper, upper_hand, NEAR_PLACES, FULL_PLACES, "gamma(2).sf at 697.25 - j / 2")
    _row(lower, lower_hand, NEAR_PLACES, FULL_PLACES, "gamma(2).cdf at 2^-498 (1 + j / 16)")
    _row(poisson, lower_hand, NEAR_PLACES, FULL_PLACES, "poisson(2^-498 (1 + j / 16)).sf(1)")
    _row(power, square, NEAR_PLACES, FULL_PLACES, "x^2 e^-x at 2^-498 (1 + j / 16)")
    _row(weight, weight_hand, NEAR_PLACES, FULL_PLACES, "x e^-x at 2^-498 (1 + j / 16)")
    _row(back, levels, BACK_PLACES, BACK_FULL_PLACES, "gamma(1.5).cdf(ppf(1e-300 (1 + j / 16)))")


def _normal_by_hand(z: D64) -> D64:
    """Phi(-z) for 33 < z < 38, z a multiple of 1 / 4: phi(z) / z (1 - r + 3 r^2 - 15 r^3 + 105 r^4 - 945 r^5 + 10395 r^6), r = 1 / z^2 (NIST
    DLMF 7.12.1), the next term 7e-17 of it; z^2 / 2 is a multiple of 1 / 32, so the exponential is taken at the number itself."""
    var r = ddiv(D64_ONE, dmul(z, z))
    var tail = D64_ONE
    for k in range(11, 0, -2):  # small-loop(the series' six factors: 1 - r (1 - 3 r (1 - 5 r (1 - .. 11 r))))
        tail = dsub(D64_ONE, dmul(dmul(dfrom_int(k), r), tail))
    return dmul(ddiv(dmul(dw(0.3989422804014327), dexp(dneg(dmul(D64_HALF, dmul(z, z))))), z), tail)


def test_far_expansions_by_hand() raises:
    print("begun: far expansions by hand", flush=True)
    # WHERE AN EXPANSION ANSWERS THE NEAR VALUES (Temme's of the gamma law, TOMS 708's two of the beta law) the far ones are a
    # continued fraction's (audit w982a). At huge shapes the tail at z deviations is the normal law's, and z deviations are exact words:
    #   gamma, a = 2^140, x = a (1 + s), s = z 2^-70: log(1 + s) - s = -s^2 / 2 + .., so the tail is Phi(-z) to z^3 / (3 sqrt a) = 1e-17;
    #   gamma, a = 2^100, x itself the word a (1 +- z 2^-50): that term is 1.5e-11 and is given: with DLMF 8.12.3 to its first
    #     order, Q = Phi(-z) (1 + (z^2 - 1) h / (3 sqrt a)), P the same with -, h = phi(z) / Phi(-z);
    #   beta, a = b = 2^99, x = 1 / 2 - z 2^-51: a log(4 x y) = a log(1 - z^2 2^-100) = -z^2 / 2 to 1e-24;
    #   beta, a = 2^80, b = 3, y = u 2^-80, x = 1 to rounding: I_x(a, 3) is Q(3, u) = (1 + u + u^2 / 2) e^-u to u^2 / a = 4e-19. (Lane w982
    #     sent that one to the last route on the wrong side of the mean: x and the mean are both the word 1.)
    # Here the prefix's constant is log(a / 2 pi) / 2 or its like, 33 and 48, one word in steps of 2^-48 or 2^-47 as a log-gamma's sum is.
    # A one-word logarithm, or an erfc of a rounded argument, was up to 256 places off at each point, as in the note above.
    var normal = List[D64]()
    var two_sided = List[D64]()
    var twice = List[D64]()
    var hand = List[D64]()
    var above = List[D64]()
    var below = List[D64]()
    var point_above = List[D64]()
    var above_hand = List[D64]()
    var point_below = List[D64]()
    var below_hand = List[D64]()
    var symmetric = List[D64]()
    var mirrored = List[D64]()
    var large_small = List[D64]()
    var small_large = List[D64]()
    var poisson_hand = List[D64]()
    for j in range(16):  # small-loop(the points)
        var z = dsub(dfrom_int(37), ddiv(dfrom_int(j), dfrom_int(4)))  # 37, 36.75, .. 33.25: 5.7e-300 and up
        var tail = _normal_by_hand(z)
        hand.append(tail)
        normal.append(sd_ndtr_held(dneg(z)))
        two_sided.append(d_normal_sf2(z))
        twice.append(dmul(D64_TWO, tail))
        var s = dmul(z, _two_to(-70))
        above.append(d_gamma_temme_at(_two_to(140), s, True))
        below.append(d_gamma_temme_at(_two_to(140), dneg(s), False))
        var step = dmul(z, _two_to(-50))
        var a = _two_to(100)
        var ratio = ddiv(dmul(dw(0.3989422804014327), dexp(dneg(dmul(D64_HALF, dmul(z, z))))), tail)  # h
        var more = ddiv(dmul(dmul(dsub(dmul(z, z), D64_ONE), ratio), _two_to(-50)), dfrom_int(3))
        point_above.append(d_gammaincc(a, dmul(a, dadd(D64_ONE, step))))
        above_hand.append(dmul(tail, dadd(D64_ONE, more)))
        point_below.append(d_gammainc(a, dmul(a, dsub(D64_ONE, step))))
        below_hand.append(dmul(tail, dsub(D64_ONE, more)))
        var b = _two_to(99)
        var off = dmul(z, _two_to(-51))
        symmetric.append(d_betainc(b, b, dsub(D64_HALF, off), dadd(D64_HALF, off)))
        mirrored.append(d_betaincc(b, b, dadd(D64_HALF, off), dsub(D64_HALF, off)))
        var u = dsub(dfrom_int(690), dfrom_int(j))
        var y = dmul(u, _two_to(-80))
        large_small.append(d_betainc(_two_to(80), dfrom_int(3), D64_ONE, y))
        small_large.append(d_betaincc(dfrom_int(3), _two_to(80), y, D64_ONE))
        poisson_hand.append(dmul(dadd(dadd(D64_ONE, u), dmul(D64_HALF, dmul(u, u))), dexp(dneg(u))))
    _row(normal, hand, NEAR_PLACES, NEAR_PLACES, "the normal lower tail at -37 + j / 4")
    _row(two_sided, twice, NEAR_PLACES, NEAR_PLACES, "the normal two-sided tail at 37 - j / 4")
    _row(above, hand, NEAR_PLACES, FULL_PLACES, "gamma(2^140)'s upper tail from its offset")
    _row(below, hand, NEAR_PLACES, FULL_PLACES, "gamma(2^140)'s lower tail from its offset")
    _row(point_above, above_hand, NEAR_PLACES, FULL_PLACES, "gamma(2^100)'s upper tail")
    _row(point_below, below_hand, NEAR_PLACES, FULL_PLACES, "gamma(2^100)'s lower tail")
    _row(symmetric, hand, NEAR_PLACES, FULL_PLACES, "beta(2^99, 2^99)'s lower tail")
    _row(mirrored, hand, NEAR_PLACES, FULL_PLACES, "beta(2^99, 2^99)'s upper tail")
    _row(large_small, poisson_hand, NEAR_PLACES, FULL_PLACES, "beta(2^80, 3)'s lower tail at 1 - u 2^-80")
    _row(small_large, poisson_hand, NEAR_PLACES, FULL_PLACES, "beta(3, 2^80)'s upper tail at u 2^-80")
    # THE FAR LOGARITHM OF A LOWER TAIL at a large shape, a = 2^50 at x = a (1 - s), s = 2^-18: z = s sqrt a = 128 deviations.
    # a (log(1 - s) + s) = -(2^13 + 2^-4 / 3 + 2^-24) = -8192.0208333929; less log(2 pi) / 2 = 0.9189385332 and log 128 = 4.8520302639; plus
    # log(1 - r + 3 r^2 - 15 r^3) = -0.0000610256, r = 1 / z^2 = 2^-14: -8197.7918632 to 2e-8. To the twelfth place: 8192.020833392938 +
    # 0.918938533205 + 4.852030263920 + 0.000061025843 = 8197.791863215906, less 1 / (a s) = 2^-32 = 2.33e-10 (the integral of
    # t^(a - 1) e^-t ends on 1 / (a s - 1), not 1 / (a s)): -8197.791863215673. (Its series was cut at 200,000 terms, where a term is
    # still e^-0.76 of the first: 0.47 off. Lane w1154: the value stood here rounded in its seventh place, 1.6e-8 off, and was asked to
    # 1e-8; now to 1e-10, some fifty words of the logarithm.)
    var level = d_log_gamma_tail[False](_two_to(50), dmul(_two_to(50), dsub(D64_ONE, _two_to(-18))))
    require(abs(dv(level) + 8197.791863215673) <= 1e-10,
            "log P(2^50, 2^50 (1 - 2^-18)): " + String(dv(level)) + ", not -8197.791863215673")


def test_far_beta_tails_by_hand() raises:
    print("begun: far beta tails by hand", flush=True)
    var beta_low = List[D64]()
    var beta_up = List[D64]()
    var beta_hand = List[D64]()
    var step_got = List[D64]()
    var step_hand = List[D64]()
    var t2_got = List[D64]()
    var t2_hand = List[D64]()
    var t4_got = List[D64]()
    var t4_hand = List[D64]()
    var cauchy = List[D64]()
    var cauchy_hand = List[D64]()
    var f_got = List[D64]()
    var f_hand = List[D64]()
    var ncf = List[D64]()
    var ncf_hand = List[D64]()
    var binom = List[D64]()
    var binom_hand = List[D64]()
    var levels = List[D64]()
    var beta_back = List[D64]()
    var t_back = List[D64]()
    var f_back = List[D64]()
    for j in range(16):  # small-loop(the points)
        var s = _step(_two_to(-498), j)
        var square = dmul(s, s)
        beta_hand.append(square)
        # beta(2, 1): I_x(2, 1) = x^2 (the density is 2 x). At x = 2^-498 (1 + j / 16): 2^-996 = 1.5e-300 and up
        beta_low.append(d_betainc(D64_TWO, D64_ONE, s, dsub(D64_ONE, s)))
        # beta(1, 2), the upper tail: 1 - I_x(1, 2) = (1 - x)^2 (the density is 2 (1 - x)), at 1 - x = that same s
        beta_up.append(d_betaincc(D64_ONE, D64_TWO, D64_ONE, s))
        # the prefix itself, x^2 (1 - x) / B(2, 1) = 2 x^2 there (the step ncf's walk starts from)
        step_got.append(d_beta_power(D64_TWO, D64_ONE, s, dsub(D64_ONE, s)))
        step_hand.append(dmul(D64_TWO, square))
        # Student, 2 degrees of freedom: P(|T| > t) = 1 - t / sqrt(2 + t^2) = 1 / t^2 - 3 / (2 t^4) + ..; at t = 2^498 (1 + j / 16)
        # the second term is 1e-300 of the first: 1 / t^2
        var t = _step(_two_to(498), j)
        t2_got.append(d_student_sf2(D64_TWO, t))
        t2_hand.append(ddiv(D64_ONE, dmul(t, t)))
        # Student, 4 degrees of freedom: P(|T| > t) = I_x(2, 1/2), x = 4 / (4 + t^2), whose leading term is x^2 / (2 B(2, 1/2)) =
        # 3 x^2 / 8 (B(2, 1/2) = Gamma(2) Gamma(1/2) / Gamma(5/2) = 4 / 3) = 6 / t^4, the next one 1e-149 of it. At
        # t = 2^249 (1 + j / 16): 6 2^-996 = 9e-300 and up
        var u = _step(_two_to(249), j)
        var u2 = dmul(u, u)
        t4_got.append(d_student_sf2(dfrom_int(4), u))
        t4_hand.append(ddiv(dfrom_int(6), dmul(u2, u2)))
        # Student, 1 degree of freedom (Cauchy): P(|T| > t) = (2 / pi) atan(1 / t) = 2 / (pi t) past the float64 range of
        # t^2, where the tail is its leading power (`d_student_ask`): at t = 2^600 (1 + j / 16), 1.5e-181 and down
        var c = _step(_two_to(600), j)
        cauchy.append(d_student_sf2(D64_ONE, c))
        cauchy_hand.append(ddiv(D64_TWO, dmul(dw(3.141592653589793), c)))
        # F(2, 4): sf(x) = (1 + x / 2)^-2 (F(2, m).sf is (1 + 2 x / m)^(-m / 2)); at x = 2^499 (1 + j / 16) the 1 is lost in
        # x / 2: (x / 2)^-2, 2^-996 and down
        var f = _step(_two_to(499), j)
        var h = dmul(D64_HALF, f)
        f_got.append(d_fdtrc(D64_TWO, dfrom_int(4), f))
        f_hand.append(ddiv(D64_ONE, dmul(h, h)))
        # ncf(4, 2, nc = 2): sum_j W(j) I_u(2 + j, 1), W the Poisson weights of mean 1 and u = 4 x / (4 x + 2) = 2 x at a tiny x: W(0) u^2 =
        # 4 x^2 / e, the next term of the order x of it
        ncf.append(AllLaws.cdf[law_code(CONT_NCF)](s, dfrom_int(4), D64_TWO, D64_TWO, D64_ZERO))
        ncf_hand.append(ddiv(dmul(dfrom_int(4), square), dw(2.718281828459045)))
        # binom(4, p): P(X > 3) = P(X = 4) = p^4; at p = 2^-249 (1 + j / 16): 2^-996 = 1.5e-300 and up
        var p = _step(_two_to(-249), j)
        var p2 = dmul(p, p)
        binom.append(disc_eval[DISC_BINOM, DISC_SF](dfrom_int(3), dfrom_int(4), p, D64_ZERO, D64_ZERO))
        binom_hand.append(dmul(p2, p2))
        # the quantiles and back, at the level 1e-300 (1 + j / 16). beta(1.5, 2.5)'s lower tail is at x = 1e-200, the leading
        # power x^1.5: a word of x is 0.75 of a last place of the tail. t(1.5)'s lower tail is at t = -1e200 and f(1.5, 2.5)'s
        # upper tail at 1e240: the shapes' log-gammas, one word each, are in the quantile and in the tail by two formulas
        var q = _step(dw(1e-300), j)
        levels.append(q)
        var b = d_betaincinv(dw(1.5), dw(2.5), q)
        beta_back.append(d_betainc(dw(1.5), dw(2.5), b, dsub(D64_ONE, b)))
        t_back.append(d_stdtr(dw(1.5), d_stdtrit(dw(1.5), q)))
        f_back.append(d_fdtrc(dw(1.5), dw(2.5), d_fdtri_c(dw(1.5), dw(2.5), q)))
    _row(beta_low, beta_hand, NEAR_PLACES, FULL_PLACES, "beta(2, 1).cdf at 2^-498 (1 + j / 16)")
    _row(beta_up, beta_hand, NEAR_PLACES, FULL_PLACES, "beta(1, 2).sf at 1 - 2^-498 (1 + j / 16)")
    _row(step_got, step_hand, NEAR_PLACES, FULL_PLACES, "x^2 (1 - x) / B(2, 1) at 2^-498 (1 + j / 16)")
    _row(t2_got, t2_hand, NEAR_PLACES, FULL_PLACES, "t(2): P(|T| > 2^498 (1 + j / 16))")
    _row(t4_got, t4_hand, NEAR_PLACES, FULL_PLACES, "t(4): P(|T| > 2^249 (1 + j / 16))")
    _row(cauchy, cauchy_hand, NEAR_PLACES, FULL_PLACES, "t(1): P(|T| > 2^600 (1 + j / 16))")
    _row(f_got, f_hand, NEAR_PLACES, FULL_PLACES, "f(2, 4).sf at 2^499 (1 + j / 16)")
    _row(ncf, ncf_hand, NEAR_PLACES, FULL_PLACES, "ncf(4, 2, 2).cdf at 2^-498 (1 + j / 16)")
    _row(binom, binom_hand, NEAR_PLACES, FULL_PLACES, "binom(4, 2^-249 (1 + j / 16)).sf(3)")
    _row(beta_back, levels, BACK_PLACES, BACK_FULL_PLACES, "beta(1.5, 2.5).cdf(ppf(1e-300 (1 + j / 16)))")
    _row(t_back, levels, BACK_PLACES, BACK_FULL_PLACES, "t(1.5).cdf(ppf(1e-300 (1 + j / 16)))")
    _row(f_back, levels, BACK_PLACES, BACK_FULL_PLACES, "f(1.5, 2.5).sf(isf(1e-300 (1 + j / 16)))")


#: nct's rows (lane w1002): its tail is a sum of some sixty nodes, each an exponential times Phi(z) e^(z^2 / 2), so a point's own error
#: is twice a prefix's; between the points 32 last places, 7e-15, where one word of the level was off by up to 256 at each
comptime NCT_PLACES = Float64(32.0)


def _nct_two(t: D64, nc: D64, r: D64, share: D64) -> D64:
    """nct's P(T <= t) at two degrees of freedom, t > 0. s = sqrt(V / 2) has the density 2 s e^(-s^2), and by parts
        E Phi(t s - nc) = Phi(-nc) + t / sqrt(2 pi) integral_0^inf e^(-(t s - nc)^2 / 2 - s^2) ds
                        = Phi(-nc) + r e^(-nc^2 / (2 + t^2)) Phi(nc r),   r = t / sqrt(2 + t^2)
    (the square completed at s = t nc / (2 + t^2)). `share` = nc^2 / (2 + t^2): the caller's rows take a t whose 2 + t^2 is a square,
    so r and the share are exact quotients."""
    return dadd(sd_ndtr_held(dneg(nc)), dmul(dmul(r, dexp(dneg(share))), sd_ndtr_held(dmul(nc, r))))


def test_nct_tails_by_hand() raises:
    comptime NCT = law_code(CONT_NCT)
    print("begun: nct's tails by hand", flush=True)
    var upper = List[D64]()
    var upper_hand = List[D64]()
    var lower = List[D64]()
    var mirror = List[D64]()
    var lower_hand = List[D64]()
    var levels = List[D64]()
    var back = List[D64]()
    for j in range(16):  # small-loop(the points)
        # THE UPPER TAIL, nc = 1: 1 less `_nct_two` at a large t, r = 1 - 1 / t^2 + ..: (2 Phi(1) + phi(1)) / t^2, the next term 1e-300 of
        # it. 2 * 0.8413447460685429486 + 0.2419707245191433498 = 1.924660216656229247. At t = 2^498 (1 + j / 16): 2.9e-300 and down
        var t = _step(_two_to(498), j)
        upper.append(AllLaws.sf[NCT](t, D64_TWO, D64_ONE, D64_ZERO, D64_ZERO))
        upper_hand.append(ddiv(dw(1.924660216656229247), dmul(t, t)))
        # THE LOWER TAIL at t = 1/2: 2 + t^2 = (3/2)^2, r = 1/3, and at nc = 3 k / 2 the share is k^2: e^(-k^2) / 3 times Phi(k / 2), which is
        # 1 to 1e-28 from k = 22 on, beside Phi(-nc), e^-60 of it. At k = 26.25 - j / 4 (k^2 a multiple of 1/16): 1.8e-300 and up
        var k = dsub(dw(26.25), ddiv(dfrom_int(j), dfrom_int(4)))
        var nc = dmul(dw(1.5), k)
        var square = dmul(k, k)
        lower.append(AllLaws.cdf[NCT](D64_HALF, D64_TWO, nc, D64_ZERO, D64_ZERO))
        mirror.append(AllLaws.sf[NCT](dneg(D64_HALF), D64_TWO, dneg(nc), D64_ZERO, D64_ZERO))
        lower_hand.append(ddiv(dexp(dneg(square)), dfrom_int(3)))
        # its logarithm, -k^2 - log 3 (log 3 = 1.0986122886681098): one word of it is right to its own last places
        _last_places(AllLaws.log_tail[NCT, True](D64_HALF, D64_TWO, nc, D64_ZERO, D64_ZERO), dsub(dneg(square), dw(1.0986122886681098)),
                     4.0, "log nct(2, 1.5 (26.25 - j / 4)).cdf(1 / 2)", j)
        var q = _step(dw(1e-300), j)
        levels.append(q)
        back.append(AllLaws.sf[NCT](AllLaws.isf[NCT](q, D64_TWO, D64_ONE, D64_ZERO, D64_ZERO), D64_TWO, D64_ONE, D64_ZERO, D64_ZERO))
        # THE STEP OF Phi (core/contin_d64.mojo's note above `_nct_upper`): t = 1 / d - d / 2 has 2 + t^2 = w^2, w = 1 / d + d / 2; at d = 2^-i,
        # nc = c w, the share is c^2 and r = t / w. At c = 5/4 the upper tail's peak is at s = 1, inside Phi = 1, and the step stands at
        # log s = log(5/4) = 0.223 between two nodes a tenth apart, 0.2 and 0.3: a rule of the peak's own step counts the density to
        # 0.25, 0.027 * 2 s^2 e^(-s^2) = 0.017 too much of 0.79 at a large nc. i = 1, 4, .., 22: nc from 1.1 to 5.2e6 (t and nc are exact, 48
        # bits), on both sides of nc = 40, from where the rule is bent about the jump, and past 5e4 df, where it answered NaN
        var d = _two_to(-(1 + 3 * (j % 8)))
        var c = D64_HALF if j < 8 else dw(1.25)
        var over = ddiv(D64_ONE, d)
        var half = dmul(D64_HALF, d)
        var at = dsub(over, half)
        var w = dadd(over, half)
        var want = _nct_two(at, dmul(c, w), ddiv(at, w), dmul(c, c))
        _last_places(AllLaws.cdf[NCT](at, D64_TWO, dmul(c, w), D64_ZERO, D64_ZERO), want, FULL_PLACES, "nct(2, c w).cdf beside its centre", j)
        _last_places(AllLaws.sf[NCT](at, D64_TWO, dmul(c, w), D64_ZERO, D64_ZERO), dsub(D64_ONE, want), FULL_PLACES,
                     "nct(2, c w).sf beside its centre", j)
    _row(upper, upper_hand, NCT_PLACES, FULL_PLACES, "nct(2, 1).sf at 2^498 (1 + j / 16)")
    _row(lower, lower_hand, NCT_PLACES, FULL_PLACES, "nct(2, 1.5 k).cdf at 1 / 2, k = 26.25 - j / 4")
    _row(mirror, lower_hand, NCT_PLACES, FULL_PLACES, "nct(2, -1.5 k).sf at -1 / 2, k = 26.25 - j / 4")
    _row(back, levels, NCT_PLACES, FULL_PLACES, "nct(2, 1).sf(isf(1e-300 (1 + j / 16)))")


def _nct_both(t: D64, df: D64, nc: D64, low: Float64, high: Float64, places: Float64, what: String) raises:
    """nct's two tails at t against the hand values `low` and `high`, and the same two by reflection, P(T > -t; -nc) = P(T < t; nc)."""
    comptime NCT = law_code(CONT_NCT)
    _last_places(AllLaws.cdf[NCT](t, df, nc, D64_ZERO, D64_ZERO), dw(low), places, what + ", cdf", 0)
    _last_places(AllLaws.sf[NCT](t, df, nc, D64_ZERO, D64_ZERO), dw(high), places, what + ", sf", 0)
    _last_places(AllLaws.sf[NCT](dneg(t), df, dneg(nc), D64_ZERO, D64_ZERO), dw(low), places, what + ", sf of the mirror", 0)
    _last_places(AllLaws.cdf[NCT](dneg(t), df, dneg(nc), D64_ZERO, D64_ZERO), dw(high), places, what + ", cdf of the mirror", 0)


def test_nct_ends_by_hand() raises:
    """The ends of nct's parameter ranges (audit w1002a)."""
    comptime NCT = law_code(CONT_NCT)
    print("begun: nct's ends by hand", flush=True)
    # t = 0: P(T <= 0) = P(Z <= -nc) at any df. Phi(-1) = 0.15865525393145705142
    _nct_both(D64_ZERO, dw(7.0), D64_ONE, 0.15865525393145705142, 0.84134474606854294858, 8.0, "nct(7, 1) at 0")
    # nc = 0 is Student's law: one degree of freedom, 1/2 + atan(1) / pi = 3/4 at 1; two, 1/2 + t / (2 sqrt(2 + t^2)) = 1/2 + 1/6 at 1/2
    _nct_both(D64_ONE, D64_ONE, D64_ZERO, 0.75, 0.25, 16.0, "nct(1, 0) at 1")
    _nct_both(D64_HALF, D64_TWO, D64_ZERO, 0.66666666666666666667, 0.33333333333333333333, 16.0, "nct(2, 0) at 1 / 2")
    # and far out Cauchy's tail 1 / (pi t) (the next term t^-2 of it): 1 / pi = 0.31830988618379067154 at t = 2^900
    _last_places(AllLaws.sf[NCT](_two_to(900), D64_ONE, D64_ZERO, D64_ZERO, D64_ZERO),
                 dmul(dw(0.31830988618379067154), _two_to(-900)), NCT_PLACES, "nct(1, 0).sf at 2^900", 0)
    # A LARGE df: s = 1 + x with E x = -1 / (4 df) and E x^2 = 1 / (2 df), so P(T > t) = Phi(z) + t phi(z) (1 - t z) / (4 df) + O(df^-2), z = nc - t.
    # nc = 1, t = 2, df = 1e12: 0.15865525393145705142 + 1.5 * 0.24197072451914334980 * 1e-12 = 0.15865525393182000751; the normal law
    # alone is 1e4 last places from it
    _nct_both(D64_TWO, dw(1e12), D64_ONE, 0.84134474606817999249, 0.15865525393182000751, 32.0, "nct(1e12, 1) at 2")
    # A TINY df: s is 0 but for a share of the law of some df log(1 / df), so the tails are Phi(-+nc) whatever t is: Phi(-3 / 2) =
    # 0.066807201268858057 (the lower end's terms fall by e^(-df / 8) from node to node: NaN before)
    _nct_both(D64_TWO, dw(1e-300), dw(1.5), 0.066807201268858057, 0.93319279873114194, 32.0, "nct(1e-300, 3 / 2) at 2")
    # A TINY df AND A LARGE nc: Phi(t s - nc) is 0 up to s = nc / t and 1 past it (its own width moves the tail by nc^-2 of it), and
    # P(s > nc / t) = P(chi2 / 2 > x) = a E1(x) (1 + O(a log a)), a = df / 2, x = a (nc / t)^2. df = 2e-30, nc = 1e12: at t = 1e-3 x = 1 and
    # E1(1) = 0.21938393439552027368; at t = 1 x = 1e-6 and E1(x) = -0.57721566490153286 + 13.815510557964274 + 1e-6 - 2.5e-13 =
    # 13.238295893062491
    _nct_both(dw(1e-3), dw(2e-30), dw(1e12), 2.1938393439552027e-31, 1.0, 48.0, "nct(2e-30, 1e12) at 1e-3")
    _nct_both(D64_ONE, dw(2e-30), dw(1e12), 1.3238295893062491e-29, 1.0, 48.0, "nct(2e-30, 1e12) at 1")
    # A SMALL df in between, t <= nc: the two tails are two integrals, whose sum is 1
    for j in range(16):  # small-loop(the points)
        var df = D64_TWO
        for _ in range(2 + j % 8):  # small-loop(powers of ten)
            df = ddiv(df, dfrom_int(10))
        var nc = dfrom_int(3 if j < 8 else 12)
        _last_places(dadd(AllLaws.cdf[NCT](D64_TWO, df, nc, D64_ZERO, D64_ZERO), AllLaws.sf[NCT](D64_TWO, df, nc, D64_ZERO, D64_ZERO)),
                     D64_ONE, 32.0, "nct(2 10^-k, nc).cdf + sf at 2", j)
    # the far end of the numbers: an answer in [0, 1], and the logarithm's leading term -a (nc / t)^2 where a s^2 is out of range
    for j in range(8):  # small-loop(the corners)
        var t = dw(1e-300) if j % 2 == 0 else dw(1e300)
        var df = dw(1e-280) if (j // 2) % 2 == 0 else dw(1e300)
        var nc = dw(60.0) if j < 4 else dw(1e300)
        var below = dv(AllLaws.cdf[NCT](t, df, nc, D64_ZERO, D64_ZERO))
        var above = dv(AllLaws.sf[NCT](t, df, nc, D64_ZERO, D64_ZERO))
        require(below >= 0.0 and below <= 1.0 and above >= 0.0 and above <= 1.0 and abs(below + above - 1.0) <= 1e-14,
                "nct at a corner of its range, " + String(j) + ": " + String(below) + " and " + String(above))


def test_huge_noncentralities_by_hand() raises:
    """ncx2 and ncf where their mixtures have millions of terms (audit w1002a; core/contin_d64.mojo HUGE NONCENTRALITIES). With d and k whole
    numbers whose squares are float64 numbers, X = (Z + d)^2 is ncx2 at one degree of freedom, so P(X > (d + t)^2) = Phi(-t) + Phi(-2 d - t) and
    P(X <= (d - t)^2) = Phi(-t), the other term 0; at three degrees the tails are Phi(-t) +- phi(t) / d (by parts over the third normal)."""
    comptime NCX2 = law_code(CONT_NCX2)
    comptime NCF = law_code(CONT_NCF)
    print("begun: huge noncentralities by hand", flush=True)
    var three = dfrom_int(3)
    for j in range(16):  # small-loop(the points)
        # nc = 2^50 = 1.13e15 at t = 1, 3, .., 31, and nc = 1e18 at t = 0, 16 and 32 (1e9 + 32 has 26 bits, its square 52)
        var t = dfrom_int(2 * j + 1)
        var d = _two_to(25)
        var nc = dmul(d, d)
        var up = dadd(d, t)
        var down = dsub(d, t)
        var want = sd_ndtr_held(dneg(t))
        var density = dmul(dexp(dneg(dmul(D64_HALF, dmul(t, t)))), dw(0.39894228040143267794))
        var x_up = dmul(up, up)
        var x_down = dmul(down, down)
        _last_places(AllLaws.sf[NCX2](x_up, D64_ONE, nc, D64_ZERO, D64_ZERO), want, NCT_PLACES, "ncx2(1, 2^50).sf", j)
        _last_places(AllLaws.cdf[NCX2](x_down, D64_ONE, nc, D64_ZERO, D64_ZERO), want, NCT_PLACES, "ncx2(1, 2^50).cdf", j)
        _last_places(AllLaws.sf[NCX2](x_up, three, nc, D64_ZERO, D64_ZERO), dadd(want, ddiv(density, d)), FULL_PLACES, "ncx2(3, 2^50).sf", j)
        _last_places(AllLaws.cdf[NCX2](x_down, three, nc, D64_ZERO, D64_ZERO), dsub(want, ddiv(density, d)), FULL_PLACES,
                     "ncx2(3, 2^50).cdf", j)
        # the density phi(t) / (2 sqrt x): -t^2 / 2 - log sqrt(2 pi) - log(2 (d + t)), 0.91893853320467274178 the second
        _last_places(AllLaws.logpdf[NCX2](x_up, D64_ONE, nc, D64_ZERO, D64_ZERO),
                     dneg(dadd(dadd(dmul(D64_HALF, dmul(t, t)), dw(0.91893853320467274178)), dlog(dadd(up, up)))), 16.0,
                     "ncx2(1, 2^50).logpdf", j)
        if j < 3:
            var far = dfrom_int(16 * j)
            var d9 = dw(1e9)
            var there = sd_ndtr_held(dneg(far))
            var above = dadd(d9, far)
            var under = dsub(d9, far)
            _last_places(AllLaws.sf[NCX2](dmul(above, above), D64_ONE, dw(1e18), D64_ZERO, D64_ZERO), there, NCT_PLACES, "ncx2(1, 1e18).sf", j)
            _last_places(AllLaws.cdf[NCX2](dmul(under, under), D64_ONE, dw(1e18), D64_ZERO, D64_ZERO), there, NCT_PLACES,
                         "ncx2(1, 1e18).cdf", j)
    # nc = 1e15 with df = 2e15, at the mean 3e15: 1/2 - phi(0) (the third cumulant, 24 nc + 8 df, over 6 S^3), S^2 = 4 nc + 2 df = 8e15:
    # 4e16 / 6 / S^3 = (5 / 6) / S
    var skew = ddiv(dw(0.39894228040143267794 * 5.0 / 6.0), dw(89442719.099991587856))
    _last_places(AllLaws.sf[NCX2](dw(3e15), dw(2e15), dw(1e15), D64_ZERO, D64_ZERO), dsub(D64_HALF, skew), 8.0, "ncx2(2e15, 1e15).sf at its mean", 0)
    # a tail far below the float64 range: sqrt x = d / 2, log Phi(-2^24)
    var half = _two_to(24)
    _last_places(AllLaws.log_tail[NCX2, True](dmul(half, half), D64_ONE, _two_to(50), D64_ZERO, D64_ZERO), d_log_ndtr(dneg(half)), 8.0,
                 "log ncx2(1, 2^50).cdf(2^48)", 0)
    # NCF at dfn = dfd = 2: Y / 2 is exponential, so P(F <= x) = E e^(-X / w) = w / (w + 2) e^(-nc / (w + 2)), w = 2 x. At w + 2 = 2^m nc it is
    # (1 - 2 / (2^m nc)) e^(-2^-m)
    for m in range(-5, 3):  # small-loop(the places)
        var nc = _two_to(50)
        var place = _two_to(50 + m)
        var x = dsub(dmul(D64_HALF, place), D64_ONE)
        var want = dmul(dsub(D64_ONE, ddiv(D64_TWO, place)), dexp(dneg(_two_to(-m))))
        _last_places(AllLaws.cdf[NCF](x, D64_TWO, D64_TWO, nc, D64_ZERO), want, FULL_PLACES, "ncf(2, 2, 2^50).cdf", m)
        _last_places(AllLaws.sf[NCF](x, D64_TWO, D64_TWO, nc, D64_ZERO), dsub(D64_ONE, want), FULL_PLACES, "ncf(2, 2, 2^50).sf", m)
    _last_places(AllLaws.cdf[NCF](dw(5e17), D64_TWO, D64_TWO, dw(1e18), D64_ZERO), dw(0.36787944117144232160), FULL_PLACES,
                 "ncf(2, 2, 1e18).cdf(5e17)", 0)
    # its density there, 2 (2 / (w + 2)^2 + w nc / (w + 2)^3) e^(-nc / (w + 2)) = 2 / (nc e) at w + 2 = nc: -49 log 2 - 1 at nc = 2^50
    _last_places(AllLaws.logpdf[NCF](dsub(_two_to(49), D64_ONE), D64_TWO, D64_TWO, _two_to(50), D64_ZERO), dw(-34.964211847437320), 16.0,
                 "ncf(2, 2, 2^50).logpdf", 0)
    # past 2^98 the one term j = nc / 2: at nc = 2^120 and w = nc still 1 / e
    _last_places(AllLaws.cdf[NCF](_two_to(119), D64_TWO, D64_TWO, _two_to(120), D64_ZERO), dw(0.36787944117144232160), FULL_PLACES,
                 "ncf(2, 2, 2^120).cdf(2^119)", 0)


def test_the_normal_tail_of_a_datum() raises:
    """The laws and functions whose far answer is the normal tail at the caller's own number hold its last places (audit w1002a), against
    the other form of that tail, Mills' series past 30 (erfc at the rounded x / sqrt 2 alone is off by up to x^2 2^-53, 1.1e-13):
    exponnorm at K = 2^-60, P(X > x) = Phi(-x) + phi(x) / (2^60 - x) (..), whose second term is 3e-17 of the first at x = 31; and Owen's
    T(h, a) = Phi(-h) / 2 where e^(-a^2 h^2 / 2) is 0."""
    for j in range(16):  # small-loop(the points)
        var x = dadd(dw(30.5), ddiv(dfrom_int(j), dfrom_int(3)))
        var want = d_normal_past_30(x, D64_ONE)
        _last_places(AllLaws.sf[law_code(LAW_EXPONNORM)](x, _two_to(-60), D64_ZERO, D64_ZERO, D64_ZERO), want, NCT_PLACES,
                     "exponnorm(2^-60).sf", j)
        _last_places(sx_owens_t(x, dw(1e6)), dmul(D64_HALF, want), NCT_PLACES, "owens_t(h, 1e6)", j)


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
