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
from core.d64_pairs import pair_log, pair_log_coefficient, pair_product, pair_sum
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_SIGN, D64_TWO, D64_ZERO, dadd, ddiv, dexp, dfrom_int, dlog, dmul,
    dneg, dsub, dv, dw,
)
from core.discrete_d64 import DISC_BINOM, DISC_POISSON, DISC_SF, disc_eval
from core.tails_d64 import (
    d_betainc, d_betaincc, d_betaincinv, d_chdtrc, d_fdtrc, d_fdtri_c, d_gammainc, d_gammaincc, d_gammaincinv, d_stdtr, d_stdtrit,
    d_student_sf2,
)
from core.law_all import AllLaws
from core.law_codes import (
    LAW_INTEGRAL_FIRST, LAW_IRWINHALL, LAW_KSONE, LAW_KSTWO, LAW_LEVY_STABLE, LAW_NORMINVGAUSS, LAW_RICE, LAW_SKEWCAUCHY,
    LAW_STUDENTIZED_RANGE, LAW_TRAPEZOID, LAW_TRUNCWEIBULL_MIN, LAW_VONMISES_LINE, LAW_WRAPCAUCHY, ST_DIST_COUNT, ST_GAMMA, ST_T,
    dist_discrete, law_code, law_row,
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


def _held(dist: Int) -> Bool:
    """The laws whose far tails carry their logarithm in two words (lane w982; round_trip_words.mojo `trip_slack`'s `held`): the
    standard t, chi2, f, beta and gamma laws, codes 1 to 5 (core/law_codes.mojo ST_T .. ST_GAMMA)."""
    return dist >= ST_T and dist <= ST_GAMMA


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
            var rule = trip_rule(read[0], read[1], read[2], levels[i], flat, _held(DIST))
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


# ================================================================ the far tails by hand (lane w982)
# A FAR TAIL HOLDS ITS LAST PLACES. Each row below is a tail of the gamma or beta family at about 1e-300 that elementary
# mathematics gives in closed form, read at sixteen points a sixteenth apart, against that form in a few float64 operations.
# WHY SIXTEEN POINTS: the fault these rows are for is a prefix's logarithm carried in one word (core/tails_d64.mojo's note at
# its imports), and the rounding of one word of a logarithm of -690 is anywhere within 5.7e-14 of the tail, 256 of its last
# places, a different amount at every point. One point can fall within the row's few last places by chance (one in sixteen
# for 16 of them); sixteen do not (16^-16). The fault arms: tools/identity_lanes/one_body.checks (w982).


def _two_to(k: Int) -> D64:
    """2^k, -1022 <= k <= 1023: the word itself."""
    return UInt64(1023 + k) << 52


def _step(base: D64, j: Int) -> D64:
    """base (1 + j / 16), exact for a power of two."""
    return dmul(base, dadd(D64_ONE, ddiv(dfrom_int(j), dfrom_int(16))))


def _last_places(got: D64, want: D64, places: Float64, what: String, j: Int) raises:
    """got is want to `places` of its last places (2^-52 of it each)."""
    require(abs(dv(got) - dv(want)) <= places * 2.220446049250313e-16 * abs(dv(want)),
            what + ", point " + String(j) + ": " + String(dv(got)) + ", not " + String(dv(want)) + " to " + String(places)
            + " last places (" + String((dv(got) - dv(want)) / dv(want)) + " of it off)")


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
    # 0.9375, 3 = 2^2 0.75, 5 = 2^2 1.25), so a wrong series, quotient or log 2 does not cancel. 2.708 to 1e-17 of it: the
    # one-word logarithms hold 2.2e-16 of it each
    var l3_low = D64_ZERO
    var l3 = pair_log(dfrom_int(3), l3_low)
    var l5_low = D64_ZERO
    var l5 = pair_log(dfrom_int(5), l5_low)
    var gap = dv(dadd(dsub(dsub(l15, l3), l5), dsub(dsub(l15_low, l3_low), l5_low)))
    require(abs(gap) <= 3e-17, "log 15 - log 3 - log 5 in two words: " + String(gap))
    # log(2^-1060) = -1060 log 2, a subnormal argument: its top word is -1060 * 0.6931471805599453 = -734.7360113935420 to a last place
    var deep = pair_log(UInt64(1) << 14, low)  # (the subnormal word 2^-1074 2^14)
    require(abs(dv(deep) + 734.736011393542) <= 2.5e-13, "log 2^-1060: " + String(dv(deep)))


def test_far_gamma_tails_by_hand() raises:
    for j in range(16):  # small-loop(the points)
        # chi2 with 2 degrees of freedom: sf(x) = Q(1, x / 2) = e^(-x / 2). At x = 1381.5 - j: e^-690.75 = 1.0259e-300 and up
        var x = dsub(dw(1381.5), dfrom_int(j))
        _last_places(d_chdtrc(D64_TWO, x), dexp(dneg(dmul(D64_HALF, x))), 16.0, "chi2(2).sf at 1381.5 - j", j)
        # gamma, a = 2: Q(2, x) = (1 + x) e^-x (one integration by parts). At x = 697.25 - j / 2: 698.25 e^-697.25 = 1.08e-300
        var g = dsub(dw(697.25), dmul(D64_HALF, dfrom_int(j)))
        _last_places(d_gammaincc(D64_TWO, g), dmul(dadd(D64_ONE, g), dexp(dneg(g))), 16.0, "gamma(2).sf at 697.25 - j / 2", j)
        # gamma, a = 2, the lower tail: P(2, x) = 1 - (1 + x) e^-x = x^2 / 2 - x^3 / 3 + ..; at x = 2^-498 (1 + j / 16) the second
        # term is 2e-150 of the first: x^2 / 2, 2^-997 = 7.5e-301 and up. (The Poisson law's P(X > 1) at mu = x is this.)
        var s = _step(_two_to(-498), j)
        var half_square = dmul(D64_HALF, dmul(s, s))
        _last_places(d_gammainc(D64_TWO, s), half_square, 16.0, "gamma(2).cdf at 2^-498 (1 + j / 16)", j)
        _last_places(disc_eval[DISC_POISSON, DISC_SF](D64_ONE, s, D64_ZERO, D64_ZERO, D64_ZERO), half_square, 16.0,
                     "poisson(2^-498 (1 + j / 16)).sf(1)", j)
        # the quantile and back: gamma(1.5)'s lower tail of 1e-300 (1 + j / 16) is at x = 1.2e-200, where one word of x is
        # 0.75 of a last place of the tail
        var q = _step(dw(1e-300), j)
        _last_places(d_gammainc(dw(1.5), d_gammaincinv(dw(1.5), q)), q, 16.0, "gamma(1.5).cdf(ppf(1e-300 (1 + j / 16)))", j)


def test_far_beta_tails_by_hand() raises:
    for j in range(16):  # small-loop(the points)
        var s = _step(_two_to(-498), j)
        var square = dmul(s, s)
        # beta(2, 1): I_x(2, 1) = x^2 (the density is 2 x). At x = 2^-498 (1 + j / 16): 2^-996 = 1.5e-300 and up
        _last_places(d_betainc(D64_TWO, D64_ONE, s, dsub(D64_ONE, s)), square, 16.0, "beta(2, 1).cdf at 2^-498 (1 + j / 16)", j)
        # beta(1, 2), the upper tail: 1 - I_x(1, 2) = (1 - x)^2 (the density is 2 (1 - x)), at 1 - x = that same s
        _last_places(d_betaincc(D64_ONE, D64_TWO, D64_ONE, s), square, 16.0, "beta(1, 2).sf at 1 - 2^-498 (1 + j / 16)", j)
        # Student, 2 degrees of freedom: P(|T| > t) = 1 - t / sqrt(2 + t^2) = 1 / t^2 - 3 / (2 t^4) + ..; at t = 2^498 (1 + j / 16)
        # the second term is 1e-300 of the first: 1 / t^2
        var t = _step(_two_to(498), j)
        _last_places(d_student_sf2(D64_TWO, t), ddiv(D64_ONE, dmul(t, t)), 16.0, "t(2): P(|T| > 2^498 (1 + j / 16))", j)
        # Student, 4 degrees of freedom: P(|T| > t) = I_x(2, 1/2), x = 4 / (4 + t^2), whose leading term is x^2 / (2 B(2, 1/2)) =
        # 3 x^2 / 8 (B(2, 1/2) = Gamma(2) Gamma(1/2) / Gamma(5/2) = 4 / 3) = 6 / t^4, the next one 1e-149 of it. At
        # t = 2^249 (1 + j / 16): 6 2^-996 = 9e-300 and up
        var u = _step(_two_to(249), j)
        var u2 = dmul(u, u)
        _last_places(d_student_sf2(dfrom_int(4), u), ddiv(dfrom_int(6), dmul(u2, u2)), 16.0,
                     "t(4): P(|T| > 2^249 (1 + j / 16))", j)
        # Student, 1 degree of freedom (Cauchy): P(|T| > t) = (2 / pi) atan(1 / t) = 2 / (pi t) past the float64 range of
        # t^2, where the tail is its leading power (`d_student_ask`): at t = 2^600 (1 + j / 16), 1.5e-181 and down. The two
        # log-gammas of the power are one word each: 32 last places
        var c = _step(_two_to(600), j)
        _last_places(d_student_sf2(D64_ONE, c), ddiv(D64_TWO, dmul(dw(3.141592653589793), c)), 32.0,
                     "t(1): P(|T| > 2^600 (1 + j / 16))", j)
        # F(2, 4): sf(x) = (1 + x / 2)^-2 (F(2, m).sf is (1 + 2 x / m)^(-m / 2)); at x = 2^499 (1 + j / 16) the 1 is lost in
        # x / 2: (x / 2)^-2, 2^-996 and down
        var f = _step(_two_to(499), j)
        var h = dmul(D64_HALF, f)
        _last_places(d_fdtrc(D64_TWO, dfrom_int(4), f), ddiv(D64_ONE, dmul(h, h)), 16.0, "f(2, 4).sf at 2^499 (1 + j / 16)", j)
        # binom(4, p): P(X > 3) = P(X = 4) = p^4; at p = 2^-249 (1 + j / 16): 2^-996 = 1.5e-300 and up
        var p = _step(_two_to(-249), j)
        var p2 = dmul(p, p)
        _last_places(disc_eval[DISC_BINOM, DISC_SF](dfrom_int(3), dfrom_int(4), p, D64_ZERO, D64_ZERO), dmul(p2, p2), 16.0,
                     "binom(4, 2^-249 (1 + j / 16)).sf(3)", j)
        # the quantiles and back, at the level 1e-300 (1 + j / 16). beta(1.5, 2.5)'s lower tail is at x = 1e-200, the leading
        # power x^1.5: a word of x is 0.75 of a last place of the tail. t(1.5)'s lower tail is at t = -1e200 and f(1.5, 2.5)'s
        # upper tail at 1e240: the shapes' log-gammas, one word each, are in the quantile and in the tail by two formulas
        var q = _step(dw(1e-300), j)
        var b = d_betaincinv(dw(1.5), dw(2.5), q)
        _last_places(d_betainc(dw(1.5), dw(2.5), b, dsub(D64_ONE, b)), q, 32.0,
                     "beta(1.5, 2.5).cdf(ppf(1e-300 (1 + j / 16)))", j)
        _last_places(d_stdtr(dw(1.5), d_stdtrit(dw(1.5), q)), q, 64.0, "t(1.5).cdf(ppf(1e-300 (1 + j / 16)))", j)
        _last_places(d_fdtrc(dw(1.5), dw(2.5), d_fdtri_c(dw(1.5), dw(2.5), q)), q, 64.0,
                     "f(1.5, 2.5).sf(isf(1e-300 (1 + j / 16)))", j)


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
