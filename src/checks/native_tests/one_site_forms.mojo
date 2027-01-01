# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TWO WAYS AN OPERATION IS CALLED ARE THE SAME WORDS (audit w953d, 2026-12-27; lane w961).

An Apple kernel holds every call inlined (AGENTS.md part 6), so a large routine may stand in it at one site only. Lane w953 wrote
some routines a second time for that; lane w961 made each ONE body whose case (the side of 0, the shift rule, whether an
expansion holds, the turn) is an argument: a compile-time word on every other column, where the body is called once a case and
folds to that case's statements, and a run-time word in an Apple kernel, where it is called once. What is left written twice is
how a few loops are entered (a data-dependent second turn, a merged first turn), a line or two each, with the reason beside it.
Two texts drift, a wrong word is not seen by comparing a column with itself, and only a device run on Apple would show either.
Neither way holds anything of the Apple GPU: here both run on the host, over arguments that reach each branch, and every word
must be equal (two NaN are). Where the body is one, values worked by hand hold it to the right answer too.

Its fault arms (tools/identity_lanes/one_body.checks, w953d and w961) each change ONE way of calling, or the one body where a hand
value stands. Every table's rows are independent and run across the host cores (`check_cases`)."""
from std.testing import TestSuite
from checks.native_tests.round_trip_words import TRIP_NONE, TRIP_SLACK, beside, law_shapes, trip_rule
from checks.native_tests.testsuite_cases import check_cases, require
from core.contin_d64 import (
    CONT_NCF, CONT_NCT, CONT_TRUNCNORM, CONT_VONMISES, _invgauss_log_form, _mass_over_density, _truncnorm_log_tail,
    _vonmises_tail, cont_log_tail, nct_norms, truncnorm_log_side, vm_ask, vm_far_log, vm_log_side, vm_whole,
)
from core.contin_laws import (
    LAW_ARGUS, LAW_DGAMMA, LAW_DWEIBULL, LAW_EXPONNORM, LAW_GENNORM, LAW_PEARSON3, LAW_VONMISES_LINE, law_has_word, law_log_tail,
)
from core.contin_laws_integral import (
    LT_BESSEL, LT_BESSEL_PEAK, LT_GAUSS_LOWER, LT_GIG_PEAK, LT_GIG_UPPER, LT_MIX_ANY, LT_MIX_PEAK, LT_MIX_PEAK_CLIFF, LT_MIX_UPPER,
    LT_MIX_UPPER_CLIFF, LoneWorker, _kstwo_far_log_sites, _kstwo_logpdf_one, _kstwo_logpdf_sites, _kstwo_tail_sites, kstwo_ask,
    line_log_integral, line_log_integral_one,
)
from core.law_all import AllLaws
from core.law_codes import LAW_LANDAU, LAW_LEVY_STABLE, ST_DIST_COUNT, ST_MORE
from core.law_kinds import dist_discrete, law_code, law_row
from core.law_last import _integral_quantile_one, _integral_quantile_sites
from core.law_gamma import _gamma_own_log, _gamma_tail_far, _gamma_tail_side
from core.law_maps_first import _argus_quantile_form, _argus_tail_form, _two_sided_form
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, deq, dfrom_int, disnan, dlt, dmul, dsub, dv, dw,
)
from core.special_bessel_d64 import _ik_inlined, _jy_form, sx_i0_scaled, sx_iv
from core.special_d64 import _zd_hurwitz_form
from core.special_erf_d64 import _erfcx_form
from core.tails_d64 import (
    D_TAIL_GREATER, D_TAIL_LESS, D_TAIL_TWO_SIDED, _d_gamma_inv_form, d_gamma_side_or_log_form, d_gammaincc, d_log_gamma_side_form,
)
from x_prep.common import FP
from x_prep.stats_censored import _asked_at_one_site, _beside_term, _one_site_term
from x_prep.stats_goodness import _cvm_correction_form
from x_prep.stats_nulls import davis_block
from x_prep.stats_pairs import sign_tails
from x_prep.stats_search_step import word_put_d
from x_prep.stats_vectors import _fisher_kappa, _fisher_order, _fisher_parts


def _same(one_site: D64, plain: D64, what: String, a: D64, b: D64) raises:
    """Equal words, or two NaN; a and b the arguments that name the case."""
    if one_site != plain and not (disnan(one_site) and disnan(plain)):
        raise Error(what + " at " + String(dv(a)) + ", " + String(dv(b)) + ": the one-site form " + String(dv(one_site)) + " (word "
                    + String(one_site) + "), the plain one " + String(dv(plain)) + " (word " + String(plain) + ")")


def _near(got: D64, want: Float64, relative: Float64, what: String) raises:
    require(abs(dv(got) - want) <= relative * abs(want), what + ": " + String(dv(got)) + ", not " + String(want))


# ---------------------------------------------------------------- core/special_bessel_d64.mojo

comptime _ORDERS = 10


def _bessel_case(unit: Int) raises:
    # 0.49999999999999994 is the last order below 1/2: it plus 1/2 rounds to 1, a whole step down for a rule that counts steps
    var orders: List[Float64] = [0.0, 0.3333333333333333, 0.49999999999999994, 0.5, 2.5, 30.0, 3990.0, 4001.0, 5000.0, 7000.0]
    var points: List[Float64] = [1e-40, 1e-31, 0.3, 1.999, 2.0, 24.0, 3990.0, 4001.0, 4300.0, 1e5]
    var nu = dw(orders[unit])
    for i in range(len(points)):  # small-loop(the arguments)
        var x = dw(points[i])
        for ask in range(1, 4):  # small-loop(J alone, Y alone, both)
            var one = _jy_form[True](nu, x, (ask & 1) != 0, (ask & 2) != 0)
            var plain = _jy_form[False](nu, x, (ask & 1) != 0, (ask & 2) != 0)
            _same(one[0], plain[0], "J", nu, x)
            _same(one[1], plain[1], "Y", nu, x)
        for ask in range(2):  # small-loop(I alone, or K too)
            var one = _ik_inlined[True, True](nu, x, ask == 1)
            var plain = _ik_inlined[True, False](nu, x, ask == 1)
            for j in range(4):  # small-loop(the answer's words)
                _same(one[j], plain[j], "I and K, word " + String(j), nu, x)
        var one = _ik_inlined[False, True](nu, x, True)
        var plain = _ik_inlined[False, False](nu, x, True)
        for j in range(4):  # small-loop(the answer's words)
            _same(one[j], plain[j], "K alone, word " + String(j), nu, x)


def test_bessel_forms() raises:
    check_cases("the Bessel functions' two forms", _ORDERS, _bessel_case)


def test_order_zero() raises:
    # I_0(x) e^-x with the order known at compile time is the general routine's word; 0.4657596075936404 at 1 (DLMF 10.32.1: the
    # series' sum 1.2660658777520084 over e)
    var points: List[Float64] = [0.0, 1e-300, 1e-40, 1e-30, 0.3, 1.0, 1.999, 2.0, 24.0, 25.0, 1000.0, 1e9, dv(D64_INF)]
    for i in range(len(points)):  # small-loop(the arguments: a microsecond each)
        var x = dw(points[i])
        _same(sx_i0_scaled(x), sx_iv(D64_ZERO, x, D64_ONE), "I_0", x, D64_ZERO)
    _near(sx_i0_scaled(D64_ONE), 0.4657596075936404, 1e-14, "I_0(1) / e")


def test_bessel_beside_a_half() raises:
    # at the order 1/2, to the last place at so small an x: Y = -sqrt(2 / (pi x)) = -7.978845608028654e19 and
    # K = sqrt(pi / (2 x)) = 1.2533141373155003e20 at x = 1e-40 (DLMF 10.16.1, 10.39.2); the order one step below it moves
    # both by log(2 / x) 5.6e-17 = 5e-15 of themselves
    var nu = dw(0.49999999999999994)
    var x = dw(1e-40)
    _near(_jy_form[True](nu, x, True, True)[1], -7.978845608028654e19, 1e-13, "Y beside the order 1/2, the one-site form")
    _near(_jy_form[False](nu, x, True, True)[1], -7.978845608028654e19, 1e-13, "Y beside the order 1/2, the plain form")
    _near(_ik_inlined[False, True](nu, x, True)[2], 1.2533141373155003e20, 1e-13, "K beside the order 1/2, the one-site form")
    _near(_ik_inlined[False, False](nu, x, True)[2], 1.2533141373155003e20, 1e-13, "K beside the order 1/2, the plain form")


# ---------------------------------------------------------------- core/special_d64.mojo, core/special_erf_d64.mojo


def _zeta_case(unit: Int) raises:
    var orders: List[Float64] = [1.0000001, 1.5, 2.0, 2.5, 5.0, 5.5, 30.0, 64.0, 70.25, 700.0]
    var points: List[Float64] = [0.1, 1.0, 3.25, 9.5, 12.0, 1000.0, 1e17]
    var s = dw(orders[unit])
    var less = dsub(s, D64_ONE)
    for i in range(len(points)):  # small-loop(the arguments)
        var q = dw(points[i])
        _same(_zd_hurwitz_form[True](s, less, q), _zd_hurwitz_form[False](s, less, q), "zeta", s, q)


def test_zeta_forms() raises:
    check_cases("the Hurwitz zeta's two forms", 10, _zeta_case)


def test_erfcx_forms() raises:
    var points: List[Float64] = [-1e300, -30.0, -26.7, -26.0, -5.0, -0.0, 0.0, 0.3, 1.25, 2.0, 40.0, 1e300]
    for i in range(len(points)):  # small-loop(the arguments: a microsecond each)
        var x = dw(points[i])
        _same(_erfcx_form[True](x), _erfcx_form[False](x), "erfcx", x, D64_ZERO)
    # the one body by hand: erfcx(1) = e erfc(1) = 2.718281828459045 * 0.15729920705028513 = 0.427583576155807, and below 0
    # erfcx(-1) = 2 e - erfcx(1) = 5.008980080762283
    _near(_erfcx_form[True](D64_ONE), 0.427583576155807, 1e-14, "erfcx(1)")
    _near(_erfcx_form[True](dw(-1.0)), 5.008980080762283, 1e-14, "erfcx(-1)")


# ---------------------------------------------------------------- core/tails_d64.mojo (the gamma law at one site, lane w961)


def _gamma_case(unit: Int) raises:
    var shapes: List[Float64] = [0.3, 1.0, 1.5, 7.0, 40.0, 300.0]
    var points: List[Float64] = [0.0, 1e-300, 1e-9, 0.2, 1.0, 1.4, 6.0, 39.0, 47.0, 290.0, 400.0, 2000.0, dv(D64_INF)]
    var levels: List[Float64] = [1e-300, 1e-30, 1e-12, 1e-6, 0.01, 0.3, 0.5]
    var a = dw(shapes[unit])
    for i in range(len(points)):  # small-loop(the arguments)
        var x = dw(points[i])
        for side in range(2):  # small-loop(the two tails)
            var upper = side == 1
            _same(d_log_gamma_side_form[True](a, x, upper), d_log_gamma_side_form[False](a, x, upper), "the gamma law's log tail", a, x)
            _same(d_gamma_side_or_log_form[True](a, x, upper, False), d_gamma_side_or_log_form[False](a, x, upper, False),
                  "the gamma law's tail at the site of its logarithm", a, x)
            _same(d_gamma_side_or_log_form[True](a, x, upper, True), d_gamma_side_or_log_form[False](a, x, upper, True),
                  "the gamma law's log tail at the site of its tail", a, x)
    for i in range(len(levels)):  # small-loop(the targets: the far ones by Newton's steps on the logarithm, the others by Halley's)
        var target = dw(levels[i])
        var rest = dsub(D64_ONE, target)
        _same(_d_gamma_inv_form[True](a, target, rest, False), _d_gamma_inv_form[False](a, target, rest, False),
              "the gamma law's inverse of P", a, target)
        _same(_d_gamma_inv_form[True](a, rest, target, True), _d_gamma_inv_form[False](a, rest, target, True),
              "the gamma law's inverse of Q", a, target)


def test_gamma_forms() raises:
    check_cases("the gamma law's two forms", 6, _gamma_case)
    # the inverse by hand at the shape 1, where P(1, x) = 1 - e^-x: x = -log(0.7) = 0.35667494393873245 for P = 0.3, and
    # x = 12 log 10 = 27.631021115928547 for Q = 1e-12 (a far target: Newton's steps on the logarithm)
    _near(_d_gamma_inv_form[True](D64_ONE, dw(0.3), dw(0.7), False), 0.35667494393873245, 1e-12, "gammaincinv(1, 0.3)")
    _near(_d_gamma_inv_form[True](D64_ONE, dsub(D64_ONE, dw(1e-12)), dw(1e-12), True), 27.631021115928547, 1e-12,
          "gammainccinv(1, 1e-12)")


def _pearson_case(unit: Int) raises:
    # the skews: next to 0 (the normal law), 0.25 (the gamma shape 64: Temme's expansion near the mean), 0.8 and -0.8 (6.25)
    var skews: List[Float64] = [1e-12, 0.25, 0.8, -0.8]
    var points: List[Float64] = [-40.0, -3.0, -0.5, 0.0, 0.7, 4.0, 60.0]
    var s = dw(skews[unit])
    for i in range(len(points)):  # small-loop(the arguments)
        var x = dw(points[i])
        for side in range(2):  # small-loop(the two tails)
            var upper = side == 1
            _same(_gamma_tail_far[LAW_PEARSON3](x, s, D64_ZERO, upper, False), _gamma_tail_side[LAW_PEARSON3](x, s, D64_ZERO, upper),
                  "pearson3's tail at the site of its far logarithm", x, s)
            _same(_gamma_tail_far[LAW_PEARSON3](x, s, D64_ZERO, upper, True), _gamma_own_log[LAW_PEARSON3](x, s, D64_ZERO, upper),
                  "pearson3's far logarithm at the site of its tail", x, s)


def test_pearson3_site() raises:
    check_cases("pearson3's tail and its far logarithm at one site", 4, _pearson_case)


# ---------------------------------------------------------------- core/contin_d64.mojo


def _truncnorm_case(unit: Int) raises:
    var lower: List[Float64] = [-1.0, 3.0, dv(D64_NEG_INF), 0.5, 1000.0, -8.0]
    var upper: List[Float64] = [2.0, dv(D64_INF), -4.0, 0.50001, dv(D64_INF), 9.0]
    var points: List[Float64] = [-0.9, 0.0, 1.99, 3.0001, 3.5, 40.0, -40.0, -4.5, -4.0001, 0.500001, 0.500009, 1000.0001, 1001.0, 8.0]
    var a = dw(lower[unit])
    var b = dw(upper[unit])
    var whole = _mass_over_density(a, b)
    for i in range(len(points)):  # small-loop(the arguments inside the interval)
        var z = dw(points[i])
        if dlt(a, z) and dlt(z, b):
            _same(truncnorm_log_side(z, a, b, whole, True), _truncnorm_log_tail[True](z, a, b), "truncnorm's upper tail", z, a)
            _same(truncnorm_log_side(z, a, b, whole, False), _truncnorm_log_tail[False](z, a, b), "truncnorm's lower tail", z, a)


def test_truncnorm_forms() raises:
    check_cases("truncnorm's two forms", 6, _truncnorm_case)


def _invgauss_case(unit: Int) raises:
    var means: List[Float64] = [0.01, 0.5, 1.0, 30.0, 1e6]
    var points: List[Float64] = [1e-3, 0.0099, 0.0101, 0.3, 0.5, 1.0, 1.7, 29.0, 40.0, 1e4, 1e6, 1e12]
    var mu = dw(means[unit])
    for i in range(len(points)):  # small-loop(the arguments)
        var x = dw(points[i])
        _same(_invgauss_log_form[True](x, mu, True), _invgauss_log_form[False](x, mu, True), "invgauss' upper tail", x, mu)
        _same(_invgauss_log_form[True](x, mu, False), _invgauss_log_form[False](x, mu, False), "invgauss' lower tail", x, mu)


def test_invgauss_forms() raises:
    check_cases("invgauss' two forms", 5, _invgauss_case)
    # the one body by hand: at mu = 1, x = 1 the lower tail is Phi(0) + e^2 Phi(-2) = 1/2 + 7.38905609893065 * 0.022750131948179195
    # = 0.66810200122317, the upper one 0.33189799877683: their logarithms (log(2/3) + log1p(0.0021530018347585) and
    # log(1/3) + log1p(-0.0043060036695169))
    _near(_invgauss_log_form[True](D64_ONE, D64_ONE, False), -0.403314420660536, 1e-9, "log of invgauss(1)'s lower tail at 1")
    _near(_invgauss_log_form[True](D64_ONE, D64_ONE, True), -1.102927589871173, 1e-9, "log of invgauss(1)'s upper tail at 1")


def _vonmises_case(unit: Int) raises:
    var kappas: List[Float64] = [0.0, 0.5, 4.0, 400.0, 5000.0]
    var points: List[Float64] = [-9.5, -7.0, -3.1415, -2.0, -1e-5, 0.0, 0.3, 1.0, 2.9, 3.14159, 7.0]
    var kappa = dw(kappas[unit])
    var whole = vm_whole(kappa)
    for i in range(len(points)):  # small-loop(the angles)
        var z = dw(points[i])
        _same(vm_ask(z, kappa, whole, True, False), _vonmises_tail[True](z, kappa), "von Mises' upper tail", z, kappa)
        _same(vm_ask(z, kappa, whole, False, False), _vonmises_tail[False](z, kappa), "von Mises' lower tail", z, kappa)
        _same(dadd(vm_log_side(z, kappa, whole, True, False), D64_ZERO), cont_log_tail[CONT_VONMISES, True](z, kappa, D64_ZERO, D64_ZERO),
              "the logarithm of von Mises' upper tail", z, kappa)
        _same(dadd(vm_log_side(z, kappa, whole, False, False), D64_ZERO), cont_log_tail[CONT_VONMISES, False](z, kappa, D64_ZERO, D64_ZERO),
              "the logarithm of von Mises' lower tail", z, kappa)
        if dlt(dabs(z), dw(3.1415926)):
            if not deq(z, D64_ZERO):
                _same(vm_ask(z, kappa, whole, True, True), vm_far_log(dabs(z), kappa), "von Mises' far logarithm", z, kappa)
            _same(dadd(vm_log_side(z, kappa, whole, True, True), D64_ZERO), law_log_tail[LAW_VONMISES_LINE, True](z, kappa, D64_ZERO, D64_ZERO),
                  "the logarithm of vonmises_line's upper tail", z, kappa)
            _same(dadd(vm_log_side(z, kappa, whole, False, True), D64_ZERO), law_log_tail[LAW_VONMISES_LINE, False](z, kappa, D64_ZERO, D64_ZERO),
                  "the logarithm of vonmises_line's lower tail", z, kappa)


def test_vonmises_forms() raises:
    check_cases("von Mises' two forms", 5, _vonmises_case)
    # the one body by hand: at kappa = 0 the law is uniform on the circle, so the lower tail at z is 1/2 + z / (2 pi) (a whole
    # turn adds 1): 1/2 + 7 / 6.283185307179586 = 1.6140846016432674 at 7, and the upper one 1 less it
    _near(vm_ask(dw(7.0), D64_ZERO, vm_whole(D64_ZERO), False, False), 1.6140846016432674, 1e-13, "von Mises' lower tail at 7, kappa 0")
    _near(vm_ask(dw(7.0), D64_ZERO, vm_whole(D64_ZERO), True, False), -0.6140846016432674, 1e-13, "von Mises' upper tail at 7, kappa 0")
    # and its logarithm, one body too (`vm_log_side`): at -pi / 2 the upper tail is 3/4, read from the lower one, 1/4, by both laws
    _near(vm_log_side(dw(-1.5707963267948966), D64_ZERO, vm_whole(D64_ZERO), True, False), -0.2876820724517809, 1e-13,
          "the logarithm of von Mises' upper tail at -pi / 2, kappa 0")
    _near(cont_log_tail[CONT_VONMISES, True](dw(-1.5707963267948966), D64_ZERO, D64_ZERO, D64_ZERO), -0.2876820724517809, 1e-13,
          "stats.vonmises.logsf at -pi / 2, kappa 0")
    _near(law_log_tail[LAW_VONMISES_LINE, True](dw(-1.5707963267948966), D64_ZERO, D64_ZERO, D64_ZERO), -0.2876820724517809, 1e-13,
          "stats.vonmises_line.logsf at -pi / 2, kappa 0")


# ---------------------------------------------------------------- core/contin_laws.mojo


def _argus_case(unit: Int) raises:
    var shapes: List[Float64] = [0.05, 1.0, 2.5, 30.0]
    var points: List[Float64] = [1e-6, 0.1, 0.5, 0.7, 0.8, 0.999]
    var levels: List[Float64] = [1e-12, 0.01, 0.09, 0.3, 0.5, 0.7, 0.95, 0.999999999]
    var chi = dw(shapes[unit])
    for i in range(len(points)):  # small-loop(the arguments)
        var x = dw(points[i])
        _same(_argus_tail_form[True](x, chi, True), _argus_tail_form[False](x, chi, True), "argus' upper tail", x, chi)
        _same(_argus_tail_form[True](x, chi, False), _argus_tail_form[False](x, chi, False), "argus' lower tail", x, chi)
        # (the one body: the two tails of one point are one whole, to the rounding of their two quotients)
        var whole = dadd(_argus_tail_form[True](x, chi, True), _argus_tail_form[True](x, chi, False))
        _near(whole, 1.0, 1e-12, "argus' two tails at " + String(dv(x)) + ", chi " + String(dv(chi)))
    for i in range(len(levels)):  # small-loop(the levels)
        var q = dw(levels[i])
        var isf = _argus_quantile_form[True](q, chi, D64_ZERO, D64_ZERO, True)
        var ppf = _argus_quantile_form[True](q, chi, D64_ZERO, D64_ZERO, False)
        _same(isf, _argus_quantile_form[False](q, chi, D64_ZERO, D64_ZERO, True), "argus' isf", q, chi)
        _same(ppf, _argus_quantile_form[False](q, chi, D64_ZERO, D64_ZERO, False), "argus' ppf", q, chi)
        # (the one body: the tail at the quantile is the level it was asked at)
        _argus_at_level(ppf, chi, False, levels[i], "argus' lower tail at its quantile of " + String(levels[i]))
        _argus_at_level(isf, chi, True, levels[i], "argus' upper tail at its quantile of " + String(levels[i]))


def _argus_at_level(x: D64, chi: D64, upper: Bool, level: Float64, what: String) raises:
    """argus' tail at the quantile x is `level`, as far as the word x holds the quantile (checks/native_tests/round_trip_words.mojo).
    THE TEST WAS WRONG, NOT THE QUANTILE (lane w980; round r51's one failure here): it asked 1e-6 of the level at every
    level. The upper tail of 1e-12 at chi = 30 is at x = 1 - 1.3433266e-11 (the gamma law's inverse at 3/2 by its leading term,
    y = (1e-12 Gamma(5/2))^(2/3) = 1.2089940e-8, and 1 - x = y / 900), which is 120996.107 words of 2^-53 below 1; the quantile
    answered is the nearest word, 120996 of them, and the tail there, (1 - x)^(3/2)'s, is 1.5 * 0.107 / 120996 = 1.32e-6 short:
    the 9.999986779351107e-13 the round read; one word of x is 1.5 / 120996 = 1.24e-5 of the tail. The tail itself loses nothing
    there: it is read from (1 - x) (1 + x), and 1 - x is exact. So the level is the tail to 1e-13 and its logarithm's rounding,
    or lies between the tails two words of x to either side (the quantile's own quotient, difference and root are within one)."""
    var below = dv(_argus_tail_form[True](beside(x, -_ARGUS_WORDS), chi, upper))
    var at = dv(_argus_tail_form[True](x, chi, upper))
    var above = dv(_argus_tail_form[True](beside(x, _ARGUS_WORDS), chi, upper))
    require(trip_rule(below, at, above, level, TRIP_SLACK) != TRIP_NONE,
            what + ": " + String(at) + " (" + String(below) + " and " + String(above) + " two words of x to either side), not "
            + String(level))


#: the words of x to either side of argus' quantile (`_argus_at_level`)
comptime _ARGUS_WORDS = 2


def test_argus_forms() raises:
    check_cases("argus' two forms", 4, _argus_case)


def test_argus_lower_beside_one() raises:
    # chi = 1000 (T = 500000) at x = 1 - 3 / 2^20: 1 - x^2 = 3 / 2^19 - 9 / 2^40, and T of it is
    # y = 2.86102294921875 - 0.000004092726157978177 = 2.861018856492592. The lower tail is Q(3/2, y) (Q(3/2, T) is 0, P(3/2, T) 1).
    # T - T x^2 is 2^-35 off, T's last place halved: 2.5e-11 of the tail, whose density over itself is 0.87 there
    var x = dw(1.0 - 3.0 / 1048576.0)
    var chi = dw(1000.0)
    var want = dv(d_gammaincc(dw(1.5), dw(2.861018856492592)))
    _near(_argus_tail_form[True](x, chi, False), want, 1e-13, "argus' lower tail beside 1, the one-site form")
    _near(_argus_tail_form[False](x, chi, False), want, 1e-13, "argus' lower tail beside 1, the plain form")


def _two_sided[DIST: Int](s1: D64) raises:
    var points: List[Float64] = [-30.0, -1.5, -1e-9, 0.0, 1e-9, 0.4, 2.0, 30.0]
    for i in range(len(points)):  # small-loop(the arguments)
        var x = dw(points[i])
        for side in range(2):  # small-loop(the two tails)
            _same(_two_sided_form[DIST, True](x, s1, side == 1), _two_sided_form[DIST, False](x, s1, side == 1),
                  "the two-sided law " + String(DIST), x, s1)


def test_two_sided_forms() raises:
    for i in range(3):  # small-loop(the shapes: microseconds each)
        var s1 = dw(0.4 + 1.3 * Float64(i))
        _two_sided[LAW_DGAMMA](s1)
        _two_sided[LAW_DWEIBULL](s1)
        _two_sided[LAW_GENNORM](s1)
    # the one body by hand: dweibull(1) and dgamma(1) are the Laplace law, whose lower tail at 2 is 1 - e^-2 / 2 =
    # 0.9323323583816936 and whose upper one e^-2 / 2 = 0.06766764161830635; at 0 each tail is 1/2
    _near(_two_sided_form[LAW_DWEIBULL, True](dw(2.0), D64_ONE, False), 0.9323323583816936, 1e-14, "dweibull(1)'s lower tail at 2")
    _near(_two_sided_form[LAW_DWEIBULL, True](dw(2.0), D64_ONE, True), 0.06766764161830635, 1e-14, "dweibull(1)'s upper tail at 2")
    _near(_two_sided_form[LAW_DGAMMA, True](dw(2.0), D64_ONE, False), 0.9323323583816936, 1e-13, "dgamma(1)'s lower tail at 2")
    _near(_two_sided_form[LAW_DGAMMA, True](dw(-2.0), D64_ONE, False), 0.06766764161830635, 1e-13, "dgamma(1)'s lower tail at -2")
    _near(_two_sided_form[LAW_GENNORM, True](D64_ZERO, D64_ONE, True), 0.5, 1e-15, "gennorm(1)'s upper tail at 0")


# ---------------------------------------------------------------- x_prep/stats_nulls.mojo, x_prep/stats_pairs.mojo


def test_davis_forms() raises:
    # twelve sorted values as float64 words (two float32 words each); p = 0.3: the beta law's shapes are 3.9 and 9.1
    var n = 12
    var words = List[Float32](length=2 * n, fill=Float32(0.0))
    var f = FP(unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(n):  # small-loop(the values)
        word_put_d(f, 2 * i, dw(0.25 * Float64(i * i) - 3.0))
    var one = dw(3.9)
    var two = dw(9.1)
    var nn = dfrom_int(n)
    for first in range(0, n, 5):  # small-loop(a block from the line's start, and blocks with mass before them)
        _same(davis_block[True](f, 0, one, two, nn, n, first, n), davis_block[False](f, 0, one, two, nn, n, first, n),
              "Harrell and Davis' block", dfrom_int(first), nn)
    # the one statement by hand: over the whole line of equal values the masses add up to the whole law, 1
    for i in range(n):  # small-loop(the values)
        word_put_d(f, 2 * i, dw(2.5))
    _near(davis_block[True](f, 0, one, two, nn, n, 0, n), 2.5, 1e-13, "Harrell and Davis' quantile of twelve values of 5/2")
    _near(davis_block[False](f, 0, one, two, nn, n, 0, n), 2.5, 1e-13, "Harrell and Davis' quantile of twelve values of 5/2")
    _ = len(words)  # (read through its address: named again past the reads)


def test_sign_forms() raises:
    var alts: List[Int] = [D_TAIL_TWO_SIDED, D_TAIL_LESS, D_TAIL_GREATER]
    var counts: List[Float64] = [0.0, 1.0, 4.0, 11.0, 12.0]
    for a in range(len(alts)):  # small-loop(the alternatives)
        for i in range(len(counts)):  # small-loop(the counts up to the quantile)
            for j in range(len(counts)):  # small-loop(the counts below it)
                var one = sign_tails[True](dw(counts[i]), dw(counts[j] - 1.0), dw(12.0), dw(0.3), alts[a])
                var plain = sign_tails[False](dw(counts[i]), dw(counts[j] - 1.0), dw(12.0), dw(0.3), alts[a])
                _same(one[0], plain[0], "the sign test's lower tail", dw(counts[i]), dw(counts[j]))
                _same(one[1], plain[1], "the sign test's upper tail", dw(counts[i]), dw(counts[j]))
    # the one read by hand: of four trials at 1/2, at most one success is 5/16 and more than two is 5/16
    var four = sign_tails[True](D64_ONE, dw(2.0), dw(4.0), D64_HALF, D_TAIL_TWO_SIDED)
    _near(four[0], 0.3125, 1e-14, "P(X <= 1) of binom(4, 1/2)")
    _near(four[1], 0.3125, 1e-14, "P(X > 2) of binom(4, 1/2)")


# ---------------------------------------------------------------- x_prep/stats_censored.mojo


def _censored[ROW: Int](s1: D64, s2: D64, s3: D64 = D64_ZERO) raises:
    """`_censored_law` of the further law of a row number."""
    _censored_law[law_code(ROW)](s1, s2, s3)


def _censored_law[DIST: Int](s1: D64, s2: D64, s3: D64) raises:
    """The rows of a censored fit under the law of code DIST: known, below, above and between, each point with each later one. Every
    form of the law that a kernel reads is in them: the density, both tails and both logarithms, near and far."""
    var points: List[Float64] = [-1e62, -40.0, -2.5, -0.7, 0.2, 1.4, 1.9, 3.0, 40.0, 1200.0]
    var plain_shape = D64_ZERO
    var shape = D64_ZERO
    var word = D64_ZERO
    comptime if DIST >= ST_MORE:
        plain_shape = AllLaws.log_shape[DIST](s1, s2, s3, D64_ZERO)
        shape = plain_shape
        comptime if law_has_word(law_row(DIST)):
            word = AllLaws.word[DIST](s1, s2)
            shape = AllLaws.shape_of_word[DIST](word)
        elif law_row(DIST) == CONT_NCT:
            var norms = nct_norms(s1, s2)
            shape = norms[0]
            word = norms[1]
        _same(shape, plain_shape, "the shapes' word of law " + String(DIST), s1, s2)
    for i in range(len(points)):  # small-loop(the lower ends)
        var low = dw(points[i])
        var known: D64
        comptime if DIST >= ST_MORE:
            known = AllLaws.logpdf_at[DIST](low, s1, s2, s3, plain_shape, D64_ZERO)
        else:
            known = AllLaws.logpdf[DIST](low, s1, s2, s3, D64_ZERO)
        _same(_one_site_term[AllLaws, DIST](low, low, low, low, s1, s2, s3, shape, D64_ZERO, word), dsub(known, D64_ZERO),
              "a known value, law " + String(DIST), low, low)
        for j in range(i, len(points) + 1):  # small-loop(the upper ends: the point itself stands for "below it")
            var from_ = D64_NEG_INF if j == i else low
            var to = D64_INF if j == len(points) else dw(points[j])
            var one = _one_site_term[AllLaws, DIST](from_, to, from_, to, s1, s2, s3, shape, D64_ZERO, word)
            var plain = _beside_term[AllLaws, DIST](from_, to, from_, to, s1, s2, s3, D64_ZERO)
            _same(dadd(one, D64_ZERO), dadd(plain, D64_ZERO), "a censored value, law " + String(DIST), from_, to)
            if j == i or j == len(points):  # one open end: the form that holds nothing else (`tail_logs_block`'s, whose word is kept:
                # the sign of a logarithm of 0 too, lane w1002)
                one = _one_site_term[AllLaws, DIST, True](from_, to, from_, to, s1, s2, s3, D64_ZERO, D64_ZERO, word)
                _same(one, plain, "a tail's logarithm alone, law " + String(DIST), from_, to)


def _censored_case(unit: Int) raises:
    if unit == 0:
        _censored[CONT_TRUNCNORM](dw(-1.0), dw(2.0))
    elif unit == 1:
        _censored[CONT_VONMISES](dw(4.0), D64_ZERO)
    elif unit == 2:
        _censored[LAW_VONMISES_LINE](dw(400.0), D64_ZERO)
    elif unit == 3:
        _censored[LAW_EXPONNORM](dw(1.5), D64_ZERO)
    elif unit == 4:
        _censored[CONT_NCT](dw(5.0), dw(1.3))
    elif unit == 5:
        _censored[CONT_NCT](dw(5.0), D64_ZERO)
    elif unit == 6:  # (lane w1002, from here on: a centre far from 0, whose tails are read on both sides of it and by both integrals)
        _censored[CONT_NCT](dw(2.0), dw(39.0))
    elif unit == 7:
        _censored[CONT_NCT](dw(0.7), dw(-6.0))
    elif unit == 8:
        _censored[CONT_NCF](dw(4.0), dw(7.0), dw(1.5))
    elif unit == 9:
        _censored[CONT_NCF](dw(3.0), dw(2.5), D64_ZERO)
    elif unit == 10:
        _censored[LAW_LEVY_STABLE](dw(1.5), dw(0.5))
    elif unit == 11:
        _censored[LAW_LEVY_STABLE](dw(0.75), D64_ONE)  # (its support starts at 0)
    elif unit == 12:
        _censored[LAW_LEVY_STABLE](dw(0.75), dw(-0.25), D64_ONE)  # (Nolan's S0)
    elif unit == 13:
        _censored[LAW_LEVY_STABLE](D64_HALF, D64_ONE)  # (Levy's law)
    elif unit == 14:
        _censored[LAW_LEVY_STABLE](D64_ONE, D64_ZERO)  # (Cauchy's)
    elif unit == 15:
        _censored[LAW_LEVY_STABLE](D64_TWO, D64_ZERO)  # (the normal law of variance 2)
    elif unit == 16:
        _censored[LAW_LEVY_STABLE](D64_ONE, dw(-0.5))
    elif unit == 17:  # (audit w1002a: nct's bent rule, on both sides of the jump and turned)
        _censored[CONT_NCT](dw(3.0), dw(60.0))
    elif unit == 18:  # (and its slow lower end)
        _censored[CONT_NCT](dw(0.001), dw(3.0))
    elif unit == 19:  # (and ncf's terms a stride apart)
        _censored[CONT_NCF](dw(3.0), dw(2.5), dw(1e15))
    else:
        _censored[LAW_LANDAU](D64_ZERO, D64_ZERO)


def test_censored_forms() raises:
    check_cases("the censored rows' two forms", 21, _censored_case)


def _every_law_case(unit: Int) raises:
    """The law of code `unit` where an Apple kernel reads it by asks (x_prep/stats_censored.mojo `_asked_at_one_site`), at shapes inside
    its domain (`law_shapes`): the six standard laws and every further one of that rule, so a law that joins it is asked here
    without a line written for it. The other laws, and those on whole numbers, are rows with nothing in them."""
    comptime for d in range(ST_DIST_COUNT):
        comptime if not dist_discrete(d):
            comptime if _asked_at_one_site(d):
                if unit == d:
                    var s = law_shapes(d)
                    _censored_law[d](dw(s[0]), dw(s[1]), dw(s[2]))


def test_every_asked_law() raises:
    check_cases("every law read by asks, both forms", ST_DIST_COUNT, _every_law_case)


# ---------------------------------------------------------------- core/contin_laws_integral.mojo, core/law_last.mojo (lane w1002)


def _stable_quantile_case(unit: Int) raises:
    """A stable law's quantile by the Apple kernel's one loop, whose turns read the tail and the density at one site, and by the other
    columns' two loops."""
    var levels: List[Float64] = [1e-300, 1e-9, 0.02, 0.5]
    var p = dw(levels[unit // 2])
    var above = unit % 2 == 1
    var one_team = LoneWorker()
    var plain_team = LoneWorker()
    _same(_integral_quantile_one[LAW_LEVY_STABLE](p, dw(1.5), dw(0.5), D64_ZERO, D64_ZERO, above, one_team),
          _integral_quantile_sites[LAW_LEVY_STABLE](p, dw(1.5), dw(0.5), D64_ZERO, D64_ZERO, above, plain_team),
          "levy_stable's quantile", p, D64_ONE if above else D64_ZERO)
    _same(_integral_quantile_one[LAW_LANDAU](p, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, above, one_team),
          _integral_quantile_sites[LAW_LANDAU](p, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, above, plain_team),
          "landau's quantile", p, D64_ONE if above else D64_ZERO)


def test_stable_quantile_forms() raises:
    check_cases("the stable laws' quantiles, one loop and two", 8, _stable_quantile_case)


def _mix_case(unit: Int) raises:
    """genhyperbolic's four integrals, the integrand's two sides run-time words at one site (LT_MIX_ANY) and each its own function."""
    var starts: List[Float64] = [0.0, -0.5]
    var second: List[Float64] = [0.0, 0.8]  # (0: the slow end of an order up to 1)
    var p = dw(-0.75)
    for i in range(2):  # small-loop(where the peak is looked for)
        for j in range(2):  # small-loop(the second word)
            var u = dw(starts[i])
            var q = dw(second[j])
            var one: D64
            var plain: D64
            if unit == 0:
                one = line_log_integral_one[LT_MIX_ANY](u, p, q, dw(0.6), dw(1.7), D64_ZERO, False, False)
                plain = line_log_integral[LT_MIX_UPPER](u, p, q, dw(0.6), dw(1.7), D64_ZERO)
            elif unit == 1:
                one = line_log_integral_one[LT_MIX_ANY](u, dw(-2.5), q, dw(0.6), dw(1.7), dw(0.3), True, False)
                plain = line_log_integral[LT_MIX_PEAK](u, dw(-2.5), q, dw(0.6), dw(1.7), dw(0.3))
            elif unit == 2:
                one = line_log_integral_one[LT_MIX_ANY](u, p, q, dw(0.9), dw(12.0), D64_ZERO, False, True)
                plain = line_log_integral[LT_MIX_UPPER_CLIFF](u, p, q, dw(0.9), dw(12.0), D64_ZERO)
            else:
                one = line_log_integral_one[LT_MIX_ANY](u, dw(-2.5), q, dw(0.9), dw(-12.0), D64_ZERO, True, True)
                plain = line_log_integral[LT_MIX_PEAK_CLIFF](u, dw(-2.5), q, dw(0.9), dw(-12.0), D64_ZERO)
            _same(one, plain, "genhyperbolic's integral " + String(unit), u, q)


def test_mix_forms() raises:
    check_cases("genhyperbolic's four integrals at one site", 4, _mix_case)


def _line_same[TERM: Int](start: Float64, p1: Float64, p2: Float64, p3: Float64, p4: Float64, p5: Float64) raises:
    """`line_log_integral` of one integrand as an Apple kernel takes it and as the other columns do."""
    _same(line_log_integral_one[TERM](dw(start), dw(p1), dw(p2), dw(p3), dw(p4), dw(p5)),
          line_log_integral[TERM](dw(start), dw(p1), dw(p2), dw(p3), dw(p4), dw(p5)), "integrand " + String(TERM), dw(p1), dw(p2))


def _integral_case(unit: Int) raises:
    if unit == 0:
        _line_same[LT_BESSEL](0.3, 0.7, 2.5, 0.0, 0.0, 0.0)
    elif unit == 1:
        _line_same[LT_GIG_UPPER](-0.4, 0.7, 2.5, 3.0, 0.0, 0.0)
    elif unit == 2:  # (shapes below a hundredth: both slow ends)
        _line_same[LT_GAUSS_LOWER](0.0, 0.005, 0.004, 1.5, 0.3, 1.0)
    elif unit == 3:
        _line_same[LT_GAUSS_LOWER](0.5, 2.5, 1.5, 1.5, 0.3, 0.4)
    elif unit == 4:
        _line_same[LT_BESSEL_PEAK](0.0, 2.5, 0.8, 0.0, 0.0, 0.0)
    elif unit == 5:
        _line_same[LT_GIG_PEAK](-0.4, 2.5, 0.8, 1.2, 1.9, 0.0)
    else:  # kstwo at a sample size on each of its routes: the tails, their far logarithms and the density
        var sizes: List[Float64] = [1.0, 5.0, 300.0, 300.0, 2000000.0]
        var points: List[Float64] = [0.6, 0.35, 0.09, 0.33, 0.0012]  # (at 300 and 0.99 the upper tail is some 2e-600)
        var n = dw(sizes[unit - 6])
        for i in range(3):  # small-loop(a point and two past it)
            var x = dmul(dw(points[unit - 6]), dfrom_int(1 + i))
            if not dlt(x, D64_ONE):
                continue
            for side in range(2):  # small-loop(the two tails)
                var upper = side == 1
                var tail = _kstwo_tail_sites(x, n, upper)
                _same(kstwo_ask(x, n, upper, False), tail, "kstwo's tail", x, n)
                if dlt(tail, dw(1e-300)):  # (the far logarithm is asked of such a tail alone)
                    _same(kstwo_ask(x, n, upper, True), _kstwo_far_log_sites(x, n, upper), "kstwo's far logarithm", x, n)
            _same(_kstwo_logpdf_one(x, n), _kstwo_logpdf_sites(x, n), "kstwo's log density", x, n)


def test_integral_forms() raises:
    check_cases("the integral laws' two forms", 11, _integral_case)


# ---------------------------------------------------------------- x_prep/stats_goodness.mojo, x_prep/stats_vectors.mojo


def _cvm_case(unit: Int) raises:
    var points: List[Float64] = [0.02, 0.05, 0.3, 0.74, 2.0, 7.9]
    var x = dw(points[unit])
    _same(_cvm_correction_form[True](x), _cvm_correction_form[False](x), "the Cramer-von Mises correction", x, D64_ZERO)


def test_cvm_forms() raises:
    check_cases("the Cramer-von Mises correction's two forms", 6, _cvm_case)


def _fisher_case(unit: Int) raises:
    var sizes: List[Int] = [2, 3, 10, 200]
    var kappas: List[Float64] = [1e-12, 0.5, 2.0, 40.0, 3000.0]
    var n = sizes[unit]
    var v = _fisher_order(n)
    for i in range(len(kappas)):  # small-loop(the concentrations)
        var kappa = dw(kappas[i])
        var one = _fisher_parts[True](v, kappa)
        var plain = _fisher_parts[False](v, kappa)
        _same(one[0], plain[0], "von Mises-Fisher's constant", kappa, dfrom_int(n))
        _same(one[1], plain[1], "von Mises-Fisher's resultant", kappa, dfrom_int(n))
        var r = plain[1]
        _same(_fisher_kappa[True](v, r, dmul(r, r), n), _fisher_kappa[False](v, r, dmul(r, r), n), "von Mises-Fisher's kappa", kappa, dfrom_int(n))
        if n == 3 and i == 2:  # (in three dimensions the resultant is coth(kappa) - 1 / kappa: 0.5373147207275481 at 2)
            _near(one[1], 0.5373147207275481, 1e-14, "the resultant at kappa 2 in three dimensions")


def test_fisher_forms() raises:
    check_cases("von Mises-Fisher's two forms", 4, _fisher_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
