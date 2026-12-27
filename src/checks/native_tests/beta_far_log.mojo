# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FAR LOGARITHMS OF t, f AND beta HOLD THEIR DIGITS AT EVERY SHAPE (lane w961, 2026-12-27).

Below 1e-300 the logarithm of a tail of these laws is the incomplete beta's prefix plus the logarithm of its continued
fraction (core/tails_d64.mojo `d_log_beta_far`). Until this lane the fraction was NR's `betacf`, whose first denominator is
1 less a number next to 1 at a large shape: stats.t.logsf(40, 1e15) was 1e-7 off. It is DiDonato and Morris' fraction in
lambda = a y - b x now (`_d_beta_fraction`), and the F and the beta law hand over their own lambda. Five things are held here,
on the host's words (the kernels run the same functions):

  the closed forms       laws whose tail is a power (a shape of 1, F with two degrees of freedom) or a finite sum (a whole
                         shape of 10), and Student's against the normal tail: every value worked by hand, see each row;
  two large shapes       I_x(a, a) as Student's tail (DLMF 8.17.6), its exponent, Mills' series and the terms in 1 / n by hand;
  the datum's lambda     the beta law's lambda from x alone (`D_LAM_ADD`) is the exact one, bit for bit, at a point whose
                         1 - x is rounded;
  the F law's two sides  the upper tail at 2 and the lower tail at 1/2 of an F law with equal degrees of freedom are one
                         number, and here one word;
  no step at 1e-300      the logarithm of the value, read from TOMS 708's expansions or from the same fraction, and the far
                         logarithm agree where both exist.

Its fault arms are in tools/identity_lanes/one_body.checks (w961)."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dadd, ddiv, disnan, dlog, dmul, dsub, dv, dw
from core.tails_d64 import (
    D_BETA_FAR, d_beta_lacks, d_beta_law_ask, d_betainc, d_f_ask, d_log_beta_far, d_log_beta_far_add, d_log_beta_far_lam,
    d_student_ask, d_student_sf2,
)

#: 2^40 and 2^41, the large shapes of the rows below, and 2^-30
comptime _A40 = Float64(1099511627776.0)
comptime _A41 = Float64(2199023255552.0)
comptime _U30 = Float64(9.313225746154785e-10)


def _within(got: D64, want: Float64, atol: Float64, what: String) raises:
    require(abs(dv(got) - want) <= atol, what + ": " + String(dv(got)) + ", not " + String(want) + " within " + String(atol))


def test_closed_forms() raises:
    # Student at 1e15 degrees of freedom is the normal law but for z^2 (z^2 + 1) / (4 df) of the tail (Fisher's first term,
    # phi z (z^2 + 1) / (4 df), over the tail phi / (z M), M Mills' series 1 - 1/z^2 + 3/z^4 - .. = 0.99937616822882 at 40):
    # log Q(40) = -800 - log 40 - log(2 pi) / 2 + log M = -804.6084420137538, and 6.408e-10 above it
    _within(d_student_ask(dw(1e15), dw(40.0), True), -804.608442013113, 1e-12, "log of Student's tail at 40, 1e15 degrees of freedom")
    # I_x(a, 1) = x^a: a log1p(-2^-30) at a = 2^40 is -(2^10 + 2^-21 + 2^-50 / 3)
    var x = dsub(D64_ONE, dw(_U30))
    _within(d_beta_law_ask(dw(_A40), D64_ONE, x, False, D_BETA_FAR), -1024.0000004768372, 1e-12, "log of beta(2^40, 1)'s lower tail")
    # 1 - I_x(1, b) = (1 - x)^b: the same number from the upper side's shapes
    _within(d_beta_law_ask(D64_ONE, dw(_A40), dw(_U30), True, D_BETA_FAR), -1024.0000004768372, 1e-12,
            "log of beta(1, 2^40)'s upper tail")
    # F(2, v)'s upper tail is (1 + 2 x / v)^(-v / 2): -2^40 log1p(2^-30) = -(2^10 - 2^-21 + 2^-50 / 3) at v = 2^41, x = 1024
    _within(d_f_ask(dw(2.0), dw(_A41), dw(1024.0), True, D_BETA_FAR), -1023.9999995231628, 1e-12, "log of F(2, 2^41)'s upper tail")
    # F(v, 2)'s lower tail is (1 + 2 / (v x))^(-v / 2): the same number at x = 2^-10
    _within(d_f_ask(dw(_A41), dw(2.0), dw(0.0009765625), False, D_BETA_FAR), -1023.9999995231628, 1e-12,
            "log of F(2^41, 2)'s lower tail")
    # I_x(a, 10) = x^a sum_{k < 10} (a)_k y^k / k!: with a y = 1024 the sum is sum 1024^k / k! = 3.4416500186080614e21 times
    # 1 + 3.2676e-11 (the rising factorial's first order, 2^-21 sum_{k < 8} 1024^k / k!), its logarithm 49.590237965866612
    _within(d_beta_law_ask(dw(_A40), dw(10.0), x, False, D_BETA_FAR), -974.4097625109705, 1e-9, "log of beta(2^40, 10)'s lower tail")


def test_two_large_shapes() raises:
    # I_x(a, a) is half of I_s(a, 1/2), s = 4 x (1 - x) (DLMF 8.17.6), so at x = (1 - d) / 2 it is Student's one-sided tail with
    # n = 2 a degrees of freedom at t^2 = n d^2 / (1 - d^2). With e = d^2 and z = 1 / 4096, n e = 4096 in both rows:
    #   log I = -(n + 1) / 2 (e + e^2 / 2 + e^3 / 3) - 6 log 2 - log(2 pi) / 2 + S + 3 / (4 n),
    #   S = log(1 - z + 3 z^2 - 15 z^3 + 105 z^4) = -z + 5 z^2 / 2 - 37 z^3 / 3 + 353 z^4 / 4 = -2.439917925481526e-4
    # (the e / 2 of the power, of log t and of 1 / g', g the exponent, cancel: -e / 2 - e / 2 + e).
    # a = 2^49, d = 2^-19: 2048 + 2^-28 + 4.158883083359672 + 0.918938533204673 + 2.439917925481526e-4 = 2053.0780656120822
    var a = dw(562949953421312.0)
    var off = dw(9.5367431640625e-07)  # 2^-20
    _within(d_beta_law_ask(a, a, dsub(D64_HALF, off), False, D_BETA_FAR), -2053.0780656120822, 2e-12, "log of beta(2^49, 2^49)'s lower tail")
    _within(d_beta_law_ask(a, a, dadd(D64_HALF, off), True, D_BETA_FAR), -2053.0780656120822, 2e-12, "log of beta(2^49, 2^49)'s upper tail")
    # a = 2^39, d = 2^-14: 2^-18 in the place of 2^-28 (e^2), and 3 / (4 n) = 7e-13
    a = dw(549755813888.0)
    off = dw(3.0517578125e-05)  # 2^-15
    _within(d_beta_law_ask(a, a, dsub(D64_HALF, off), False, D_BETA_FAR), -2053.0780694230535, 2e-12, "log of beta(2^39, 2^39)'s lower tail")


def test_past_the_square_root_of_the_range() raises:
    # I_x(a, 1) = x^a at a = 2^600, x = 1 - 2^-30: -2^570 (1 + 2^-31), 2^570 = 3.864537523017258e171 and 2^-31 of it
    # 1.7995655e162. Lambda is 2^570: two of its size multiplied leave the float64 range (audit w961a: the far logarithm was -inf)
    var a = dw(4.149515568880993e180)
    _within(d_beta_law_ask(a, D64_ONE, dsub(D64_ONE, dw(_U30)), False, D_BETA_FAR), -3.864537524816823e171, 1e159,
            "log of beta(2^600, 1)'s lower tail")


def test_the_datum_gives_lambda() raises:
    # x = 1/2 - 2^-16 - 2^-54: 1 - x is rounded by 2^-54, and at a = b = 2^40 lambda = a (1 - 2 x) = 2^25 + 2^-13 exactly,
    # which is what a y - b x plus `d_beta_lacks` must come to (both exact sums); without the word lambda is 2^-14 off
    # and the logarithm 2^-28
    var a = dw(_A40)
    var x = dsub(dw(0.4999847412109375), dw(5.551115123125783e-17))
    var y = dsub(D64_ONE, x)
    var lacks = d_beta_lacks(a, x, y)
    require(lacks != D64_ZERO, "1 - x is not rounded at the chosen x")
    var from_datum = d_log_beta_far_add(a, a, x, y, lacks)
    var exact = d_log_beta_far_lam(a, a, x, y, dw(33554432.0001220703125))
    require(not disnan(exact), "the far logarithm at lambda 2^25 is NaN")
    require(from_datum == exact, "the beta law's lambda from x: " + String(dv(from_datum)) + ", with the exact lambda "
            + String(dv(exact)))
    require(d_beta_law_ask(a, a, x, False, D_BETA_FAR) == exact, "the beta law's far logarithm does not read the datum's lambda")


def test_f_two_sides() raises:
    # F(n, n): the upper tail at 2 is the lower tail at 1/2. Both come to I at (1/3, 2/3) with lambda a / 3, formed from
    # the same words: one word. Its leading part is a log(8 / 9), a = 2^40: -1.295038172587e11 (the rest is below 30)
    var n = dw(_A41)
    var up = d_f_ask(n, n, dw(2.0), True, D_BETA_FAR)
    var low = d_f_ask(n, n, D64_HALF, False, D_BETA_FAR)
    require(not disnan(up), "the far logarithm of F(2^41, 2^41)'s upper tail at 2 is NaN")
    require(up == low, "F(2^41, 2^41): the upper tail at 2 " + String(dv(up)) + ", the lower tail at 1/2 " + String(dv(low)))
    require(abs(dv(up) + 1.295038172587e11) <= 1e3, "F(2^41, 2^41)'s tail at 2: " + String(dv(up)))


def _no_step(value: D64, far: D64, what: String) raises:
    require(dv(value) > 1e-300 and dv(value) < 1e-250, what + ": the value " + String(dv(value)) + " is not where both forms exist")
    _within(far, dv(dlog(value)), 1e-11, what + ": the far logarithm against the logarithm of the value")


def test_no_step_at_the_switch() raises:
    # Student at 36 and 1e15 degrees of freedom (the value is TOMS 708's expansion in the large shape, about 4e-284)
    _no_step(dmul(D64_HALF, d_student_sf2(dw(1e15), dw(36.0))), d_student_ask(dw(1e15), dw(36.0), True), "Student, 1e15")
    # a = b = 2^40 at 36.8 standard deviations below the mean (the value is the uniform asymptotic expansion, about 3e-296)
    var a = dw(_A40)
    var off = dw(1.239776611328125e-05)  # 13 2^-20
    _no_step(d_betainc(a, a, dsub(D64_HALF, off), dadd(D64_HALF, off)), d_log_beta_far(a, a, dsub(D64_HALF, off), dadd(D64_HALF, off)),
             "beta(2^40, 2^40)")
    # a = 2^40, b = 10 at a y = 700 (the large-shape expansion and its exact steps, about 1e-284)
    var y = ddiv(dw(175.0), dw(274877906944.0))
    _no_step(d_betainc(a, dw(10.0), dsub(D64_ONE, y), y), d_log_beta_far(a, dw(10.0), dsub(D64_ONE, y), y), "beta(2^40, 10)")
    # a = b = 1000 at x = 0.15 (both read the one fraction: about 5e-295)
    _no_step(d_betainc(dw(1000.0), dw(1000.0), dw(0.15), dw(0.85)), d_log_beta_far(dw(1000.0), dw(1000.0), dw(0.15), dw(0.85)),
             "beta(1000, 1000)")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
