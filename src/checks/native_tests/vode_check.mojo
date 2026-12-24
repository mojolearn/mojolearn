# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""VODE's coefficients and its changes of order (optimize/vode_body.mojo, the body every column runs) against values worked
by hand (lane w819, 2026-12-24). h = 1 throughout.

A CONSTANT STEP. tq_2 is what the correction e is divided by to give the formula's error, so with e = E h^(q+1) y^(q+1) and
the formula's known error C h^(q+1) y^(q+1) it is E / C; tq_3 is E over the C of the order q + 1, the difference of two
corrections being E h^(q+2) y^(q+2):
  BDF 1  l = 1 + x; e = h^2 y'', C = 1/2: tq_2 = 2. BDF 2 has C = 2/9: tq_3 = 9/2
  BDF 2  1 / xi* = 3/2 - 1: l = (1 + x)(1 + x/2) = 1, 3/2, 1/2. The history holds y_(n-1), f_(n-1) and y_(n-2), so y_n(0) =
         y_(n-2) + 2 h f_(n-1); with 3/2 Y_n - 2 Y_(n-1) + 1/2 Y_(n-2) = h Y'_n - h^3/3 Y''' (Taylor) the f of the formula is
         Y' - h^2/3 Y''', so e = h^3/3 Y''' + 2/3 h^3 Y''' = h^3 Y''': tq_2 = 9/2; BDF 3 has C = 3/22: tq_3 = 22/3; z[2] =
         h^2 y''/2 is itself BDF 1's error: tq_1 = 1
  Adams 1  l = 1 + x: tq_2 = 2; the trapezium has C = 1/12: tq_3 = 12
  Adams 2  l' = c (1 + x), l(-1) = 0: l = 1, 2, 1. The prediction (AB2, 5/12 h^3 y''') less the correction (-1/12) is 1/2:
         tq_2 = 6; order 3 has C = 1/24 and E = 1/2: tq_3 = 12; tq_1 = 1 as above
A VARIABLE STEP, tau_1 = 1/2, so xi_2 = 3/2:
  BDF 3  prod = (1 + x)(1 + 2x/3) = 1, 5/3, 2/3; 1 / xi* = 11/6 - 5/3 = 1/6: l = 1, 11/6, 2/3 + 5/18 = 17/18, 1/9; l_1 is the
         constant step's 11/6: the leading coefficient stays
  Adams 3  the integral of that prod from -1 to 0 is 1 - 5/6 + 2/9 = 7/18: l = 1, 18/7, 5/6 * 18/7 = 15/7, 2/9 * 18/7 = 4/7
         (l(-1) = 1 - 18/7 + 15/7 - 4/7 = 0)
A LOWER ORDER, 4 to 3 on tau = 1, of the history z = (0, 0, 0, 0, 1):
  Adams  D' = 4 x (x + 1)(x + 2), D = x^4 + 4 x^3 + 4 x^2: z[2] = -4, z[3] = -4
  BDF    D = x^2 (x + 1)(x + 2) = x^4 + 3 x^3 + 2 x^2: z[2] = -2, z[3] = -3
A HIGHER ORDER, BDF 2 to 3 with tau = (1, 2): xi_1 = 1, xi_2 = 3, T = (3/2 - 1 - 1/3) / 3 = 1/18; the kept correction 18 gives
z[3] = 1 and D = x^2 (x + 1): z[2] = 1."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from optimize.lsoda_body import ivs_layout, ivs_words
from optimize.vode_body import VODE_ROWS, _EL, _TAU, _TQ, _adjust, _coefficients
from optimize.words import IVP_METHOD_VODE
from pkpd.bodies import FPtr

comptime _ORDER_MOST = 5  # maxord of the two changes of order


def _near(got: Float32, want: Float64, name: String) raises:
    """Eight roundings of the value."""
    require(abs(Float64(got) - want) <= 5e-7 * max(abs(want), 1.0), name + ": " + String(got) + " for " + String(want))


def _made(bdf: Bool, q: Int, tau: List[Float32]) -> List[Float32]:
    """l (13 words), then tq (5), at h = 1 with the orders compared next."""
    var o = ivs_layout[IVP_METHOD_VODE](1, 0, 0, Float32(0), Float32(0), Float32(0))
    var ws = List[Float32](length=ivs_words(IVP_METHOD_VODE, 1), fill=Float32(0))
    for i in range(len(tau)):  # small-loop(the last steps)
        ws[o.rr + _TAU + i] = tau[i]
    var p: FPtr = ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    _coefficients(p, o.rr, bdf, q, Float32(1), 1)
    var made = List[Float32](capacity=18)
    for i in range(13):  # small-loop(l)
        made.append(ws[o.rr + _EL + i])
    for i in range(5):  # small-loop(tq)
        made.append(ws[o.rr + _TQ + i])
    return made^


def _history(bdf: Bool, q: Int, more: Bool, tau: List[Float32], at: Int, value: Float32) -> List[Float32]:
    """The history (one component) after a change of order, its row `at` having been `value` and the others 0."""
    var o = ivs_layout[IVP_METHOD_VODE](1, 0, 0, Float32(0), Float32(0), Float32(0))
    var ws = List[Float32](length=ivs_words(IVP_METHOD_VODE, 1), fill=Float32(0))
    for i in range(len(tau)):  # small-loop(the last steps)
        ws[o.rr + _TAU + i] = tau[i]
    ws[o.dd + at] = value
    var p: FPtr = ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    _adjust(p, o, bdf, q, Float32(1), more, _ORDER_MOST)
    var z = List[Float32](capacity=VODE_ROWS)
    for i in range(VODE_ROWS):  # small-loop(the rows)
        z.append(ws[o.dd + i])
    return z^


def _check(made: List[Float32], first: Int, want: List[Float64], name: String) raises:
    for i in range(len(want)):  # small-loop(a few words)
        _near(made[first + i], want[i], name + " word " + String(i))


def test_constant_step() raises:
    var even: List[Float32] = [1.0, 1.0, 1.0]
    var b1 = _made(True, 1, even)
    _check(b1, 0, [1.0, 1.0], "BDF 1 l")
    _near(b1[13 + 1], 2.0, "BDF 1 tq_2")
    _near(b1[13 + 2], 4.5, "BDF 1 tq_3")
    var b2 = _made(True, 2, even)
    _check(b2, 0, [1.0, 1.5, 0.5], "BDF 2 l")
    _check(b2, 13, [1.0, 4.5, 22.0 / 3.0, 0.45], "BDF 2 tq")
    var a1 = _made(False, 1, even)
    _check(a1, 0, [1.0, 1.0], "Adams 1 l")
    _near(a1[13 + 1], 2.0, "Adams 1 tq_2")
    _near(a1[13 + 2], 12.0, "Adams 1 tq_3")
    var a2 = _made(False, 2, even)
    _check(a2, 0, [1.0, 2.0, 1.0], "Adams 2 l")
    _check(a2, 13, [1.0, 6.0, 12.0, 0.6], "Adams 2 tq")


def test_variable_step() raises:
    var tau: List[Float32] = [0.5, 0.5, 0.5]
    _check(_made(True, 3, tau), 0, [1.0, 11.0 / 6.0, 17.0 / 18.0, 1.0 / 9.0], "BDF 3 l")
    _check(_made(False, 3, tau), 0, [1.0, 18.0 / 7.0, 15.0 / 7.0, 4.0 / 7.0], "Adams 3 l")


def test_lower_order() raises:
    var even: List[Float32] = [1.0, 1.0, 1.0, 1.0]
    _check(_history(False, 4, False, even, 4, Float32(1)), 0, [0.0, 0.0, -4.0, -4.0], "Adams 4 to 3 z")
    _check(_history(True, 4, False, even, 4, Float32(1)), 0, [0.0, 0.0, -2.0, -3.0], "BDF 4 to 3 z")


def test_higher_order() raises:
    var tau: List[Float32] = [1.0, 2.0]
    _check(_history(True, 2, True, tau, _ORDER_MOST, Float32(18)), 0, [0.0, 0.0, 1.0, 1.0], "BDF 2 to 3 z")
    _check(_history(False, 2, True, tau, 3, Float32(7)), 0, [0.0, 0.0, 0.0, 0.0], "Adams 2 to 3 z")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
