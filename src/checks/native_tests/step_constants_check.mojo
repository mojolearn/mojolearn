# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPPERS' NUMBERS ARE ROUNDED ONCE IN EITHER WORD (lane S10c, 2027-01-01). core/rk_tableau.mojo and pkpd/width_steps.mojo keep each number as
the float64 nearest it, from which a float32 kernel's word is rounded: two roundings of one number.

WHEN THEY DIFFER FROM ONE. The float32 nearest to x and the one nearest to d, the float64 nearest to x, are two numbers only where a midpoint of
neighbouring float32 numbers lies between x and d or is d. A midpoint has 25 significant bits, so it is a float64 number, and no float64 number
lies between x and the nearest one: only d itself can be that midpoint. Then its last 29 bits are 1 and 28 zeros. So one look at the last 29 bits
of each float64 word says that its float32 word is the one nearest to the number as it was written, whatever its decimals are."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.rk_tableau import dop853_words, rk23_words, rk45_a, rk45_b, rk45_c, rk45_e, rk45_p
from dae.stepper import dae_radau_rate
from pkpd.implicit_coefficients import (
    RX_C0, RX_C1, RX_E0, RX_E1, RX_E2, RX_IM, RX_P00, RX_P01, RX_P02, RX_P10, RX_P11, RX_P12, RX_P20, RX_P21, RX_P22, RX_RE, RX_REAL, _bdf_alpha,
    _bdf_error_const, _bdf_gamma, _radau_ti0, _radau_ti1, _radau_ti2,
)
from pkpd.width_steps import oint, onum
from stiff.ark_table import ARK_STAGES, ark_explicit, ark_gamma, ark_implicit, ark_less, ark_time

comptime _W = DType.uint64


def _once(word: UInt64, name: String) raises:
    require((word & UInt64(0x1FFFFFFF)) != UInt64(0x10000000), name + " lies on the midpoint of two float32 numbers: write its float32 word by itself")


def test_explicit_tableaus() raises:
    var pairs: List[List[UInt64]] = [rk23_words[_W](), dop853_words[_W]()]
    for k in range(len(pairs)):  # small-loop(the two tables)
        for e in range(len(pairs[k])):  # small-loop(a table's words)
            _once(pairs[k][e], String("RK23's" if k == 0 else "DOP853's") + " word " + String(e))
    for s in range(7):  # small-loop(RK45's stages)
        if s > 0 and s < 6:
            _once(rk45_c[_W](s), "RK45's c " + String(s))
            for j in range(s):  # small-loop(the stages before)
                _once(rk45_a[_W](s, j), "RK45's a " + String(s) + ", " + String(j))
        if s < 6:
            _once(rk45_b[_W](s), "RK45's b " + String(s))
        _once(rk45_e[_W](s), "RK45's e " + String(s))
        for q in range(4):  # small-loop(the interpolant's powers)
            _once(rk45_p[_W](s, q), "RK45's p " + String(s) + ", " + String(q))


def test_implicit_coefficients() raises:
    for k in range(6):  # small-loop(BDF's orders)
        _once(_bdf_gamma[_W](k), "BDF's gamma " + String(k))
        _once(_bdf_alpha[_W](k), "BDF's alpha " + String(k))
        _once(_bdf_error_const[_W](k), "BDF's error constant " + String(k))
    var radau: List[UInt64] = [
        onum[_W, RX_REAL](), onum[_W, RX_RE](), onum[_W, RX_IM](), onum[_W, RX_C0](), onum[_W, RX_C1](), onum[_W, RX_E0](), onum[_W, RX_E1](),
        onum[_W, RX_E2](), onum[_W, RX_P00](), onum[_W, RX_P10](), onum[_W, RX_P20](), onum[_W, RX_P01](), onum[_W, RX_P11](), onum[_W, RX_P21](),
        onum[_W, RX_P02](), onum[_W, RX_P12](), onum[_W, RX_P22](),
    ]
    for k in range(len(radau)):  # small-loop(Radau's numbers)
        _once(radau[k], "Radau's number " + String(k))
    var one = oint[_W](1)
    var none = oint[_W](0)
    for k in range(3):  # small-loop(the columns of T^-1, each read off a unit vector: 1 times a number, and zeros added to it)
        var a = one if k == 0 else none
        var b = one if k == 1 else none
        var c = one if k == 2 else none
        _once(_radau_ti0(a, b, c), "Radau's T^-1, row 0, " + String(k))
        _once(_radau_ti1(a, b, c), "Radau's T^-1, row 1, " + String(k))
        _once(_radau_ti2(a, b, c), "Radau's T^-1, row 2, " + String(k))
        for s in range(3):  # small-loop(the stages)
            _once(dae_radau_rate[_W](s, k), "Radau's A^-1, " + String(s) + ", " + String(k))


def test_additive_pair() raises:
    """stiff/ark_table.mojo's quotients, and the numbers of Radau's T and the least scale as the steps of a large state write them."""
    _once(ark_gamma[_W](), "ARK3(2)4L[2]SA's gamma")
    for i in range(ARK_STAGES):  # small-loop(the stages)
        _once(ark_time[_W](i), "ARK3(2)4L[2]SA's c " + String(i))
        _once(ark_less[_W](i), "ARK3(2)4L[2]SA's b less the embedded b " + String(i))
        for j in range(i):  # small-loop(the stages before)
            _once(ark_explicit[_W](i, j), "ARK3(2)4L[2]SA's explicit a " + String(i) + ", " + String(j))
            _once(ark_implicit[_W](i, j), "ARK3(2)4L[2]SA's implicit a " + String(i) + ", " + String(j))
    var written: List[UInt64] = [
        onum[_W, 0.09443876248897524](), onum[_W, -0.14125529502095421](), onum[_W, 0.03002919410514742](), onum[_W, 0.25021312296533332](),
        onum[_W, 0.20412935229379994](), onum[_W, -0.38294211275726192](), onum[_W, 1e-15](),
    ]
    for k in range(len(written)):  # small-loop(the numbers)
        _once(written[k], "a large state's number " + String(k))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
