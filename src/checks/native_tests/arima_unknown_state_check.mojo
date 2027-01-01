# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ARIMA(enforce_stationarity=False) behind a gap (arima/impl/wide_body.mojo `_least_seen`): the likelihood at given
parameters by hand, where a small autoregressive term is all that an observation sees an unknown state through."""
from std.math import nan
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from arima.impl.wide_body import arima_wide_words, wide_kalman_body

comptime _FP = MutPointer[Float32, MutAnyOrigin]
comptime _IP = MutPointer[Int32, MutAnyOrigin]


def _at(mut words: List[Float32]) -> _FP:
    return _FP(unsafe_from_address=Int(words.unsafe_ptr()))


def _loglike(var y: List[Float32], var ar: List[Float32]) -> Float32:
    """log L of the autoregression `ar` with unit noise over y, its state unknown at the start."""
    var p = len(ar)
    var work = List[Float32](length=arima_wide_words(p, 0, True), fill=Float32(0.0))
    var none = List[Float32](length=1, fill=Float32(0.0))
    var unit = List[Float32](length=1, fill=Float32(1.0))
    var answer = List[Float32](length=1, fill=Float32(0.0))
    var info = List[Int32](length=2, fill=Int32(0))
    var ip = _IP(unsafe_from_address=Int(info.unsafe_ptr()))
    var zero = _at(none)
    wide_kalman_body[False, True, False](
        0, _at(work), _at(y), zero, zero, zero, _at(ar), zero, zero, zero, _at(unit), zero, _at(answer), zero, ip,
        ip.unsafe_offset(1), len(y), 0, p, 0, 0, 0, 0, 0, 0, False, False, False)
    _ = len(work) + len(y) + len(ar) + len(none) + len(unit) + len(info)  # read through their addresses above
    return answer[0]


def test_one_term() raises:
    """y = gap, 3, 1 with phi = 0.02: 3 finds the state whatever phi is, and 1 is 0.06 plus noise:
    -(log 2 pi + 0.94^2) / 2."""
    var said = _loglike([nan[DType.float32](), 3.0, 1.0], [0.02])
    require(abs(said + 1.3607385) < 1e-5, "one small term: " + String(said))


def test_two_terms() raises:
    """y = 2, gap, 1, 1 with phi = 0.01, 0.5: 2 finds the first state and 1 the second, through 0.01^2 = 1e-4: the value in
    the gap is (1 - 0.5 x 2 - e3) / 0.01, 0 with the variance 1e4. The last is 0.01 x 1 + 0.5 of it plus noise: mean 0.01,
    variance 2501: -(log 2 pi + log 2501 + 0.99^2 / 2501) / 2."""
    var said = _loglike([2.0, nan[DType.float32](), 1.0, 1.0], [0.01, 0.5])
    require(abs(said + 4.8313575) < 1e-3, "two terms, the first small: " + String(said))


def test_no_gap() raises:
    """y = 1, 2, 5, 9 with phi = 30, -200: two values find the two states, and the others miss by 5 - 60 + 200 = 145 and
    9 - 150 + 400 = 259: -(2 log 2 pi + 145^2 + 259^2) / 2. The terms' size is nothing to what is found."""
    var said = _loglike([1.0, 2.0, 5.0, 9.0], [30.0, -200.0])
    require(abs(said + 44054.8378771) < 0.05, "no gap: " + String(said))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
