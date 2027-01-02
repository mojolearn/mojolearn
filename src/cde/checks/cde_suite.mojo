# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the control paths' bodies on the host (suite bodies only, `run_checks`; the TestSuite entry is
checks/native_tests/cde_check.mojo), on six knots at uneven times and two channels, one with values missing inside and at both ends:

    the transposes      weights . (the coefficients of a change of the series) = (the weights' gradient) . that change, for each kind of path:
                        the coefficients are linear in the observed values
    one curve           a natural path's piece ends where the next begins, with its slope and its second derivative
    a path at a time    `PathValue` and `PathValueBack` transposed in the same sense, the value and the derivative
    Lyndon words        their number for (letters, length), and the places of the first ones
"""
from cde.logsig_cells import logsig_tensor, logsig_words
from cde.path_cells import (
    FIT_HERMITE, FIT_LINEAR, FIT_NATURAL, FIT_RECTILINEAR, PATH_SCRATCH, PP_ASKED, PP_C, PP_L, PP_LEN, PP_LINEAR, PP_NU, PP_TIME,
    PathFit, PathFitBack, PathValue, PathValueBack,
)
from checks.native_tests.testsuite_cases import require
from checks.numerics import _nd_nan
from pkpd.bodies import FPtr, IPtr

comptime _KNOTS = 6
comptime _CHANNELS = 2


def _near(got: Float32, wanted: Float32, apart: Float32, text: String) raises:
    var off = got - wanted
    require(off <= apart and off >= -apart, text + ": " + String(got) + " for " + String(wanted))


def _dot(a: List[Float32], b: List[Float32]) -> Float32:
    var total = Float32(0)
    for i in range(len(a)):
        if b[i] == b[i]:  # (a missing value has no change)
            total += a[i] * b[i]
    return total


def _series(turned: Bool) -> List[Float32]:
    """Two series with the same values missing."""
    var none = _nd_nan()
    if turned:
        var second: List[Float32] = [0.0, none, 1.0, 1.5, 2.5, none, 3.5, -1.0, 4.0, 2.0, 5.0, none]
        return second^
    var first: List[Float32] = [0.0, none, 1.0, 0.5, 2.5, none, 3.5, 2.0, 4.0, -1.0, 5.0, none]
    return first^


def _weights(count: Int) -> List[Float32]:
    var made = List[Float32](capacity=count)
    for i in range(count):
        made.append(Float32((7 * i) % 11 - 5) / Float32(4))
    return made^


def _fit[KIND: Int](mut x: List[Float32], mut t: List[Float32], count: Int) -> List[Float32]:
    var p = List[Int32](length=PP_LEN, fill=Int32(0))
    p[PP_L] = Int32(_KNOTS)
    p[PP_C] = Int32(_CHANNELS)
    var scratch = List[Float32](length=PATH_SCRATCH * _KNOTS, fill=Float32(0))
    var made = List[Float32](length=count, fill=Float32(0))
    var xp = FPtr(unsafe_from_address=Int(x.unsafe_ptr()))
    var tp = FPtr(unsafe_from_address=Int(t.unsafe_ptr()))
    var gp = FPtr(unsafe_from_address=Int(scratch.unsafe_ptr()))
    var hp = FPtr(unsafe_from_address=Int(made.unsafe_ptr()))
    var pp = IPtr(unsafe_from_address=Int(p.unsafe_ptr()))
    for item in range(_CHANNELS):
        PathFit[KIND].run(item, 0, 0, xp, tp, tp, tp, tp, tp, gp, hp, pp, pp)
    _ = len(x) + len(t) + len(scratch) + len(p)
    return made^


def _fit_back[KIND: Int](mut x: List[Float32], mut t: List[Float32], mut given: List[Float32]) -> List[Float32]:
    var p = List[Int32](length=PP_LEN, fill=Int32(0))
    p[PP_L] = Int32(_KNOTS)
    p[PP_C] = Int32(_CHANNELS)
    var scratch = List[Float32](length=PATH_SCRATCH * _KNOTS, fill=Float32(0))
    var made = List[Float32](length=_KNOTS * _CHANNELS, fill=Float32(0))
    var xp = FPtr(unsafe_from_address=Int(x.unsafe_ptr()))
    var tp = FPtr(unsafe_from_address=Int(t.unsafe_ptr()))
    var cp = FPtr(unsafe_from_address=Int(given.unsafe_ptr()))
    var gp = FPtr(unsafe_from_address=Int(scratch.unsafe_ptr()))
    var hp = FPtr(unsafe_from_address=Int(made.unsafe_ptr()))
    var pp = IPtr(unsafe_from_address=Int(p.unsafe_ptr()))
    for item in range(_CHANNELS):
        PathFitBack[KIND].run(item, 0, 0, xp, tp, cp, tp, tp, tp, gp, hp, pp, pp)
    _ = len(x) + len(t) + len(given) + len(scratch) + len(p)
    return made^


def _transposed[KIND: Int](name: String, count: Int) raises:
    var t: List[Float32] = [0.0, 1.0, 2.5, 3.5, 4.0, 5.0]
    var one = _series(False)
    var other = _series(True)
    var low = _fit[KIND](one, t, count)
    var high = _fit[KIND](other, t, count)
    var weights = _weights(count)
    var back = _fit_back[KIND](one, t, weights)
    var change = List[Float32](capacity=len(one))
    for i in range(len(one)):
        change.append(other[i] - one[i])
    _near(_dot(weights, high) - _dot(weights, low), _dot(back, change), 2e-4, name + ": the transpose")


def _one_curve() raises:
    var t: List[Float32] = [0.0, 1.0, 2.5, 3.5, 4.0, 5.0]
    var x = _series(False)
    var made = _fit[FIT_NATURAL](x, t, (_KNOTS - 1) * 4 * _CHANNELS)
    for j in range(_CHANNELS):
        for i in range(_KNOTS - 2):
            var at = i * 4 * _CHANNELS + j
            var then = at + 4 * _CHANNELS
            var f = t[i + 1] - t[i]
            var b = made[at + _CHANNELS]
            var c = made[at + 2 * _CHANNELS]
            var d = made[at + 3 * _CHANNELS]
            _near(made[at] + (b + (c / 2 + d / 3 * f) * f) * f, made[then], 1e-5, "natural: the value at a knot")
            _near(b + (c + d * f) * f, made[then + _CHANNELS], 1e-5, "natural: the slope at a knot")
            _near(c + 2 * d * f, made[then + 2 * _CHANNELS], 2e-5, "natural: the second derivative at a knot")


def _at_times(linear: Bool, slope: Bool) raises:
    """Two times, one of them past the last knot."""
    var words = _KNOTS * _CHANNELS if linear else (_KNOTS - 1) * 4 * _CHANNELS
    var p = List[Int32](length=PP_LEN + 2, fill=Int32(0))
    p[PP_L] = Int32(_KNOTS)
    p[PP_C] = Int32(_CHANNELS)
    p[PP_LINEAR] = Int32(1) if linear else Int32(0)
    p[PP_ASKED] = 2
    p[PP_NU] = Int32(1) if slope else Int32(0)
    p[PP_LEN] = 1
    p[PP_LEN + 1] = 4
    var wide: List[Float32] = [1.0, 1.5, 1.0, 0.5, 1.0]
    var since: List[Float32] = [0.75, 1.25]
    var path = _weights(words)
    var given: List[Float32] = [1.0, -0.5, 0.25, 2.0]
    var values = List[Float32](length=4, fill=Float32(0))
    var back = List[Float32](length=words, fill=Float32(0))
    var ap = FPtr(unsafe_from_address=Int(path.unsafe_ptr()))
    var bp = FPtr(unsafe_from_address=Int(wide.unsafe_ptr()))
    var dp = FPtr(unsafe_from_address=Int(since.unsafe_ptr()))
    var cp = FPtr(unsafe_from_address=Int(given.unsafe_ptr()))
    var vp = FPtr(unsafe_from_address=Int(values.unsafe_ptr()))
    var hp = FPtr(unsafe_from_address=Int(back.unsafe_ptr()))
    var pp = IPtr(unsafe_from_address=Int(p.unsafe_ptr()))
    for item in range(4):
        PathValue[DType.float32].run(item, 0, 0, ap, bp, cp, dp, bp, bp, bp, vp, pp, pp)
    for item in range(_CHANNELS):
        PathValueBack[DType.float32].run(item, 0, 0, ap, bp, cp, dp, bp, bp, bp, hp, pp, pp)
    _ = len(p) + len(wide) + len(since)
    _near(_dot(given, values), _dot(back, path), 5e-5, "a path at two times: the transpose")


def _words() raises:
    require(len(logsig_words(2, 3)) == 5, "two letters to length 3: 2 + 1 + 2 Lyndon words")
    require(len(logsig_words(3, 2)) == 6, "three letters to length 2: 3 + 3")
    require(len(logsig_words(2, 4)) == 8, "two letters to length 4: 2 + 1 + 2 + 3")
    require(len(logsig_words(1, 3)) == 1, "one letter has one word")
    var places = logsig_words(2, 2)
    require(places[0] == 1 and places[1] == 2 and places[2] == 4, "1, 2 and 12 stand at 1, 2 and 4")
    require(logsig_tensor(2, 3, 100) == 15, "1 + 2 + 4 + 8")
    require(logsig_tensor(2, 3, 10) == 11, "more than the most")


def run_checks() raises:
    var cubic = (_KNOTS - 1) * 4 * _CHANNELS
    _transposed[FIT_LINEAR]("linear", _KNOTS * _CHANNELS)
    _transposed[FIT_RECTILINEAR]("rectilinear", (2 * _KNOTS - 1) * _CHANNELS)
    _transposed[FIT_HERMITE]("backward differences", cubic)
    _transposed[FIT_NATURAL]("natural", cubic)
    _one_curve()
    _at_times(True, False)
    _at_times(True, True)
    _at_times(False, False)
    _at_times(False, True)
    _words()
