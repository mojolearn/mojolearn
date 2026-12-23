# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WINDOWS THAT TAKE A TABLE (lane w752b, 2026-12-23): scipy.signal.windows' general_cosine, taylor, chebwin and
kaiser_bessel_derived (SciPy 1.18.1, _windows.py). The other windows are point formulas of two parameters
(signal/windows.mojo's codes).

ONE BODY FOR THREE. general_cosine, taylor and chebwin of m points are the same sum about their middle,
sum_k a_k cos(2 pi k t / D) with t = 2 n - (m - 1): general_cosine has D = 2 (m - 1) and the caller's a_k; taylor has
D = 2 m and a_k twice Taylor's F_k (a_0 = 1); chebwin has D = 2 m and a_k the samples of the Chebyshev polynomial, which
is SciPy's inverse transform written term by term, an even and an odd length alike. signal/more_cells.mojo MC_COSINE_SUM
is that sum, its angles exact fractions of a turn; the tables, a few numbers for a design and m for chebwin, are made
here in float64.

kaiser_bessel_derived is the square root of a running sum of a Kaiser window: a chain over half the window, made on the
host with the other designs.

CARE: once per call. No state."""
from std.math import sqrt
from core.d64_math import dcosh, dpow10
from core.d64_words import dv, dw
from core.member_schema_text import schema_parse_float
from signal.analog_design import acosh64, atan64
from signal.design import window_values
from signal.more_cells import MC_COSINE_SUM
from signal.samples_run import SampleTables, samples_list
from signal.sig_math import PI64, cospi64, m64
from signal.windows import WIN_KAISER, WIN_SYM_FROM_CALL, WIN_SYM_SYMMETRIC, WinSpec, window_base_name, window_suffix

comptime TW_COSINE = 1
comptime TW_TAYLOR = 2
comptime TW_CHEBYSHEV = 3
comptime TW_KAISER_DERIVED = 4


def _taylor_terms(nbar: Int, sll: Float64) -> List[Float64]:
    """1, 2 F_1, .., 2 F_{nbar - 1}."""
    var level = dv(dpow10(dw(sll / 20.0)))
    var a = acosh64(level) / PI64
    var a2 = m64(a, a)
    var edge = Float64(nbar) - 0.5
    var s2 = Float64(nbar * nbar) / (a2 + m64(edge, edge))
    var terms: List[Float64] = [1.0]
    for m in range(1, nbar):  # small-loop(the terms)
        var m2 = Float64(m * m)
        var top = Float64(1.0) if m % 2 == 1 else Float64(-1.0)
        var low = Float64(2.0)
        for i in range(1, nbar):  # small-loop(the terms)
            var half = Float64(i) - 0.5
            top = m64(top, 1.0 - m2 / s2 / (a2 + m64(half, half)))
            if i != m:
                low = m64(low, 1.0 - m2 / Float64(i * i))
        terms.append(2.0 * (top / low))
    return terms^


def _chebyshev_terms(m: Int, at: Float64) -> List[Float64]:
    """The Chebyshev polynomial of degree m - 1 at beta cos(pi k / m)."""
    var order = Float64(m - 1)
    var beta = dv(dcosh(dw(acosh64(dv(dpow10(dw(abs(at) / 20.0)))) / order)))
    var terms = List[Float64](capacity=m)
    for k in range(m):  # small-loop(the window's points: a design's table)
        var x = m64(beta, cospi64(Float64(k) / Float64(m)))
        if abs(x) > 1.0:
            var v = dv(dcosh(dw(m64(order, acosh64(abs(x))))))
            terms.append(-v if x < 0.0 and m % 2 == 0 else v)
        else:
            # cos(order acos x), acos x = 2 atan sqrt((1 - x) / (1 + x))
            var angle = PI64 if x == -1.0 else 2.0 * atan64(sqrt((1.0 - x) / (1.0 + x)))
            terms.append(cospi64(m64(order, angle) / PI64))
    return terms^


def _derived(length: Int, beta: Float64, sym: Bool) raises -> List[Float64]:
    if not sym:
        raise Error("ValueError: Kaiser-Bessel Derived windows are only defined for symmetric shapes")
    if length < 1:
        return List[Float64]()
    if length % 2 != 0:
        raise Error("ValueError: Kaiser-Bessel Derived windows are only defined for even number of points")
    var half = length // 2
    var kaiser = window_values(WinSpec(WIN_KAISER, beta, Float64(0), 1, False), half + 1, True)
    for i in range(1, half + 1):  # small-loop(a design's running sum)
        kaiser[i] += kaiser[i - 1]
    var w = List[Float64](length=length, fill=Float64(0))
    for i in range(half):  # small-loop(half the window)
        w[i] = sqrt(kaiser[i] / kaiser[half])
        w[length - 1 - i] = w[i]
    return w^


def table_window[DEVICE: Bool](kind: Int, length: Int, sym: Bool, given: List[Float64]) raises -> List[Float64]:
    """The window of `kind`: `given` is general_cosine's a; taylor's nbar, sll and norm; chebwin's at; the derived
    window's beta."""
    if length < 0:
        raise Error("ValueError: Window length M must be a non-negative integer")
    if kind == TW_KAISER_DERIVED:
        return _derived(length, given[0], sym)
    if length <= 1:
        return List[Float64](length=length, fill=Float64(1))
    var m = length if sym else length + 1
    var terms: List[Float64]
    var turn = 2 * m
    var scale = Float64(1.0)
    if kind == TW_COSINE:
        terms = given.copy()
        turn = 2 * (m - 1)
    elif kind == TW_TAYLOR:
        if given[0] < 1.0:
            raise Error("ValueError: mojolearn.signal.windows.taylor: nbar must be positive, got " + String(Int(given[0])))
        terms = _taylor_terms(Int(given[0]), given[1])
        if given[2] != 0.0:
            # the value at the middle, where every cosine is 1
            scale = 0.0
            for k in range(len(terms)):  # small-loop(the terms)
                scale += terms[k]
    else:
        terms = _chebyshev_terms(m, given[0])
    var words = List[UInt64](capacity=len(terms))
    for k in range(len(terms)):  # small-loop(the terms)
        words.append(dw(terms[k]))
    var t = SampleTables(words^, List[UInt64](), [dw(scale)], [Int64(len(terms)), Int64(turn), Int64(m)])
    var points = samples_list[MC_COSINE_SUM, 1, DEVICE](t, m, 40 * len(terms))
    var w = List[Float64](capacity=length)
    var top = Float64(0.0)
    for i in range(m):  # small-loop(the window's points: a design's numbers)
        var v = dv(points[i])
        top = v if i == 0 else max(top, v)
        if i < length:
            w.append(v)
    if kind == TW_CHEBYSHEV:
        for i in range(length):  # small-loop(the window's points)
            w[i] = w[i] / top
    return w^


def table_window_kind(name: String) -> Int:
    """scipy.signal.get_window's names of these windows; 0: another window."""
    if name == "general_cosine":
        return TW_COSINE
    if name == "taylor" or name == "taylorwin":
        return TW_TAYLOR
    if name == "chebwin" or name == "cheb":
        return TW_CHEBYSHEV
    if name == "kaiser_bessel_derived" or name == "kbd":
        return TW_KAISER_DERIVED
    return 0


def named_table_values[DEVICE: Bool = False](text: String, length: Int, call_sym: Bool, mut made: List[Float64]) raises -> Bool:
    """The window of a (name, *parameters) text (its items joined by "\x1f"), when it is one of these four: SciPy's
    get_window. A name's '_symmetric' or '_periodic' overrides `call_sym`. general_cosine's coefficients are its items."""
    var parts = text.split("\x1f")
    var given_name = String(parts[0])
    var suffix = window_suffix(given_name)
    var name = window_base_name(given_name, suffix)
    var kind = table_window_kind(name)
    if kind == 0:
        return False
    var sym = call_sym if suffix == WIN_SYM_FROM_CALL else suffix == WIN_SYM_SYMMETRIC
    var given = List[Float64]()
    for i in range(1, len(parts)):  # small-loop(the window's parameters)
        var item = String(parts[i])
        if kind == TW_TAYLOR and i == 3 and (item == "True" or item == "False"):
            given.append(Float64(1) if item == "True" else Float64(0))
            continue
        var parsed = schema_parse_float(String(item.strip()))
        if not parsed.ok:
            raise Error("TypeError: mojolearn.signal: the window parameter must be a real number, got '" + item + "'")
        given.append(parsed.number)
    if kind == TW_TAYLOR:
        if len(given) == 0:
            given.append(4.0)
        if len(given) == 1:
            given.append(30.0)
        if len(given) == 2:
            given.append(1.0)
    if len(given) == 0:
        raise Error("ValueError: '" + name + "' must have parameters, but window='" + name + "'!")
    if len(given) > (3 if kind == TW_TAYLOR else 1) and kind != TW_COSINE:
        raise Error("TypeError: mojolearn.signal: the '" + name + "' window got " + String(len(parts) - 1) + " parameters")
    made = table_window[DEVICE](kind, length, sym, given)
    return True
