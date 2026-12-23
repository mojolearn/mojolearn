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
is that sum, its angles exact fractions of a turn; the caller's or Taylor's few a_k are made here in float64, chebwin's m
by a run of their own (MC_CHEBYSHEV).

kaiser_bessel_derived is the square root of a running sum of a Kaiser window: a sum a run of points (MC_SUM), the runs
added in order here, and each point the sum before its run and its own part of it (MC_DERIVED).

`point_window` is every other window's points on the column, for the functions that take a window parameter.

CARE: once per call. No state."""
from core.d64_math import dcosh, dpow10
from core.d64_words import dv, dw
from core.member_schema_text import schema_parse_float
from signal.analog_design import acosh64
from signal.design import window_check, window_values
from signal.more_cells import (
    FLAG_RUN, MC_CHEBYSHEV, MC_COSINE_SUM, MC_DERIVED, MC_SHARE, MC_SUM, MC_TOP, MC_WINDOW,
)
from signal.samples_run import SampleTables, samples_list
from signal.sig_math import PI64, m64
from signal.windows import WIN_DPSS, WIN_KAISER, WIN_SYM_FROM_CALL, WIN_SYM_SYMMETRIC, WinSpec, window_base_name, window_suffix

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


def point_window[DEVICE: Bool](spec: WinSpec, length: Int, call_sym: Bool) raises -> List[Float64]:
    """signal/design.mojo `window_values` with the points made on the column: one run of MC_WINDOW. (The Slepian taper is
    no formula of a point: its design is `window_values`'.)"""
    if spec.code == WIN_DPSS or length < 1:
        return window_values(spec, length, call_sym)
    window_check(spec, length, call_sym)
    return _floats(_window_words[DEVICE](spec, length, spec.sym_for(call_sym)))


def _window_words[DEVICE: Bool](spec: WinSpec, length: Int, sym: Bool) raises -> List[UInt64]:
    var words: List[Int64] = [Int64(spec.code), Int64(spec.count), Int64(1 if spec.center_none else 0), Int64(length),
                              Int64(1 if sym else 0)]
    var t = SampleTables(List[UInt64](), List[UInt64](), [dw(spec.p0), dw(spec.p1)], words^)
    return samples_list[MC_WINDOW, 1, DEVICE](t, length, 200)


def _floats(words: List[UInt64]) -> List[Float64]:
    """The window as this library's host tables hold one."""
    var w = List[Float64](capacity=len(words))
    for i in range(len(words)):  # small-loop(a copy of the window's points)
        w.append(dv(words[i]))
    return w^


def _runs(n: Int) -> Int:
    return (n + FLAG_RUN - 1) // FLAG_RUN


def _derived[DEVICE: Bool](length: Int, beta: Float64, sym: Bool) raises -> List[Float64]:
    if not sym:
        raise Error("ValueError: Kaiser-Bessel Derived windows are only defined for symmetric shapes")
    if length < 1:
        return List[Float64]()
    if length % 2 != 0:
        raise Error("ValueError: Kaiser-Bessel Derived windows are only defined for even number of points")
    # the running sums of the Kaiser window: a sum a run of points, the runs in order, then each point its own run's part
    var points = length // 2 + 1
    var kaiser = _window_words[DEVICE](WinSpec(WIN_KAISER, beta, Float64(0), 1, False), points, True)
    var t = SampleTables(kaiser^, List[UInt64](), List[UInt64](), [Int64(points)], True)
    var sums = samples_list[MC_SUM, 1, DEVICE](t, _runs(points), FLAG_RUN)
    var before = List[UInt64](capacity=len(sums) + 1)
    var total = Float64(0)
    for r in range(_runs(points)):  # driver-loop: over the runs of points
        before.append(dw(total))
        total += dv(sums[r])
    before.append(dw(total))
    t.c = before^
    t.q = [Int64(length)]
    return _floats(samples_list[MC_DERIVED, 1, DEVICE](t, length, FLAG_RUN))


def _chebyshev[DEVICE: Bool](m: Int, length: Int, at: Float64) raises -> List[Float64]:
    """chebwin: the samples of the Chebyshev polynomial, their transform, and that over its greatest point (four runs)."""
    var beta = dv(dcosh(dw(acosh64(dv(dpow10(dw(abs(at) / 20.0)))) / Float64(m - 1))))
    var none = SampleTables(List[UInt64](), List[UInt64](), [dw(beta)], [Int64(m)])
    var terms = samples_list[MC_CHEBYSHEV, 1, DEVICE](none, m, 300)
    var sums = SampleTables(terms^, List[UInt64](), [dw(Float64(1))], [Int64(m), Int64(2 * m), Int64(m)])
    var points = samples_list[MC_COSINE_SUM, 1, DEVICE](sums, m, 40 * m)
    var made = SampleTables(points^, List[UInt64](), List[UInt64](), [Int64(m)], True)
    var tops = samples_list[MC_TOP, 1, DEVICE](made, _runs(m), FLAG_RUN)
    var top = dv(tops[0])
    for r in range(1, _runs(m)):  # driver-loop: over the runs of points
        top = max(top, dv(tops[r]))
    made.c = [dw(top)]
    return _floats(samples_list[MC_SHARE, 1, DEVICE](made, length, 20))


def table_window[DEVICE: Bool](kind: Int, length: Int, sym: Bool, given: List[Float64]) raises -> List[Float64]:
    """The window of `kind`: `given` is general_cosine's a; taylor's nbar, sll and norm; chebwin's at; the derived
    window's beta."""
    if length < 0:
        raise Error("ValueError: Window length M must be a non-negative integer")
    if kind == TW_KAISER_DERIVED:
        return _derived[DEVICE](length, given[0], sym)
    if length <= 1:
        return List[Float64](length=length, fill=Float64(1))
    var m = length if sym else length + 1
    if kind == TW_CHEBYSHEV:
        return _chebyshev[DEVICE](m, length, given[0])
    var terms: List[Float64]
    var turn = 2 * m
    var scale = Float64(1.0)
    if kind == TW_COSINE:
        terms = given.copy()
        turn = 2 * (m - 1)
    else:
        if given[0] < 1.0:
            raise Error("ValueError: mojolearn.signal.windows.taylor: nbar must be positive, got " + String(Int(given[0])))
        terms = _taylor_terms(Int(given[0]), given[1])
        if given[2] != 0.0:
            # the value at the middle, where every cosine is 1
            scale = 0.0
            for k in range(len(terms)):  # small-loop(the terms)
                scale += terms[k]
    var words = List[UInt64](capacity=len(terms))
    for k in range(len(terms)):  # small-loop(the terms)
        words.append(dw(terms[k]))
    var t = SampleTables(words^, List[UInt64](), [dw(scale)], [Int64(len(terms)), Int64(turn), Int64(m)])
    return _floats(samples_list[MC_COSINE_SUM, 1, DEVICE](t, length, 40 * len(terms)))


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


def names_table_window(text: String) -> Bool:
    """Whether a (name, *parameters) text names one of these four (`named_table_values`)."""
    var parts = text.split("\x1f")
    var given_name = String(parts[0])
    return table_window_kind(window_base_name(given_name, window_suffix(given_name))) != 0


def named_table_values[DEVICE: Bool](text: String, length: Int, call_sym: Bool, mut made: List[Float64]) raises -> Bool:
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
