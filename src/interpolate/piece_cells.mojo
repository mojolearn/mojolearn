# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LINES AND PIECEWISE POLYNOMIALS (lane w764): interp1d's and interp's values, the slopes of the monotone, Akima's and
the cubic spline's pieces, a piece's coefficients, and the calculus of a piecewise polynomial. Each function is one unit
of a launch (interpolate/words.mojo IC_*), called by interpolate/cells.mojo `interp_cell` on the host and in a kernel.

THE FORMULAS are the published ones, as scipy.interpolate 1.18.1 states them: the monotone slopes are Fritsch and
Butland's weighted harmonic mean with the three-point ends of Moler's pchiptx; Akima's slopes with the two further
slopes a side extrapolated, and the modified weights of makima; the cubic spline's tridiagonal system for its
second derivatives (the same spline as SciPy's system for the slopes gives).

Float64 words in one fixed order; no allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dfloor, dfrom_int, dge, dgt,
    disnan, dle, dlt, dmax, dmul, dneg, dsub, dto_int,
)
from core.d64_math import choose_exact
from core.spline_cells import pw_axis_word, pw_horner, pw_segment
from decomposition.structured_cells import StPtr
from interpolate.words import (
    END_CHORD, END_FIRST, END_NOT_A_KNOT, END_PARABOLA, END_SECOND, IP_BLOCK, IP_RUN, InterpArgs, LINE_LINEAR, LINE_NEAREST,
    LINE_NEAREST_UP, LINE_NEXT, LINE_PREVIOUS, OUT_EDGE, OUT_EXTEND, OUT_PERIOD, OUT_WORDS, OUT_ZERO, ROOT_HEAD,
    ip_blocks, ip_root_step,
)
from x_decomp.cells import I32Ptr

comptime _THREE = UInt64(0x4008000000000000)
#: 1e-9: below this part of the largest weight Akima's slope is the mean of its two outer slopes
comptime _AKIMA_BREAK = UInt64(0x3E112E0BE826D695)
#: 2^-50: a value of a polynomial below this part of its terms' sizes counts as a zero
comptime _ROOT_ZERO = UInt64(0x3CD0000000000000)
#: The halvings of a root's bracket: one of doubles of one sign ends sooner, when its middle is an end of it.
comptime _ROOT_HALVINGS = 1100
#: The most powers of a piece whose roots are sought, or that is in the Bernstein basis (a kernel's frame).
comptime PIECE_WIDE = 32


@always_inline
def ip_outside(mode: Int, x: D64, low: D64, high: D64, mut state: Int) -> D64:
    """The point that answers for x under `mode` (OUT_*): state 0 evaluate there, 1 NaN, 2 zero."""
    state = 0
    if disnan(x):
        state = 1
        return x
    if mode == OUT_PERIOD:
        var span = dsub(high, low)
        var away = dsub(x, low)
        return dadd(low, dsub(away, dmul(dfloor(ddiv(away, span)), span)))
    if mode == OUT_EXTEND:
        return x
    var under = dlt(x, low)
    if not under and not dgt(x, high):
        return x
    if mode == OUT_EDGE:
        return low if under else high
    state = 2 if mode == OUT_ZERO else 1
    return x


# ---------------------------------------------------------------- lines


@always_inline
def ic_line(u: Int, a: InterpArgs, w: StPtr):
    """IC_LINE. i0 the n places, ascending; i1 the values (A, n, B); i2 the Q points; i3 the answers (A, Q, B); i4 n;
    i5 the kind (LINE_*); i6 what a point outside takes (OUT_EXTEND; OUT_WORDS: word i7 below, i7 + 1 above, an odd curve
    those two further (interpolate/admit.mojo `ip_outside_words`); OUT_PERIOD:
    the rest of its division by the word i7, which lies among the places); i8 A;
    i9 B; i10 Q. Unit q blocks + k: point q, curves IP_BLOCK k on. A point at a place takes its value, exactly; a NaN
    point has the value NaN."""
    var curves = a.i8 * a.i9
    var blocks = ip_blocks(curves)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var x = w[unsafe_offset=a.i2 + q]
    if a.i6 == OUT_PERIOD and not disnan(x):
        x = dsub(x, dmul(dfloor(ddiv(x, w[unsafe_offset=a.i7])), w[unsafe_offset=a.i7]))
    var places = w.unsafe_offset(a.i0)
    var n = a.i4
    var low = pw_segment(places, n, x)
    var pick = low
    var share = D64_ZERO
    var between = False
    var fixed = False
    var word = D64_NAN
    var first = places[unsafe_offset=0]
    var last = places[unsafe_offset=n - 1]
    if disnan(x):
        fixed = True
    elif dlt(x, first) and (a.i6 == OUT_WORDS or a.i5 == LINE_PREVIOUS):
        fixed = True
        word = w[unsafe_offset=a.i7] if a.i6 == OUT_WORDS else D64_NAN
    elif dgt(x, last) and (a.i6 == OUT_WORDS or a.i5 == LINE_NEXT):
        fixed = True
        word = w[unsafe_offset=a.i7 + 1] if a.i6 == OUT_WORDS else D64_NAN
    elif a.i5 == LINE_NEXT:
        if low < n - 1 and dlt(places[unsafe_offset=low], x):
            pick = low + 1
    elif a.i5 <= LINE_NEAREST_UP and n > 1:
        low = min(low, n - 2)
        var left = places[unsafe_offset=low]
        var right = places[unsafe_offset=low + 1]
        if a.i5 == LINE_LINEAR:
            if deq(x, right):
                pick = low + 1
            else:
                pick = low
                between = not deq(x, left)
                if between:
                    share = ddiv(dsub(x, left), dsub(right, left))
        else:
            var half = dadd(dmul(left, D64_HALF), dmul(right, D64_HALF))
            var up = dgt(x, half) if a.i5 == LINE_NEAREST else dge(x, half)
            pick = low + 1 if up else low
    var beside = word  # an odd curve's: the second part of a complex number
    if fixed and a.i6 == OUT_WORDS and not disnan(x):
        beside = w[unsafe_offset=a.i7 + (2 if dlt(x, first) else 3)]
    var count = a.i10
    for v in range(from_v, min(from_v + IP_BLOCK, curves)):  # this block's curves
        var before = v // a.i9
        var after = v - before * a.i9
        var y = word if v & 1 == 0 else beside
        if not fixed:
            var at = a.i1 + (before * n + pick) * a.i9 + after
            y = w[unsafe_offset=at]
            if between:
                y = dadd(y, dmul(share, dsub(w[unsafe_offset=at + a.i9], y)))
        w[unsafe_offset=a.i3 + (before * count + q) * a.i9 + after] = dcanon(y)


@always_inline
def ic_take(u: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_TAKE. Word u of an array (A, N, B) at i1: place mp[i] of the array (A, n, B) at i0; i4 n, i5 N, i9 B. A place
    below 0 takes NaN."""
    var row = u // a.i9
    var before = row // a.i5
    var place = Int(mp[unsafe_offset=row - before * a.i5])
    w[unsafe_offset=a.i1 + u] = w[unsafe_offset=a.i0 + (before * a.i4 + place) * a.i9 + (u - row * a.i9)] if place >= 0 else D64_NAN


# ---------------------------------------------------------------- slopes


@always_inline
def _value(a: InterpArgs, w: StPtr, v: Int, i: Int) -> D64:
    """Curve v at place i of the values (A, n, B) at i1; i4 n, i9 B."""
    var before = v // a.i9
    return w[unsafe_offset=a.i1 + (before * a.i4 + i) * a.i9 + (v - before * a.i9)]


@always_inline
def _gap(a: InterpArgs, w: StPtr, i: Int) -> D64:
    return dsub(w[unsafe_offset=a.i0 + i + 1], w[unsafe_offset=a.i0 + i])


@always_inline
def _rise(a: InterpArgs, w: StPtr, v: Int, i: Int) -> D64:
    """The slope of curve v's chord from place i to the next."""
    return ddiv(dsub(_value(a, w, v, i + 1), _value(a, w, v, i)), _gap(a, w, i))


@always_inline
def _sign(x: D64) -> Int:
    return 1 if dgt(x, D64_ZERO) else (-1 if dlt(x, D64_ZERO) else 0)


@always_inline
def pchip_end(h0: D64, h1: D64, m0: D64, m1: D64) -> D64:
    """The one-sided three-point slope at an end, kept from changing the shape of the data."""
    var d = ddiv(dsub(dmul(dadd(dmul(D64_TWO, h0), h1), m0), dmul(h0, m1)), dadd(h0, h1))
    if _sign(d) != _sign(m0):
        return D64_ZERO
    var most = dmul(_THREE, m0)
    if _sign(m0) != _sign(m1) and dgt(dabs(d), dabs(most)):
        return most
    return d


@always_inline
def pchip_middle(before: D64, after: D64, m0: D64, m1: D64) -> D64:
    """The slope at a knot between chords of slopes m0 and m1 over the gaps `before` and `after`: 0 where the data turn or
    are flat, else the weighted harmonic mean."""
    if _sign(m0) != _sign(m1) or _sign(m0) == 0:
        return D64_ZERO
    var w1 = dadd(dmul(D64_TWO, after), before)
    var w2 = dadd(after, dmul(D64_TWO, before))
    return ddiv(D64_ONE, ddiv(dadd(ddiv(w1, m0), ddiv(w2, m1)), dadd(w1, w2)))


@always_inline
def ic_pchip(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_PCHIP. i0 the n places, i1 the values (A, n, B), i4 n, i9 B. Unit v n + i: curve v's slope at place i, into
    line v of y."""
    var n = a.i4
    var v = u // n
    var i = u - v * n
    var d: D64
    if n == 2:
        d = _rise(a, w, v, 0)
    elif i == 0:
        d = pchip_end(_gap(a, w, 0), _gap(a, w, 1), _rise(a, w, v, 0), _rise(a, w, v, 1))
    elif i == n - 1:
        d = pchip_end(_gap(a, w, n - 2), _gap(a, w, n - 3), _rise(a, w, v, n - 2), _rise(a, w, v, n - 3))
    else:
        d = pchip_middle(_gap(a, w, i - 1), _gap(a, w, i), _rise(a, w, v, i - 1), _rise(a, w, v, i))
    y[unsafe_offset=u] = d


@always_inline
def _akima_rise(a: InterpArgs, w: StPtr, v: Int, j: Int) -> D64:
    """The chords' slopes with two more a side, each on the line through its two neighbours: 0, 1, then the n - 1 chords
    from 2 on, then n + 1, n + 2."""
    var n = a.i4
    if j >= 2 and j <= n:
        return _rise(a, w, v, j - 2)
    if j < 2:
        var m2 = _rise(a, w, v, 0)
        var m1 = dsub(dmul(D64_TWO, m2), _rise(a, w, v, 1))
        return m1 if j == 1 else dsub(dmul(D64_TWO, m1), m2)
    var end = _rise(a, w, v, n - 2)
    var one = dsub(dmul(D64_TWO, end), _rise(a, w, v, n - 3))
    return one if j == n + 1 else dsub(dmul(D64_TWO, one), end)


@always_inline
def _akima_weight(left: D64, right: D64, modified: Bool) -> D64:
    var d = dabs(dsub(right, left))
    return dadd(d, dmul(D64_HALF, dabs(dadd(right, left)))) if modified else d


@always_inline
def ic_akima_scale(u: Int, a: InterpArgs, w: StPtr):
    """IC_AKIMA_SCALE. i0, i1, i4, i9 as IC_PCHIP's; i5 1 for makima; i6 where run u's answer goes; i7 the slopes there
    are, V n: the largest sum of the two weights of slopes u IP_RUN on."""
    var n = a.i4
    var most = D64_ZERO
    for e in range(u * IP_RUN, min((u + 1) * IP_RUN, a.i7)):  # this run's slopes
        var v = e // n
        var i = e - v * n
        var f1 = _akima_weight(_akima_rise(a, w, v, i + 2), _akima_rise(a, w, v, i + 3), a.i5 != 0)
        var f2 = _akima_weight(_akima_rise(a, w, v, i), _akima_rise(a, w, v, i + 1), a.i5 != 0)
        most = dmax(most, dadd(f1, f2))
    w[unsafe_offset=a.i6 + u] = most


@always_inline
def ic_akima(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_AKIMA. As IC_AKIMA_SCALE, i6 the word that holds the largest sum. Unit v n + i into line v of y."""
    var n = a.i4
    if n == 2:
        y[unsafe_offset=u] = _rise(a, w, u // n, 0)
        return
    var v = u // n
    var i = u - v * n
    var m0 = _akima_rise(a, w, v, i)
    var m1 = _akima_rise(a, w, v, i + 1)
    var m2 = _akima_rise(a, w, v, i + 2)
    var m3 = _akima_rise(a, w, v, i + 3)
    var f1 = _akima_weight(m2, m3, a.i5 != 0)
    var f2 = _akima_weight(m0, m1, a.i5 != 0)
    var both = dadd(f1, f2)
    if dgt(both, dmul(_AKIMA_BREAK, w[unsafe_offset=a.i6])):
        y[unsafe_offset=u] = dadd(m1, dmul(ddiv(f2, both), dsub(m2, m1)))
    else:
        y[unsafe_offset=u] = dmul(D64_HALF, dadd(m0, m3))


# ---------------------------------------------------------------- the cubic spline's bends

# THE UNKNOWNS ARE THE BENDS (lane w869): b_i, half the second derivative at place i, which is the coefficient of z^2 of piece i. The
# coefficient of z^3 is then a difference of two bends over one gap. Out of the slopes it was a difference of slopes over the gap's
# square: with places 1e-6 apart in a row a thousand long four digits of it were left, and a natural end's 0 was 1e-4. Between two
# pieces of gaps g, h and chords of slopes m, m' the slope is one: g b_(i-1) + 2 (g + h) b_i + h b_(i+1) = 3 (m' - m).


@always_inline
def ic_cubic_row(i: Int, a: InterpArgs, w: StPtr, s: StPtr):
    """IC_CUBIC_ROW. Equation i of the bends, into the band s of the solver's LU (one diagonal a side, a row kept for the
    fill: entry (i, j) at (2 + i - j) N + j). i0 the n places; i4 n; i5, i6 the conditions at the ends (END_*); i7 the
    order N: n, or n - 2 for a periodic spline, whose equation for the last bend but one is taken out."""
    var n = a.i4
    var order = a.i7
    var first = i == 0 and order == n
    if first or i == n - 1:
        # the gap at the end, its neighbour, and the entry of the place inside
        var near = _gap(a, w, 0 if first else n - 2)
        var condition = a.i5 if first else a.i6
        var inside = order + 1 if first else 3 * order + i - 1
        if condition == END_FIRST or condition == END_CHORD:
            s[unsafe_offset=2 * order + i] = dmul(D64_TWO, near)
            s[unsafe_offset=inside] = near
        elif condition == END_SECOND or condition == END_PARABOLA:
            s[unsafe_offset=2 * order + i] = dmul(D64_TWO, near)
        else:
            # the two end pieces are one cubic: the bends of the first three places are on a line, the third put into
            # the equation of the second
            var next = _gap(a, w, 1 if first else n - 3)
            s[unsafe_offset=2 * order + i] = dsub(near, next)
            s[unsafe_offset=inside] = dadd(dmul(D64_TWO, near), next)
        return
    var before = _gap(a, w, i - 1 if i > 0 else n - 2)
    var after = _gap(a, w, i)
    s[unsafe_offset=2 * order + i] = dmul(D64_TWO, dadd(before, after))
    if i + 1 < order:
        s[unsafe_offset=order + i + 1] = after
    if i > 0:
        s[unsafe_offset=3 * order + i - 1] = before


@always_inline
def _cubic_turn(a: InterpArgs, w: StPtr, v: Int, left: Int, right: Int) -> D64:
    """What the chord `right` rises more steeply than the chord `left`."""
    return dsub(_rise(a, w, v, right), _rise(a, w, v, left))


@always_inline
def ic_cubic_side(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_CUBIC_SIDE. Unit v N + i: the right-hand side of equation i for curve v, into line v of y. i0, i1, i4, i5, i6,
    i7, i9 as above; i8 the derivatives given at the ends (V words of the first end, then V of the last one); i10 V, for a
    periodic spline: line V holds the column of the bend taken out."""
    var n = a.i4
    var order = a.i7
    var v = u // order
    var i = u - v * order
    if order != n:
        if v == a.i10:
            y[unsafe_offset=u] = D64_ZERO
            if i == 0:
                y[unsafe_offset=u] = dneg(_gap(a, w, n - 2))
            if i == order - 1:
                y[unsafe_offset=u] = dsub(y[unsafe_offset=u], _gap(a, w, n - 3))
            return
        y[unsafe_offset=u] = dmul(_THREE, _cubic_turn(a, w, v, i - 1 if i > 0 else n - 2, i))
        return
    var first = i == 0
    if not first and i != n - 1:
        y[unsafe_offset=u] = dmul(_THREE, _cubic_turn(a, w, v, i - 1, i))
        return
    var near = _gap(a, w, 0 if first else n - 2)
    var condition = a.i5 if first else a.i6
    if condition == END_CHORD:
        y[unsafe_offset=u] = D64_ZERO
        return
    if condition == END_FIRST or condition == END_SECOND:
        var given = w[unsafe_offset=a.i8 + v] if first else w[unsafe_offset=a.i8 + a.i10 + v]
        if condition == END_SECOND:
            y[unsafe_offset=u] = dmul(near, given)
        else:
            var chord = _rise(a, w, v, 0 if first else n - 2)
            y[unsafe_offset=u] = dmul(_THREE, dsub(chord, given) if first else dsub(given, chord))
        return
    # the first or the last two chords, over the two gaps they span
    var turn = _cubic_turn(a, w, v, 0 if first else n - 3, 1 if first else n - 2)
    var span = dsub(w[unsafe_offset=a.i0 + 2], w[unsafe_offset=a.i0]) if first else dsub(w[unsafe_offset=a.i0 + n - 1], w[unsafe_offset=a.i0 + n - 3])
    # three points: the parabola's one bend; else the condition's equation (`ic_cubic_row`)
    y[unsafe_offset=u] = dmul(near, ddiv(dmul(D64_TWO if condition == END_PARABOLA else _THREE, turn), span))


@always_inline
def ic_cubic_wrap(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_CUBIC_WRAP. Unit v n + i: bend i of the periodic spline of curve v, into the words i2 + v n + i. The condensed
    solutions are the lines of y (N = i7 words each; line i10 = V the column's); the equation taken out gives the bend
    n - 2, the others follow, and the last is the first. Three places (N 1): the two equations are of one size and of
    opposite signs, and so are the bends."""
    var n = a.i4
    var v = u // n
    var i = u - v * n
    if n == 3:
        var bend = ddiv(dmul(_THREE, _cubic_turn(a, w, v, 1, 0)), dsub(w[unsafe_offset=a.i0 + 2], w[unsafe_offset=a.i0]))
        w[unsafe_offset=a.i2 + u] = dneg(bend) if i == 1 else bend
        return
    var order = a.i7
    var own = y.unsafe_offset(v * order)
    var column = y.unsafe_offset(a.i10 * order)
    var last = _gap(a, w, n - 2)
    var before = _gap(a, w, n - 3)
    # (the equation of bend n - 2: `before` its left gap, whose other end is the last of the condensed ones; `last` its
    # right one, whose other end is the first)
    var side = dmul(_THREE, _cubic_turn(a, w, v, n - 3, n - 2))
    var top = dsub(dsub(side, dmul(last, own[unsafe_offset=0])), dmul(before, own[unsafe_offset=order - 1]))
    var low = dadd(dadd(dmul(D64_TWO, dadd(last, before)), dmul(last, column[unsafe_offset=0])), dmul(before, column[unsafe_offset=order - 1]))
    var out_one = ddiv(top, low)
    if i == n - 2:
        w[unsafe_offset=a.i2 + u] = out_one
    else:
        var at = 0 if i == n - 1 else i
        w[unsafe_offset=a.i2 + u] = dadd(own[unsafe_offset=at], dmul(out_one, column[unsafe_offset=at]))


@always_inline
def ic_cubic_piece(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_CUBIC_PIECE. Unit i V + v: the four coefficients of piece i of curve v at i3, (4, n - 1, V), from the bends: one
    line of n a curve, at i2 in w, or in y where i2 is below 0. i0, i1, i4, i5, i6, i9, i10 as above.

    Where the two pieces at an end are one cubic ('not-a-knot') both take its coefficient of z^3 from the bends at their
    far ends: over the shorter of them alone the difference of two near bends is rounding."""
    var n = a.i4
    var i = u // a.i10
    var v = u - i * a.i10
    var bends = y.unsafe_offset(v * n) if a.i2 < 0 else w.unsafe_offset(a.i2).unsafe_offset(v * n)
    var left = i
    var right = i + 1
    if a.i5 == END_NOT_A_KNOT and i <= 1:
        left = 0
        right = 2
    elif a.i6 == END_NOT_A_KNOT and i >= n - 3:
        left = n - 3
        right = n - 1
    var bend = bends[unsafe_offset=i]
    var step = (n - 1) * a.i10
    w[unsafe_offset=a.i3 + u] = dcanon(ddiv(dsub(bends[unsafe_offset=right], bends[unsafe_offset=left]), dmul(_THREE, dsub(w[unsafe_offset=a.i0 + right], w[unsafe_offset=a.i0 + left]))))
    w[unsafe_offset=a.i3 + step + u] = dcanon(bend)
    var fall = ddiv(dmul(_gap(a, w, i), dadd(dmul(D64_TWO, bend), bends[unsafe_offset=i + 1])), _THREE)
    w[unsafe_offset=a.i3 + 2 * step + u] = dcanon(dsub(_rise(a, w, v, i), fall))
    w[unsafe_offset=a.i3 + 3 * step + u] = dcanon(_value(a, w, v, i))


# ---------------------------------------------------------------- a cubic piece


@always_inline
def hermite_powers(h: D64, y0: D64, y1: D64, d0: D64, d1: D64, mut c3: D64, mut c2: D64):
    """The two highest coefficients of the cubic of values y0, y1 and slopes d0, d1 over a gap h (the others are d0 and
    y0)."""
    var chord = ddiv(dsub(y1, y0), h)
    var t = ddiv(dsub(dadd(d0, d1), dmul(D64_TWO, chord)), h)
    c3 = ddiv(t, h)
    c2 = dsub(ddiv(dsub(chord, d0), h), t)


@always_inline
def ic_hermite(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_HERMITE. Unit i V + v: the four coefficients of piece i of curve v at i3, (4, n - 1, V). i0, i1, i4, i9 as above;
    the slopes one line of n a curve in y; i10 V."""
    var n = a.i4
    var i = u // a.i10
    var v = u - i * a.i10
    var line = v * n + i
    var d0 = y[unsafe_offset=line]
    var d1 = y[unsafe_offset=line + 1]
    var y0 = _value(a, w, v, i)
    var c3 = D64_ZERO
    var c2 = D64_ZERO
    hermite_powers(_gap(a, w, i), y0, _value(a, w, v, i + 1), d0, d1, c3, c2)
    var step = (n - 1) * a.i10
    w[unsafe_offset=a.i3 + u] = dcanon(c3)
    w[unsafe_offset=a.i3 + step + u] = dcanon(c2)
    w[unsafe_offset=a.i3 + 2 * step + u] = dcanon(d0)
    w[unsafe_offset=a.i3 + 3 * step + u] = dcanon(y0)


@always_inline
def ic_hermite_at(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_HERMITE_AT. i0, i1, i4, i9 as above, the slopes in y; i2 the Q points, i3 the answers (A, Q, B), i7 the
    derivative's order, i8 A, i10 Q. Unit q blocks + k as IC_LINE's; a point outside takes the end piece."""
    var curves = a.i8 * a.i9
    var blocks = ip_blocks(curves)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var x = w[unsafe_offset=a.i2 + q]
    var n = a.i4
    var i = pw_segment(w.unsafe_offset(a.i0), n - 1, x)
    var h = _gap(a, w, i)
    var z = dsub(x, w[unsafe_offset=a.i0 + i])
    var none = disnan(x)
    for v in range(from_v, min(from_v + IP_BLOCK, curves)):  # this block's curves
        var c3 = D64_ZERO
        var c2 = D64_ZERO
        var c1 = y[unsafe_offset=v * n + i]
        var c0 = _value(a, w, v, i)
        hermite_powers(h, c0, _value(a, w, v, i + 1), c1, y[unsafe_offset=v * n + i + 1], c3, c2)
        for k in range(min(a.i7, 4)):  # one derivative: 3 c3, 2 c2, c1
            c0 = c1
            c1 = dmul(D64_TWO, c2)
            c2 = dmul(_THREE, c3)
            c3 = D64_ZERO
        var value = dadd(dmul(dadd(dmul(dadd(dmul(c3, z), c2), z), c1), z), c0)
        var before = v // a.i9
        w[unsafe_offset=a.i3 + (before * a.i10 + q) * a.i9 + (v - before * a.i9)] = D64_NAN if none else dcanon(value)


# ---------------------------------------------------------------- a piecewise polynomial's calculus


@always_inline
def ic_piece_shift(u: Int, a: InterpArgs, w: StPtr):
    """IC_PIECE_SHIFT. Unit i V + v: piece i of curve v. i0 the m + 1 breakpoints; i1 the coefficients (P, m, V), the
    highest power first; i2 the answer; i4 m; i5 the derivative's order nu > 0, or 0: the antiderivative, whose constant
    is the integral of the piece (IC_SCAN makes it the integral of those before it); i6 P; i10 V."""
    var step = a.i4 * a.i10
    var src = w.unsafe_offset(a.i1).unsafe_offset(u)
    var dst = w.unsafe_offset(a.i2).unsafe_offset(u)
    if a.i5 > 0:
        var kept = a.i6 - a.i5
        if kept <= 0:
            dst[unsafe_offset=0] = D64_ZERO
        for p in range(kept):  # the powers that stay
            var c = src[unsafe_offset=p * step]
            for k in range(a.i5):  # the derivative's factor of this power
                c = dmul(c, dfrom_int(a.i6 - 1 - p - k))
            dst[unsafe_offset=p * step] = dcanon(c)
        return
    for p in range(a.i6):  # the powers
        dst[unsafe_offset=p * step] = ddiv(src[unsafe_offset=p * step], dfrom_int(a.i6 - p))
    dst[unsafe_offset=a.i6 * step] = D64_ZERO
    dst[unsafe_offset=a.i6 * step] = pw_horner(dst, step, a.i6 + 1, _gap(a, w, u // a.i10), 0)


@always_inline
def ic_scan(u: Int, a: InterpArgs, w: StPtr):
    """IC_SCAN. The running sums of V sequences of n words, word i of sequence v at i0 + i V + v; i1 the blocks' sums
    (blocks x V), IP_RUN words a block; i4 n; i5 1: the sum of those before a word, 0: with the word itself; i10 V.
    i6 the pass: 0 a block of one sequence (unit b V + v), 1 one sequence's blocks (unit v), 2 a word (unit i V + v)."""
    var curves = a.i10
    var blocks = (a.i4 + IP_RUN - 1) // IP_RUN
    if a.i6 == 0:
        var b = u // curves
        var v = u - b * curves
        var sum = D64_ZERO
        for i in range(b * IP_RUN, min((b + 1) * IP_RUN, a.i4)):  # the block's words, in order
            var at = a.i0 + i * curves + v
            var own = w[unsafe_offset=at]
            if a.i5 != 0:
                w[unsafe_offset=at] = sum
                sum = dadd(sum, own)
            else:
                sum = dadd(sum, own)
                w[unsafe_offset=at] = sum
        w[unsafe_offset=a.i1 + u] = sum
    elif a.i6 == 1:
        var sum = D64_ZERO
        for b in range(blocks):  # the blocks, in order
            var own = w[unsafe_offset=a.i1 + b * curves + u]
            w[unsafe_offset=a.i1 + b * curves + u] = sum
            sum = dadd(sum, own)
    else:
        var i = u // curves
        w[unsafe_offset=a.i0 + u] = dcanon(dadd(w[unsafe_offset=a.i1 + (i // IP_RUN) * curves + (u - i * curves)], w[unsafe_offset=a.i0 + u]))


# NO TWO-WORD VECTOR in the two functions below (lane w947, 2026-12-26). They held each end's words in SIMD[DType.uint64, 2]
# values, some of them indexed by the loop's variable (`ends[e]`, `whole[e] = ..`). Apple's air-lld (metal 32023.883) segfaults on
# the kernel Mojo 1.2.0 writes for that, and air-opt says of its AIR "Inserted value type doesn't match aggregate type"; the cell
# with scalars alone links. The AIR and the one command that crashes: ~/mojolearn-evidence/w945/repro/. The words are now scalars:
# the same operations in the same order, the same bits. Restore the pair when the toolchain links it (src/sequence/README.md).


@always_inline
def _area_to(x: D64, v: Int, a: InterpArgs, w: StPtr, mut rest: D64) -> D64:
    """The integral of curve v from the first breakpoint to x, by the antiderivative's piece: its constant, the integral of the
    pieces before it (returned), and the rest (in `rest`). Apart, so that between two places of one piece the constants cancel
    whole (lane w831: a short range far along lost the digits of all that lies before it)."""
    var i = pw_segment(w.unsafe_offset(a.i0), a.i4, x)
    var c = w.unsafe_offset(a.i1).unsafe_offset(i * a.i10).unsafe_offset(v)
    var step = a.i4 * a.i10
    var z = dsub(x, w[unsafe_offset=a.i0 + i])
    rest = dmul(z, pw_horner(c, step, a.i6 - 1, z, 0))
    return c[unsafe_offset=(a.i6 - 1) * step]


@always_inline
def ic_piece_area(v: Int, a: InterpArgs, w: StPtr):
    """IC_PIECE_AREA. Curve v's integral between the words i2 and i2 + 1, at i3 + v. i0 the m + 1 breakpoints; i1 the
    antiderivative (P, m, V); i4 m; i6 P; i7 what lies outside (OUT_NAN, OUT_EXTEND, OUT_PERIOD: whole periods count
    each the whole integral); i10 V."""
    var low = w[unsafe_offset=a.i0]
    var high = w[unsafe_offset=a.i0 + a.i4]
    # whole and part of the end before (0) and of this one (1): the lower and the upper end after the loop
    var whole0 = D64_ZERO
    var part0 = D64_ZERO
    var whole1 = D64_ZERO
    var part1 = D64_ZERO
    for e in range(2):  # the two ends
        whole0 = whole1
        part0 = part1
        var x = w[unsafe_offset=a.i2 + e]
        if disnan(x) or (a.i7 != OUT_EXTEND and a.i7 != OUT_PERIOD and (dlt(x, low) or dgt(x, high))):
            w[unsafe_offset=a.i3 + v] = D64_NAN
            return
        if a.i7 == OUT_PERIOD:
            var span = dsub(high, low)
            var turns = dfloor(ddiv(dsub(x, low), span))
            var rest = dsub(x, dmul(turns, span))
            var last_part = D64_ZERO
            var last_whole = _area_to(high, v, a, w, last_part)
            var before = _area_to(rest, v, a, w, part1)
            whole1 = dadd(dmul(turns, dadd(last_whole, last_part)), before)
        else:
            whole1 = _area_to(x, v, a, w, part1)
    w[unsafe_offset=a.i3 + v] = dcanon(dadd(dsub(whole1, whole0), dsub(part1, part0)))


# ---------------------------------------------------------------- the roots of a piece


@always_inline
def _is_zero(c: StPtr, step: Int, powers: Int, z: D64, nu: Int, value: D64) -> Bool:
    """Whether `value`, the polynomial's derivative at z, is zero to rounding: below 2^-50 of the sum of its terms'
    sizes."""
    if deq(value, D64_ZERO):
        return True
    var size = D64_ZERO
    var r = dabs(z)
    for which in range(powers - nu):  # Horner's steps on the sizes
        var term = dabs(c[unsafe_offset=which * step])
        for k in range(nu):
            term = dmul(term, dfrom_int(powers - 1 - which - k))
        size = dadd(dmul(size, r), term)
    return dle(dabs(value), dmul(_ROOT_ZERO, size))


@always_inline
def ic_roots(i: Int, a: InterpArgs, w: StPtr):
    """IC_ROOTS. The real roots of piece i, ascending, as places x: at i3 + i ip_root_step(P) the head, then the roots. i0 the
    m + 1 breakpoints, i1 the coefficients (P, m), i4 m, i5 1: the end pieces go on beyond the breakpoints, i6 P <=
    PIECE_WIDE; i7 the word of the level sought (p(x) = that word). A piece that is that level everywhere has one root,
    its left end, and then NaN.

    THE ROOTS of each derivative, from the last that is not constant down to the polynomial itself, lie one between two
    neighbours of the next derivative's roots; each is closed in by halving. No starting guess, no failed case."""
    var step = a.i4
    var dst = w.unsafe_offset(a.i3).unsafe_offset(i * ip_root_step(a.i6))
    var left = w[unsafe_offset=a.i0 + i]
    var c = w.unsafe_offset(a.i1).unsafe_offset(i)
    var powers = a.i6
    var level = w[unsafe_offset=a.i7]
    while powers > 1 and deq(c[unsafe_offset=0], D64_ZERO):  # the powers that are there
        c = c.unsafe_offset(step)
        powers -= 1
    dst[unsafe_offset=0] = UInt64(0)
    dst[unsafe_offset=1] = dsub(c[unsafe_offset=(powers - 1) * step], level)
    dst[unsafe_offset=2] = dsub(pw_horner(c, step, powers, _gap(a, w, i), 0), level)
    if powers == 1:
        if deq(dst[unsafe_offset=1], D64_ZERO):
            dst[unsafe_offset=0] = UInt64(2)
            dst[unsafe_offset=ROOT_HEAD] = left
            dst[unsafe_offset=ROOT_HEAD + 1] = D64_NAN
        return
    # the range in z = x - left; Cauchy's bound where an end piece goes on
    var bound = D64_ZERO
    for p in range(1, powers):
        var term = c[unsafe_offset=p * step]
        if p == powers - 1:
            term = dsub(term, level)
        bound = dmax(bound, dabs(ddiv(term, c[unsafe_offset=0])))
    bound = dadd(bound, D64_ONE)
    var low = D64_ZERO
    var high = _gap(a, w, i)
    if a.i5 != 0 and i == 0:
        low = dneg(bound)
    if a.i5 != 0 and i == a.i4 - 1:
        high = dmax(bound, high)
    var found = Array[UInt64, PIECE_WIDE](fill=D64_ZERO)
    var count = 0
    var nu = powers - 2
    while nu >= 0:  # the derivatives, the straight line first
        var next = Array[UInt64, PIECE_WIDE](fill=D64_ZERO)
        var made = 0
        var from_z = low
        var shift = level if nu == 0 else D64_ZERO
        var from_v = dsub(pw_horner(c, step, powers, from_z, nu), shift)
        var from_zero = _is_zero(c, step, powers, from_z, nu, from_v)
        if from_zero:
            next[made] = from_z
            made += 1
        for e in range(count + 1):  # the ranges between the roots of the derivative after this one
            var to_z = found[e] if e < count else high
            if not dgt(to_z, from_z):
                continue
            var to_v = dsub(pw_horner(c, step, powers, to_z, nu), shift)
            var to_zero = _is_zero(c, step, powers, to_z, nu, to_v)
            if to_zero:
                if made < PIECE_WIDE:
                    next[made] = to_z
                    made += 1
            elif not from_zero and dlt(from_v, D64_ZERO) != dlt(to_v, D64_ZERO):
                var l = from_z
                var r = to_z
                var falls = dlt(to_v, D64_ZERO)
                for halving in range(_ROOT_HALVINGS):
                    var middle = dadd(dmul(l, D64_HALF), dmul(r, D64_HALF))
                    if not dgt(middle, l) or not dlt(middle, r):
                        break
                    var value = dsub(pw_horner(c, step, powers, middle, nu), shift)
                    if deq(value, D64_ZERO):
                        r = middle
                        break
                    if dlt(value, D64_ZERO) == falls:
                        r = middle
                    else:
                        l = middle
                if made < PIECE_WIDE:
                    next[made] = r
                    made += 1
            from_z = to_z
            from_v = to_v
            from_zero = to_zero
        count = made
        for e in range(made):
            found[e] = next[e]
        nu -= 1
    count = min(count, a.i6)
    dst[unsafe_offset=0] = UInt64(count)
    for e in range(count):
        dst[unsafe_offset=ROOT_HEAD + e] = dadd(left, found[e])


# ---------------------------------------------------------------- the Bernstein basis


@always_inline
def _choose(n: Int, k: Int) -> D64:
    """n over k, exact for n < PIECE_WIDE (core/d64_math.mojo `choose_exact`)."""
    return dfrom_int(choose_exact(n, k))


@always_inline
def ic_bernstein(u: Int, a: InterpArgs, w: StPtr):
    """IC_BERNSTEIN. Unit i V + v: piece i of curve v. i0 the breakpoints, i1 the coefficients (P, m, V), i2 the answer,
    i4 m, i5 0 from the Bernstein basis to powers of x - x[i], 1 back, i6 P <= PIECE_WIDE, i10 V."""
    var step = a.i4 * a.i10
    var k = a.i6 - 1
    var h = _gap(a, w, u // a.i10)
    var src = w.unsafe_offset(a.i1).unsafe_offset(u)
    var dst = w.unsafe_offset(a.i2).unsafe_offset(u)
    if a.i5 == 0:
        var scale = D64_ONE  # h^s
        for s in range(k + 1):  # the power s: (k over s) times the s-th difference of the first coefficients, over h^s
            var sum = D64_ZERO
            for j in range(s + 1):
                var term = dmul(_choose(s, j), src[unsafe_offset=j * step])
                sum = dadd(sum, dneg(term) if ((s - j) & 1) == 1 else term)
            dst[unsafe_offset=(k - s) * step] = dcanon(ddiv(dmul(_choose(k, s), sum), scale))
            scale = dmul(scale, h)
        return
    for j in range(k + 1):  # coefficient j: the powers s <= j, each its share (j over s) / (k over s)
        var sum = D64_ZERO
        var scale = D64_ONE
        for s in range(j + 1):
            sum = dadd(sum, ddiv(dmul(dmul(src[unsafe_offset=(k - s) * step], scale), _choose(j, s)), _choose(k, s)))
            scale = dmul(scale, h)
        dst[unsafe_offset=j * step] = dcanon(sum)


@always_inline
def ic_bernstein_at(u: Int, a: InterpArgs, w: StPtr):
    """IC_BERNSTEIN_AT. Unit q V + v: the derivative of order i7 at point q (i2) of curve v, at i3 + u, by de Casteljau's
    steps. i0, i1, i4, i6, i10 as above; i8 what a point outside takes (OUT_*)."""
    var q = u // a.i10
    var state = 0
    var x = ip_outside(a.i8, w[unsafe_offset=a.i2 + q], w[unsafe_offset=a.i0], w[unsafe_offset=a.i0 + a.i4], state)
    if state != 0:
        w[unsafe_offset=a.i3 + u] = D64_NAN
        return
    var i = pw_segment(w.unsafe_offset(a.i0), a.i4, x)
    var h = _gap(a, w, i)
    var share = ddiv(dsub(x, w[unsafe_offset=a.i0 + i]), h)
    var rest = dsub(D64_ONE, share)
    var src = w.unsafe_offset(a.i1).unsafe_offset(i * a.i10).unsafe_offset(u - q * a.i10)
    var b = Array[UInt64, PIECE_WIDE](fill=D64_ZERO)
    var left = a.i6
    for j in range(left):
        b[j] = src[unsafe_offset=j * a.i4 * a.i10]
    for d in range(min(a.i7, a.i6)):  # the derivative: k times the coefficients' differences over the gap
        left -= 1
        for j in range(left):
            b[j] = ddiv(dmul(dfrom_int(left), dsub(b[j + 1], b[j])), h)
    if left <= 0:
        w[unsafe_offset=a.i3 + u] = D64_ZERO
        return
    while left > 1:  # de Casteljau's steps
        left -= 1
        for j in range(left):
            b[j] = dadd(dmul(rest, b[j]), dmul(share, b[j + 1]))
    w[unsafe_offset=a.i3 + u] = dcanon(b[0])


@always_inline
def ic_bernstein_shift(u: Int, a: InterpArgs, w: StPtr):
    """IC_BERNSTEIN_SHIFT. IC_PIECE_SHIFT in the Bernstein basis, its words the same: i5 the derivative's order nu > 0 (i6 at
    most PIECE_WIDE), or the antiderivative in two launches: 0 puts the integral of the piece in the last row of the answer,
    which IC_SCAN makes the integral of those before it, and -1 the rows, each that constant and the gap over P times the
    coefficients before it."""
    var step = a.i4 * a.i10
    var src = w.unsafe_offset(a.i1).unsafe_offset(u)
    var dst = w.unsafe_offset(a.i2).unsafe_offset(u)
    var h = _gap(a, w, u // a.i10)
    if a.i5 > 0:
        var left = a.i6
        var b = Array[UInt64, PIECE_WIDE](fill=D64_ZERO)
        for j in range(left):
            b[j] = src[unsafe_offset=j * step]
        for d in range(min(a.i5, a.i6)):  # k times the coefficients' differences over the gap
            left -= 1
            for j in range(left):
                b[j] = ddiv(dmul(dfrom_int(left), dsub(b[j + 1], b[j])), h)
        for j in range(max(left, 1)):
            dst[unsafe_offset=j * step] = dcanon(b[j]) if left > 0 else D64_ZERO
        return
    var share = ddiv(h, dfrom_int(a.i6))
    var sum = D64_ZERO
    if a.i5 < 0:
        sum = dst[unsafe_offset=a.i6 * step]
        dst[unsafe_offset=0] = dcanon(sum)
    for j in range(a.i6):  # the coefficients
        sum = dadd(sum, dmul(share, src[unsafe_offset=j * step]))
        if a.i5 < 0:
            dst[unsafe_offset=(j + 1) * step] = dcanon(sum)
    if a.i5 == 0:
        dst[unsafe_offset=a.i6 * step] = sum


@always_inline
def ic_axis(u: Int, a: InterpArgs, w: StPtr):
    """IC_AXIS. Word u of the answer (i8, i10, i9) at i1, from the same one with its i10 points in front at i0."""
    w[unsafe_offset=a.i1 + u] = w[unsafe_offset=a.i0 + pw_axis_word(u, a.i10, a.i8, a.i9)]


@always_inline
def ic_stack(q: Int, a: InterpArgs, w: StPtr):
    """IC_STACK. Point q's coordinate, at i1 + q i4, from the array at i0 that broadcasts to the points' extents: i2 those
    extents, then the array's step along each (0 where it repeats); i3 how many."""
    var left = q
    var at = 0
    for back in range(a.i3):  # the axes, the last first
        var e = a.i3 - 1 - back
        var extent = dto_int(w[unsafe_offset=a.i2 + e])
        var rest = left // extent
        at += (left - rest * extent) * dto_int(w[unsafe_offset=a.i2 + a.i3 + e])
        left = rest
    w[unsafe_offset=a.i1 + q * a.i4] = w[unsafe_offset=a.i0 + at]


@always_inline
def ic_join(u: Int, a: InterpArgs, w: StPtr):
    """IC_JOIN. Word u of the values (A, n + N, B) at i2: those (A, n, B) at i0 and behind them along the axis those
    (A, N, B) at i1. i4 n, i5 N, i9 B."""
    var row = u // a.i9
    var before = row // (a.i4 + a.i5)
    var place = row - before * (a.i4 + a.i5)
    var b = u - row * a.i9
    if place < a.i4:
        w[unsafe_offset=a.i2 + u] = w[unsafe_offset=a.i0 + (before * a.i4 + place) * a.i9 + b]
    else:
        w[unsafe_offset=a.i2 + u] = w[unsafe_offset=a.i1 + (before * a.i5 + place - a.i4) * a.i9 + b]


# ---------------------------------------------------------------- pieces put together


@always_inline
def _raised(mut b: Array[UInt64, PIECE_WIDE], have: Int, more: Int):
    """The `have` coefficients of a polynomial in the Bernstein basis as those of a degree `more` higher: each step a mean of
    two neighbours."""
    for k in range(have, have + more):  # the degree reached
        var over = dfrom_int(k)
        b[k] = b[k - 1]
        for back in range(1, k):
            var j = k - back
            b[j] = ddiv(dadd(dmul(dfrom_int(j), b[j - 1]), dmul(dfrom_int(k - j), b[j])), over)


@always_inline
def ic_extend(u: Int, a: InterpArgs, w: StPtr):
    """IC_EXTEND. Unit i V + v: piece i of curve v of the m + M pieces at i2, (P, m + M, V): the m at i0, (p, m, V), then the M
    at i1, (q, M, V). i4 m, i5 M, i6 p, i7 q, i9 P the larger of the two, i10 V; the powers one of them lacks are the
    highest, 0, or (i8 1, the Bernstein basis) its degree is raised."""
    var ahead = a.i4 * a.i10
    var lead = u < ahead
    var have = a.i6 if lead else a.i7
    var layer = ahead if lead else a.i5 * a.i10
    var src = w.unsafe_offset(a.i0).unsafe_offset(u) if lead else w.unsafe_offset(a.i1).unsafe_offset(u - ahead)
    var dst = w.unsafe_offset(a.i2).unsafe_offset(u)
    var step = ahead + a.i5 * a.i10
    var lacks = a.i9 - have
    if a.i8 == 0:
        for j in range(a.i9):
            dst[unsafe_offset=j * step] = D64_ZERO if j < lacks else src[unsafe_offset=(j - lacks) * layer]
        return
    var b = Array[UInt64, PIECE_WIDE](fill=D64_ZERO)
    for j in range(have):
        b[j] = src[unsafe_offset=j * layer]
    _raised(b, have, lacks)
    for j in range(a.i9):
        dst[unsafe_offset=j * step] = dcanon(b[j])


@always_inline
def ic_hermite_ends(u: Int, a: InterpArgs, w: StPtr):
    """IC_HERMITE_ENDS. Unit i V + v: piece i of curve v in the Bernstein basis, at i2, (P, m, V), from the value and the first
    derivatives at its two ends, rows of V numbers at i1. i0 the breakpoints, i3 four numbers a piece: the row of the left
    end's value and how many rows it has, then the right end's; i4 m, i9 P, i10 V.

    The q-th derivative at the left end is (n - 1) .. (n - q) / h^q times the q-th difference of the first q + 1 of the n
    coefficients, and at the right end the same of the last ones, so each derivative gives one coefficient from those
    before it."""
    var i = u // a.i10
    var v = u - i * a.i10
    var h = _gap(a, w, i)
    var head = w.unsafe_offset(a.i3).unsafe_offset(4 * i)
    var left = dto_int(head[unsafe_offset=1])
    var right = dto_int(head[unsafe_offset=3])
    var n = left + right
    var at_left = w.unsafe_offset(a.i1).unsafe_offset(dto_int(head[unsafe_offset=0]) * a.i10).unsafe_offset(v)
    var at_right = w.unsafe_offset(a.i1).unsafe_offset(dto_int(head[unsafe_offset=2]) * a.i10).unsafe_offset(v)
    var b = Array[UInt64, PIECE_WIDE](fill=D64_ZERO)
    var scale = D64_ONE  # h^q / ((n - 1) .. (n - q))
    for q in range(left):
        var own = dmul(at_left[unsafe_offset=q * a.i10], scale)
        for j in range(q):
            var part = dmul(_choose(q, j), b[j])
            own = dadd(own, part) if ((q - j) & 1) == 1 else dsub(own, part)
        b[q] = own
        scale = ddiv(dmul(scale, h), dfrom_int(max(n - 1 - q, 1)))
    scale = D64_ONE
    for q in range(right):
        var own = dmul(at_right[unsafe_offset=q * a.i10], scale)
        if (q & 1) == 1:
            own = dneg(own)
        for j in range(1, q + 1):
            var part = dmul(_choose(q, j), b[n - 1 - q + j])
            own = dadd(own, part) if (j & 1) == 1 else dsub(own, part)
        b[n - 1 - q] = own
        scale = ddiv(dmul(scale, h), dfrom_int(max(n - 1 - q, 1)))
    _raised(b, n, a.i9 - n)
    var dst = w.unsafe_offset(a.i2).unsafe_offset(u)
    for j in range(a.i9):
        dst[unsafe_offset=j * a.i4 * a.i10] = dcanon(b[j])


# ---------------------------------------------------------------- places on a circle (interp's period)


@always_inline
def ic_period(i: Int, a: InterpArgs, w: StPtr):
    """IC_PERIOD. Place i at i0 less its whole periods (the word i2), at i1 + i: `ic_line`'s own steps for a point."""
    var x = w[unsafe_offset=a.i0 + i]
    w[unsafe_offset=a.i1 + i] = dsub(x, dmul(dfloor(ddiv(x, w[unsafe_offset=a.i2])), w[unsafe_offset=a.i2]))


@always_inline
def ic_period_ends(u: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_PERIOD_ENDS. Word u of the n + 2 places at i2 and of the values at i3: the n places at i0 and values at i1 in the
    order mp, the last one a period (the word i7) sooner before them and the first one a period later after them, as
    numpy.interp's. i4 n."""
    var n = a.i4
    var src = Int(mp[unsafe_offset=n - 1 if u == 0 else (0 if u == n + 1 else u - 1)])
    var x = w[unsafe_offset=a.i0 + src]
    if u == 0:
        x = dsub(x, w[unsafe_offset=a.i7])
    elif u == n + 1:
        x = dadd(x, w[unsafe_offset=a.i7])
    w[unsafe_offset=a.i2 + u] = x
    w[unsafe_offset=a.i3 + u] = w[unsafe_offset=a.i1 + src]
