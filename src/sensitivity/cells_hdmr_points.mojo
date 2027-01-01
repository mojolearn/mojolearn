# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF EACH STEP OF THE GRADIENT OF analyze.hdmr IN X, AND OF ITS EMULATOR (lane w1332, 2026-12-31; sensitivity/cells_hdmr.mojo has
the expansion, its fits and the gradient in Y; sensitivity/cells.mojo `sens_cell` is the one door).

THE GRADIENT IN X. X moves the splines alone. Of a system F of an order, fitted to what is left before it, r, by c = A^-1 F'r with
A = F'F + lambda, let p = F c be the fit, g_u the gradient in each of its terms at the rows, w = A^-1 s with s the products of each column with
its own term's g_u, and q = F w. Then dL = sum of dF[k, i] (c[i] (g_u[k] - q[k]) + w[i] (r[k] - p[k])), u the term of column i. w and the
terms of q are what the gradient in Y makes on its way (`_projected` of the terms' gradients), so an order costs one step more.
A column is a product of splines, each of one variable at x = (X - low) / (high - low); its slope in one of them is the same product with that
spline's own. low and high are the variable's least and largest number: their slopes, (x - 1) / width and - x / width of each point's, go to
the points that stand there, in equal shares.

THE EMULATOR is one array: the mean of Y, the least and the largest number of each variable, then the coefficients of every order's systems,
each the mean over the draws (the splines are the same in all of them, so the mean of the functions is the function of the means).
THE GRADIENT IN IT, g given at each point: the expansion is linear in the mean and the coefficients, so theirs are the sums of g, and of g times
each column; a variable's ends move x = (X - low) / (high - low), and take the sums of g dY/dX (x - 1) and of - g dY/dX x.

No state, no allocation, no launch."""
from core.d64_words import D64, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dgt, dlt, dmul, dneg, dsub, dw
from core.words_up import TailsP
from sensitivity.cells_hdmr import _row, _triple
from sensitivity.cells_order import _n
from sensitivity.words import (
    HW_BASIS, HW_D, HW_FRESH, HW_N, HW_ROWS, HW_SECOND, HW_SIZE, HW_SYSTEMS, SC_HD_BASIS_SLOPE, SC_HD_EMULATE, SC_HD_EMULATE_SLOPE, SC_HD_ENDS,
    SC_HD_EM_JOIN, SC_HD_EM_POINTS, SC_HD_EM_PULL, SC_HD_ENDS_GIVE, SC_HD_LEFT, SC_HD_SLOPE, SENS_BLOCK, sens_pair,
)

comptime _THREE = dw(3.0)
comptime _NINE = dw(9.0)
comptime _TWELVE = dw(12.0)


@always_inline
def _spline_slope(x: D64, r: Int, intervals: Int) -> D64:
    """The slope in x of cells_hdmr.mojo `_spline`: of 4 - 6 t^2 + 3 |t|^3 and (2 - |t|)^3, times the intervals."""
    var signed = dsub(dmul(x, dfrom_int(intervals)), dfrom_int(r - 1))
    var t = dabs(signed)
    if not dlt(t, D64_TWO):
        return D64_ZERO
    var made: D64
    if not dlt(t, D64_ONE):
        var rest = dsub(D64_TWO, t)
        made = dneg(dmul(_THREE, dmul(rest, rest)))
    else:
        made = dsub(dmul(_NINE, dmul(t, t)), dmul(_TWELVE, t))
    if dlt(signed, D64_ZERO):
        made = dneg(made)
    return dmul(made, dfrom_int(intervals))


@always_inline
def _left[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """A line of a term less the fit of its system at a row: half 0 the term's own line of a, half 1 the draw's one line of a. The fit is the
    sum of all the terms of order 1, and the term itself of the others (b)."""
    var rows = _n(p, 0)
    var terms = _n(p, 1)
    var line = i // rows
    var k = i - line * rows
    var draw = line // terms
    var u = line - draw * terms
    var half = _n(p, 4)
    var place = (draw * _n(p, 2) + _n(p, 3)) * rows + k  # the order's first term at the row
    var fit = D64_ZERO
    comptime if KIND == 1:
        for v in range(terms):  # the terms
            fit = dadd(fit, b[unsafe_offset=place + v * rows])
    else:
        fit = b[unsafe_offset=place + u * rows]
    var from_ = a[unsafe_offset=place + u * rows] if half == 0 else a[unsafe_offset=draw * rows + k]
    d0[unsafe_offset=((2 * draw + half) * terms + u) * rows + k] = dsub(from_, fit)


@always_inline
def _moved[KIND: Int](value: TailsP, slope: TailsP, m: Int, v0: Int, v1: Int, v2: Int, column: Int, j: Int) -> D64:
    """The slope of a column of a pair or a triple in its variable j, from a point's splines and their slopes: the product with that
    variable's slope in the place of its spline."""
    var left = column
    var made = D64_ONE
    comptime if KIND == 3:
        left = column // m
        var last = v2 * m + column - left * m
        made = slope[unsafe_offset=last] if v2 == j else value[unsafe_offset=last]
    var one = v0 * m + left // m
    var two = v1 * m + left % m
    made = dmul(made, slope[unsafe_offset=one] if v0 == j else value[unsafe_offset=one])
    return dmul(made, slope[unsafe_offset=two] if v1 == j else value[unsafe_offset=two])


@always_inline
def _slope[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """What an order gives variable j of the point at a place of a draw, in the units of its splines (0 of a point the draw left out).
    a: the splines of every point, then their slopes; b: the draws' points; c: `_left`'s lines; d1: the coefficients c, then w."""
    var n = _n(p, HW_N)
    var d = _n(p, HW_D)
    var m = _n(p, HW_BASIS)
    var rows = _n(p, HW_ROWS)
    var size = _n(p, HW_SIZE)
    var systems = _n(p, HW_SYSTEMS)
    var at = i // d
    var j = i - at * d
    var draw = at // n
    var k = at - draw * n
    var point = _row(b, n, draw, k)
    var total = D64_ZERO
    if k < rows:
        var value = a.unsafe_offset(point * d * m)
        var slope = a.unsafe_offset((n + point) * d * m)
        var first_c = draw * systems * size
        var first_w = _n(p, HW_SECOND) + first_c
        comptime if KIND == 1:
            var lines = c.unsafe_offset(2 * draw * d * rows)
            var of_c = lines[unsafe_offset=j * rows + k]
            var of_w = lines[unsafe_offset=(d + j) * rows + k]
            for r in range(m):  # the variable's own columns
                var column = j * m + r
                var weight = dadd(dmul(d1[unsafe_offset=first_c + column], of_c), dmul(d1[unsafe_offset=first_w + column], of_w))
                total = dadd(total, dmul(weight, slope[unsafe_offset=column]))
        else:
            var lines = c.unsafe_offset(2 * draw * systems * rows)
            for u in range(systems):  # the terms of the order
                var v0 = 0
                var v1 = 0
                var v2 = -1
                comptime if KIND == 2:
                    sens_pair(d, u, v0, v1)
                else:
                    _triple(d, u, v0, v1, v2)
                if v0 != j and v1 != j and v2 != j:
                    continue
                var of_c = lines[unsafe_offset=u * rows + k]
                var of_w = lines[unsafe_offset=(systems + u) * rows + k]
                for column in range(size):  # the term's columns
                    var moved = _moved[KIND](value, slope, m, v0, v1, v2, column, j)
                    var place = u * size + column
                    var weight = dadd(dmul(d1[unsafe_offset=first_c + place], of_c), dmul(d1[unsafe_offset=first_w + place], of_w))
                    total = dadd(total, dmul(weight, moved))
    var dst = (draw * n + point) * d + j
    if _n(p, HW_FRESH) == 0:
        total = dadd(d0[unsafe_offset=dst], total)
    d0[unsafe_offset=dst] = total


@always_inline
def _ends(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """A block of four sums of a variable: what its points give its least number and its largest, and how many stand on each (a: `_slope`'s sum
    over the draws, b: the points, c: the ranges)."""
    var n = _n(p, 0)
    var d = _n(p, 1)
    var nb = _n(p, 2)
    var line = i // nb
    var block = i - line * nb
    var which = line // d
    var j = line - which * d
    var low = c[unsafe_offset=2 * j]
    var width = dsub(c[unsafe_offset=2 * j + 1], low)
    var total = D64_ZERO
    for k in range(block * SENS_BLOCK, min(n, (block + 1) * SENS_BLOCK)):  # the block's points
        var x = b[unsafe_offset=k * d + j]
        if which == 2:
            if deq(x, low):
                total = dadd(total, D64_ONE)
        elif which == 3:
            if deq(x, c[unsafe_offset=2 * j + 1]):
                total = dadd(total, D64_ONE)
        elif dgt(width, D64_ZERO):
            var share = ddiv(dsub(x, low), width)
            share = dsub(share, D64_ONE) if which == 0 else dneg(share)
            total = dadd(total, dmul(a[unsafe_offset=k * d + j], share))
    d0[unsafe_offset=i] = total


@always_inline
def _ends_give(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """The gradient in a number of X: its own, and its share of the ends it stands on, over the width (c: `_ends`' sums, d1: the ranges)."""
    var d = _n(p, 0)
    var j = i % d
    var low = d1[unsafe_offset=2 * j]
    var high = d1[unsafe_offset=2 * j + 1]
    var width = dsub(high, low)
    var made = D64_ZERO
    if dgt(width, D64_ZERO):
        made = a[unsafe_offset=i]
        if deq(b[unsafe_offset=i], low):
            made = dadd(made, ddiv(c[unsafe_offset=j], c[unsafe_offset=2 * d + j]))
        if deq(b[unsafe_offset=i], high):
            made = dadd(made, ddiv(c[unsafe_offset=d + j], c[unsafe_offset=3 * d + j]))
        made = ddiv(made, width)
    d0[unsafe_offset=i] = made


@always_inline
def _emulate(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """The expansion at a point: a its splines, b the emulator."""
    var d = _n(p, 0)
    var m = _n(p, 1)
    var orders = _n(p, 2)
    var own = a.unsafe_offset(i * d * m)
    var at = 1 + 2 * d
    var total = b[unsafe_offset=0]
    for column in range(d * m):  # order 1
        total = dadd(total, dmul(b[unsafe_offset=at + column], own[unsafe_offset=column]))
    at += d * m
    if orders > 1:
        for u in range(d * (d - 1) // 2):  # the pairs
            var first = 0
            var second = 0
            sens_pair(d, u, first, second)
            for r in range(m):  # small-loop(a variable's splines)
                var along = D64_ZERO
                for s in range(m):  # small-loop(as above)
                    along = dadd(along, dmul(b[unsafe_offset=at + r * m + s], own[unsafe_offset=second * m + s]))
                total = dadd(total, dmul(own[unsafe_offset=first * m + r], along))
            at += m * m
    if orders > 2:
        for u in range(d * (d - 1) * (d - 2) // 6):  # the triples
            var first = 0
            var second = 0
            var third = 0
            _triple(d, u, first, second, third)
            for column in range(m * m):  # the products of the first two
                var along = D64_ZERO
                for s in range(m):  # small-loop(a variable's splines)
                    along = dadd(along, dmul(b[unsafe_offset=at + column * m + s], own[unsafe_offset=third * m + s]))
                var both = dmul(own[unsafe_offset=first * m + column // m], own[unsafe_offset=second * m + column % m])
                total = dadd(total, dmul(both, along))
            at += m * m * m
    d0[unsafe_offset=i] = total


@always_inline
def _emulate_slope(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """The slope of the expansion at a point in one of its variables (a: the points' splines, then their slopes; b: the emulator)."""
    var d = _n(p, 0)
    var m = _n(p, 1)
    var orders = _n(p, 2)
    var at = i // d
    var j = i - at * d
    var value = a.unsafe_offset(at * d * m)
    var slope = a.unsafe_offset((_n(p, 3) + at) * d * m)
    var width = dsub(b[unsafe_offset=2 + 2 * j], b[unsafe_offset=1 + 2 * j])
    var place = 1 + 2 * d
    var total = D64_ZERO
    for r in range(m):  # small-loop(the variable's splines)
        total = dadd(total, dmul(b[unsafe_offset=place + j * m + r], slope[unsafe_offset=j * m + r]))
    place += d * m
    if orders > 1:
        for u in range(d * (d - 1) // 2):  # the pairs
            var v0 = 0
            var v1 = 0
            sens_pair(d, u, v0, v1)
            if v0 == j or v1 == j:
                for column in range(m * m):  # the pair's columns
                    total = dadd(total, dmul(b[unsafe_offset=place + column], _moved[2](value, slope, m, v0, v1, -1, column, j)))
            place += m * m
    if orders > 2:
        for u in range(d * (d - 1) * (d - 2) // 6):  # the triples
            var v0 = 0
            var v1 = 0
            var v2 = 0
            _triple(d, u, v0, v1, v2)
            if v0 == j or v1 == j or v2 == j:
                for column in range(m * m * m):  # the triple's columns
                    total = dadd(total, dmul(b[unsafe_offset=place + column], _moved[3](value, slope, m, v0, v1, v2, column, j)))
            place += m * m * m
    d0[unsafe_offset=i] = ddiv(total, width) if dgt(width, D64_ZERO) else D64_ZERO


@always_inline
def _em_pull(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """A block of the gradient in the mean of Y (number 0) or in a coefficient of the emulator: b, the gradient at each point, times the
    coefficient's column (a: the points' splines)."""
    var d = _n(p, 0)
    var m = _n(p, 1)
    var orders = _n(p, 2)
    var n = _n(p, 3)
    var nb = _n(p, 4)
    var number = i // nb
    var block = i - number * nb
    # the column's splines among a point's, -1 for none
    var one = -1
    var two = -1
    var three = -1
    if number > 0:
        var at = number - 1
        var pairs = d * (d - 1) // 2 * m * m
        if at < d * m:
            one = at
        elif orders > 1 and at - d * m < pairs:
            at -= d * m
            var u = at // (m * m)
            var column = at - u * m * m
            var first = 0
            var second = 0
            sens_pair(d, u, first, second)
            one = first * m + column // m
            two = second * m + column % m
        else:
            at -= d * m + pairs
            var u = at // (m * m * m)
            var column = at - u * m * m * m
            var first = 0
            var second = 0
            var third = 0
            _triple(d, u, first, second, third)
            one = first * m + column // (m * m)
            two = second * m + column // m % m
            three = third * m + column % m
    var total = D64_ZERO
    for k in range(block * SENS_BLOCK, min(n, (block + 1) * SENS_BLOCK)):  # the block's points
        var own = a.unsafe_offset(k * d * m)
        var v = b[unsafe_offset=k]
        if one >= 0:
            v = dmul(v, own[unsafe_offset=one])
        if two >= 0:
            v = dmul(v, own[unsafe_offset=two])
        if three >= 0:
            v = dmul(v, own[unsafe_offset=three])
        total = dadd(total, v)
    d0[unsafe_offset=i] = total


@always_inline
def _em_join(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """The gradient in the emulator, in its order: a that in the mean and the coefficients, b those in the least numbers, then in the largest."""
    var d = _n(p, 0)
    if i == 0:
        d0[unsafe_offset=0] = a[unsafe_offset=0]
    elif i <= 2 * d:
        var j = (i - 1) // 2
        d0[unsafe_offset=i] = b[unsafe_offset=(i - 1 - 2 * j) * d + j]
    else:
        d0[unsafe_offset=i] = a[unsafe_offset=i - 2 * d]


@always_inline
def sens_cell_hdmr_points[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Unit i of a step of this file."""
    comptime if CELL == SC_HD_BASIS_SLOPE:
        # the slope of spline r of variable j at a point, behind the splines (as SC_HD_BASIS, with where the slopes begin)
        var d = _n(p, 0)
        var m = _n(p, 1) + 3
        var at = i // m
        var ends = b.unsafe_offset(2 * (at % d))
        var width = dsub(ends[unsafe_offset=1], ends[unsafe_offset=0])
        var made = D64_ZERO
        if dgt(width, D64_ZERO):
            made = _spline_slope(ddiv(dsub(a[unsafe_offset=at], ends[unsafe_offset=0]), width), i - at * m, _n(p, 1))
        d0[unsafe_offset=_n(p, 2) + i] = made
    elif CELL == SC_HD_LEFT:
        _left[KIND](i, p, a, b, d0)
    elif CELL == SC_HD_SLOPE:
        _slope[KIND](i, p, a, b, c, d0, d1)
    elif CELL == SC_HD_ENDS:
        _ends(i, p, a, b, c, d0)
    elif CELL == SC_HD_ENDS_GIVE:
        _ends_give(i, p, a, b, c, d0, d1)
    elif CELL == SC_HD_EMULATE:
        _emulate(i, p, a, b, d0)
    elif CELL == SC_HD_EM_POINTS:
        # the gradient in a number of X: the slope there (a) times the point's own (b)
        d0[unsafe_offset=i] = dmul(a[unsafe_offset=i], b[unsafe_offset=i // _n(p, 0)])
    elif CELL == SC_HD_EM_PULL:
        _em_pull(i, p, a, b, d0)
    elif CELL == SC_HD_EM_JOIN:
        _em_join(i, p, a, b, d0)
    else:
        comptime assert CELL == SC_HD_EMULATE_SLOPE, "sensitivity/cells_hdmr_points.mojo: unknown step"
        _emulate_slope(i, p, a, b, d0)
