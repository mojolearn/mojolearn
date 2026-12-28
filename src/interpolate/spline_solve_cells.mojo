# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE QR OF A LEAST-SQUARES SPLINE, THE PERIODIC SPLINE AND THE DESIGN MATRIX (audit w764): each function is one unit of a
launch (interpolate/words.mojo IC_*), called by interpolate/cells.mojo `interp_cell` on the host and in a kernel.

THE QR (make_lsq_spline's method 'qr', lsq_univariate_spline and splrep on given knots; interpolate/spline_run.mojo
`qr_solve`): Givens rotations of the weighted table of B-splines, never its square, so an answer loses the digits of the
problem's condition number once. The rows of one knot interval share their k + 1 columns: each interval's rows, in runs,
become a triangle of k + 1 rows, every run by itself (IC_QR_RUN); the triangles, in order, are then turned into the one
banded factor (IC_QR_CHAIN: a chain of the intervals, k + 1 rotations a row, since a row of interval g ends at column g + k
and so does everything met before it). Both keep their rotations, and each curve's data take them by itself (IC_QR_SIDE,
IC_QR_TURN). The factor is upper triangular: the banded LU with no diagonal below solves it.

THE PERIODIC SPLINE (make_interp_spline's bc_type 'periodic', splrep's per): n - 1 = N unknowns around a circle, equation
i the value at site i, whose B-splines lie within H = k // 2 of the unknown i. The last min(H, N) unknowns are taken out:
the others' equations are a band (a block of a totally positive collocation matrix with a diagonal that is nowhere 0, so
not singular), solved for the data and for the columns taken out; what is left is a system of at most H unknowns.

Float64 words in one fixed order; no allocation, no state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, dcanon, deq, dmul, dsub
from core.spline_cells import SPLINE_WIDE, bs_interval, bs_rows, row_at, row_put
from decomposition.structured_cells import StPtr, st_rotation
from interpolate.piece_cells import ip_outside
from interpolate.spline_fit_cells import _site_from
from interpolate.words import InterpArgs


# ---------------------------------------------------------------- the QR


@always_inline
def _turned(u: D64, v: D64, turns: StPtr) -> D64:
    """The rotation that takes (u, v) to (r, 0), its cosine and sine at `turns`; r. Nothing to take out: no turn."""
    if deq(v, D64_ZERO):
        turns[unsafe_offset=0] = D64_ONE
        turns[unsafe_offset=1] = D64_ZERO
        return u
    var cosine = D64_ZERO
    var sine = D64_ZERO
    var r = st_rotation(u, v, cosine, sine)
    turns[unsafe_offset=0] = cosine
    turns[unsafe_offset=1] = sine
    return r


@always_inline
def ic_qr_run[LENT: Bool](u: Int, a: InterpArgs, w: StPtr, lent: StPtr):
    """IC_QR_RUN. Run r of knot interval g, unit g R + r: the upper triangle, (k + 1)^2 words at i8, of its rows of the
    weighted table i2 (IC_BASIS'), and its rotations, 2 (k + 1) words a site at i0. i5 k, i6 the m sites, i7 R."""
    var runs = a.i7
    var g = u // runs
    var run = u - g * runs
    var wide = a.i5 + 1
    var step = wide + 1
    var table = w.unsafe_offset(a.i2)
    var begin = _site_from(table, step, a.i6, g)
    var end = _site_from(table, step, a.i6, g + 1)
    var chunk = (end - begin + runs - 1) // runs
    var triangle = w.unsafe_offset(a.i8).unsafe_offset(u * wide * wide)
    for e in range(wide * wide):
        triangle[unsafe_offset=e] = D64_ZERO
    var row = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    for i in range(begin + run * chunk, min(begin + (run + 1) * chunk, end)):  # this run's sites
        for e in range(wide):
            row_put[LENT](row, lent, e, table[unsafe_offset=i * step + 1 + e])
        for j in range(wide):  # the row's words taken out, each into its row of the triangle
            var turns = w.unsafe_offset(a.i0).unsafe_offset((i * wide + j) * 2)
            var held = triangle.unsafe_offset(j * wide)
            held[unsafe_offset=j] = _turned(held[unsafe_offset=j], row_at[LENT](row, lent, j), turns)
            for l in range(j + 1, wide):
                var one = held[unsafe_offset=l]
                var own = row_at[LENT](row, lent, l)
                held[unsafe_offset=l] = dadd(dmul(turns[unsafe_offset=0], one), dmul(turns[unsafe_offset=1], own))
                row_put[LENT](row, lent, l, dsub(dmul(turns[unsafe_offset=0], own), dmul(turns[unsafe_offset=1], one)))


@always_inline
def ic_qr_side[LENT: Bool](u: Int, a: InterpArgs, w: StPtr, lent: StPtr):
    """IC_QR_SIDE. Unit v U + run (U = i10 runs in all): curve v's weighted data of that run under its rotations, k + 1
    words at i8 + u (k + 1). i1 the values (A, m, B), i3 the weights, i9 B; the others IC_QR_RUN's."""
    var v = u // a.i10
    var unit = u - v * a.i10
    var runs = a.i7
    var g = unit // runs
    var run = unit - g * runs
    var wide = a.i5 + 1
    var step = wide + 1
    var table = w.unsafe_offset(a.i2)
    var begin = _site_from(table, step, a.i6, g)
    var end = _site_from(table, step, a.i6, g + 1)
    var chunk = (end - begin + runs - 1) // runs
    var before = v // a.i9
    var data = w.unsafe_offset(a.i1).unsafe_offset(before * a.i6 * a.i9).unsafe_offset(v - before * a.i9)
    var held = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    comptime if LENT:
        for j in range(wide):
            row_put[LENT](held, lent, j, D64_ZERO)
    for i in range(begin + run * chunk, min(begin + (run + 1) * chunk, end)):  # this run's sites
        var rest = dmul(w[unsafe_offset=a.i3 + i], data[unsafe_offset=i * a.i9])
        for j in range(wide):
            var turns = w.unsafe_offset(a.i0).unsafe_offset((i * wide + j) * 2)
            var one = row_at[LENT](held, lent, j)
            row_put[LENT](held, lent, j, dadd(dmul(turns[unsafe_offset=0], one), dmul(turns[unsafe_offset=1], rest)))
            rest = dsub(dmul(turns[unsafe_offset=0], rest), dmul(turns[unsafe_offset=1], one))
    for j in range(wide):
        w[unsafe_offset=a.i8 + u * wide + j] = row_at[LENT](held, lent, j)


@always_inline
def ic_qr_chain[LENT: Bool](a: InterpArgs, w: StPtr, s: StPtr, lent: StPtr):
    """IC_QR_CHAIN. One unit: the triangles i10 .. i11 - 1 at i2 taken into the factor, in order: entry (r, c) of it at
    (k + r - c) n + c of s (zeros before the first). Its rotations, 2 (k + 1)^2 words a triangle, at i3. i4 n, i5 k, i7 R.
    A chain: each row turns against the factor the rows before it made."""
    var n = a.i4
    var k = a.i5
    var wide = k + 1
    var row = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    for unit in range(a.i10, a.i11):  # the triangles, in order
        var g = unit // a.i7
        var triangle = w.unsafe_offset(a.i2).unsafe_offset(unit * wide * wide)
        for e in range(wide):  # its rows
            for l in range(e, wide):
                row_put[LENT](row, lent, l, triangle[unsafe_offset=e * wide + l])
            for j in range(e, wide):
                var turns = w.unsafe_offset(a.i3).unsafe_offset(((unit * wide + e) * wide + j) * 2)
                var held = s.unsafe_offset(k * n).unsafe_offset(g).unsafe_offset(j)
                held[unsafe_offset=0] = _turned(held[unsafe_offset=0], row_at[LENT](row, lent, j), turns)
                for l in range(j + 1, wide):
                    var at = s.unsafe_offset((k - (l - j)) * n).unsafe_offset(g).unsafe_offset(l)
                    var one = at[unsafe_offset=0]
                    var own = row_at[LENT](row, lent, l)
                    at[unsafe_offset=0] = dadd(dmul(turns[unsafe_offset=0], one), dmul(turns[unsafe_offset=1], own))
                    row_put[LENT](row, lent, l, dsub(dmul(turns[unsafe_offset=0], own), dmul(turns[unsafe_offset=1], one)))


@always_inline
def ic_qr_turn(v: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_QR_TURN. Curve v's words of the triangles i10 .. i11 - 1 (i2, IC_QR_SIDE's, i6 triangles a curve) under
    IC_QR_CHAIN's rotations (i3), into line v of y, n = i4 words, zeros before the first. i5 k, i7 R."""
    var n = a.i4
    var wide = a.i5 + 1
    var line = y.unsafe_offset(v * n)
    if a.i10 == 0:
        for r in range(n):
            line[unsafe_offset=r] = D64_ZERO
    for unit in range(a.i10, a.i11):  # the triangles, in order
        var g = unit // a.i7
        var side = w.unsafe_offset(a.i2).unsafe_offset((v * a.i6 + unit) * wide)
        for e in range(wide):
            var rest = side[unsafe_offset=e]
            for j in range(e, wide):
                var turns = w.unsafe_offset(a.i3).unsafe_offset(((unit * wide + e) * wide + j) * 2)
                var one = line[unsafe_offset=g + j]
                line[unsafe_offset=g + j] = dadd(dmul(turns[unsafe_offset=0], one), dmul(turns[unsafe_offset=1], rest))
                rest = dsub(dmul(turns[unsafe_offset=0], rest), dmul(turns[unsafe_offset=1], one))


# ---------------------------------------------------------------- the periodic spline


@always_inline
def ic_wrap_row[LENT: Bool](i: Int, a: InterpArgs, w: StPtr, s: StPtr, y: StPtr, lent: StPtr):
    """IC_WRAP_ROW. Equation i < M = i6 of the periodic spline of N = i4 unknowns: its words over the first M unknowns into
    the band s (H = k // 2 diagonals a side, H rows for the fill), those over the N - M taken out into the lines V = i10
    on of y. i0 the knots, i1 the sites, i5 k."""
    var order = a.i4
    var kept = a.i6
    var k = a.i5
    var half = k // 2
    for e in range(order - kept):
        y[unsafe_offset=(a.i10 + e) * kept + i] = D64_ZERO
    var t = w.unsafe_offset(a.i0)
    var x = w[unsafe_offset=a.i1 + i]
    var ell = bs_interval(t, k, order + k, x)
    var h = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    bs_rows[LENT](t, x, k, ell, 0, h, lent)
    for j in range(k + 1):  # the B-splines there
        var off = ell - k + j - half - i
        if off < -half or off > half:  # (an odd degree's last one, which begins at the site: 0)
            continue
        var col = (i + off) % order
        if col < kept:
            var at = (2 * half + i - col) * kept + col
            s[unsafe_offset=at] = dadd(s[unsafe_offset=at], row_at[LENT](h, lent, j))
        else:
            var at = (a.i10 + col - kept) * kept + i
            y[unsafe_offset=at] = dadd(y[unsafe_offset=at], row_at[LENT](h, lent, j))


@always_inline
def ic_wrap_small[LENT: Bool](u: Int, a: InterpArgs, w: StPtr, s: StPtr, y: StPtr, lent: StPtr):
    """IC_WRAP_SMALL. The system of the E = N - M unknowns taken out, from the equations M .. N - 1 less the others'
    solutions (i2: (M, V + E), the curves, then the columns): unit e E + f its entry (e, f), into s row by row; unit E E +
    v E + e the right-hand side of curve v, into line v of y. i3 the values (A, N + 1, B), i9 B; the others IC_WRAP_ROW's."""
    var order = a.i4
    var kept = a.i6
    var taken = order - kept
    var k = a.i5
    var half = k // 2
    var matrix = u < taken * taken
    var own = u if matrix else u - taken * taken
    var line = own // taken  # the row of an entry, the curve of a right-hand side
    var e = line if matrix else own - line * taken
    var f = own - line * taken if matrix else -1
    var i = kept + e
    var solved = a.i10 + f if matrix else line
    var sum = D64_ZERO
    if not matrix:
        var before = line // a.i9
        sum = w[unsafe_offset=a.i3 + (before * (order + 1) + i) * a.i9 + (line - before * a.i9)]
    var t = w.unsafe_offset(a.i0)
    var x = w[unsafe_offset=a.i1 + i]
    var ell = bs_interval(t, k, order + k, x)
    var h = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    bs_rows[LENT](t, x, k, ell, 0, h, lent)
    for j in range(k + 1):  # the B-splines there
        var off = ell - k + j - half - i
        if off < -half or off > half:
            continue
        var col = (i + off) % order
        if col < kept:
            sum = dsub(sum, dmul(row_at[LENT](h, lent, j), w[unsafe_offset=a.i2 + col * (a.i10 + taken) + solved]))
        elif col - kept == f:
            sum = dadd(sum, row_at[LENT](h, lent, j))
    if matrix:
        s[unsafe_offset=own] = sum
    else:
        y[unsafe_offset=own] = sum


@always_inline
def ic_wrap_join(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_WRAP_JOIN. Unit j V + v: coefficient j of the N + k of curve v, at i3 + u, from the solutions i2 (as above) and
    the unknowns taken out, line v of y. i4 N, i5 k, i6 M, i10 V; i7 above 0: added to the word that is there."""
    var j = u // a.i10
    var v = u - j * a.i10
    var taken = a.i4 - a.i6
    var col = (j - a.i5 // 2) % a.i4
    var held = w[unsafe_offset=a.i3 + u] if a.i7 > 0 else D64_ZERO
    if col >= a.i6:
        w[unsafe_offset=a.i3 + u] = dcanon(dadd(held, y[unsafe_offset=v * taken + col - a.i6]))
        return
    var row = w.unsafe_offset(a.i2).unsafe_offset(col * (a.i10 + taken))
    var sum = row[unsafe_offset=v]
    for e in range(taken):  # the unknowns taken out
        sum = dsub(sum, dmul(row[unsafe_offset=a.i10 + e], y[unsafe_offset=v * taken + e]))
    w[unsafe_offset=a.i3 + u] = dcanon(dadd(held, sum))


# ---------------------------------------------------------------- the design matrix


@always_inline
def ic_design_row[LENT: Bool](j: Int, a: InterpArgs, w: StPtr, lent: StPtr):
    """IC_DESIGN_ROW. Row j of the matrix of the B-splines at the points i1 as a CSR matrix: its k + 1 values at i2, their
    columns at i3 and where the next row begins at i6 + j + 1 (int64 words). i0 the knots, i4 n, i5 k, i7 whether a point
    outside [t[k], t[n]] has the end piece's (OUT_EXTEND) or stands for its place in the period (OUT_PERIOD)."""
    var k = a.i5
    var t = w.unsafe_offset(a.i0)
    var state = 0
    var x = ip_outside(a.i7, w[unsafe_offset=a.i1 + j], t[unsafe_offset=k], t[unsafe_offset=a.i4], state)
    var ell = bs_interval(t, k, a.i4, x)
    var h = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    bs_rows[LENT](t, x, k, ell, 0, h, lent)
    for e in range(k + 1):
        w[unsafe_offset=a.i2 + j * (k + 1) + e] = row_at[LENT](h, lent, e)
        w[unsafe_offset=a.i3 + j * (k + 1) + e] = UInt64(ell - k + e)
    if j == 0:
        w[unsafe_offset=a.i6] = UInt64(0)
    w[unsafe_offset=a.i6 + j + 1] = UInt64((j + 1) * (k + 1))
