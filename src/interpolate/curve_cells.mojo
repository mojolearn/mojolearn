# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CURVES SMOOTHED ON KNOTS (lane w806, 2026-12-23): a data site's part of the residual over all the curves, and the normal
equations of a periodic spline. Each function is one unit of a launch (interpolate/words.mojo IC_*), called by
interpolate/cells.mojo `interp_cell` on the host and in a kernel.

THE PERIODIC NORMAL EQUATIONS. A spline of degree k on G knot intervals of one period has G unknowns; the open spline that it
is on the period has G + k coefficients, coefficient j the unknown j mod G. IC_NORMAL's runs are the open spline's products;
entry (i, j) of the periodic matrix is the sum of the open entries (p, q) with p = i and q = j mod G, and the squared jumps
of the k-th derivative at the knots inside the interval (not where the period closes, as scipy's), times the weight. The matrix is a band around a
circle: k + 1 unknowns are taken out, the rest is a band solved by Cholesky for the data and for the columns taken out, and
what is left is a full system of k + 1 (interpolate/spline_solve_cells.mojo THE PERIODIC SPLINE does so for the spline
through data; IC_WRAP_JOIN puts the coefficients together for both).

Float64 words in one fixed order; no allocation, no state."""
from core.d64_words import D64, D64_ZERO, dadd, ddiv, dgt, dmul, dsqrt, dsub
from decomposition.structured_cells import StPtr
from interpolate.words import InterpArgs


@always_inline
def ic_chord(j: Int, a: InterpArgs, w: StPtr):
    """IC_CHORD. At i1 + j the length of the chord from point j - 1 to point j of the points (m, V) at i0, 0 for the first; i10 V."""
    var square = D64_ZERO
    if j > 0:
        for v in range(a.i10):
            var gap = dsub(w[unsafe_offset=a.i0 + j * a.i10 + v], w[unsafe_offset=a.i0 + (j - 1) * a.i10 + v])
            square = dadd(square, dmul(gap, gap))
    w[unsafe_offset=a.i1 + j] = dsqrt(square)


@always_inline
def ic_part(u: Int, a: InterpArgs, w: StPtr):
    """IC_PART. Word u at i0 over the word i1, at i2 + u."""
    w[unsafe_offset=a.i2 + u] = ddiv(w[unsafe_offset=a.i0 + u], w[unsafe_offset=a.i1])


@always_inline
def ic_site_miss(j: Int, a: InterpArgs, w: StPtr):
    """IC_SITE_MISS. At i8 + j: site j's sum over the i10 curves of (weight (datum - spline))^2. i1 the data (m, V), i2 the
    weighted table (IC_BASIS), i3 the weights, i5 k, i9 the coefficients (n, V)."""
    var curves = a.i10
    var row = w.unsafe_offset(a.i2).unsafe_offset(j * (a.i5 + 2))
    var c = w.unsafe_offset(a.i9).unsafe_offset(Int(row[unsafe_offset=0]) * curves)
    var sum = D64_ZERO
    for v in range(curves):
        var rest = dmul(w[unsafe_offset=a.i3 + j], w[unsafe_offset=a.i1 + j * curves + v])
        for e in range(a.i5 + 1):
            rest = dsub(rest, dmul(row[unsafe_offset=1 + e], c[unsafe_offset=e * curves + v]))
        sum = dadd(sum, dmul(rest, rest))
    w[unsafe_offset=a.i8 + j] = sum


@always_inline
def ic_site_rest(u: Int, a: InterpArgs, w: StPtr):
    """IC_SITE_REST. Word u of the values (A, m, B) at i1 less the splines there, at i8 + u; 0 at a site of weight 0. i2 the
    weighted table (IC_BASIS), i3 the weights, i5 k, i6 m, i9 B; coefficient p of curve v is the word i10 + p i7 + v i11."""
    var row = u // a.i9
    var after = u - row * a.i9
    var before = row // a.i6
    var j = row - before * a.i6
    var weight = w[unsafe_offset=a.i3 + j]
    if not dgt(weight, D64_ZERO):
        w[unsafe_offset=a.i8 + u] = D64_ZERO
        return
    var held = w.unsafe_offset(a.i2).unsafe_offset(j * (a.i5 + 2))
    var c = w.unsafe_offset(a.i10).unsafe_offset(Int(held[unsafe_offset=0]) * a.i7).unsafe_offset((before * a.i9 + after) * a.i11)
    var rest = dmul(weight, w[unsafe_offset=a.i1 + u])
    for e in range(a.i5 + 1):
        rest = dsub(rest, dmul(held[unsafe_offset=1 + e], c[unsafe_offset=e * a.i7]))
    w[unsafe_offset=a.i8 + u] = ddiv(rest, weight)


@always_inline
def _ring_entry(i: Int, j: Int, a: InterpArgs, w: StPtr) -> D64:
    """Entry (i, j) of the periodic matrix. i0 the jumps (row q over the B-splines q .. q + k + 1), i4 G, i5 k, i7 R, i8 the
    runs, i9 the word that multiplies the jumps' products (0: none)."""
    var ring = a.i4
    var k = a.i5
    var n = ring + k
    var sum = D64_ZERO
    for p in range(i, n, ring):
        for q in range(j, n, ring):
            var e = p - q if p >= q else q - p
            if e <= k:
                var at = w.unsafe_offset(a.i8).unsafe_offset((e * n + min(p, q)) * a.i7)
                for r in range(a.i7):  # the runs, in order
                    sum = dadd(sum, at[unsafe_offset=r])
    if dgt(w[unsafe_offset=a.i9], D64_ZERO):
        var jumps = D64_ZERO
        for b in range(k + 2):  # the knots whose jumps hold unknown i
            var q = (i - b) % ring
            if q == ring - 1:  # (where the ends meet: scipy counts the knots inside the interval)
                continue
            var row = w.unsafe_offset(a.i0).unsafe_offset(q * (k + 2))
            for c in range(k + 2):
                if (q + c) % ring == j:
                    jumps = dadd(jumps, dmul(row[unsafe_offset=b], row[unsafe_offset=c]))
        sum = dadd(sum, dmul(w[unsafe_offset=a.i9], jumps))
    return sum


@always_inline
def _ring_side(i: Int, v: Int, a: InterpArgs, w: StPtr) -> D64:
    """Word i of curve v's right-hand side; i3 above 0 (a step of the solve, `CurveFit._ring`): less the jumps' part of the
    equations at the coefficients (n, V) at i1."""
    var n = a.i4 + a.i5
    var sum = D64_ZERO
    for p in range(i, n, a.i4):
        var at = w.unsafe_offset(a.i8).unsafe_offset(((a.i5 + 1 + v) * n + p) * a.i7)
        for r in range(a.i7):  # the runs, in order
            sum = dadd(sum, at[unsafe_offset=r])
    if a.i3 > 0 and dgt(w[unsafe_offset=a.i9], D64_ZERO):
        var pull = D64_ZERO
        for b in range(a.i5 + 2):  # the knots whose jumps hold unknown i, `_ring_entry`'s
            var q = (i - b) % a.i4
            if q == a.i4 - 1:
                continue
            var row = w.unsafe_offset(a.i0).unsafe_offset(q * (a.i5 + 2))
            var jump = D64_ZERO
            for c in range(a.i5 + 2):
                jump = dadd(jump, dmul(row[unsafe_offset=c], w[unsafe_offset=a.i1 + ((q + c) % a.i4) * a.i10 + v]))
            pull = dadd(pull, dmul(row[unsafe_offset=b], jump))
        sum = dsub(sum, dmul(w[unsafe_offset=a.i9], pull))
    return sum


@always_inline
def ic_ring_row(u: Int, a: InterpArgs, w: StPtr, s: StPtr, y: StPtr):
    """IC_RING_ROW. The equations of the first M = i6 unknowns, U = k + 1. Unit e M + j, e <= U: entry (j + e, j) into the
    lower band s; the units after them, l M + i: word i of line l of y, the V = i10 curves, then the columns of the G - M
    unknowns taken out. The rest `_ring_entry`'s."""
    var kept = a.i6
    var bands = (a.i5 + 2) * kept
    if u < bands:
        var e = u // kept
        var j = u - e * kept
        if j + e < kept:
            s[unsafe_offset=u] = _ring_entry(j + e, j, a, w)
        return
    var line = (u - bands) // kept
    var i = u - bands - line * kept
    y[unsafe_offset=u - bands] = _ring_side(i, line, a, w) if line < a.i10 else _ring_entry(i, kept + line - a.i10, a, w)


@always_inline
def ic_ring_small(u: Int, a: InterpArgs, w: StPtr, s: StPtr, y: StPtr):
    """IC_RING_SMALL. The system of the E = G - M unknowns taken out less the others' solutions (i2: (M, V + E)): unit e E +
    f its entry (e, f), into s row by row; unit E E + v E + e the right-hand side of curve v, into line v of y."""
    var ring = a.i4
    var kept = a.i6
    var taken = ring - kept
    var matrix = u < taken * taken
    var own = u if matrix else u - taken * taken
    var line = own // taken
    var e = line if matrix else own - line * taken
    var f = own - line * taken
    var row = kept + e
    var solved = a.i10 + f if matrix else line
    var sum = _ring_entry(row, kept + f, a, w) if matrix else _ring_side(row, line, a, w)
    if kept > 0:  # (then G > 2 (k + 1): the neighbours below are all different)
        for off in range(-a.i5 - 1, a.i5 + 2):
            var col = (row + off) % ring
            if col < kept:
                sum = dsub(sum, dmul(_ring_entry(row, col, a, w), w[unsafe_offset=a.i2 + col * (a.i10 + taken) + solved]))
    if matrix:
        s[unsafe_offset=own] = sum
    else:
        y[unsafe_offset=own] = sum
