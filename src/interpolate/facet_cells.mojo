# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SCATTERED POINTS IN ANY DIMENSION (lane w779): the simplex of the Delaunay triangulation that holds a point, found for
that point alone, without the triangulation. Each function is one unit of a launch (interpolate/words.mojo IC_*).

THE LINEAR PROGRAM. Lift every data point p to the height |p|^2. The triangulation is the lower hull of the lifted points,
and the facet under a point q is the optimal basis of: the highest plane at q that is not above any lifted point. D + 1
points are its basis; q's weights in them are its barycentric coordinates. One pivot looks through the n points for the
one farthest below the plane, takes it in, and lets the corner go whose weight comes to zero first. One thread a point
asked for, n (2 D + 2) operations a pivot, some tens of pivots.

THE START is a simplex around the unit cube, in which the points' measures lie, whose D + 1 corners stand infinitely high:
a height is a pair (how many such corners' heights, a number), compared in that order. A point that keeps weight on such a
corner at the end is outside the data's hull.

TIES. Points on one sphere have many triangulations. The one meant is that of heights lowered by e^(row + 1) for a small
e, the lowest row the most: each polytope of such points is cut from its lowest row, as the fan of
interpolate/triangle_cells.mojo is, so two points asked for in one of them agree on its simplices. Equal ways out of a
basis are told apart by moving q by (e, e^2, ..), so no basis comes twice.

Float64 words in one fixed order; no allocation, no state."""
from core.d64_words import (
    D64, D64_NEG_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dgt, disnan, dlt, dmul, dneg, dsqrt, dsub,
)
from decomposition.structured_cells import StPtr
from interpolate.words import FACET_AXES, IP_RUN, InterpArgs

comptime _CORNERS = FACET_AXES + 1
comptime _Rows = Array[UInt64, _CORNERS * _CORNERS]
comptime _Line = Array[UInt64, _CORNERS]
#: 2^-40: below it a height, a weight or a ratio is a tie (the measures lie in the unit cube)
comptime _TIE = UInt64(0x3D70000000000000)
#: 2^-30: below it a point's coordinate in a basis is none
comptime _NO_SHARE = UInt64(0x3E10000000000000)


@always_inline
def _at(rows: _Rows, j: Int, x: StPtr, d: Int) -> D64:
    """Corner j's weight at x: row j of the inverse, its last number the constant."""
    var sum = rows[j * _CORNERS + d]
    for e in range(d):
        sum = dadd(sum, dmul(rows[j * _CORNERS + e], x[e]))
    return sum


@always_inline
def _gives_way(s: Int, rows: _Rows, basis: Array[Int, _CORNERS], x: StPtr, d: Int) -> Bool:
    """Whether point s, on the plane of the basis, lies below it once the heights are lowered (module note): the lowest row
    among s and the corners it has a share of decides."""
    var lowest = s
    var below = True
    for j in range(d + 1):  # the corners
        var share = _at(rows, j, x, d)
        if dgt(dabs(share), _NO_SHARE):
            if basis[j] == s:
                return False
            if basis[j] < lowest:
                lowest = basis[j]
                below = dlt(share, D64_ZERO)
    return below


@always_inline
def _sooner(rows: _Rows, weights: _Line, shares: _Line, j: Int, r: Int, d: Int) -> Bool:
    """Whether corner j's weight comes to zero before corner r's as the new point's grows (module note, the ties)."""
    var own = ddiv(weights[j], shares[j])
    var other = ddiv(weights[r], shares[r])
    for e in range(d + 1):
        if dlt(own, dsub(other, _TIE)):
            return True
        if dgt(own, dadd(other, _TIE)):
            return False
        if e < d:
            own = ddiv(rows[j * _CORNERS + e], shares[j])
            other = ddiv(rows[r * _CORNERS + e], shares[r])
    return False


@always_inline
def ic_facet(q: Int, a: InterpArgs, w: StPtr):
    """IC_FACET. The place of point q (interpolate/triangle_cells.mojo IC_MIX's words): 1 + 2 (D + 1) words at i2. i0 the i4
    points' measures, i1 those of the points asked for, i5 D <= FACET_AXES."""
    var d = a.i5
    var n = a.i4
    var dst = w + a.i2 + q * (3 + 2 * d)
    dst[0] = UInt64(0)
    var x = w + a.i1 + q * d
    for e in range(d):  # outside the cube: outside the hull
        if disnan(x[e]) or dlt(x[e], dneg(_TIE)) or dgt(x[e], dadd(D64_ONE, _TIE)):
            return
    # the first basis: the corner (-1, .., -1) and one 2 D + 1 along each axis from it
    var basis = Array[Int, _CORNERS](fill=0)
    var rows = _Rows(fill=D64_ZERO)
    var step = ddiv(D64_ONE, dfrom_int(2 * d + 1))
    for e in range(d):
        rows[e] = dneg(step)
        rows[(e + 1) * _CORNERS + e] = step
        rows[(e + 1) * _CORNERS + d] = step
    rows[d] = dsub(D64_ONE, dmul(dfrom_int(d), step))
    for j in range(d + 1):
        basis[j] = n + j
    var weights = _Line(fill=D64_ZERO)
    for _ in range(256 + 64 * d):  # the pivots
        var high = _Line(fill=D64_ZERO)  # the plane over the infinitely high corners, and the one over the points
        var plane = _Line(fill=D64_ZERO)
        var kept = False
        for j in range(d + 1):  # the corners
            weights[j] = _at(rows, j, x, d)
            var height = D64_ONE
            if basis[j] >= n:
                kept = True
            else:
                height = D64_ZERO
                var p = w + a.i0 + basis[j] * d
                for e in range(d):
                    height = dadd(height, dmul(p[e], p[e]))
            for e in range(d + 1):
                var part = dmul(height, rows[j * _CORNERS + e])
                if basis[j] >= n:
                    high[e] = dadd(high[e], part)
                else:
                    plane[e] = dadd(plane[e], part)
        var found = -1
        var kind = 0
        var most = D64_ZERO
        for s in range(n):  # the points
            var p = w + a.i0 + s * d
            if kept:
                var over = high[d]
                for e in range(d):
                    over = dadd(over, dmul(high[e], p[e]))
                if dgt(over, _TIE):
                    if kind < 2 or dgt(over, most):
                        kind = 2
                        most = over
                        found = s
                    continue
                if dlt(over, dneg(_TIE)):
                    continue
            if kind == 2:
                continue
            var under = plane[d]  # the plane there, less the height
            for e in range(d):
                under = dadd(under, dmul(p[e], dsub(plane[e], p[e])))
            if dgt(under, _TIE):
                if kind < 1 or dgt(under, most):
                    kind = 1
                    most = under
                    found = s
            elif found < 0 and not dlt(under, dneg(_TIE)) and _gives_way(s, rows, basis, p, d):
                found = s
        if found < 0:
            break
        var shares = _Line(fill=D64_ZERO)
        var leaves = -1
        for j in range(d + 1):  # the corner that goes
            shares[j] = _at(rows, j, w + a.i0 + found * d, d)
            if dgt(shares[j], _TIE) and (leaves < 0 or _sooner(rows, weights, shares, j, leaves, d)):
                leaves = j
        if leaves < 0:
            break
        basis[leaves] = found
        for e in range(d + 1):  # the inverse with the new point in that corner's place
            var own = ddiv(rows[leaves * _CORNERS + e], shares[leaves])
            for j in range(d + 1):
                if j != leaves:
                    rows[j * _CORNERS + e] = dsub(rows[j * _CORNERS + e], dmul(shares[j], own))
            rows[leaves * _CORNERS + e] = own
    var outside = D64_ZERO
    var real = -1
    for j in range(d + 1):
        weights[j] = _at(rows, j, x, d)
        if basis[j] >= n:
            outside = dadd(outside, dabs(weights[j]))
        elif real < 0:
            real = j
    if real < 0 or dgt(outside, _NO_SHARE):
        return
    dst[0] = UInt64(1)
    for j in range(d + 1):
        dst[1 + j] = UInt64(basis[j] if basis[j] < n else basis[real])
        dst[2 + d + j] = weights[j] if basis[j] < n else D64_ZERO


@always_inline
def ic_spread(u: Int, a: InterpArgs, w: StPtr):
    """IC_SPREAD. How far the i4 points of i5 coordinates at i0 reach from the first one, out of the flat of the i6 unit
    directions at i1. i7 0: unit b, the farthest of block b (IP_RUN points): its distance's square and its row, two words
    at i2 + 2 b. i7 1, one unit: the farthest of all, whose direction is written after the others; its square at i3 + i6."""
    var d = a.i5
    var most = D64_NEG_INF
    var row = 0
    var rest = Array[UInt64, FACET_AXES](fill=D64_ZERO)
    if a.i7 != 0:
        for b in range((a.i4 + IP_RUN - 1) // IP_RUN):  # the blocks, in order
            if dgt(w[a.i2 + 2 * b], most):
                most = w[a.i2 + 2 * b]
                row = Int(w[a.i2 + 2 * b + 1])
    var first = row if a.i7 != 0 else u * IP_RUN
    var end = row + 1 if a.i7 != 0 else min((u + 1) * IP_RUN, a.i4)
    for i in range(first, end):  # the block's points, or the one found
        for e in range(d):
            rest[e] = dsub(w[a.i0 + i * d + e], w[a.i0 + e])
        for g in range(a.i6):  # less its parts along the directions
            var part = D64_ZERO
            for e in range(d):
                part = dadd(part, dmul(rest[e], w[a.i1 + g * d + e]))
            for e in range(d):
                rest[e] = dsub(rest[e], dmul(part, w[a.i1 + g * d + e]))
        var far = D64_ZERO
        for e in range(d):
            far = dadd(far, dmul(rest[e], rest[e]))
        if a.i7 != 0:
            w[a.i3 + a.i6] = far
            var size = dsqrt(far)
            for e in range(d):
                w[a.i1 + a.i6 * d + e] = D64_ZERO if deq(size, D64_ZERO) else ddiv(rest[e], size)
        elif dgt(far, most):
            most = far
            row = i
    if a.i7 == 0:
        w[a.i2 + 2 * u] = most
        w[a.i2 + 2 * u + 1] = UInt64(row)
