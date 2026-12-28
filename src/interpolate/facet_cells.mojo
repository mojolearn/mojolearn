# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SCATTERED POINTS IN ANY DIMENSION (lane w779): the simplex of the Delaunay triangulation that holds a point, found for
that point alone, without the triangulation. Each function is one unit of a launch (interpolate/words.mojo IC_*).

THE LINEAR PROGRAM. Lift every data point p to the height |p|^2. The triangulation is the lower hull of the lifted points,
and the facet under a point q is the optimal basis of: the highest plane at q that is not above any lifted point. D + 1
points are its basis; q's weights in them are its barycentric coordinates. One pivot looks for the point farthest below the
plane, takes it in, and lets the corner go whose weight comes to zero first. One thread a point asked for, some tens of
pivots.

THE BOXES. The points stand in the order of a curve that keeps neighbours together (IC_CURVE), in runs of FACET_RUN with a box
around each (IC_BOXES). A pivot bounds what each box may hold from its corners and looks into those that may hold a point
farther below than the one it has: n / FACET_RUN bounds and a few boxes' points, not n points.

THE ORIGIN of the heights and of every coordinate below is the point asked for: |p - q|^2 differs from |p|^2 by a plane, so the
triangulation is the same, and among points near q the heights are of the size of their distances' squares, not of 1 (lane w834:
from the cube's corner, points nearer than 1e-6 of the range had equal heights to rounding, and the simplex taken among them
might not be Delaunay's). For the same reason a basis is inverted afresh from its corners at each pivot, its corner nearest
q first (`_invert`), and a height is a tie within 2^-40 of the square of how far the plane's sphere reaches from q, and what
the measures' own last place makes of that distance.

THE START is a simplex around the unit cube, in which the points' measures lie, whose D + 1 corners stand infinitely high:
a height is a pair (how many such corners' heights, a number), compared in that order. A point that keeps weight on such a
corner at the end is outside the data's hull.

THE LAST STEPS (lane w869). On the way a basis may be two far points with a cluster between them, nearly on one line: its inverse
has 1e-8 of its size left for a cluster of 1e-7, and the corner that goes is then the wrong one of two. The search ends all the
same on a simplex of Delaunay's, the neighbour of the one meant, where x has a weight below 0. So at the end the weights are
looked at once, and from a simplex that does not hold x the search goes on across the facet toward x, whose basis is a good one.

TIES. Points on one sphere have many triangulations. The one meant is that of heights lowered by e^(row + 1) for a small
e, the lowest row the most: each polytope of such points is cut from its lowest row, as the fan of
interpolate/triangle_cells.mojo is, so two points asked for in one of them agree on its simplices. Equal ways out of a
basis are told apart by moving q by (e, e^2, ..), so no basis comes twice; and a point exactly on a facet of two
simplices is in the one that holds the moved q: the one toward the greater first coordinate, or, where the facet runs
along that axis, the greater second one, and so on. Its weight at the corner off the facet is 0 in either, so the two
agree on the value; the rule makes every device take the same one, and so the same bits.

Float64 words in one fixed order; no allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_NEG_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dfloor, dfrom_int, dgt, disnan, dlt, dmax, dmin,
    dmul, dneg, dsqrt, dsub, dto_int,
)
from decomposition.structured_cells import StPtr
from interpolate.words import FACET_AXES, FACET_RUN, IP_RUN, InterpArgs
from x_decomp.cells import I32Ptr

comptime _CORNERS = FACET_AXES + 1
comptime _Rows = Array[UInt64, _CORNERS * _CORNERS]
comptime _Line = Array[UInt64, _CORNERS]
comptime _Slots = Array[Int, _CORNERS]
#: 2^-40: below it a weight, a ratio or a height is a tie (of what it is measured against: module note)
comptime _TIE = UInt64(0x3D70000000000000)
#: 2^-48: what a distance between two measures may owe to their last places (they lie in the unit cube)
comptime _LAST_PLACE = UInt64(0x3CF0000000000000)
#: 2^-30: below it a point's coordinate in a basis is none
comptime _NO_SHARE = UInt64(0x3E10000000000000)
#: 2^-44: what rounding may take from a sum of at most 12 terms, against their sizes
comptime _ROUNDING = UInt64(0x3D30000000000000)


@always_inline
def out_of_reach(x: StPtr, reach: StPtr, d: Int) -> Bool:
    """Whether a point as given, x, lies outside the box of the data points by more than the tolerance: scipy's first test, whose
    tolerance is a distance in the coordinates (over their ranges, with rescale), whatever the points' scale. reach: the d
    least coordinates less it, then the d greatest and it (interpolate/triangle_entry.mojo `_Points.reach`). A NaN does not."""
    var gone = False
    for e in range(d):
        gone = gone or dlt(x[unsafe_offset=e], reach[unsafe_offset=e]) or dgt(x[unsafe_offset=e], reach[unsafe_offset=d + e])
    return gone


@always_inline
def _at(rows: _Rows, j: Int, p: StPtr, x: StPtr, d: Int) -> D64:
    """Corner j's weight at p: row j of the inverse over p - x, its last number the constant (the weight at x)."""
    var sum = rows[j * _CORNERS + d]
    for e in range(d):
        sum = dadd(sum, dmul(rows[j * _CORNERS + e], dsub(p[unsafe_offset=e], x[unsafe_offset=e])))
    return sum


@always_inline
def _corner_at(corner: Int, e: Int, points: StPtr, n: Int, x: StPtr, d: Int) -> D64:
    """Coordinate e of a basis's corner less x's: a point's, or an infinitely high one's, (-1, .., -1) and 2 D along each axis in
    turn, -1 elsewhere."""
    if corner < n:
        return dsub(points[unsafe_offset=corner * d + e], x[unsafe_offset=e])
    return dsub(dfrom_int(2 * d if corner - n == e + 1 else -1), x[unsafe_offset=e])


@always_inline
def _invert(mut rows: _Rows, basis: Array[Int, _CORNERS], points: StPtr, n: Int, x: StPtr, d: Int):
    """The rows of the basis: row j holds corner j's weight as a plane over p - x, the inverse of the matrix whose column j is corner j
    and a 1. By exchanges in place: the 1s first, on the corner nearest x, so that the others' differences from it are formed
    between near numbers; then the coordinates in order, each on the corner that has the most of it left."""
    var work = _Rows(fill=D64_ZERO)
    var row_of = _Slots(fill=-1)  # the coordinate exchanged for a corner
    var corner_of = _Slots(fill=-1)
    var nearest = 0
    var least = D64_ZERO
    for j in range(d + 1):  # the corners
        var far = D64_ZERO
        for e in range(d):
            var part = _corner_at(basis[j], e, points, n, x, d)
            work[e * _CORNERS + j] = part
            far = dmax(far, dabs(part))
        work[d * _CORNERS + j] = D64_ONE
        if j == 0 or dlt(far, least):
            least = far
            nearest = j
    for turn in range(d + 1):  # the exchanges
        var r = d if turn == 0 else turn - 1
        var c = nearest
        if turn > 0:
            c = -1
            var most = D64_ZERO
            for j in range(d + 1):  # the corners left
                if row_of[j] < 0:
                    var size = dabs(work[r * _CORNERS + j])
                    if c < 0 or dgt(size, most):
                        c = j
                        most = size
        row_of[c] = r
        corner_of[r] = c
        var under = work[r * _CORNERS + c]
        for j in range(d + 1):
            if j != c:
                work[r * _CORNERS + j] = dneg(ddiv(work[r * _CORNERS + j], under))
        for i in range(d + 1):  # the other rows
            if i != r:
                var own = work[i * _CORNERS + c]
                for j in range(d + 1):
                    if j != c:
                        work[i * _CORNERS + j] = dadd(work[i * _CORNERS + j], dmul(own, work[r * _CORNERS + j]))
                work[i * _CORNERS + c] = ddiv(own, under)
        work[r * _CORNERS + c] = ddiv(D64_ONE, under)
    for j in range(d + 1):  # each number to its corner's row and its coordinate's place
        for e in range(d + 1):
            rows[j * _CORNERS + e] = work[row_of[j] * _CORNERS + corner_of[e]]


@always_inline
def _gives_way(s: Int, rows: _Rows, basis: Array[Int, _CORNERS], p: StPtr, x: StPtr, d: Int, n: Int, mp: I32Ptr) -> Bool:
    """Whether point s, on the plane of the basis, lies below it once the heights are lowered (module note): the lowest row
    among s and the corners it has a share of decides. mp the points' rows."""
    var lowest = Int(mp[unsafe_offset=s])
    var below = True
    for j in range(d + 1):  # the corners
        var share = _at(rows, j, p, x, d)
        if dgt(dabs(share), _NO_SHARE):
            if basis[j] == s:
                return False
            var row = Int(mp[unsafe_offset=basis[j]]) if basis[j] < n else basis[j]
            if row < lowest:
                lowest = row
                below = dlt(share, D64_ZERO)
    return below


@always_inline
def _sooner(rows: _Rows, weights: _Line, shares: _Line, j: Int, r: Int, d: Int) -> Bool:
    """Whether corner j's weight comes to zero before corner r's as the new point's grows (module note, the ties)."""
    var own = ddiv(weights[j], shares[j])
    var other = ddiv(weights[r], shares[r])
    for e in range(d + 1):
        var tie = dmul(_TIE, dmax(D64_ONE, dmax(dabs(own), dabs(other))))
        if dlt(own, dsub(other, tie)):
            return True
        if dgt(own, dadd(other, tie)):
            return False
        if e < d:
            own = ddiv(rows[j * _CORNERS + e], shares[j])
            other = ddiv(rows[r * _CORNERS + e], shares[r])
    return False


@always_inline
def ic_curve(i: Int, a: InterpArgs, w: StPtr):
    """IC_CURVE. Point i's sort key at i1 + i: the leading bits of its i5 measures in turn, 52 in all, a whole number."""
    var bits = 52 // a.i5
    var most = (1 << bits) - 1
    var key = 0
    for back in range(bits):  # the bits, the highest first
        for e in range(a.i5):
            var place = min(dto_int(dfloor(dmul(w[unsafe_offset=a.i0 + i * a.i5 + e], dfrom_int(most + 1)))), most)
            key = 2 * key + ((place >> (bits - 1 - back)) & 1)
    w[unsafe_offset=a.i1 + i] = dfrom_int(key)


@always_inline
def ic_boxes(b: Int, a: InterpArgs, w: StPtr):
    """IC_BOXES. The least, then the greatest i5 coordinates of the points of box b (FACET_RUN of the i4 at i0), at
    i1 + 2 b i5."""
    var d = a.i5
    var dst = w.unsafe_offset(a.i1).unsafe_offset(2 * d * b)
    for e in range(d):
        var low = w[unsafe_offset=a.i0 + b * FACET_RUN * d + e]
        var high = low
        for s in range(b * FACET_RUN + 1, min((b + 1) * FACET_RUN, a.i4)):  # the box's points
            low = dmin(low, w[unsafe_offset=a.i0 + s * d + e])
            high = dmax(high, w[unsafe_offset=a.i0 + s * d + e])
        dst[unsafe_offset=e] = low
        dst[unsafe_offset=d + e] = high


@always_inline
def _most_over(high: _Line, box: StPtr, x: StPtr, d: Int) -> D64:
    """At least the plane `high` over any point of the box."""
    var sum = high[d]
    var size = dabs(high[d])
    for e in range(d):
        var part = dmul(high[e], dsub(box[unsafe_offset=d + e] if dgt(high[e], D64_ZERO) else box[unsafe_offset=e], x[unsafe_offset=e]))
        sum = dadd(sum, part)
        size = dadd(size, dabs(part))
    return dadd(sum, dmul(_ROUNDING, size))


@always_inline
def _most_under(plane: _Line, box: StPtr, x: StPtr, d: Int) -> D64:
    """At least the plane less the height at any point of the box: a parabola an axis, highest at half the plane's slope."""
    var sum = plane[d]
    var size = dabs(plane[d])
    for e in range(d):
        var at = dmin(dmax(dmul(D64_HALF, plane[e]), dsub(box[unsafe_offset=e], x[unsafe_offset=e])), dsub(box[unsafe_offset=d + e], x[unsafe_offset=e]))
        var part = dmul(at, dsub(plane[e], at))
        sum = dadd(sum, part)
        size = dadd(size, dabs(part))
    return dadd(sum, dmul(_ROUNDING, size))


@always_inline
def _may_hold(high: _Line, plane: _Line, kept: Bool, over_tie: D64, tie: D64, kind: Int, most: D64, box: StPtr, x: StPtr,
              d: Int) -> Bool:
    """Whether the box may hold a point that `ic_facet`'s search would take over the one it has (kind, most)."""
    if kept:
        var over = _most_over(high, box, x, d)
        if dlt(over, dneg(over_tie)):
            return False
        if dgt(over, over_tie):
            return kind < 2 or dgt(over, most)
    if kind == 2:
        return False
    var under = _most_under(plane, box, x, d)
    return dgt(under, most) if kind == 1 else not dlt(under, dneg(tie))


@always_inline
def _owed(rows: _Rows, j: Int, d: Int) -> D64:
    """What corner j's weight may owe to the last places of the measures: its slope times theirs."""
    var slope = D64_ZERO
    for e in range(d):
        slope = dadd(slope, dabs(rows[j * _CORNERS + e]))
    return dmul(_LAST_PLACE, slope)


@always_inline
def _beside(rows: _Rows, weights: _Line, d: Int) -> Int:
    """The corner with the least weight at x, where that is below 0 by more than it may owe: x is then across the facet of the
    other corners. -1: x is in the simplex."""
    var corner = -1
    var least = D64_ZERO
    for j in range(d + 1):
        if dlt(weights[j], least) and dlt(weights[j], dneg(_owed(rows, j, d))):
            corner = j
            least = weights[j]
    return corner


@always_inline
def _across[HIGH: Bool](rows: _Rows, high: _Line, plane: _Line, j: Int, points: StPtr, n: Int, x: StPtr, d: Int) -> Int:
    """The point that makes the simplex on the other side of the facet without corner j: of those on that side, the one the
    plane turned about the facet meets first. -1: there is none, the facet is the hull's. HIGH: the basis has infinitely high
    corners, whose plane `high` counts first (module note, THE START)."""
    var found = -1
    var least = D64_ZERO
    var first = D64_ZERO
    var owed = dneg(_owed(rows, j, d))
    for s in range(n):  # the points
        var p = points.unsafe_offset(s * d)
        var share = _at(rows, j, p, x, d)
        if not dlt(share, owed):
            continue
        var over = dneg(plane[d])  # the height there, less the plane
        for e in range(d):
            var gap = dsub(p[unsafe_offset=e], x[unsafe_offset=e])
            over = dadd(over, dmul(gap, dsub(gap, plane[e])))
        var turn = ddiv(over, dneg(share))
        var sooner = found < 0 or dlt(turn, least)
        comptime if HIGH:
            var above = high[d]
            for e in range(d):
                above = dadd(above, dmul(high[e], dsub(p[unsafe_offset=e], x[unsafe_offset=e])))
            var ahead = ddiv(above, share)
            var tie = dmul(_TIE, dmax(D64_ONE, dmax(dabs(ahead), dabs(first))))
            sooner = found < 0 or dlt(ahead, dsub(first, tie)) or (sooner and not dgt(ahead, dadd(first, tie)))
            if sooner:
                first = ahead
        if sooner:
            found = s
            least = turn
    return found


@always_inline
def _planes(basis: Array[Int, _CORNERS], rows: _Rows, points: StPtr, n: Int, x: StPtr, d: Int, mut weights: _Line,
            mut high: _Line, mut plane: _Line) -> Bool:
    """The corners' weights at x, the plane over the infinitely high corners and the one over the points; whether the basis
    has an infinitely high corner."""
    var kept = False
    for j in range(d + 1):  # the corners
        weights[j] = rows[j * _CORNERS + d]
        var height = D64_ONE
        if basis[j] >= n:
            kept = True
        else:
            height = D64_ZERO
            var p = points.unsafe_offset(basis[j] * d)
            for e in range(d):
                var gap = dsub(p[unsafe_offset=e], x[unsafe_offset=e])
                height = dadd(height, dmul(gap, gap))
        for e in range(d + 1):
            var part = dmul(height, rows[j * _CORNERS + e])
            if basis[j] >= n:
                high[e] = dadd(high[e], part)
            else:
                plane[e] = dadd(plane[e], part)
    return kept


@always_inline
def _beyond(mut basis: Array[Int, _CORNERS], points: StPtr, n: Int, x: StPtr, own: StPtr, lack: D64, d: Int, mp: I32Ptr,
            dst: StPtr):
    """The place of the point `own` where a weight may lack `lack` of 0 (scipy's simplex_tolerance), from the basis under x, own's
    nearest place in the cube: the infinitely high corners go, one after the other, each across its facet, which leaves
    the simplex on the piece of the hull under own; then, while a weight lacks more, across the facet with the least one
    that has a simplex behind it. No place where there is none, or where a weight is above 1 + `lack`."""
    var rows = _Rows(fill=D64_ZERO)
    var weights = _Line(fill=D64_ZERO)
    for _ in range(256 + 64 * d):  # the simplices
        _invert(rows, basis, points, n, x, d)
        var high = _Line(fill=D64_ZERO)
        var plane = _Line(fill=D64_ZERO)
        var kept = _planes(basis, rows, points, n, x, d, weights, high, plane)
        var leaves = -1
        var found = -1
        if kept:
            for j in range(d + 1):  # the infinitely high corners: one has points across
                if leaves < 0 and basis[j] >= n:
                    found = _across[True](rows, high, plane, j, points, n, x, d)
                    if found >= 0:
                        leaves = j
        else:
            var tried = _Slots(fill=0)
            for j in range(d + 1):
                weights[j] = _at(rows, j, own, x, d)
            for turn in range(d + 1):  # the facets that have own beyond them, the farthest first
                var corner = -1
                for j in range(d + 1):
                    if tried[j] == 0 and dlt(weights[j], dneg(lack)) and (corner < 0 or dlt(weights[j], weights[corner])):
                        corner = j
                if corner < 0:
                    if turn > 0:  # (each of them is the hull's)
                        return
                    for j in range(d + 1):  # nor may a weight be above 1 and the lack, as in scipy
                        if dgt(weights[j], dadd(D64_ONE, lack)):
                            return
                    dst[unsafe_offset=0] = UInt64(1)
                    for j in range(d + 1):
                        dst[unsafe_offset=1 + j] = UInt64(Int(mp[unsafe_offset=basis[j]]))
                        dst[unsafe_offset=2 + d + j] = weights[j]
                    return
                tried[corner] = 1
                found = _across[False](rows, high, plane, corner, points, n, x, d)
                if found >= 0:
                    leaves = corner
                    break
        if leaves < 0:
            return
        basis[leaves] = found


@always_inline
def ic_facet(q: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_FACET. The place of point q (interpolate/triangle_cells.mojo IC_MIX's words): 1 + 2 (D + 1) words at i2. i0 the i4
    points' measures in the order of IC_CURVE's keys, mp their rows, i3 their boxes (IC_BOXES), i1 the measures of the points
    asked for, i5 D <= FACET_AXES. i6 above 0: the word that says how much of 0 a weight may lack (`_beyond`), so that the
    nearest simplex's plane goes on to a point outside the points. i7 the points asked for as given, i8 how far they may lie
    (`out_of_reach`)."""
    var d = a.i5
    var n = a.i4
    var boxes = (n + FACET_RUN - 1) // FACET_RUN
    var dst = w.unsafe_offset(a.i2).unsafe_offset(q * (3 + 2 * d))
    dst[unsafe_offset=0] = UInt64(0)
    if out_of_reach(w.unsafe_offset(a.i7).unsafe_offset(q * d), w.unsafe_offset(a.i8), d):
        return
    var x = w.unsafe_offset(a.i1).unsafe_offset(q * d)
    var own = x
    if a.i6 > 0:  # the search is for the nearest place in the cube, held where the place's words go
        x = dst.unsafe_offset(1)
        for e in range(d):
            x[unsafe_offset=e] = own[unsafe_offset=e]
            if not disnan(own[unsafe_offset=e]):
                x[unsafe_offset=e] = dmax(D64_ZERO, dmin(D64_ONE, own[unsafe_offset=e]))
    for e in range(d):  # outside the cube: outside the hull
        if disnan(x[unsafe_offset=e]) or dlt(x[unsafe_offset=e], dneg(_TIE)) or dgt(x[unsafe_offset=e], dadd(D64_ONE, _TIE)):
            return
    # the first basis: the corners of `_corner_at`, the infinitely high ones
    var basis = Array[Int, _CORNERS](fill=0)
    var rows = _Rows(fill=D64_ZERO)
    for j in range(d + 1):
        basis[j] = n + j
    var weights = _Line(fill=D64_ZERO)
    for _ in range(256 + 64 * d):  # the pivots
        _invert(rows, basis, w.unsafe_offset(a.i0), n, x, d)
        var high = _Line(fill=D64_ZERO)  # the plane over the infinitely high corners, and the one over the points
        var plane = _Line(fill=D64_ZERO)
        var kept = _planes(basis, rows, w.unsafe_offset(a.i0), n, x, d, weights, high, plane)
        # the ties: the plane is the height at the points of a sphere about half its slope, which reaches `reach` from x
        var centre = D64_ZERO
        var slope = D64_ONE
        for e in range(d):
            centre = dadd(centre, dmul(dmul(D64_HALF, plane[e]), dmul(D64_HALF, plane[e])))
            slope = dadd(slope, dabs(high[e]))
        var reach = dadd(dsqrt(centre), dsqrt(dabs(dadd(plane[d], centre))))
        var tie = dmul(reach, dadd(dmul(_TIE, reach), _LAST_PLACE))
        var over_tie = dmul(_TIE, slope)
        var found = -1
        var kind = 0
        var most = D64_ZERO
        var lead = 0  # the box that may hold the point farthest below the plane is looked into first
        var hope = D64_NEG_INF
        for b in range(boxes):
            var box = w.unsafe_offset(a.i3).unsafe_offset(2 * d * b)
            var bound = _most_over(high, box, x, d) if kept else _most_under(plane, box, x, d)
            if dgt(bound, hope):
                hope = bound
                lead = b
        for turn in range(boxes + 1):  # the boxes
            var b = lead if turn == 0 else turn - 1
            if (turn > 0 and b == lead) or not _may_hold(high, plane, kept, over_tie, tie, kind, most, w.unsafe_offset(a.i3).unsafe_offset(2 * d * b), x, d):
                continue
            for s in range(b * FACET_RUN, min((b + 1) * FACET_RUN, n)):  # its points
                var p = w.unsafe_offset(a.i0).unsafe_offset(s * d)
                if kept:
                    var over = high[d]
                    for e in range(d):
                        over = dadd(over, dmul(high[e], dsub(p[unsafe_offset=e], x[unsafe_offset=e])))
                    if dgt(over, over_tie):
                        if kind < 2 or dgt(over, most):
                            kind = 2
                            most = over
                            found = s
                        continue
                    if dlt(over, dneg(over_tie)):
                        continue
                if kind == 2:
                    continue
                var under = plane[d]  # the plane there, less the height
                for e in range(d):
                    var gap = dsub(p[unsafe_offset=e], x[unsafe_offset=e])
                    under = dadd(under, dmul(gap, dsub(plane[e], gap)))
                if dgt(under, tie):
                    if kind < 1 or dgt(under, most):
                        kind = 1
                        most = under
                        found = s
                elif found < 0 and not dlt(under, dneg(tie)) and _gives_way(s, rows, basis, p, x, d, n, mp):
                    found = s
        var leaves = -1
        if found < 0:  # no point is below: the simplex is Delaunay's, and x is in it or a facet away (module note, THE LAST STEPS)
            if not kept:
                leaves = _beside(rows, weights, d)
            if leaves >= 0:
                found = _across[False](rows, high, plane, leaves, w.unsafe_offset(a.i0), n, x, d)
            if found < 0:
                break
        var chosen = leaves >= 0
        var shares = _Line(fill=D64_ZERO)
        for j in range(d + 1):  # the corner that goes
            shares[j] = _at(rows, j, w.unsafe_offset(a.i0).unsafe_offset(found * d), x, d)
            if not chosen and dgt(shares[j], _TIE) and (leaves < 0 or _sooner(rows, weights, shares, j, leaves, d)):
                leaves = j
        if leaves < 0:
            break
        basis[leaves] = found
        for e in range(d + 1):  # (its weight at x, for the last pivot of a search that runs out)
            weights[e] = dsub(weights[e], dmul(shares[e], ddiv(weights[leaves], shares[leaves]))) if e != leaves else weights[e]
        weights[leaves] = ddiv(weights[leaves], shares[leaves])
    if a.i6 > 0:
        _beyond(basis, w.unsafe_offset(a.i0), n, x, own, w[unsafe_offset=a.i6], d, mp, dst)
        return
    var outside = D64_ZERO
    var real = -1
    for j in range(d + 1):
        if basis[j] >= n:
            outside = dadd(outside, dabs(weights[j]))
        elif real < 0:
            real = j
    if real < 0 or dgt(outside, _NO_SHARE):
        return
    dst[unsafe_offset=0] = UInt64(1)
    for j in range(d + 1):
        dst[unsafe_offset=1 + j] = UInt64(Int(mp[unsafe_offset=basis[j] if basis[j] < n else basis[real]]))
        dst[unsafe_offset=2 + d + j] = weights[j] if basis[j] < n else D64_ZERO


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
            if dgt(w[unsafe_offset=a.i2 + 2 * b], most):
                most = w[unsafe_offset=a.i2 + 2 * b]
                row = Int(w[unsafe_offset=a.i2 + 2 * b + 1])
    var first = row if a.i7 != 0 else u * IP_RUN
    var end = row + 1 if a.i7 != 0 else min((u + 1) * IP_RUN, a.i4)
    for i in range(first, end):  # the block's points, or the one found
        for e in range(d):
            rest[e] = dsub(w[unsafe_offset=a.i0 + i * d + e], w[unsafe_offset=a.i0 + e])
        for g in range(a.i6):  # less its parts along the directions
            var part = D64_ZERO
            for e in range(d):
                part = dadd(part, dmul(rest[e], w[unsafe_offset=a.i1 + g * d + e]))
            for e in range(d):
                rest[e] = dsub(rest[e], dmul(part, w[unsafe_offset=a.i1 + g * d + e]))
        var far = D64_ZERO
        for e in range(d):
            far = dadd(far, dmul(rest[e], rest[e]))
        if a.i7 != 0:
            w[unsafe_offset=a.i3 + a.i6] = far
            var size = dsqrt(far)
            for e in range(d):
                w[unsafe_offset=a.i1 + a.i6 * d + e] = D64_ZERO if deq(size, D64_ZERO) else ddiv(rest[e], size)
        elif dgt(far, most):
            most = far
            row = i
    if a.i7 == 0:
        w[unsafe_offset=a.i2 + 2 * u] = most
        w[unsafe_offset=a.i2 + 2 * u + 1] = UInt64(row)
