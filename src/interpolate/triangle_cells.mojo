# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TRIANGLES OF SCATTERED POINTS IN THE PLANE (lane w779): the triangles of the product's Delaunay graph, the one that
holds a point, the slopes of the surface through the data and Clough and Tocher's cubic. Each function is one unit of a
launch (interpolate/words.mojo IC_*), called by interpolate/cells.mojo `interp_cell` on the host and in a kernel.

THE GRAPH is x_neighbors/spatial_par.mojo's (exact, one answer on every column): the edges of the Delaunay SUBDIVISION, so
the chords of points on one circle are left out. mp holds it as a CSR over the n points: n + 1 starts, then the neighbours,
ascending in each row. A DIRECTED EDGE is a place of `ring`: the neighbours of a point counterclockwise, the points' runs
where the CSR's are; its word is the CSR place of the neighbour. The cell on an edge's left is walked by the rule "from a
to b, then the neighbour of b just before a"; it is a triangle, or the polygon of points on one circle, which is cut into
the fan from its lowest row, so that one triangulation is meant whatever the order of the work.

THE TWO COORDINATES. A point's PLACE is an integer on a grid of 2^48 steps over the longer axis (IC_SNAP): the graph and
every test of a side are made of places, exactly (`_turn`: from the differences' leading 30 bits where those decide, as they
do but for slivers, in whole numbers of 256 bits else). Its MEASURE is the same
coordinate unrounded: the weights, so the values, are made of measures. A triangle that rounding made (its measured area
less than half of its places' area) takes its corners at their places.

Integers are held as raw words, 0 for none and a number plus 1 for the number. Float64 words in one fixed order; no
allocation, no state."""
from std.memory import bitcast

from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dfloor, dfrom_int, dge, dgt, disnan, dlt,
    dmax, dmin, dmul, dneg, dsqrt, dsub, dto_int,
)
from decomposition.structured_cells import StPtr
from interpolate.facet_cells import out_of_reach
from interpolate.words import GRID_BITS, GRID_SHIFT, IP_BLOCK, IP_RUN, InterpArgs, ip_blocks
from x_decomp.cells import I32Ptr
from x_neighbors.spatial_exact import sp_orient

comptime _THREE = UInt64(0x4008000000000000)
comptime _SIX = UInt64(0x4018000000000000)
comptime _FOUR = UInt64(0x4010000000000000)
comptime _THIRD = UInt64(0x3FD5555555555555)
#: 1/4 of a step: a point measured less than this outside a side is on it (some units of its measure's last digit)
comptime _ON_SIDE = UInt64(0x3FD0000000000000)
#: The bits that `_turn` first leaves out of a difference of places (at most 2^52), and those of one word of a place.
comptime _COARSE = 22
comptime _WORD_BITS = GRID_BITS // 2
#: The moves to a neighbouring triangle after the exact walk: a place is at most half a step from its measure.
comptime _LAST_MOVES = 8


# ---------------------------------------------------------------- places


@always_inline
def ic_snap(u: Int, a: InterpArgs, w: StPtr):
    """IC_SNAP. Unit i D + e: coordinate e of point i of the points at i0, its measure (x - low) times the axis's step
    count at i1 + u and, with i2 above 0, its place plus GRID_SHIFT at i2 + u (kept within GRID_SHIFT of the grid; a NaN's
    is 0). i3 the D least coordinates, then the D factors; i4 D."""
    var e = u - (u // a.i4) * a.i4
    var measure = dmul(dsub(w[unsafe_offset=a.i0 + u], w[unsafe_offset=a.i3 + e]), w[unsafe_offset=a.i3 + a.i4 + e])
    w[unsafe_offset=a.i1 + u] = measure
    if a.i2 > 0:
        var far = dfrom_int(GRID_SHIFT)
        var place = 0
        if not disnan(measure):
            place = dto_int(dfloor(dadd(dmax(dneg(far), dmin(far, measure)), D64_HALF)))
        w[unsafe_offset=a.i2 + u] = UInt64(place + GRID_SHIFT)


@always_inline
def ic_same(i: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_SAME. i5 0: point i's key at i1 + i, a whole number of 53 bits scattered from its place at i0: one place has one key,
    and two places hardly ever do. i5 1: the i-th of the points in the keys' order (mp, equal keys by row) has a one at i2 + its row
    where no point before it stands on its place, so the lowest row of each place."""
    if a.i5 == 0:
        var mixed = w[unsafe_offset=a.i0 + 2 * i] * UInt64(0x9E3779B97F4A7C15)
        mixed = ((mixed ^ (mixed >> UInt64(29))) + w[unsafe_offset=a.i0 + 2 * i + 1]) * UInt64(0xC2B2AE3D27D4EB4F)
        w[unsafe_offset=a.i1 + i] = dfrom_int(Int((mixed ^ (mixed >> UInt64(32))) >> UInt64(11)))
        return
    var row = Int(mp[unsafe_offset=i])
    var fresh = D64_ONE
    var back = i - 1
    while back >= 0:  # small-loop(those of the same key: the one before, but where two places share a key)
        var other = Int(mp[unsafe_offset=back])
        if not deq(w[unsafe_offset=a.i1 + row], w[unsafe_offset=a.i1 + other]):
            break
        if w[unsafe_offset=a.i0 + 2 * row] == w[unsafe_offset=a.i0 + 2 * other] and w[unsafe_offset=a.i0 + 2 * row + 1] == w[unsafe_offset=a.i0 + 2 * other + 1]:
            fresh = D64_ZERO
            break
        back -= 1
    w[unsafe_offset=a.i2 + row] = fresh


@always_inline
def ic_kept(i: Int, a: InterpArgs, w: StPtr):
    """IC_KEPT. Point i, where it stands on a place of its own: the k-th of the m that do writes its row at i3 + k and its place's
    two coordinates as float32 words (whole numbers of at most 2^24: exact), the high ones at i4 + k and the low ones at
    i4 + m + k. i0 the places, i2 the running count of those before each point (n + 1 words, the last one m), i5 n."""
    var k = dto_int(w[unsafe_offset=a.i2 + i])
    if dto_int(w[unsafe_offset=a.i2 + i + 1]) == k:
        return
    w[unsafe_offset=a.i3 + k] = UInt64(i)
    var x = Int(w[unsafe_offset=a.i0 + 2 * i]) - GRID_SHIFT
    var y = Int(w[unsafe_offset=a.i0 + 2 * i + 1]) - GRID_SHIFT
    var high = x >> _WORD_BITS
    var high_y = y >> _WORD_BITS
    w[unsafe_offset=a.i4 + k] = _two_floats(high, high_y)
    w[unsafe_offset=a.i4 + dto_int(w[unsafe_offset=a.i2 + a.i5]) + k] = _two_floats(x - (high << _WORD_BITS), y - (high_y << _WORD_BITS))


@always_inline
def _two_floats(x: Int, y: Int) -> UInt64:
    """Two whole numbers of at most 2^24 as float32 words, the first in the low half."""
    var one = bitcast[DType.uint32](Float32(x)).cast[DType.uint64]()
    return one | (bitcast[DType.uint32](Float32(y)).cast[DType.uint64]() << 32)


@always_inline
def _half(w: StPtr, at: Int, k: Int) -> Int:
    """The k-th int32 (0 or more) of those that lie two a word from `at` on."""
    return Int((w[unsafe_offset=at + (k >> 1)] >> UInt64(32 * (k & 1))) & UInt64(0xFFFFFFFF))


@always_inline
def ic_graph(u: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_GRAPH. Word u of the graph over all i4 rows, in mp: the i4 + 1 starts (a row whose place a lower one has is empty),
    then the neighbours by their rows. i0 the starts and i1 the neighbours over the kept points (two int32 a word), i2 the
    running count of kept points before each row, i3 their rows, which ascend, so each row's neighbours do."""
    if u <= a.i4:
        mp[unsafe_offset=u] = Int32(_half(w, a.i0, dto_int(w[unsafe_offset=a.i2 + u])))
    else:
        mp[unsafe_offset=u] = Int32(Int(w[unsafe_offset=a.i3 + _half(w, a.i1, u - a.i4 - 1)]))


@always_inline
def _turn(px: Int, py: Int, qx: Int, qy: Int) -> Int:
    """The sign of the cross product p x q of two differences of places, below 2^52 each: above 0 where q is counterclockwise of p.
    Exact: with each number a 2^_COARSE + a rest, the product of the leading parts decides where it is larger than what the
    rests can add, the sum of the four leading parts and 2 for each product; the 256-bit product else."""
    var ax = px >> _COARSE
    var ay = py >> _COARSE
    var bx = qx >> _COARSE
    var by = qy >> _COARSE
    var lead = ax * by - ay * bx
    if abs(lead) > abs(ax) + abs(ay) + abs(bx) + abs(by) + 4:
        return 1 if lead > 0 else -1
    return sp_orient(Int64(px), Int64(py), Int64(qx), Int64(qy))


@always_inline
def _cross(v: StPtr, o: Int, p: Int, q: Int) -> Int:
    """The sign of the cross product of the places p - o and q - o: above 0 where o, p, q turn counterclockwise. Exact."""
    var ox = Int(v[unsafe_offset=2 * o])
    var oy = Int(v[unsafe_offset=2 * o + 1])
    return _turn(Int(v[unsafe_offset=2 * p]) - ox, Int(v[unsafe_offset=2 * p + 1]) - oy, Int(v[unsafe_offset=2 * q]) - ox, Int(v[unsafe_offset=2 * q + 1]) - oy)


# ---------------------------------------------------------------- the cells of the graph


@always_inline
def _first(mp: I32Ptr, p: Int) -> Int:
    return Int(mp[unsafe_offset=p])


@always_inline
def _to(mp: I32Ptr, n: Int, slot: Int) -> Int:
    """The neighbour at a CSR place."""
    return Int(mp[unsafe_offset=n + 1 + slot])


@always_inline
def _earlier(v: StPtr, p: Int, q: Int, r: Int) -> Bool:
    """Whether q comes before r around p, counterclockwise from the direction of the first axis."""
    var qx = Int(v[unsafe_offset=2 * q]) - Int(v[unsafe_offset=2 * p])
    var qy = Int(v[unsafe_offset=2 * q + 1]) - Int(v[unsafe_offset=2 * p + 1])
    var rx = Int(v[unsafe_offset=2 * r]) - Int(v[unsafe_offset=2 * p])
    var ry = Int(v[unsafe_offset=2 * r + 1]) - Int(v[unsafe_offset=2 * p + 1])
    var q_low = qy < 0 or (qy == 0 and qx < 0)
    var r_low = ry < 0 or (ry == 0 and rx < 0)
    if q_low != r_low:
        return r_low
    return _turn(qx, qy, rx, ry) > 0


@always_inline
def _sink(v: StPtr, mp: I32Ptr, n: Int, p: Int, ring: StPtr, start: Int, count: Int):
    """One step of the heap: the entry at `start` goes down below the later ones under it."""
    var at = start
    while 2 * at + 1 < count:
        var child = 2 * at + 1
        if child + 1 < count and _earlier(v, p, _to(mp, n, Int(ring[unsafe_offset=child])), _to(mp, n, Int(ring[unsafe_offset=child + 1]))):
            child += 1
        if not _earlier(v, p, _to(mp, n, Int(ring[unsafe_offset=at])), _to(mp, n, Int(ring[unsafe_offset=child]))):
            return
        var held = ring[unsafe_offset=at]
        ring[unsafe_offset=at] = ring[unsafe_offset=child]
        ring[unsafe_offset=child] = held
        at = child


@always_inline
def ic_ring(p: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_RING. Point p's neighbours counterclockwise (no two lie in one direction): their CSR places at i1 + its run, and
    where each CSR place went at i2 + it. i0 the places, i4 n. A heap's sort, in place."""
    var n = a.i4
    var first = _first(mp, p)
    var count = _first(mp, p + 1) - first
    var ring = w.unsafe_offset(a.i1).unsafe_offset(first)
    var v = w.unsafe_offset(a.i0)
    for k in range(count):
        ring[unsafe_offset=k] = UInt64(first + k)
    for back in range(count // 2):
        _sink(v, mp, n, p, ring, count // 2 - 1 - back, count)
    for gone in range(1, count):  # the last of those left to its place
        var end = count - gone
        var held = ring[unsafe_offset=0]
        ring[unsafe_offset=0] = ring[unsafe_offset=end]
        ring[unsafe_offset=end] = held
        _sink(v, mp, n, p, ring, 0, end)
    for k in range(count):
        w[unsafe_offset=a.i2 + Int(ring[unsafe_offset=k])] = UInt64(first + k)


@always_inline
def _owner(mp: I32Ptr, n: Int, e: Int) -> Int:
    """The point an edge leaves: the last whose run begins at or before it and is not empty."""
    var low = 0
    var high = n
    while high - low > 1:  # the halvings
        var middle = (low + high) // 2
        if Int(mp[unsafe_offset=middle]) <= e:
            low = middle
        else:
            high = middle
    return low


@always_inline
def _mate(mp: I32Ptr, w: StPtr, a: InterpArgs, p: Int, q: Int) -> Int:
    """The place in q's ring of its neighbour p: the edge back from q to p."""
    var low = _first(mp, q)
    var high = _first(mp, q + 1)
    while high - low > 1:  # the halvings
        var middle = (low + high) // 2
        if _to(mp, a.i4, middle) <= p:
            low = middle
        else:
            high = middle
    return Int(w[unsafe_offset=a.i2 + low])


@always_inline
def _onward(mp: I32Ptr, w: StPtr, a: InterpArgs, mut p: Int, mut e: Int):
    """From the edge e out of p to the next one around the cell on its left; p becomes the point that one leaves."""
    var q = _to(mp, a.i4, Int(w[unsafe_offset=a.i1 + e]))
    var back = _mate(mp, w, a, p, q)
    e = (_first(mp, q + 1) if back == _first(mp, q) else back) - 1
    p = q


@always_inline
def ic_face(e: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_FACE. How many triangles edge e writes, a number at i5 + e: those of the cell on its left where the edge leaves the
    cell's lowest row, else 0, and 0 for the outside of the points (whose corners are not less than half a turn). The
    edge's word at i6 begins as none. i0 the places, i1 the rings, i2 where the CSR places went, i4 n."""
    w[unsafe_offset=a.i6 + e] = UInt64(0)
    w[unsafe_offset=a.i5 + e] = D64_ZERO
    var lead = _owner(mp, a.i4, e)
    var next_place = e + 1 if e + 1 < _first(mp, lead + 1) else _first(mp, lead)
    if _cross(w.unsafe_offset(a.i0), lead, _to(mp, a.i4, Int(w[unsafe_offset=a.i1 + e])), _to(mp, a.i4, Int(w[unsafe_offset=a.i1 + next_place]))) <= 0:
        return
    var p = lead
    var at = e
    var corners = 0
    while True:  # around the cell
        corners += 1
        _onward(mp, w, a, p, at)
        if at == e:
            break
        if p < lead:
            return
    w[unsafe_offset=a.i5 + e] = dfrom_int(corners - 2)


@always_inline
def ic_fan(e: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_FAN. The triangles that edge e writes, from triangle i5[e] on (now the running sums): the fan of the cell's corners
    from its lowest row, counterclockwise, at i7 + 3 t; what lies across the side opposite each corner at i8 + 3 t: 2 g for
    the triangle of the edge g, 2 t + 1 for triangle t; and at i6 the triangle, plus 1, on the left of each edge of the
    cell. i0, i1, i2, i4 as IC_FACE's."""
    var base = dto_int(w[unsafe_offset=a.i5 + e])
    var made = dto_int(w[unsafe_offset=a.i5 + e + 1]) - base
    if made <= 0:
        return
    var lead = _owner(mp, a.i4, e)
    var p = lead
    var at = e
    w[unsafe_offset=a.i6 + e] = UInt64(base + 1)
    _onward(mp, w, a, p, at)
    for k in range(made):  # the cell's sides that do not touch its lowest row
        var t = base + k
        var from_p = p
        var q = _to(mp, a.i4, Int(w[unsafe_offset=a.i1 + at]))
        w[unsafe_offset=a.i7 + 3 * t] = UInt64(lead)
        w[unsafe_offset=a.i7 + 3 * t + 1] = UInt64(from_p)
        w[unsafe_offset=a.i7 + 3 * t + 2] = UInt64(q)
        w[unsafe_offset=a.i6 + at] = UInt64(t + 1)
        w[unsafe_offset=a.i8 + 3 * t] = UInt64(2 * _mate(mp, w, a, from_p, q))
        w[unsafe_offset=a.i8 + 3 * t + 2] = UInt64(2 * _mate(mp, w, a, lead, from_p) if k == 0 else 2 * (t - 1) + 1)
        _onward(mp, w, a, p, at)
        if k == made - 1:  # the last side, back to the lowest row
            w[unsafe_offset=a.i6 + at] = UInt64(t + 1)
            w[unsafe_offset=a.i8 + 3 * t + 1] = UInt64(2 * _mate(mp, w, a, p, lead))
        else:
            w[unsafe_offset=a.i8 + 3 * t + 1] = UInt64(2 * (t + 1) + 1)


@always_inline
def ic_beside(u: Int, a: InterpArgs, w: StPtr):
    """IC_BESIDE. Word u of the triangles' neighbours at i8 (IC_FAN's words) becomes the triangle there, -1 for none; i6 the
    triangle, plus 1, on the left of each edge."""
    var word = Int(w[unsafe_offset=a.i8 + u])
    w[unsafe_offset=a.i8 + u] = UInt64(word >> 1) if (word & 1) == 1 else w[unsafe_offset=a.i6 + (word >> 1)] - UInt64(1)


# ---------------------------------------------------------------- the triangle of a point


@always_inline
def _corner(a: InterpArgs, w: StPtr, t: Int, c: Int) -> Int:
    return Int(w[unsafe_offset=a.i2 + 3 * t + c])


@always_inline
def _twice_area(px: D64, py: D64, qx: D64, qy: D64, rx: D64, ry: D64) -> D64:
    return dsub(dmul(dsub(qx, px), dsub(ry, py)), dmul(dsub(qy, py), dsub(rx, px)))


@always_inline
def _shares(a: InterpArgs, w: StPtr, t: Int, x: D64, y: D64, mut n0: D64, mut n1: D64, mut n2: D64,
            mut area: D64, mut slack: D64):
    """Twice the areas of the triangles that the point makes with the sides opposite the corners 0, 1 and 2 of triangle t,
    twice t's own, and the least such number of a point on a side. In measures, or with the corners at their places
    (module note)."""
    var places = w.unsafe_offset(a.i1)
    var p = Array[Int, 3](fill=0)
    var c = Array[UInt64, 6](fill=D64_ZERO)
    for k in range(3):
        p[k] = _corner(a, w, t, k)
        c[2 * k] = w[unsafe_offset=a.i0 + 2 * p[k]]
        c[2 * k + 1] = w[unsafe_offset=a.i0 + 2 * p[k] + 1]
    area = _twice_area(c[0], c[1], c[2], c[3], c[4], c[5])
    var ox = Int(places[unsafe_offset=2 * p[0]])
    var oy = Int(places[unsafe_offset=2 * p[0] + 1])
    var of_places = dsub(
        dmul(dfrom_int(Int(places[unsafe_offset=2 * p[1]]) - ox), dfrom_int(Int(places[unsafe_offset=2 * p[2] + 1]) - oy)),
        dmul(dfrom_int(Int(places[unsafe_offset=2 * p[1] + 1]) - oy), dfrom_int(Int(places[unsafe_offset=2 * p[2]]) - ox)))
    if not dge(area, dmul(D64_HALF, of_places)):
        for k in range(3):
            c[2 * k] = dfrom_int(Int(places[unsafe_offset=2 * p[k]]) - GRID_SHIFT)
            c[2 * k + 1] = dfrom_int(Int(places[unsafe_offset=2 * p[k] + 1]) - GRID_SHIFT)
        area = _twice_area(c[0], c[1], c[2], c[3], c[4], c[5])
    if deq(of_places, D64_ZERO):  # (its corners' places are on one line: what the measures leave is their rounding)
        area = D64_ZERO
    n0 = _twice_area(c[2], c[3], c[4], c[5], x, y)
    n1 = _twice_area(c[4], c[5], c[0], c[1], x, y)
    n2 = _twice_area(c[0], c[1], c[2], c[3], x, y)
    var wide = dadd(dabs(dsub(c[2], c[0])), dabs(dsub(c[4], c[0])))
    slack = dneg(dmul(_ON_SIDE, dadd(wide, dadd(dabs(dsub(c[3], c[1])), dabs(dsub(c[5], c[1]))))))


@always_inline
def ic_place(q: Int, a: InterpArgs, w: StPtr):
    """IC_PLACE. The triangle that holds point q, plus 1 (0: none, or a NaN), its three rows and the point's weights at them:
    seven words at i7 + 7 q. i0, i1 the points' measures and places, i2 the i4 triangles, i3 what lies beside them, i5, i6
    the measures and places of the points asked for, i8 the triangles tried first, i9 the weight that a point outside all
    triangles may lack, none being above 1 and it (scipy's tolerance: the nearest triangle's plane or cubic then goes on to
    it); i10 the points asked for as given, i11 how far they may lie (interpolate/facet_cells.mojo `out_of_reach`).

    The nearest of i8 triangles spread over the list, then a walk across a side that has the point beyond it: exact, and no
    triangle comes twice, as in every triangulation of least circles. Then, in measures, the last moves across a side."""
    var dst = w.unsafe_offset(a.i7).unsafe_offset(7 * q)
    dst[unsafe_offset=0] = UInt64(0)
    var x = w[unsafe_offset=a.i5 + 2 * q]
    var y = w[unsafe_offset=a.i5 + 2 * q + 1]
    if disnan(x) or disnan(y):
        return
    if out_of_reach(w.unsafe_offset(a.i10).unsafe_offset(2 * q), w.unsafe_offset(a.i11), 2):
        return
    var v = w.unsafe_offset(a.i1)
    var qx = Int(w[unsafe_offset=a.i6 + 2 * q])
    var qy = Int(w[unsafe_offset=a.i6 + 2 * q + 1])
    var t = 0
    var least = 0
    for s in range(a.i8):  # the triangles tried first
        var tried = s * a.i4 // a.i8
        var p = _corner(a, w, tried, 0)
        var dx = (Int(v[unsafe_offset=2 * p]) - qx) >> _COARSE  # (a start only: the leading digits are enough)
        var dy = (Int(v[unsafe_offset=2 * p + 1]) - qy) >> _COARSE
        var far = dx * dx + dy * dy
        if s == 0 or far < least:
            least = far
            t = tried
    var n0 = D64_ZERO
    var n1 = D64_ZERO
    var n2 = D64_ZERO
    var area = D64_ONE
    var slack = D64_ZERO
    for again in range(2):  # once; from another start where that one ends in a triangle of no area
        for _ in range(a.i4):  # the walk
            var to_next = -1
            for c in range(3):  # the side opposite corner c
                var beside = Int(w[unsafe_offset=a.i3 + 3 * t + c] + UInt64(1))
                if beside == 0:
                    continue
                var from_p = _corner(a, w, t, (c + 1) % 3)
                var to_p = _corner(a, w, t, (c + 2) % 3)
                var fx = Int(v[unsafe_offset=2 * from_p])
                var fy = Int(v[unsafe_offset=2 * from_p + 1])
                if _turn(Int(v[unsafe_offset=2 * to_p]) - fx, Int(v[unsafe_offset=2 * to_p + 1]) - fy, qx - fx, qy - fy) < 0:
                    to_next = beside - 1
                    break
            if to_next < 0:
                break
            t = to_next
        for move in range(_LAST_MOVES):
            _shares(a, w, t, x, y, n0, n1, n2, area, slack)
            var to_next = -1
            var worst = slack
            var beyond = False
            for c in range(3):  # the side that has the point farthest beyond it
                var share = n0 if c == 0 else (n1 if c == 1 else n2)
                if dlt(share, slack):
                    beyond = True
                    var beside = Int(w[unsafe_offset=a.i3 + 3 * t + c] + UInt64(1))
                    if beside > 0 and dlt(share, worst):
                        worst = share
                        to_next = beside - 1
            if not beyond:
                break
            if to_next < 0:  # beyond the points' outline: in the triangle all the same where no weight is below -w[i9]
                if dlt(dmin(n0, dmin(n1, n2)), dneg(dmul(w[unsafe_offset=a.i9], area))) and dlt(D64_ZERO, area):
                    return
                if dgt(dmax(n0, dmax(n1, n2)), dmul(dadd(D64_ONE, w[unsafe_offset=a.i9]), area)) and dlt(D64_ZERO, area):
                    return
                break
            if move + 1 < _LAST_MOVES:
                t = to_next
        if not deq(area, D64_ZERO):
            break
        # A CALLER'S TRIANGLE ON ONE LINE HOLDS NO POINT: its three weights are areas over its own, 0, so no point has any
        # there, and Qhull's transform of it is not a number. What it covers is a piece of the line, which is also a side of
        # triangles that have an area; the surface is one across a side, so any of these answers. First the triangles
        # beside it; where none of them holds the point (they are flat too, or the point is on the line beyond this one),
        # the walk again from the first triangle that has an area: it crosses a side only for a point strictly beyond it,
        # so it does not enter the line's flat triangles for a point on the line.
        var flat = t
        t = -1
        for c in range(3):
            var beside = Int(w[unsafe_offset=a.i3 + 3 * flat + c] + UInt64(1))
            if beside == 0:
                continue
            _shares(a, w, beside - 1, x, y, n0, n1, n2, area, slack)
            var least_share = dmin(slack, dneg(dmul(w[unsafe_offset=a.i9], area)))
            if dlt(D64_ZERO, area) and not dlt(dmin(n0, dmin(n1, n2)), least_share):
                t = beside - 1
                break
        if t >= 0:
            break
        if again == 1:
            return
        for tried in range(a.i4):  # the flat triangles before the first that has an area
            if _cross(v, _corner(a, w, tried, 0), _corner(a, w, tried, 1), _corner(a, w, tried, 2)) != 0:
                t = tried
                break
        if t < 0:
            return
    dst[unsafe_offset=0] = UInt64(t + 1)
    for c in range(3):
        dst[unsafe_offset=1 + c] = UInt64(_corner(a, w, t, c))
    dst[unsafe_offset=4] = ddiv(n0, area)
    dst[unsafe_offset=5] = ddiv(n1, area)
    dst[unsafe_offset=6] = ddiv(n2, area)


@always_inline
def ic_mix(u: Int, a: InterpArgs, w: StPtr):
    """IC_MIX. The values at point q, unit q blocks + b, at i3, (Q, V): the sum of the values (n, V) at i1 of the i4 rows of its
    place times the weights there; the word i2 where it has no place. i0 the places, 1 + 2 i4 words each: whether there is
    one, the rows, the weights. i10 V."""
    var blocks = ip_blocks(a.i10)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var count = min(IP_BLOCK, a.i10 - from_v)
    var place = w.unsafe_offset(a.i0).unsafe_offset(q * (1 + 2 * a.i4))
    var dst = w.unsafe_offset(a.i3).unsafe_offset(q * a.i10).unsafe_offset(from_v)
    if place[unsafe_offset=0] == UInt64(0):
        for v in range(count):
            dst[unsafe_offset=v] = w[unsafe_offset=a.i2]
        return
    var sums = Array[UInt64, IP_BLOCK](fill=D64_ZERO)
    for k in range(a.i4):  # the corners
        var c = w.unsafe_offset(a.i1).unsafe_offset(Int(place[unsafe_offset=1 + k]) * a.i10).unsafe_offset(from_v)
        var share = place[unsafe_offset=1 + a.i4 + k]
        for v in range(count):  # this block's curves
            sums[v] = dadd(sums[v], dmul(share, c[unsafe_offset=v]))
    for v in range(count):
        dst[unsafe_offset=v] = dcanon(sums[v])


# ---------------------------------------------------------------- the slopes of a surface through the data


@always_inline
def _edge(u: StPtr, p: Int, q: Int, mut ex: D64, mut ey: D64, mut over: D64):
    """The edge from p to q in measures, and 1 over the cube of its length."""
    ex = dsub(u[unsafe_offset=2 * q], u[unsafe_offset=2 * p])
    ey = dsub(u[unsafe_offset=2 * q + 1], u[unsafe_offset=2 * p + 1])
    var square = dadd(dmul(ex, ex), dmul(ey, ey))
    over = ddiv(D64_ONE, dmul(square, dsqrt(square)))


@always_inline
def ic_slope_row(p: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_SLOPE_ROW. The inverse (its first, second and fourth word) of point p's block 4 e e' / |e|^3 summed over its edges e,
    at i2 + 3 p; zeros for a point without one. i0 the measures, i4 n.

    THE SYSTEM. The surface's cubic along an edge from p to q has the values f there and the slopes g . e; the slopes that
    make the integral of its second derivative's square least, summed over the edges, solve for every p
      sum 4 e (e . g_p) / |e|^3 + sum 2 e (e . g_q) / |e|^3 = sum 6 e (f_q - f_p) / |e|^3
    (Nielson 1983; Renka and Cline 1984): symmetric and positive definite, two unknowns a point."""
    var xx = D64_ZERO
    var xy = D64_ZERO
    var yy = D64_ZERO
    for slot in range(_first(mp, p), _first(mp, p + 1)):  # the edges
        var ex = D64_ZERO
        var ey = D64_ZERO
        var over = D64_ZERO
        _edge(w.unsafe_offset(a.i0), p, _to(mp, a.i4, slot), ex, ey, over)
        var part = dmul(_FOUR, over)
        xx = dadd(xx, dmul(part, dmul(ex, ex)))
        xy = dadd(xy, dmul(part, dmul(ex, ey)))
        yy = dadd(yy, dmul(part, dmul(ey, ey)))
    var det = dsub(dmul(xx, yy), dmul(xy, xy))
    var dst = w.unsafe_offset(a.i2).unsafe_offset(3 * p)
    var given = dgt(det, D64_ZERO)
    dst[unsafe_offset=0] = ddiv(yy, det) if given else D64_ZERO
    dst[unsafe_offset=1] = dneg(ddiv(xy, det)) if given else D64_ZERO
    dst[unsafe_offset=2] = ddiv(xx, det) if given else D64_ZERO


@always_inline
def ic_slope_times(u: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_SLOPE_TIMES. Unit p V + v, two words at i3 + 2 u: the system times the direction at i1, (n, V, 2), or (i5 1) the
    right-hand side from the values at i1, (n, V). i0 the measures, i4 n, i10 V."""
    var p = u // a.i10
    var v = u - p * a.i10
    var x = D64_ZERO
    var y = D64_ZERO
    for slot in range(_first(mp, p), _first(mp, p + 1)):  # the edges
        var q = _to(mp, a.i4, slot)
        var ex = D64_ZERO
        var ey = D64_ZERO
        var over = D64_ZERO
        _edge(w.unsafe_offset(a.i0), p, q, ex, ey, over)
        var part: D64
        if a.i5 != 0:
            part = dmul(_SIX, dsub(w[unsafe_offset=a.i1 + q * a.i10 + v], w[unsafe_offset=a.i1 + u]))
        else:
            var own = w.unsafe_offset(a.i1).unsafe_offset(2 * u)
            var other = w.unsafe_offset(a.i1).unsafe_offset(2 * (q * a.i10 + v))
            part = dadd(dmul(_FOUR, dadd(dmul(ex, own[unsafe_offset=0]), dmul(ey, own[unsafe_offset=1]))),
                        dmul(D64_TWO, dadd(dmul(ex, other[unsafe_offset=0]), dmul(ey, other[unsafe_offset=1]))))
        part = dmul(part, over)
        x = dadd(x, dmul(part, ex))
        y = dadd(y, dmul(part, ey))
    w[unsafe_offset=a.i3 + 2 * u] = x
    w[unsafe_offset=a.i3 + 2 * u + 1] = y


#: The words of one curve's conjugate gradients: r . z, the step, the direction's share, 1 once it has converged, and what a
#: change of a slope is measured against at least.
comptime SLOPE_STATE = 5


@always_inline
def _larger(w: StPtr, at: Int, unit: StPtr) -> D64:
    """The larger size of the two slopes at `at`, in the units the tolerance is meant in (the two factors at `unit`)."""
    return dmax(dabs(dmul(w[unsafe_offset=at], unit[unsafe_offset=0])), dabs(dmul(w[unsafe_offset=at + 1], unit[unsafe_offset=1])))


@always_inline
def ic_slope_sum(u: Int, a: InterpArgs, w: StPtr):
    """IC_SLOPE_SUM. i5 0 or below: unit b V + v, the sum over the points of block b (IP_RUN of them) of the products of the
    words of the vectors at i0 and i1, at i2 + u; and, a row of blocks further on, -1: the largest slope of the vector at
    i1; -3: the largest change of a slope in the step just taken along the direction at i8, over the size of the point's
    new slope at i7 or the curve's least measure (state word 4), whichever is more. Above 0: unit v, those blocks met in
    order (i4 the points) and curve v's state at i3 (SLOPE_STATE words): 1 the start; 2 the step along the direction; 3
    after it the direction's share, and whether the largest change is below the tolerance. i6 the tolerance, then the two
    axes' factors; i10 V.

    WHEN IT ENDS is scipy's rule for `tol`: the largest change of a slope in a step, relative to the slope where that is
    above 1. Where every slope of the curve is small its largest one (of the first estimate) stands for the 1, so data in
    small units are solved as well as others."""
    var blocks = (a.i4 + IP_RUN - 1) // IP_RUN
    if a.i5 <= 0:
        var b = u // a.i10
        var v = u - b * a.i10
        var first = b * IP_RUN
        var end = min(first + IP_RUN, a.i4)
        var sum = D64_ZERO
        for p in range(first, end):  # the block's points, in order
            var at = 2 * (p * a.i10 + v)
            sum = dadd(sum, dadd(dmul(w[unsafe_offset=a.i0 + at], w[unsafe_offset=a.i1 + at]), dmul(w[unsafe_offset=a.i0 + at + 1], w[unsafe_offset=a.i1 + at + 1])))
        w[unsafe_offset=a.i2 + u] = sum
        if a.i5 == 0:
            return
        var unit = w.unsafe_offset(a.i6).unsafe_offset(1)
        var most = D64_ZERO
        if a.i5 == -1:
            for p in range(first, end):
                most = dmax(most, _larger(w, a.i1 + 2 * (p * a.i10 + v), unit))
        else:
            var step = dabs(w[unsafe_offset=a.i3 + SLOPE_STATE * v + 1])
            var least = w[unsafe_offset=a.i3 + SLOPE_STATE * v + 4]
            for p in range(first, end):
                var at = 2 * (p * a.i10 + v)
                most = dmax(most, ddiv(dmul(step, _larger(w, a.i8 + at, unit)), dmax(least, _larger(w, a.i7 + at, unit))))
        w[unsafe_offset=a.i2 + blocks * a.i10 + u] = most
        return
    var total = D64_ZERO
    for b in range(blocks):  # the blocks, in order
        total = dadd(total, w[unsafe_offset=a.i2 + b * a.i10 + u])
    var most = D64_ZERO
    if a.i5 != 2:
        for b in range(blocks, 2 * blocks):
            most = dmax(most, w[unsafe_offset=a.i2 + b * a.i10 + u])
    var state = w.unsafe_offset(a.i3).unsafe_offset(SLOPE_STATE * u)
    if a.i5 == 1:
        state[unsafe_offset=0] = total
        state[unsafe_offset=4] = dmin(D64_ONE, most)
        state[unsafe_offset=1] = D64_ZERO
        state[unsafe_offset=2] = D64_ZERO
        state[unsafe_offset=3] = UInt64(1) if deq(total, D64_ZERO) else UInt64(0)
    elif a.i5 == 2:
        state[unsafe_offset=1] = D64_ZERO if state[unsafe_offset=3] != UInt64(0) or deq(total, D64_ZERO) else ddiv(state[unsafe_offset=0], total)
    elif state[unsafe_offset=3] != UInt64(0):  # (converged: the direction stops growing)
        state[unsafe_offset=2] = D64_ZERO
    else:
        state[unsafe_offset=2] = ddiv(total, state[unsafe_offset=0])
        state[unsafe_offset=0] = total
        # (nothing left to solve, or values that are not numbers, whose slopes the first step has made none either)
        if dlt(most, w[unsafe_offset=a.i6]) or deq(total, D64_ZERO) or disnan(total):
            state[unsafe_offset=3] = UInt64(1)


@always_inline
def ic_slope_move(u: Int, a: InterpArgs, w: StPtr):
    """IC_SLOPE_MOVE. Unit p V + v, two words of each vector. i5 0, the start: the slopes at i0 become zeros, z at i2 the
    blocks' inverses (i6) times r at i1, the direction at i3 z. 1: along the direction, the slopes and r (i7 the system
    times it) move by curve v's step, and z follows r. 2: the direction becomes z plus its share of the old one. 3: the
    slopes per unit of the data's coordinates (i8 the two axes' factors) go to i9. i4 the curves' states."""
    var p = u // a.i10
    var state = w.unsafe_offset(a.i4).unsafe_offset(SLOPE_STATE * (u - p * a.i10))
    var at = 2 * u
    if a.i5 == 3:
        w[unsafe_offset=a.i9 + at] = dcanon(dmul(w[unsafe_offset=a.i0 + at], w[unsafe_offset=a.i8]))
        w[unsafe_offset=a.i9 + at + 1] = dcanon(dmul(w[unsafe_offset=a.i0 + at + 1], w[unsafe_offset=a.i8 + 1]))
        return
    if a.i5 == 2:
        for k in range(at, at + 2):
            w[unsafe_offset=a.i3 + k] = dadd(w[unsafe_offset=a.i2 + k], dmul(state[unsafe_offset=2], w[unsafe_offset=a.i3 + k]))
        return
    for k in range(at, at + 2):
        if a.i5 == 0:
            w[unsafe_offset=a.i0 + k] = D64_ZERO
        else:
            w[unsafe_offset=a.i0 + k] = dadd(w[unsafe_offset=a.i0 + k], dmul(state[unsafe_offset=1], w[unsafe_offset=a.i3 + k]))
            w[unsafe_offset=a.i1 + k] = dsub(w[unsafe_offset=a.i1 + k], dmul(state[unsafe_offset=1], w[unsafe_offset=a.i7 + k]))
    var inverse = w.unsafe_offset(a.i6).unsafe_offset(3 * p)
    var rx = w[unsafe_offset=a.i1 + at]
    var ry = w[unsafe_offset=a.i1 + at + 1]
    w[unsafe_offset=a.i2 + at] = dadd(dmul(inverse[unsafe_offset=0], rx), dmul(inverse[unsafe_offset=1], ry))
    w[unsafe_offset=a.i2 + at + 1] = dadd(dmul(inverse[unsafe_offset=1], rx), dmul(inverse[unsafe_offset=2], ry))
    if a.i5 == 0:
        w[unsafe_offset=a.i3 + at] = w[unsafe_offset=a.i2 + at]
        w[unsafe_offset=a.i3 + at + 1] = w[unsafe_offset=a.i2 + at + 1]


# ---------------------------------------------------------------- Clough and Tocher's cubic


@always_inline
def _toward(a: InterpArgs, w: StPtr, t: Int, c: Int, x: Array[UInt64, 6]) -> D64:
    """How far along the side opposite corner c of triangle t the cross direction leans: the direction of the slope that is
    kept linear on a side is from this triangle's middle to the middle of the one beside it, which both of them take, or
    to the side's own middle where there is none (Alfeld 1984). From the middle to the side's first end, plus this much
    of the side. x the corners."""
    var beside = Int(w[unsafe_offset=a.i3 + 3 * t + c] + UInt64(1))
    if beside == 0:
        return dneg(D64_HALF)
    var mx = D64_ZERO
    var my = D64_ZERO
    for k in range(3):
        var p = _corner(a, w, beside - 1, k)
        mx = dadd(mx, w[unsafe_offset=a.i1 + 2 * p])
        my = dadd(my, w[unsafe_offset=a.i1 + 2 * p + 1])
    mx = dmul(mx, _THIRD)
    my = dmul(my, _THIRD)
    var first = 2 * ((c + 1) % 3)
    var last = 2 * ((c + 2) % 3)
    var area = _twice_area(x[0], x[1], x[2], x[3], x[4], x[5])
    var b_first = ddiv(_twice_area(x[last], x[last + 1], x[2 * c], x[2 * c + 1], mx, my), area)
    var b_last = ddiv(_twice_area(x[2 * c], x[2 * c + 1], x[first], x[first + 1], mx, my), area)
    var under = dsub(D64_TWO, dmul(_THREE, dadd(b_first, b_last)))
    if disnan(under) or deq(under, D64_ZERO):  # (three points on a line)
        return dneg(D64_HALF)
    return ddiv(dsub(dadd(dmul(D64_TWO, b_last), b_first), D64_ONE), under)


@always_inline
def _mean3(p: D64, q: D64, r: D64) -> D64:
    return ddiv(dadd(dadd(p, q), r), _THREE)


@always_inline
def _across(g: D64, c0: D64, c1: D64, c2: D64, c3: D64, d0: D64, d2: D64) -> D64:
    """The middle coefficient of the row next to a side whose own are c0 .. c3: the one that makes the slope across the side
    linear; d0 and d2 the two others of that row, g `_toward`'s."""
    var along = dadd(dsub(dmul(_THREE, dsub(c1, c2)), c0), c3)
    var next_row = dadd(dadd(dsub(dsub(dmul(D64_TWO, c1), c0), c2), d0), d2)
    return dmul(D64_HALF, dadd(dmul(g, along), next_row))


@always_inline
def ic_clough[SLOPES: Bool](u: Int, a: InterpArgs, w: StPtr):
    """IC_CLOUGH. Unit q V + v, at i6 + u: Clough and Tocher's cubic of curve v at point q, the word i7 where it has no
    triangle; SLOPES (IC_CLOUGH_SLOPE): its derivatives along the two coordinates at i6 + 2 u, 0 without a triangle. i0 the places (IC_PLACE's), i1 the points (as given), i2 the triangles, i3 what lies beside them, i4 the
    values (n, V), i5 the slopes (n, V, 2), i10 V.

    A triangle is cut into three at its middle, a cubic on each in the Bernstein basis of the barycentric coordinates
    (Alfeld's form of the split): the values and slopes at the corners, a slope across each side that is linear along it,
    and the middle's rows by the means that make the three meet smoothly."""
    var q = u // a.i10
    var v = u - q * a.i10
    var place = w.unsafe_offset(a.i0).unsafe_offset(7 * q)
    if place[unsafe_offset=0] == UInt64(0):
        comptime if SLOPES:
            w[unsafe_offset=a.i6 + 2 * u] = D64_ZERO
            w[unsafe_offset=a.i6 + 2 * u + 1] = D64_ZERO
        else:
            w[unsafe_offset=a.i6 + u] = w[unsafe_offset=a.i7]
        return
    var t = Int(place[unsafe_offset=0]) - 1
    var x = Array[UInt64, 6](fill=D64_ZERO)
    var f = Array[UInt64, 3](fill=D64_ZERO)
    for k in range(3):
        var p = Int(place[unsafe_offset=1 + k])
        x[2 * k] = w[unsafe_offset=a.i1 + 2 * p]
        x[2 * k + 1] = w[unsafe_offset=a.i1 + 2 * p + 1]
        f[k] = w[unsafe_offset=a.i4 + p * a.i10 + v]
    # near[2 k], near[2 k + 1]: the coefficients next to corner k toward the corners k + 1 and k + 2
    var near = Array[UInt64, 6](fill=D64_ZERO)
    var inner = Array[UInt64, 3](fill=D64_ZERO)
    for k in range(3):
        var slope = w.unsafe_offset(a.i5).unsafe_offset(2 * (Int(place[unsafe_offset=1 + k]) * a.i10 + v))
        for way in range(2):
            var other = 2 * ((k + 1 + way) % 3)
            var rise = dadd(dmul(slope[unsafe_offset=0], dsub(x[other], x[2 * k])), dmul(slope[unsafe_offset=1], dsub(x[other + 1], x[2 * k + 1])))
            near[2 * k + way] = dadd(f[k], ddiv(rise, _THREE))
        inner[k] = _mean3(near[2 * k], near[2 * k + 1], f[k])
    var across = Array[UInt64, 3](fill=D64_ZERO)  # across[c]: next to the side opposite corner c
    for c in range(3):
        var i = (c + 1) % 3
        var j = (c + 2) % 3
        across[c] = _across(_toward(a, w, t, c, x), f[i], near[2 * i], near[2 * j + 1], f[j], inner[i], inner[j])
    var middle = Array[UInt64, 3](fill=D64_ZERO)
    for k in range(3):
        middle[k] = _mean3(across[(k + 1) % 3], across[(k + 2) % 3], inner[k])
    var centre = _mean3(middle[0], middle[1], middle[2])
    # the third the point lies in: opposite the corner of the least weight
    var least = 0
    for k in range(1, 3):
        if dlt(place[unsafe_offset=4 + k], place[unsafe_offset=4 + least]):
            least = k
    var i = (least + 1) % 3
    var j = (least + 2) % 3
    var p = dsub(place[unsafe_offset=4 + i], place[unsafe_offset=4 + least])
    var r = dsub(place[unsafe_offset=4 + j], place[unsafe_offset=4 + least])
    var s = dmul(_THREE, place[unsafe_offset=4 + least])
    comptime if SLOPES:
        # the cubic below, differentiated in p, r and s
        var pr6 = dmul(_SIX, dmul(p, r))
        var in_p = dadd(dmul(_THREE, dadd(dmul(dmul(p, p), f[i]), dmul(dmul(r, r), near[2 * j + 1]))), dmul(pr6, near[2 * i]))
        var in_r = dadd(dmul(_THREE, dadd(dmul(dmul(p, p), near[2 * i]), dmul(dmul(r, r), f[j]))), dmul(pr6, near[2 * j + 1]))
        var s3 = dmul(_THREE, s)
        in_p = dadd(in_p, dmul(s3, dadd(dmul(D64_TWO, dadd(dmul(p, inner[i]), dmul(r, across[least]))), dmul(s, middle[i]))))
        in_r = dadd(in_r, dmul(s3, dadd(dmul(D64_TWO, dadd(dmul(r, inner[j]), dmul(p, across[least]))), dmul(s, middle[j]))))
        var row_there = dadd(dadd(dmul(dmul(p, p), inner[i]), dmul(dmul(r, r), inner[j])),
                             dmul(dmul(D64_TWO, dmul(p, r)), across[least]))
        var last_there = dadd(dmul(p, middle[i]), dmul(r, middle[j]))
        var in_s = dadd(dmul(_THREE, row_there), dmul(s3, dadd(dmul(D64_TWO, last_there), dmul(s, centre))))
        # a weight's own derivatives: the side opposite its corner, turned, over twice the triangle's area
        var area = _twice_area(x[0], x[1], x[2], x[3], x[4], x[5])
        for e in range(2):
            var at_corner = Array[UInt64, 3](fill=D64_ZERO)
            for k in range(3):
                var first = 2 * ((k + 1) % 3) + 1 - e
                var second = 2 * ((k + 2) % 3) + 1 - e
                var side_step = dsub(x[first], x[second]) if e == 0 else dsub(x[second], x[first])
                at_corner[k] = ddiv(side_step, area)
            var made = dadd(dmul(in_p, dsub(at_corner[i], at_corner[least])), dmul(in_r, dsub(at_corner[j], at_corner[least])))
            w[unsafe_offset=a.i6 + 2 * u + e] = dcanon(dadd(made, dmul(in_s, dmul(_THREE, at_corner[least]))))
        return
    # the cubic by its powers of s: the side's own row, the next one, the middle's
    var side = dadd(
        dmul(dmul(p, p), dadd(dmul(p, f[i]), dmul(dmul(_THREE, r), near[2 * i]))),
        dmul(dmul(r, r), dadd(dmul(r, f[j]), dmul(dmul(_THREE, p), near[2 * j + 1]))))
    var row = dadd(dadd(dmul(dmul(p, p), inner[i]), dmul(dmul(r, r), inner[j])),
                   dmul(dmul(D64_TWO, dmul(p, r)), across[least]))
    var last = dadd(dmul(p, middle[i]), dmul(r, middle[j]))
    var total = dadd(dmul(dmul(_THREE, s), dadd(row, dmul(s, last))), dmul(dmul(dmul(s, s), s), centre))
    w[unsafe_offset=a.i6 + u] = dcanon(dadd(side, total))
