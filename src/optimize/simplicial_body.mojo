# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""shgo's simplicial complex (lane w787; Endres, Sandrock and Focke, 2018, section 2; scipy's sampling_method
'simplicial', scipy/optimize/_shgo_lib/_complex.py) and its minimiser pool, in closed form where scipy's has one: its first
triangulation of a box of any dimension, and every whole refinement of one or two variables. The others are grown vertex by
vertex (optimize/simplicial_complex.mojo) and only their pool is here (`complex_pool_unit`): from three variables on
scipy's refined cells cut their faces from the middle outward, not from the least corner to the greatest.

THE COMPLEX. The box is cut into k^n equal cells, k = 1, 2, 4, .. (each refinement halves every side). The vertices are
the (k + 1)^n corners of the cells and the k^n cells' centres. A cell is triangulated by the product of the n edges
(Freudenthal's triangulation: two corners share an edge when one is nowhere below the other) with the main diagonal, from
the cell's least corner to its greatest, replaced by the centre, which shares an edge with every corner. Neighbouring
cells cut their common face the same way, so the cells' triangulations are one complex. A corner u's neighbours are
then the corners u + e and u - e for the e of zeros and ones that are neither all zeros nor all ones, and the centres of
the cells around it; a centre's are its cell's corners.

THE POOL: a vertex whose value is less than every neighbour's.

`s` is laid out as shgo's other samples' (optimize/direct_body.mojo PS_*), with the cells of a side, k, one word after
its control words. Vertex t: the corners first, their places the digits of t in base k + 1, then the centres, in base k.
Coordinates are whole multiples of 1 / (2 k), k a power of two: exact in float32. A vertex a unit; no state."""
from checks.numerics import _nd_div, _nd_mul
from optimize.direct_body import PQ_N, PQ_ROOM, PS_LEN, pool_value_unit
from optimize.linalg_body import PF, PI

comptime SIMPLICIAL_LEN = PS_LEN + 1
comptime SIMPLICIAL_MOST = 16  # the most variables: a corner has 3 2^n neighbours


@always_inline
def simplicial_scratch(n: Int, slots: Int) -> Int:
    """A vertex's digits, or one evaluation's words."""
    return 3 * n + 2 * slots


def simplicial_count(n: Int, cells: Int) -> Int:
    """The vertices with `cells` cells a side; past 2^40, that."""
    var corners = 1
    var centres = 1
    for _ in range(n):  # small-loop(over the variables)
        corners *= cells + 1
        centres *= cells
        if corners > 1 << 40:
            return 1 << 40
    return corners + centres


@always_inline
def _corners(n: Int, cells: Int) -> Int:
    var c = 1
    for _ in range(n):  # small-loop(over the variables)
        c *= cells + 1
    return c


@always_inline
def simplicial_value_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Vertex t's place in the unit box, and the value there."""
    simplicial_place(t, q, s)
    pool_value_unit(t, a, q, s, ws)


@always_inline
def simplicial_place(t: Int, q: PI, s: PF):
    """Vertex t's place in the unit box."""
    var n = Int(q[unsafe_offset=PQ_N])
    var cells = Int(s[unsafe_offset=Int(q[unsafe_offset=PQ_ROOM]) * (n + 2) + PS_LEN])
    var corners = _corners(n, cells)
    var centre = t >= corners
    var rest = t - corners if centre else t
    var base = cells if centre else cells + 1
    var scale = _nd_div(Float32(1), Float32(2 * cells))  # (a power of two: exact)
    var p = s.unsafe_offset(t * n)
    for j in range(n):  # small-loop(over the variables)
        p[unsafe_offset=j] = _nd_mul(Float32(2 * (rest % base) + (1 if centre else 0)), scale)
        rest = rest // base


@always_inline
def simplicial_pool_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The flag of vertex t: 1 when its value is less than every neighbour's."""
    var n = Int(q[unsafe_offset=PQ_N])
    var room = Int(q[unsafe_offset=PQ_ROOM])
    var cells = Int(s[unsafe_offset=room * (n + 2) + PS_LEN])
    var f = s.unsafe_offset(room * n)
    var flag = f.unsafe_offset(room).unsafe_offset(t)
    var corners = _corners(n, cells)
    var centre = t >= corners
    var rest = t - corners if centre else t
    var base = cells if centre else cells + 1
    var own = f[unsafe_offset=t]
    flag[unsafe_offset=0] = Float32(0)
    if not (own < Float32(1.0e30)):
        return
    for j in range(n):  # small-loop(over the variables)
        ws[unsafe_offset=j] = Float32(rest % base)  # its digits
        rest = rest // base
    var all_ones = (1 << n) - 1
    for e in range(1 << n):  # small-loop(over the corners of a cell)
        # a centre: corner e of its cell. A corner: u + e, u - e, and the centre of the cell with least corner u - e
        for kind in range(1 if centre else 3):  # small-loop(over the three)
            if not centre and kind < 2 and (e == 0 or e == all_ones):
                continue
            var width = cells if not centre and kind == 2 else cells + 1
            var place = 0
            var step = 1
            var inside = True
            for j in range(n):  # small-loop(over the variables)
                var one = (e >> j) & 1
                var digit = Int(ws[unsafe_offset=j]) + (one if centre or kind == 0 else -one)
                inside = inside and digit >= 0 and digit < width
                place += digit * step
                step *= width
            if not inside:
                continue
            if not (own < f[unsafe_offset=place + (corners if not centre and kind == 2 else 0)]):
                return
    flag[unsafe_offset=0] = Float32(1)


@always_inline
def complex_pool_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The flag of vertex t of a complex given by its edges (lane w795; optimize/simplicial_complex.mojo): after the
    round's words, where each vertex's neighbours begin (room + 1 words), then their numbers."""
    var room = Int(q[unsafe_offset=PQ_ROOM])
    var f = s.unsafe_offset(room * Int(q[unsafe_offset=PQ_N]))
    var flag = f.unsafe_offset(room).unsafe_offset(t)
    var first = f.unsafe_offset(2 * room).unsafe_offset(PS_LEN)
    var links = first.unsafe_offset(room).unsafe_offset(1)
    var own = f[unsafe_offset=t]
    flag[unsafe_offset=0] = Float32(0)
    if not (own < Float32(1.0e30)):
        return
    for e in range(Int(first[unsafe_offset=t]), Int(first[unsafe_offset=t + 1])):  # native data loop (over the vertex's neighbours)
        if not (own < f[unsafe_offset=Int(links[unsafe_offset=e])]):
            return
    flag[unsafe_offset=0] = Float32(1)
