# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ITEM OF THE STEPS OF A LOCAL REFINEMENT (lane S12, 2027-01-01): `RefineBody.step[STEP]`, which fem/cells.mojo `FemBody` runs for the numbers from
FR_FIRST on; fem/refine.mojo issues them.

WHICH EDGES ARE CUT. Every edge of a marked cell. Then, until nothing changes: a cell with a cut edge has its refinement edge cut too. The refinement
edge is the cell's longest (of equal ones that of the least number among the mesh's edges), M.-C. Rivara's rule (Int. J. Numer. Meth. Eng. 20 (1984)
745), or, of a triangle, the edge opposite its first vertex, its newest: newest-vertex bisection (W. F. Mitchell, ACM Trans. Math. Softw. 15 (1989) 326).
The rounds end: a mark is never taken back, and there are finitely many edges. Their result does not depend on which marks a round saw: it is the least
set of edges that holds the marked cells' and is closed under the rule.

HOW A CELL IS CUT. It is halved at a cut edge, its halves at the cut edges they hold whole, and so on: of an edge's two ends one half keeps the one and
takes the middle for the other. Of several cut edges the longest is halved first (the order above), so two cells that share a face, which halve it
at the same edges in the same order, cut it alike: no vertex hangs on an edge or a face. A triangle has up to 4 parts, a tetrahedron up to 8. By
newest vertex a half is listed with the middle first, so the edge opposite it, one of its parent's other two, is the next. A half keeps its parent's
orientation.

An item writes its own words or takes an atomic maximum or minimum. No launch, no allocation, no state."""
from core.d64_words import D64_HALF, D64_ZERO, dadd, deq, dgt, dmul, dsub
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from fem.forms import FemCell, fe_facet_key, fe_find, fe_vertex
from fem.words import (
    FB_LOOKUP, FQ_BAD, FQ_D, FQ_ECOUNT, FQ_EDGES, FQ_EKEY, FQ_EORDER, FQ_EPREFIX, FQ_ERANK, FQ_FACETS, FQ_NE, FQ_NFV, FQ_POINTS, FQ_TAGS,
    FQ_VERTS_N, numw, putw, sp,
)
from formats.sparse_make_body import sort_key

comptime FR_FIRST = 400
comptime FR_MARK = 400          # a1 the cells' marks at, a2 the edges' marks at: every edge of a marked cell
comptime FR_LENGTH = 401        # a1 word at: of an edge its length's square; an item a sorted place of the edges
comptime FR_CLOSE = 402         # a1 the edges' marks at, a2 the lengths' word at (-1: newest vertex), a3 at: raised where a mark was added (-1: not told)
comptime FR_CUT = 403           # a1 the cut edges' offsets at, a2 out at: two vertices a cut edge, the lesser first
comptime FR_MIDDLE = 404        # a1 as above, a2 the new mesh's points at: the middle of a cut edge
comptime FR_COUNT = 405         # a1, a2 as of FR_CLOSE but the offsets; a3 the counts at: the parts of a cell
comptime FR_SPLIT = 406         # the same, a3 their offsets at, a4 the cells out at, a5 the parents out at
comptime FR_FACET_COUNT = 407   # the same of the caller's facets
comptime FR_FACET_SPLIT = 408   # a5 the tags out at
comptime FR_HOLDER = 409        # a1 the nodes of the cells at, a2 how many a cell, a3 out at: the least cell that holds a node
comptime FR_HELD = 410          # a1 at: what no cell lowered becomes -1
comptime FR_BEND = 411          # a1 the cells' nodes in a file at, a2 that file's coordinates at, a3 the least cell of every node at, a4 the nodes' places
# out at: of a cell of degree 2 (fem/mesh_file.mojo)
#: above every cell's number
comptime FR_NO_CELL = 2147483647


@always_inline
def fr_has_numbers(step: Int) -> Bool:
    """Whether a step that a float64 call takes reads or writes the call's numbers (where it names WIDE; fem/words.mojo `fe_has_numbers`)."""
    return step == FR_LENGTH or step == FR_MIDDLE


@always_inline
def fr_pair(a: Int, b: Int) -> Int:
    """The number of the pair of corners a != b, of up to four: (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)."""
    var low = min(a, b)
    return low * (7 - low) // 2 + max(a, b) - low - 1


@always_inline
def fr_before(u: StepUInt64s, lengths: Int, e: Int, other: Int) -> Bool:
    """Whether edge e is halved before the other."""
    var mine = u.load(lengths + e)
    var its = u.load(lengths + other)
    return dgt(mine, its) or (deq(mine, its) and e < other)


@always_inline
def fr_is_cut(i: StepInt32s, offsets: Int, e: Int) -> Bool:
    return i.load(offsets + e + 1) != i.load(offsets + e)


@always_inline
def fr_split(i: StepInt32s, u: StepUInt64s, n: Int, verts: Array[Int, 4], edges: Array[Int, 6], nvert: Int, offsets: Int, lengths: Int, to: Int) -> Int:
    """The parts of a simplex of n corners `verts`, `edges` the numbers of its edges by `fr_pair`, and how many they are; written from `to` on (below 0:
    counted alone). A part's corner is a corner's number, or 4 more than the number of the pair whose middle it is."""
    var codes = Array[Int, 32](fill=0)
    for k in range(n):
        codes[k] = k
    var newest = lengths < 0 and n == 3
    var count = 1
    var part = 0
    while part < count:
        var first = -1
        var second = -1
        var edge = -1
        for a in range(n - 1):
            for b in range(a + 1, n):
                if newest and a == 0:
                    continue
                var x = codes[4 * part + a]
                var y = codes[4 * part + b]
                if x > 3 or y > 3:
                    continue
                var e = edges[fr_pair(x, y)]
                if fr_is_cut(i, offsets, e) and (edge < 0 or fr_before(u, lengths, e, edge)):
                    first = a
                    second = b
                    edge = e
        if edge < 0:
            part += 1
            continue
        var middle = 4 + fr_pair(codes[4 * part + first], codes[4 * part + second])
        if newest:
            var c0 = codes[4 * part]
            var c2 = codes[4 * part + 2]
            codes[4 * part + 2] = codes[4 * part + 1]
            codes[4 * part + 1] = c0
            codes[4 * part] = middle
            codes[4 * count] = middle
            codes[4 * count + 1] = c2
            codes[4 * count + 2] = c0
        else:
            for k in range(n):
                codes[4 * count + k] = codes[4 * part + k]
            codes[4 * part + second] = middle
            codes[4 * count + first] = middle
        count += 1
    if to >= 0:
        for p in range(count):
            for k in range(n):
                var code = codes[4 * p + k]
                var vertex = nvert
                if code < 4:
                    vertex = verts[code]
                else:
                    vertex += Int(i.load(offsets + edges[code - 4]))
                i.store(to + p * n + k, Int32(vertex))
    return count


@always_inline
def fr_cell(i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts, to: Int) -> Int:
    """The parts of cell t (`fr_split`)."""
    var s = q.a0
    var c = FemCell(i, s, t)
    var ne = sp(i, s, FQ_NE)
    var verts = Array[Int, 4](fill=0)
    var edges = Array[Int, 6](fill=0)
    for k in range(c.nv):
        verts[k] = fe_vertex(i, c, k)
    for k in range(ne):
        var local = sp(i, s, FQ_EDGES) + 2 * k
        edges[fr_pair(Int(i.load(local)), Int(i.load(local + 1)))] = Int(i.load(sp(i, s, FQ_ERANK) + t * ne + k))
    return fr_split(i, u, c.nv, verts, edges, sp(i, s, FQ_VERTS_N), q.a1, q.a2, to)


@always_inline
def fr_facet(i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts, to: Int) -> Int:
    """The parts of the caller's facet t. An edge of it that no cell has raises the flag."""
    var s = q.a0
    var nfv = sp(i, s, FQ_NFV)
    var nvert = sp(i, s, FQ_VERTS_N)
    var verts = Array[Int, 4](fill=0)
    var edges = Array[Int, 6](fill=0)
    for k in range(nfv):
        verts[k] = Int(i.load(sp(i, s, FQ_FACETS) + t * nfv + k))
    for a in range(nfv - 1):
        for b in range(a + 1, nfv):
            var key = sort_key(fe_facet_key(2, nvert, verts[a], verts[b], 0, 0))
            var place = fe_find(i, u, sp(i, s, FQ_EKEY), sp(i, s, FQ_EORDER), sp(i, s, FQ_ECOUNT), key)
            if place < 0:
                i.raise_to(sp(i, s, FQ_BAD) + FB_LOOKUP, Int32(1))
            else:
                edges[fr_pair(a, b)] = Int(i.load(sp(i, s, FQ_EPREFIX) + place + 1)) - 1
    return fr_split(i, u, nfv, verts, edges, nvert, q.a1, q.a2, to)


@always_inline
def fr_ends(i: StepInt32s, s: Int, t: Int) -> SIMD[DType.int32, 2]:
    """The two vertices, the lesser first, of the edge at sorted place t."""
    var ne = sp(i, s, FQ_NE)
    var which = Int(i.load(sp(i, s, FQ_EORDER) + t))
    var c = FemCell(i, s, which // ne)
    var local = sp(i, s, FQ_EDGES) + 2 * (which % ne)
    var v0 = fe_vertex(i, c, Int(i.load(local)))
    var v1 = fe_vertex(i, c, Int(i.load(local + 1)))
    return SIMD[DType.int32, 2](Int32(min(v0, v1)), Int32(max(v0, v1)))


struct RefineBody:
    @staticmethod
    @always_inline
    def step[STEP: Int, WIDE: Bool](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
        """Item t of a step from FR_FIRST on. WIDE: the call's numbers are float64 (fem/words.mojo A FLOAT64 CALL)."""
        var s = q.a0
        comptime if STEP == FR_MARK:
            if i.load(q.a1 + t) != Int32(0):
                var ne = sp(i, s, FQ_NE)
                for k in range(ne):
                    i.raise_to(q.a2 + Int(i.load(sp(i, s, FQ_ERANK) + t * ne + k)), Int32(1))
        elif STEP == FR_LENGTH or STEP == FR_CUT or STEP == FR_MIDDLE:
            var prefix = sp(i, s, FQ_EPREFIX)
            if i.load(prefix + t + 1) == i.load(prefix + t):
                return  # (not the first of its edge)
            var edge = Int(i.load(prefix + t))
            var ends = fr_ends(i, s, t)
            var d = sp(i, s, FQ_D)
            var points = sp(i, s, FQ_POINTS)
            comptime if STEP == FR_LENGTH:
                var total = D64_ZERO
                for k in range(d):
                    var apart = dsub(numw[WIDE](i, points + Int(ends[1]) * d + k), numw[WIDE](i, points + Int(ends[0]) * d + k))
                    total = dadd(total, dmul(apart, apart))
                u.store(q.a1 + edge, total)
            else:
                if not fr_is_cut(i, q.a1, edge):
                    return
                var number = Int(i.load(q.a1 + edge))
                comptime if STEP == FR_CUT:
                    i.store(q.a2 + 2 * number, ends[0])
                    i.store(q.a2 + 2 * number + 1, ends[1])
                else:
                    var to = q.a2 + (sp(i, s, FQ_VERTS_N) + number) * d
                    for k in range(d):
                        var both = dadd(numw[WIDE](i, points + Int(ends[0]) * d + k), numw[WIDE](i, points + Int(ends[1]) * d + k))
                        putw[WIDE](i, to + k, dmul(D64_HALF, both))
        elif STEP == FR_CLOSE:
            var ne = sp(i, s, FQ_NE)
            var ranks = sp(i, s, FQ_ERANK) + t * ne
            var any = False
            var best = Int(i.load(ranks))  # (a triangle's first edge is the one opposite its first vertex)
            for k in range(ne):
                var e = Int(i.load(ranks + k))
                any = any or i.load(q.a1 + e) != Int32(0)
                if q.a2 >= 0 and fr_before(u, q.a2, e, best):
                    best = e
            if any and i.load(q.a1 + best) == Int32(0):
                i.raise_to(q.a1 + best, Int32(1))
                if q.a3 >= 0:
                    i.raise_to(q.a3, Int32(1))
        elif STEP == FR_COUNT:
            i.store(q.a3 + t, Int32(fr_cell(i, u, t, q, -1)))
        elif STEP == FR_SPLIT:
            var first = Int(i.load(q.a3 + t))
            var many = fr_cell(i, u, t, q, q.a4 + first * (sp(i, s, FQ_D) + 1))
            for k in range(many):
                i.store(q.a5 + first + k, Int32(t))
        elif STEP == FR_FACET_COUNT:
            i.store(q.a3 + t, Int32(fr_facet(i, u, t, q, -1)))
        elif STEP == FR_FACET_SPLIT:
            var first = Int(i.load(q.a3 + t))
            var many = fr_facet(i, u, t, q, q.a4 + first * sp(i, s, FQ_NFV))
            for k in range(many):
                i.store(q.a5 + first + k, i.load(sp(i, s, FQ_TAGS) + t))
        elif STEP == FR_HOLDER:
            for k in range(q.a2):
                i.lower_to(q.a3 + Int(i.load(q.a1 + t * q.a2 + k)), Int32(t))
        elif STEP == FR_HELD:
            if Int(i.load(q.a1 + t)) == FR_NO_CELL:
                i.store(q.a1 + t, Int32(-1))
        else:
            comptime assert STEP == FR_BEND, "fem/refine_cells.mojo: a step"
            var c = FemCell(i, s, t)
            for a in range(c.nb):
                var node = Int(i.load(c.dofmap + t * c.nb + a))
                if Int(i.load(q.a3 + node)) != t:
                    continue
                var source = q.a2 + Int(i.load(q.a1 + t * c.nb + a)) * c.d
                for k in range(c.d):
                    i.store(q.a4 + node * c.d + k, i.load(source + k))
