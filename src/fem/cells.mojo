# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ITEM OF EVERY FINITE ELEMENT STEP (lane w1234, 2026-12-31): `FemBody.item[STEP]`, run by core/step_run.mojo's kernel a
thread an item on a GPU and over the host's cores on the CPU column (fem/run.mojo issues the steps), over the int32 words and
the 64-bit words of one call. The steps' numbers and what each reads of its launch are in fem/words.mojo; the forms of a cell in
fem/forms.mojo. The body is written once, so every column makes the same words.

WHAT AN ITEM IS: a vertex, a cell, an edge or a facet of a cell, a sorted place, an entry. An item writes words no other item
of its step writes, or takes an atomic maximum or adds to an atomic count of whole numbers, whose result does not depend on the
order. Where several cells hold one edge or face, the one the stable sort puts first writes its node (FE_NODE_EDGE,
FE_NODE_FACE), so a node's coordinates are one cell's sum in that cell's order.

THE MESH'S ENTITIES get their numbers from sorted keys (formats/sparse_make_body.mojo `sort_key`; the sort and the scan are
formats/sparse_make_run.mojo's): an edge by (lesser vertex, greater), a hexahedron's face and a facet by `fe_facet_key`. A
triangle of a tetrahedral mesh has three vertices and no key of 62 bits: it is sorted twice, by its two least vertices and
then by (the rank of those, the third).

No launch, no allocation, no state."""
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dadd, ddiv, dfrom_int, dgt, dlt, dmul, dsub
from core.step_run import StepBody, StepInts
from core.step_words import StepInt32s, StepUInt64s
from formats.sparse_make_body import MakeBody, sort_key
from fem.forms import (
    FemCell, fe_facet_key, fe_facets, fe_facets_pull, fe_find, fe_open_matrix, fe_tagged, fe_third, fe_unknown, fe_vertex,
    fe_volume, fe_volume_pull,
)
from fem.error_cells import ErrorBody
from fem.evaluate_cells import FV_FIRST, EvaluateBody
from fem.form_cells import FormBody
from fem.form_words import FM_FIRST, FX_FIRST
from fem.reference import FE_NODE_WORDS, fe_basis
from fem.refine_cells import FR_FIRST, RefineBody
from fem.words import (
    FB_DIAGONAL, FB_FACET_NONE, FB_FACET_TWICE, FB_INDEX, FB_LOOKUP, FB_MATRIX, FB_NUMBER, FB_REPEATED, FB_UNUSED, FB_VOLUME,
    FE_ADVECTION, FE_ADVECTION_PULL, FE_ALL_USED, FE_CSR_ORDER, FE_CSR_RANGE, FE_MARK_USED,
    FE_BC_MARK, FE_BC_MATRIX, FE_BC_VECTOR, FE_CELL_FACET_KEY, FE_CHECK_INDEX, FE_CHECK_NUMBERS, FE_CHILD, FE_CHILD_FACET,
    FE_DOFMAP, FE_EDGE_KEY, FE_ELASTICITY, FE_ELASTICITY_PULL, FE_EMIT_NODE, FE_FACE_KEY, FE_FIRST, FE_FOLD, FE_GATHER_MAP,
    FE_GIVEN_FACET_KEY, FE_GRID_CELLS, FE_GRID_POINTS, FE_HITS, FE_MARK_DOFS, FE_MASS, FE_MASS_PULL, FE_MOST, FE_NARROW,
    FE_NEUMANN, FE_NEUMANN_PULL, FE_NODE_EDGE, FE_NODE_FACE, FE_NODE_INNER, FE_NODE_VERTEX, FE_OPEN_MATRIX, FE_ORIENT,
    FE_ONES, FE_PLACES, FE_PROGRAM_PLACE, FE_WIDE, FE_WIDE_SUM,
    FE_QPOINTS, FE_RANK, FE_ROBIN, FE_ROBIN_PULL, FE_RUN, FE_SINGLE, FE_SOURCE, FE_SOURCE_PULL, FE_SPREAD, FE_STIFFNESS,
    FE_STIFFNESS_PULL, FE_TABULATE, FE_TAKE_DOFS, FE_TAKE_FACET, FE_ZERO_INTS, FE_ZERO_WORDS, FQ_BAD, FQ_BOX, FQ_BS,
    FQ_CELLS, FQ_CHILD, FQ_D, FQ_ECOUNT, FQ_EDGES, FQ_EKEY, FQ_EORDER, FQ_EPREFIX, FQ_ERANK, FQ_EUNIQUE, FQ_FACES,
    FQ_FACETS, FQ_FCHILD, FQ_FCOUNT, FQ_FDOFS, FQ_FKEY, FQ_FORDER, FQ_FPREFIX, FQ_FRANK, FQ_FUNIQUE, FQ_FVERTS, FQ_INNER,
    FQ_NB, FQ_NCHILD, FQ_NE, FQ_NF, FQ_NFC, FQ_NFCHILD, FQ_NFD, FQ_NFV, FQ_NODETAB, FQ_NV, FQ_NX, FQ_NY, FQ_NZ, FQ_PER, FQ_PER_EDGE, FQ_PGRAD, FQ_POINTS,
    FQ_SHAPE, FQ_TAG, FQ_TAG_ANY, FQ_TAGS, FQ_THITS, FQ_TKEY, FQ_TORDER, FQ_VERTS_N, FQ_XBAR, FQ_XQ, copyw, numw, putw, sp,
)

#: the key of a facet that does not carry the tag asked for: after every key of a mesh
comptime FE_NO_KEY = (1 << 62) - 1


@always_inline
def _edge_word[WIDE: Bool](i: StepInt32s, points: Int, d: Int, first: Int, other: Int, a: Int, k: Int) -> D64:
    """Entry (a, k) of the matrix of a simplex's edges from its first vertex, padded by the identity."""
    if a < d and k < d:
        return dsub(numw[WIDE](i, points + other * d + a), numw[WIDE](i, points + first * d + a))
    return D64_ONE if a == k else D64_ZERO


@always_inline
def _grid_tag(v: Int, nx: Int, ny: Int, nz: Int, side: Int) -> Bool:
    """Whether grid vertex v lies on side 1 .. 6 of the box: x low, x high, y low, y high, z low, z high."""
    var ix = v % (nx + 1)
    var iy = (v // (nx + 1)) % (ny + 1)
    var iz = v // ((nx + 1) * (ny + 1))
    if side == 1:
        return ix == 0
    if side == 2:
        return ix == nx
    if side == 3:
        return iy == 0
    if side == 4:
        return iy == ny
    if side == 5:
        return iz == 0
    return iz == nz


@always_inline
def _shortest_diagonal[WIDE: Bool](i: StepInt32s, c: FemCell) -> Int:
    """Which diagonal of the octahedron inside a halved tetrahedron is the shortest, the first of equal ones: 0 between the
    middles of the edges (0, 2) and (1, 3), 1 of (0, 1) and (2, 3), 2 of (0, 3) and (1, 2). Cut along a longer
    one the inner four are flatter: of a cube's six tetrahedra three have (0, 2)-(1, 3) as the longest, sqrt 3 times the
    shortest. The lengths are float64 words, so every column chooses alike."""
    var best = 0
    var least = D64_ZERO
    for which in range(3):
        var near = 2 if which == 0 else (1 if which == 1 else 3)  # with vertex 0
        var one = 2 if which == 1 else 1  # the two others
        var two = 2 if which == 2 else 3
        var length = D64_ZERO
        for k in range(3):  # twice the diagonal along axis k
            var mine = dadd(numw[WIDE](i, c.points + 3 * fe_vertex(i, c, 0) + k), numw[WIDE](i, c.points + 3 * fe_vertex(i, c, near) + k))
            var other = dadd(numw[WIDE](i, c.points + 3 * fe_vertex(i, c, one) + k), numw[WIDE](i, c.points + 3 * fe_vertex(i, c, two) + k))
            var apart = dsub(mine, other)
            length = dadd(length, dmul(apart, apart))
        if which == 0 or dlt(length, least):
            best = which
            least = length
    return best


struct FemBody(StepBody):
    @staticmethod
    @always_inline
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        """Item t of a step (module note): one of the sparse constructors' below FE_FIRST, else this family's: a form given as a program's
        from FM_FIRST on (fem/form_cells.mojo), an error estimate's from FX_FIRST, a local refinement's from FR_FIRST, a function's at places from
        FV_FIRST; the mesh's and the named forms' before. From FE_WIDE on the same over float64 numbers: a refinement's, the mesh's, the named forms'."""
        comptime if STEP < FE_FIRST:
            MakeBody.item[STEP](t, q, i, u)
        elif STEP >= FE_WIDE + FR_FIRST:
            RefineBody.step[STEP - FE_WIDE, True](t, q, StepInt32s(i), StepUInt64s(u))
        elif STEP >= FE_WIDE:
            Self.step[STEP - FE_WIDE, True](t, q, StepInt32s(i), StepUInt64s(u))
        elif STEP >= FE_FIRST + FV_FIRST:
            EvaluateBody.step[STEP - FE_FIRST](t, q, StepInt32s(i), StepUInt64s(u))
        elif STEP >= FE_FIRST + FR_FIRST:
            RefineBody.step[STEP - FE_FIRST, False](t, q, StepInt32s(i), StepUInt64s(u))
        elif STEP >= FE_FIRST + FX_FIRST:
            ErrorBody.step[STEP - FE_FIRST](t, q, StepInt32s(i), StepUInt64s(u))
        elif STEP >= FE_FIRST + FM_FIRST:
            FormBody.step[STEP - FE_FIRST](t, q, StepInt32s(i), StepUInt64s(u))
        else:
            Self.step[STEP - FE_FIRST, False](t, q, StepInt32s(i), StepUInt64s(u))

    @staticmethod
    @always_inline
    def step[STEP: Int, WIDE: Bool](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
        """WIDE: the call's numbers are float64 (fem/words.mojo A FLOAT64 CALL)."""
        var s = q.a0
        comptime if STEP == FE_CHECK_INDEX:
            for k in range(q.a2):
                var v = Int(i.load(q.a1 + t * q.a2 + k))
                if v < 0 or v >= q.a3:
                    i.raise_to(sp(i, s, FQ_BAD) + FB_INDEX, Int32(1))
                    i.store(q.a1 + t * q.a2 + k, Int32(0))  # (the arena's own copy: the steps queued after this one read it)
        elif STEP == FE_CHECK_NUMBERS:
            comptime if WIDE:
                if (Int(i.load(2 * (q.a1 + t) + 1)) & 0x7FF00000) == 0x7FF00000:
                    i.raise_to(sp(i, s, FQ_BAD) + FB_NUMBER, Int32(1))
            else:
                if (Int(i.load(q.a1 + t)) & 0x7F800000) == 0x7F800000:
                    i.raise_to(sp(i, s, FQ_BAD) + FB_NUMBER, Int32(1))
        elif STEP == FE_ORIENT:
            var d = sp(i, s, FQ_D)
            var nv = sp(i, s, FQ_NV)
            var points = sp(i, s, FQ_POINTS)
            var at = q.a1 + t * nv
            var simplex = nv == d + 1
            # the cell's three edges at a corner: a simplex' from its first vertex, one corner for all; at corner v of a tensor
            # cell the edge of axis k goes from the vertex without bit k to the one with it
            for corner in range(1 if simplex else nv):
                var from0 = Int(i.load(at + (0 if simplex else corner & ~1)))
                var from1 = Int(i.load(at + (0 if simplex else corner & ~2)))
                var from2 = Int(i.load(at + (0 if simplex else corner & ~4)))
                var to0 = Int(i.load(at + (1 if simplex else corner | 1)))
                var to1 = Int(i.load(at + (2 if simplex else corner | 2))) if d > 1 else 0
                var to2 = Int(i.load(at + (3 if simplex else corner | 4))) if d > 2 else 0
                var m00 = _edge_word[WIDE](i, points, d, from0, to0, 0, 0)
                var m10 = _edge_word[WIDE](i, points, d, from0, to0, 1, 0)
                var m20 = _edge_word[WIDE](i, points, d, from0, to0, 2, 0)
                var m01 = _edge_word[WIDE](i, points, d, from1, to1, 0, 1)
                var m11 = _edge_word[WIDE](i, points, d, from1, to1, 1, 1)
                var m21 = _edge_word[WIDE](i, points, d, from1, to1, 2, 1)
                var m02 = _edge_word[WIDE](i, points, d, from2, to2, 0, 2)
                var m12 = _edge_word[WIDE](i, points, d, from2, to2, 1, 2)
                var m22 = _edge_word[WIDE](i, points, d, from2, to2, 2, 2)
                var det = dmul(m00, dsub(dmul(m11, m22), dmul(m12, m21)))
                det = dsub(det, dmul(m01, dsub(dmul(m10, m22), dmul(m12, m20))))
                det = dadd(det, dmul(m02, dsub(dmul(m10, m21), dmul(m11, m20))))
                if simplex and dlt(det, D64_ZERO):
                    var last = i.load(at + nv - 1)
                    i.store(at + nv - 1, i.load(at + nv - 2))
                    i.store(at + nv - 2, last)
                elif not dgt(det, D64_ZERO):
                    i.raise_to(sp(i, s, FQ_BAD) + FB_VOLUME, Int32(1))
        elif STEP == FE_GRID_POINTS:
            var d = sp(i, s, FQ_D)
            var nx = sp(i, s, FQ_NX)
            var ny = sp(i, s, FQ_NY)
            var nz = sp(i, s, FQ_NZ)
            var box = sp(i, s, FQ_BOX)
            for k in range(d):
                var index = t % (nx + 1)
                var count = nx
                if k == 1:
                    index = (t // (nx + 1)) % (ny + 1)
                    count = ny
                elif k == 2:
                    index = t // ((nx + 1) * (ny + 1))
                    count = nz
                var low = u.load(box + k)
                var high = u.load(box + 3 + k)
                var x = high
                if index < count:
                    x = dadd(low, ddiv(dmul(dsub(high, low), dfrom_int(index)), dfrom_int(count)))
                putw[WIDE](i, sp(i, s, FQ_POINTS) + t * d + k, x)
        elif STEP == FE_GRID_CELLS:
            var nv = sp(i, s, FQ_NV)
            var nx = sp(i, s, FQ_NX)
            var ny = sp(i, s, FQ_NY)
            var per = sp(i, s, FQ_PER)
            var box = t // per
            var bx = box % nx
            var by = (box // nx) % max(ny, 1)
            var bz = box // (nx * max(ny, 1))
            var shape = sp(i, s, FQ_SHAPE) + (t - box * per) * nv
            for k in range(nv):
                var corner = Int(i.load(shape + k))
                var v = bx + (corner & 1) + (nx + 1) * (by + ((corner >> 1) & 1) + (ny + 1) * (bz + ((corner >> 2) & 1)))
                i.store(sp(i, s, FQ_CELLS) + t * nv + k, Int32(v))
        elif STEP == FE_EDGE_KEY:
            var ne = sp(i, s, FQ_NE)
            var c = FemCell(i, s, t // ne)
            var local = sp(i, s, FQ_EDGES) + 2 * (t % ne)
            var v0 = fe_vertex(i, c, Int(i.load(local)))
            var v1 = fe_vertex(i, c, Int(i.load(local + 1)))
            u.store(sp(i, s, FQ_EKEY) + t, sort_key(fe_facet_key(2, sp(i, s, FQ_VERTS_N), v0, v1, 0, 0)))
        elif STEP == FE_FACE_KEY:
            var nfc = sp(i, s, FQ_NFC)
            var c = FemCell(i, s, t // nfc)
            var local = sp(i, s, FQ_FACES) + 4 * (t % nfc)
            var key = fe_facet_key(4, sp(i, s, FQ_VERTS_N), fe_vertex(i, c, Int(i.load(local))),
                                   fe_vertex(i, c, Int(i.load(local + 1))), fe_vertex(i, c, Int(i.load(local + 2))),
                                   fe_vertex(i, c, Int(i.load(local + 3))))
            u.store(sp(i, s, FQ_FKEY) + t, sort_key(key))
        elif STEP == FE_RANK:
            i.store(q.a3 + Int(i.load(q.a1 + t)), i.load(q.a2 + t + 1) - Int32(1))
        elif STEP == FE_DOFMAP:
            var c = FemCell(i, s, t)
            var to = c.dofmap + t * c.nb
            var nvert = sp(i, s, FQ_VERTS_N)
            var ne = sp(i, s, FQ_NE)
            var nfc = sp(i, s, FQ_NFC)
            var per = sp(i, s, FQ_PER_EDGE)
            var faces = nvert + per * sp(i, s, FQ_EUNIQUE)
            for v in range(c.nv):
                i.store(to + v, Int32(fe_vertex(i, c, v)))
            for k in range(ne):
                var local = sp(i, s, FQ_EDGES) + 2 * k
                var first = nvert + per * Int(i.load(sp(i, s, FQ_ERANK) + t * ne + k))
                # an edge's nodes are numbered from its lesser vertex on, whichever end the cell names first
                var rising = fe_vertex(i, c, Int(i.load(local))) < fe_vertex(i, c, Int(i.load(local + 1)))
                for j in range(per):
                    i.store(to + c.nv + per * k + j, Int32(first + (j if rising else per - 1 - j)))
            for k in range(nfc):
                i.store(to + c.nv + per * ne + k, Int32(faces + Int(i.load(sp(i, s, FQ_FRANK) + t * nfc + k))))
            if sp(i, s, FQ_INNER) != 0:
                i.store(to + c.nv + per * ne + nfc, Int32(faces + sp(i, s, FQ_FUNIQUE) + t))
        elif STEP == FE_NODE_VERTEX:
            var d = sp(i, s, FQ_D)
            for k in range(d):
                copyw[WIDE](i, sp(i, s, FQ_POINTS) + t * d + k, q.a1 + t * d + k)
        elif STEP == FE_NODE_EDGE:
            var prefix = sp(i, s, FQ_EPREFIX)
            if i.load(prefix + t + 1) != i.load(prefix + t):
                var ne = sp(i, s, FQ_NE)
                var which = Int(i.load(sp(i, s, FQ_EORDER) + t))
                var c = FemCell(i, s, which // ne)
                var local = sp(i, s, FQ_EDGES) + 2 * (which % ne)
                var v0 = fe_vertex(i, c, Int(i.load(local)))
                var v1 = fe_vertex(i, c, Int(i.load(local + 1)))
                var per = sp(i, s, FQ_PER_EDGE)
                var node = sp(i, s, FQ_VERTS_N) + per * Int(i.load(prefix + t))
                for k in range(c.d):
                    var both = dadd(numw[WIDE](i, c.points + min(v0, v1) * c.d + k), numw[WIDE](i, c.points + max(v0, v1) * c.d + k))
                    putw[WIDE](i, q.a1 + node * c.d + k, dmul(D64_HALF, both))
                    if per == 2:  # the thirds, the one near the lesser vertex first: the end near it counts twice
                        putw[WIDE](i, q.a1 + node * c.d + k, ddiv(dadd(both, numw[WIDE](i, c.points + min(v0, v1) * c.d + k)), dfrom_int(3)))
                        putw[WIDE](i, q.a1 + (node + 1) * c.d + k, ddiv(dadd(both, numw[WIDE](i, c.points + max(v0, v1) * c.d + k)), dfrom_int(3)))
        elif STEP == FE_NODE_FACE:
            var prefix = sp(i, s, FQ_FPREFIX)
            if i.load(prefix + t + 1) != i.load(prefix + t):
                var nfc = sp(i, s, FQ_NFC)
                var which = Int(i.load(sp(i, s, FQ_FORDER) + t))
                var c = FemCell(i, s, which // nfc)
                var local = sp(i, s, FQ_FACES) + 4 * (which % nfc)
                var node = sp(i, s, FQ_VERTS_N) + sp(i, s, FQ_PER_EDGE) * sp(i, s, FQ_EUNIQUE) + Int(i.load(prefix + t))
                var corners = 3 if i.load(local + 3) < Int32(0) else 4  # (a tetrahedron's face: a triangle)
                for k in range(c.d):
                    var total = D64_ZERO
                    for j in range(corners):
                        total = dadd(total, numw[WIDE](i, c.points + fe_vertex(i, c, Int(i.load(local + j))) * c.d + k))
                    putw[WIDE](i, q.a1 + node * c.d + k, ddiv(total, dfrom_int(corners)))
        elif STEP == FE_NODE_INNER:
            var c = FemCell(i, s, t)
            var node = sp(i, s, FQ_VERTS_N) + sp(i, s, FQ_PER_EDGE) * sp(i, s, FQ_EUNIQUE) + sp(i, s, FQ_FUNIQUE) + t
            for k in range(c.d):
                var total = D64_ZERO
                for v in range(c.nv):
                    total = dadd(total, numw[WIDE](i, c.points + fe_vertex(i, c, v) * c.d + k))
                putw[WIDE](i, q.a1 + node * c.d + k, ddiv(total, dfrom_int(c.nv)))
        elif STEP == FE_CELL_FACET_KEY or STEP == FE_GIVEN_FACET_KEY:
            var nfv = sp(i, s, FQ_NFV)
            var nvert = sp(i, s, FQ_VERTS_N)
            var v0 = 0
            var v1 = 0
            var v2 = 0
            var v3 = 0
            var counts = True
            comptime if STEP == FE_CELL_FACET_KEY:
                var nf = sp(i, s, FQ_NF)
                var c = FemCell(i, s, t // nf)
                var local = sp(i, s, FQ_FVERTS) + (t % nf) * nfv
                v0 = fe_vertex(i, c, Int(i.load(local)))
                if nfv > 1:
                    v1 = fe_vertex(i, c, Int(i.load(local + 1)))
                if nfv > 2:
                    v2 = fe_vertex(i, c, Int(i.load(local + 2)))
                if nfv > 3:
                    v3 = fe_vertex(i, c, Int(i.load(local + 3)))
            else:
                var given = sp(i, s, FQ_FACETS) + t * nfv
                v0 = Int(i.load(given))
                if nfv > 1:
                    v1 = Int(i.load(given + 1))
                if nfv > 2:
                    v2 = Int(i.load(given + 2))
                if nfv > 3:
                    v3 = Int(i.load(given + 3))
                counts = sp(i, s, FQ_TAG_ANY) != 0 or Int(i.load(sp(i, s, FQ_TAGS) + t)) == sp(i, s, FQ_TAG)
            var key = fe_facet_key(nfv, nvert, v0, v1, v2, v3)
            if q.a2 != 0:
                key = Int(i.load(q.a3 + t)) * nvert + fe_third(v0, v1, v2)
            u.store(q.a1 + t, sort_key(key if counts else FE_NO_KEY))
        elif STEP == FE_SINGLE:
            var head = i.load(q.a1 + t + 1) != i.load(q.a1 + t)
            var alone = t == q.a3 - 1
            if not alone:
                alone = i.load(q.a1 + t + 2) != i.load(q.a1 + t + 1)
            i.store(q.a2 + t, Int32(1) if head and alone else Int32(0))
        elif STEP == FE_TAKE_FACET:
            if i.load(q.a2 + t + 1) != i.load(q.a2 + t):
                var to = Int(i.load(q.a2 + t))
                var nf = sp(i, s, FQ_NF)
                var nfv = sp(i, s, FQ_NFV)
                var which = Int(i.load(q.a1 + t))
                var c = FemCell(i, s, which // nf)
                var local = sp(i, s, FQ_FVERTS) + (which % nf) * nfv
                var tag = 1
                var nx = sp(i, s, FQ_NX)
                var ny = sp(i, s, FQ_NY)
                var nz = sp(i, s, FQ_NZ)
                for k in range(nfv):
                    i.store(q.a3 + to * nfv + k, Int32(fe_vertex(i, c, Int(i.load(local + k)))))
                if q.a5 != 0:
                    for side in range(1, 2 * c.d + 1):
                        var on = True
                        for k in range(nfv):
                            on = on and _grid_tag(fe_vertex(i, c, Int(i.load(local + k))), nx, ny, nz, side)
                        if on:
                            tag = side
                i.store(q.a4 + to, Int32(tag))
        elif STEP == FE_CHILD:
            var nv = sp(i, s, FQ_NV)
            var nb = sp(i, s, FQ_NB)
            var many = sp(i, s, FQ_NCHILD)
            var parent = t // many
            var child = t - parent * many
            if many == 8 and nv == 4 and child >= 4:  # (a tetrahedron's inner four, by the diagonal they stand around)
                child += 4 * _shortest_diagonal[WIDE](i, FemCell(i, s, parent))
            var table = sp(i, s, FQ_CHILD) + child * nv
            for k in range(nv):
                i.store(q.a2 + t * nv + k, i.load(q.a1 + parent * nb + Int(i.load(table + k))))
        elif STEP == FE_CHILD_FACET:
            var nfv = sp(i, s, FQ_NFV)
            var nvert = sp(i, s, FQ_VERTS_N)
            var many = sp(i, s, FQ_NFCHILD)
            var parent = t // many
            var given = sp(i, s, FQ_FACETS) + parent * nfv
            var table = sp(i, s, FQ_FCHILD) + (t - parent * many) * nfv * 2
            for k in range(nfv):
                var x = Int(i.load(table + 2 * k))
                var y = Int(i.load(table + 2 * k + 1))
                var px = Int(i.load(given + x))
                var py = Int(i.load(given + y))
                var v = px
                if x != y:
                    var place = -1
                    if nfv == 4 and x == 0 and y == 3:
                        var key = fe_facet_key(4, nvert, Int(i.load(given)), Int(i.load(given + 1)), Int(i.load(given + 2)),
                                               Int(i.load(given + 3)))
                        place = fe_find(i, u, sp(i, s, FQ_FKEY), sp(i, s, FQ_FORDER), sp(i, s, FQ_FCOUNT), sort_key(key))
                        if place >= 0:
                            v = nvert + sp(i, s, FQ_EUNIQUE) + Int(i.load(sp(i, s, FQ_FPREFIX) + place + 1)) - 1
                    else:
                        var key = fe_facet_key(2, nvert, px, py, 0, 0)
                        place = fe_find(i, u, sp(i, s, FQ_EKEY), sp(i, s, FQ_EORDER), sp(i, s, FQ_ECOUNT), sort_key(key))
                        if place >= 0:
                            v = nvert + Int(i.load(sp(i, s, FQ_EPREFIX) + place + 1)) - 1
                    if place < 0:
                        i.raise_to(sp(i, s, FQ_BAD) + FB_LOOKUP, Int32(1))
                i.store(q.a1 + t * nfv + k, Int32(v))
            i.store(q.a2 + t, i.load(sp(i, s, FQ_TAGS) + parent))
        elif STEP == FE_MARK_DOFS:
            var c = FemCell(i, s, t)
            var nfd = sp(i, s, FQ_NFD)
            for lf in range(sp(i, s, FQ_NF)):
                var place = fe_tagged(i, u, s, c, lf)
                if place < 0:
                    continue
                _ = i.add_to(sp(i, s, FQ_THITS) + place, Int32(1))
                for k in range(nfd):
                    var local = Int(i.load(sp(i, s, FQ_FDOFS) + lf * nfd + k))
                    i.raise_to(q.a1 + Int(i.load(c.dofmap + t * c.nb + local)), Int32(1))
        elif STEP == FE_TAKE_DOFS:
            if i.load(q.a1 + t + 1) != i.load(q.a1 + t):
                var to = Int(i.load(q.a1 + t))
                if q.a4 < 0:
                    for k in range(q.a3):
                        i.store(q.a2 + to * q.a3 + k, Int32(t * q.a3 + k))
                else:
                    i.store(q.a2 + to, Int32(t * q.a3 + q.a4))
        elif STEP == FE_HITS:
            if u.load(sp(i, s, FQ_TKEY) + Int(i.load(sp(i, s, FQ_TORDER) + t))) != sort_key(FE_NO_KEY):
                var hits = Int(i.load(sp(i, s, FQ_THITS) + t))
                if hits == 0:
                    i.raise_to(sp(i, s, FQ_BAD) + FB_FACET_NONE, Int32(1))
                elif hits > 1:
                    i.raise_to(sp(i, s, FQ_BAD) + FB_FACET_TWICE, Int32(1))
        elif STEP == FE_QPOINTS:
            var c = FemCell(i, s, t)
            for r in range(q.a2):
                var row = q.a1 + r * c.rw
                for k in range(c.d):
                    var x = D64_ZERO
                    for v in range(c.nv):
                        x = dadd(x, dmul(u.load(row + 1 + v), numw[WIDE](i, c.points + fe_vertex(i, c, v) * c.d + k)))
                    putw[WIDE](i, sp(i, s, FQ_XQ) + (t * q.a2 + r) * c.d + k, x)
        elif STEP == FE_MASS or STEP == FE_STIFFNESS or STEP == FE_ADVECTION or STEP == FE_ELASTICITY or STEP == FE_SOURCE:
            fe_volume[STEP, WIDE](i, u, s, t)
        elif STEP == FE_ROBIN or STEP == FE_NEUMANN:
            fe_facets[STEP, WIDE](i, u, s, t)
        elif STEP == FE_MASS_PULL:
            fe_volume_pull[FE_MASS, WIDE](i, u, s, t)
        elif STEP == FE_STIFFNESS_PULL:
            fe_volume_pull[FE_STIFFNESS, WIDE](i, u, s, t)
        elif STEP == FE_ADVECTION_PULL:
            fe_volume_pull[FE_ADVECTION, WIDE](i, u, s, t)
        elif STEP == FE_ELASTICITY_PULL:
            fe_volume_pull[FE_ELASTICITY, WIDE](i, u, s, t)
        elif STEP == FE_SOURCE_PULL:
            fe_volume_pull[FE_SOURCE, WIDE](i, u, s, t)
        elif STEP == FE_ROBIN_PULL:
            fe_facets_pull[FE_ROBIN, WIDE](i, u, s, t)
        elif STEP == FE_NEUMANN_PULL:
            fe_facets_pull[FE_NEUMANN, WIDE](i, u, s, t)
        elif STEP == FE_PROGRAM_PLACE:
            var c = FemCell(i, s, t)
            var xbar = sp(i, s, FQ_XBAR) + t * c.nv * c.d
            for r in range(q.a2):
                var row = q.a1 + r * c.rw
                for v in range(c.nv):
                    for k in range(c.d):
                        var more = dmul(u.load(row + 1 + v), numw[WIDE](i, sp(i, s, FQ_PGRAD) + (t * q.a2 + r) * c.d + k))
                        u.store(xbar + v * c.d + k, dadd(u.load(xbar + v * c.d + k), more))
        elif STEP == FE_EMIT_NODE:
            var nv = sp(i, s, FQ_NV)
            var wide = nv * q.a1
            var cell = t // wide
            var within = t - cell * wide
            var vertex = Int(i.load(sp(i, s, FQ_CELLS) + cell * nv + within // q.a1))
            i.store(q.a2 + t, Int32(vertex * q.a1 + within % q.a1))
            i.store(q.a3 + t, Int32(0))
        elif STEP == FE_FOLD:
            var total = D64_ZERO
            for k in range(t * FE_RUN, min((t + 1) * FE_RUN, q.a2)):
                total = dadd(total, u.load(q.a1 + k * q.a4 + q.a5))
            u.store(q.a3 + t, total)
        elif STEP == FE_NARROW:
            putw[WIDE](i, q.a2 + t, u.load(q.a1 + t))
        elif STEP == FE_ZERO_INTS:
            i.store(q.a1 + t, Int32(0))
        elif STEP == FE_ZERO_WORDS:
            u.store(q.a1 + t, D64_ZERO)
        elif STEP == FE_SPREAD:
            u.store(q.a3 + Int(i.load(q.a1 + t)), u.load(q.a2 + t))
        elif STEP == FE_BC_MARK:
            var unknown = Int(i.load(q.a1 + t))
            if unknown < 0 or unknown >= q.a6:
                i.raise_to(sp(i, s, FQ_BAD) + FB_INDEX, Int32(1))
            else:
                if i.add_to(q.a4 + unknown, Int32(1)) != Int32(0):  # (of two items that name it one sees the other's 1)
                    i.raise_to(sp(i, s, FQ_BAD) + FB_REPEATED, Int32(1))
                if q.a3 != 0:
                    copyw[WIDE](i, q.a2 + (t if q.a3 == 2 else 0), q.a5 + unknown)
                else:  # (the table may be a start that the caller gave: fem/solve.mojo)
                    putw[WIDE](i, q.a5 + unknown, D64_ZERO)
        elif STEP == FE_BC_VECTOR:
            if i.load(q.a5 + t) != Int32(0):
                copyw[WIDE](i, q.a6 + t, q.a7 + t)
            else:
                var total = numw[WIDE](i, q.a4 + t)
                for e in range(Int(i.load(q.a1 + t)), Int(i.load(q.a1 + t + 1))):  # the row's entries, in their order
                    var column = Int(i.load(q.a2 + e))
                    if i.load(q.a5 + column) != Int32(0):
                        total = dsub(total, dmul(numw[WIDE](i, q.a3 + e), numw[WIDE](i, q.a6 + column)))
                putw[WIDE](i, q.a7 + t, total)
        elif STEP == FE_BC_MATRIX:
            var held = i.load(q.a5 + t) != Int32(0)
            var found = False
            for e in range(Int(i.load(q.a1 + t)), Int(i.load(q.a1 + t + 1))):  # the row's entries
                var column = Int(i.load(q.a2 + e))
                if held:
                    # (a diagonal entry stored more than once is their sum: the first is the 1)
                    putw[WIDE](i, q.a7 + e, D64_ONE if column == t and not found else D64_ZERO)
                    found = found or column == t
                elif i.load(q.a5 + column) != Int32(0):
                    putw[WIDE](i, q.a7 + e, D64_ZERO)
                else:
                    copyw[WIDE](i, q.a3 + e, q.a7 + e)
            if held and not found:
                i.raise_to(sp(i, s, FQ_BAD) + FB_DIAGONAL, Int32(1))
        elif STEP == FE_MOST:
            i.raise_to(q.a2, i.load(q.a1 + t))
        elif STEP == FE_TABULATE:
            var d = sp(i, s, FQ_D)
            var nb = sp(i, s, FQ_NB)
            var x0 = numw[WIDE](i, q.a1 + t * d)
            var x1 = numw[WIDE](i, q.a1 + t * d + 1) if d > 1 else D64_ZERO
            var x2 = numw[WIDE](i, q.a1 + t * d + 2) if d > 2 else D64_ZERO
            for a in range(nb):
                var one = fe_basis(i, sp(i, s, FQ_NODETAB) + FE_NODE_WORDS * a, x0, x1, x2)
                putw[WIDE](i, q.a2 + t * nb + a, one[0])
                for k in range(d):
                    putw[WIDE](i, q.a3 + (t * nb + a) * d + k, one[1 + k])
        elif STEP == FE_OPEN_MATRIX:
            _ = fe_open_matrix(i, u, s, FemCell(i, s, t))
        elif STEP == FE_WIDE_SUM:
            for j in range(q.a3):
                var total = D64_ZERO
                for r in range(q.a2):
                    total = dadd(total, numw[WIDE](i, q.a1 + (t * q.a2 + r) * q.a3 + j))
                u.store(q.a4 + t * q.a3 + j, total)
        elif STEP == FE_MARK_USED:
            i.raise_to(q.a2 + Int(i.load(q.a1 + t)), Int32(1))
        elif STEP == FE_ALL_USED:
            if i.load(q.a1 + t) == Int32(0):
                i.raise_to(sp(i, s, FQ_BAD) + FB_UNUSED, Int32(1))
        elif STEP == FE_CSR_RANGE:
            var place = Int(i.load(q.a1 + t))
            if place < 0 or place >= q.a2:
                i.raise_to(sp(i, s, FQ_BAD) + FB_MATRIX, Int32(1))
                i.store(q.a1 + t, Int32(0))  # (the arena's own copy: the steps queued after this one read it)
        elif STEP == FE_CSR_ORDER:
            var starts = Int(i.load(q.a1 + t))
            var wrong = starts > Int(i.load(q.a1 + t + 1)) or (t == 0 and starts != 0)
            if t == q.a2 - 1:
                wrong = wrong or Int(i.load(q.a1 + q.a2)) != q.a3
            if wrong:
                i.raise_to(sp(i, s, FQ_BAD) + FB_MATRIX, Int32(1))
        elif STEP == FE_ONES:
            putw[WIDE](i, q.a1 + t, D64_ONE)
        elif STEP == FE_PLACES:
            i.store(q.a1 + t, Int32(t // q.a2 * q.a3 + t % q.a4 + q.a5))
        else:
            comptime assert STEP == FE_GATHER_MAP, "fem/cells.mojo: a step"
            var c = FemCell(i, s, t // (sp(i, s, FQ_NB) * sp(i, s, FQ_BS)))
            i.store(q.a1 + t, Int32(fe_unknown(i, c, t - c.e * c.n)))
