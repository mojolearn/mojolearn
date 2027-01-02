# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FINER MESHES (lanes w1234, 2026-12-31, and S12, 2027-01-01): fem.refine, every cell cut by halving its edges, or those marked and the neighbours that
must follow (fem/refine_cells.mojo states the rule).

WHERE IT RUNS: every step on this library's column; the host reads the counts that size the answers and the flags. Of a local refinement also one
number after every four rounds of the closure, whose rounds are as many as the longest chain of cells that a cut passes along.

CARE: once per call. No state."""
from core.device_lent import on_device_array
from core.fn_entry_kit import FnIntPtr
from fem.fem_entry import (
    MeshMore, _A_MARKED, _Q_DTYPE, _Q_EDGE, _arr, _checked, _given_facets, _mesh_answer, _narrow, _open, _refused,
)
from fem.reference import (
    FK_TETRAHEDRON, FK_TRIANGLE, fem_children, fem_element, fem_facet_children, fem_inner_children, fem_is_simplex, fem_kind_name,
)
from fem.refine_cells import (
    FR_CLOSE, FR_COUNT, FR_CUT, FR_FACET_COUNT, FR_FACET_SPLIT, FR_LENGTH, FR_MARK, FR_MIDDLE, FR_SPLIT,
)
from fem.run import FemPart, FemRunOf, fem_sized
from fem.words import (
    FE_CHECK_INDEX, FE_NODE_VERTEX, FE_ORIENT, FE_PLACES, FE_ZERO_INTS, FQ_CELLS, FQ_CELLS_N, FQ_CHILD, FQ_D, FQ_ECOUNT, FQ_EPREFIX, FQ_EUNIQUE,
    FQ_FACETS, FQ_FACETS_N, FQ_FCHILD, FQ_KIND, FQ_NCHILD, FQ_NE, FQ_NFCHILD, FQ_NV, FQ_POINTS, FQ_VERTS_N,
)
from formats.sparse_make_body import scan_room
from optimize.stepper_call import STEPPER_FLOAT64


def refine(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The points in float32, or in float64 where dtype asks for it (fem/fem_entry.mojo THE WORD W)."""
    if q[unsafe_offset=_Q_DTYPE] == STEPPER_FLOAT64:
        return _refine[DType.uint64](a, q)
    return _refine[DType.float32](a, q)


def _refine[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("refine")
    var marked = _arr(a, q, _A_MARKED)
    var marked_there = on_device_array(marked)
    var newest = q[unsafe_offset=_Q_EDGE] != 0
    if newest and not marked.given():
        raise _refused(who, "edge says where marked cells are halved; without marked every cell is cut at all its edges")
    var r = _open[W](a, q, who, 2, 1)
    var kind = r.get(FQ_KIND)
    var cells = r.get(FQ_CELLS_N)
    if marked.given():
        if not fem_is_simplex(kind):
            raise _refused(who, "marked cells are cut alone in a mesh of intervals, triangles or tetrahedra: a cut " + fem_kind_name(kind)
                           + " would leave a vertex hanging on its neighbour's edge")
        if newest and kind == FK_TETRAHEDRON:
            raise _refused(who, "edge='newest' is a rule of triangles; tetrahedra are halved at their longest edge")
        if marked.rank() != 1 or marked.count() != cells:
            raise _refused(who, "marked holds one number a cell, " + String(cells) + ", as fem.mark_cells answers it")
    var with_facets = _given_facets(r, a, q, who)
    if with_facets:
        r.step[FE_CHECK_INDEX](r.get(FQ_FACETS_N), 2 * r.get(FQ_FACETS_N) * r.nfv, r.get(FQ_FACETS), r.nfv, r.get(FQ_VERTS_N))
    r.number()
    if marked.given():
        var marks = r.take(marked.address, cells, marked_there)
        return _locally(r, marks, newest, with_facets, who)
    return _everywhere(r, with_facets, who)


def _everywhere[W: DType, //](mut r: FemRunOf[W], with_facets: Bool, who: String) raises -> Int:
    """Every cell cut: the nodes of the degree 2 element are the new mesh's vertices."""
    var kind = r.get(FQ_KIND)
    var cells = r.get(FQ_CELLS_N)
    var nodes = r.nodes()
    var points = r.node_points()
    var el = fem_element(kind, 2)
    var cut = fem_children(el)
    var per = len(cut) // r.get(FQ_NV)
    if kind == FK_TETRAHEDRON:
        cut.extend(Span(fem_inner_children()))
    var cut_at = r.put_ints(_narrow(cut))
    r.set(FQ_CHILD, cut_at)
    r.set(FQ_NCHILD, per)
    var made = r.children(per)
    var parents = r.m.take_ints(cells * per)
    r.step[FE_PLACES](cells * per, cells * per, parents, per, 1, 1)
    var facets = FemPart(0, 0)
    var tags = FemPart(0, 0)
    if with_facets:
        var halves = fem_facet_children(r.nfv)
        var each = len(halves) // (2 * r.nfv)
        var halves_at = r.put_ints(_narrow(halves))
        r.set(FQ_FCHILD, halves_at)
        r.set(FQ_NFCHILD, each)
        var found = r.facet_children(each)
        facets = found[0]
        tags = found[1]
    # every edge is cut: their offsets are their numbers
    var offsets = r.m.take_ints(r.get(FQ_EUNIQUE) + 1)
    r.step[FE_PLACES](r.get(FQ_EUNIQUE) + 1, r.get(FQ_EUNIQUE) + 1, offsets, 1, 1, 1)
    return _refined(r, points, nodes, made, parents, offsets, r.get(FQ_EUNIQUE), with_facets, facets, tags, who)


def _locally[W: DType, //](mut r: FemRunOf[W], marked: Int, newest: Bool, with_facets: Bool, who: String) raises -> Int:
    """The marked cells cut, and those that must follow."""
    var cells = r.get(FQ_CELLS_N)
    var nv = r.get(FQ_NV)
    var d = r.get(FQ_D)
    var edges = r.get(FQ_EUNIQUE)
    var ne = r.get(FQ_NE)
    var cut = r.m.take_ints(scan_room(edges))
    r.step[FE_ZERO_INTS](edges, edges, cut)
    r.step[FR_MARK](cells, 2 * cells * ne, marked, cut)
    var lengths = -1
    if nv > 2 and not newest:
        lengths = r.m.take_words(edges)
        r.step[FR_LENGTH](r.get(FQ_ECOUNT), 16 * r.get(FQ_ECOUNT), lengths)
    var told = r.m.take_ints(1)
    while nv > 2:  # driver-loop: over the rounds of the closure, four a turn: each reads the marks of the one before (an interval is its own edge)
        for _ in range(3):  # driver-loop: over the rounds whose end is not asked
            r.step[FR_CLOSE](cells, 16 * cells * ne, cut, lengths, -1)
        r.step[FE_ZERO_INTS](1, 1, told)
        r.step[FR_CLOSE](cells, 16 * cells * ne, cut, lengths, told)
        if r.m.run.ints(told, 1)[0] == Int32(0):
            break
    var middles = r.m.scan(cut, edges)
    var nodes = r.get(FQ_VERTS_N) + middles
    fem_sized(who, nodes * d)
    var points = r.numbers(nodes * d)
    r.step[FE_NODE_VERTEX](r.get(FQ_VERTS_N), r.get(FQ_VERTS_N) * d, points)
    r.step[FR_MIDDLE](r.get(FQ_ECOUNT), 16 * r.get(FQ_ECOUNT), cut, points)
    var parts = r.m.take_ints(scan_room(cells))
    r.step[FR_COUNT](cells, 256 * cells, cut, lengths, parts)
    var many = r.m.scan(parts, cells)
    fem_sized(who, many * nv)
    var made = r.m.take_ints(many * nv)
    var parents = r.m.take_ints(many)
    r.step[FR_SPLIT](cells, 256 * cells, cut, lengths, parts, made, parents)
    var facets = FemPart(0, 0)
    var tags = FemPart(0, 0)
    if with_facets:
        var count = r.get(FQ_FACETS_N)
        var pieces = r.m.take_ints(scan_room(count))
        r.step[FR_FACET_COUNT](count, 256 * count, cut, lengths, pieces)
        var kept = r.m.scan(pieces, count) if count > 0 else 0
        facets = FemPart(r.m.take_ints(kept * r.nfv), kept * r.nfv)
        tags = FemPart(r.m.take_ints(kept), kept)
        r.step[FR_FACET_SPLIT](count, 256 * count, cut, lengths, pieces, facets.at, tags.at)
    return _refined(r, FemPart(points, nodes * d), nodes, FemPart(made, many * nv), parents, cut, middles, with_facets, facets, tags, who)


def _refined[W: DType, //](mut r: FemRunOf[W], points: FemPart, nodes: Int, made: FemPart, parents: Int, offsets: Int, middles: Int, with_facets: Bool,
                           var facets: FemPart, var tags: FemPart, who: String) raises -> Int:
    """The answer: the new mesh checked, its boundary where no facets were given, every cell's parent, and the edges whose middles are new points."""
    var count = made.count // r.get(FQ_NV)
    var ends = r.m.take_ints(2 * middles)
    r.step[FR_CUT](r.get(FQ_ECOUNT), 8 * r.get(FQ_ECOUNT), offsets, ends)
    _checked(r, who)
    r.set(FQ_POINTS, points.at)
    r.set(FQ_VERTS_N, nodes)
    r.set(FQ_CELLS, made.at)
    r.set(FQ_CELLS_N, count)
    if fem_is_simplex(r.get(FQ_KIND)):
        r.step[FE_ORIENT](count, 64 * count, made.at)
    if not with_facets:
        var edge = r.boundary(False)
        facets = edge[0]
        tags = edge[1]
    _checked(r, who)
    var more = List[MeshMore]()
    more.append(MeshMore(String("parents"), FemPart(parents, count), [count], False))
    more.append(MeshMore(String("cut_edges"), FemPart(ends, 2 * middles), [middles, 2], False))
    return _mesh_answer(r, points, made, facets, tags, more)
