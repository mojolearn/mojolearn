# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MESHES FROM FILES AND INTO THEM (lane S12, 2027-01-01): fem.read_mesh and fem.write_mesh over fem/mesh_text.mojo's formats. A file is read and written by
the host; what a mesh needs beside its numbers (a simplex' orientation, the boundary where the file marks none, the numbers of degree 2 nodes) is made by
the steps create_mesh runs.

CARE: once per call. No state."""
from core.fn_entry_kit import FN_U8, FnArray, FnIntPtr, FnResult, fn_lent, fn_text
from fem.fem_entry import (
    MeshMore, _A_ALONG, _A_CELLS, _A_DOFS, _A_FACETS, _A_MARKED, _A_PATH, _A_POINTS, _A_TAGS, _A_X, _Q_FORMAT, _Q_PATH_COUNT, _arr, _checked, _ints_of,
    _mesh_answer, _refused,
)
from fem.form_entry import _form_kind
from fem.mesh_text import MeshGiven, MeshText, mesh_corner, mesh_middles, mesh_parsed, msh_written, vtk_written
from fem.reference import fem_element, fem_facet_vertices, fem_vertices
from fem.refine_cells import FR_BEND, FR_HOLDER, FR_NO_CELL
from fem.run import FemPart, FemRun, fem_sized
from fem.words import FE_ORIENT, FE_PLACES, FQ_CELLS, FQ_D, FQ_DOFMAP
from tokenizer.lm_corpus_files_run import corpus_run_read, corpus_run_write_bytes

comptime _MSH = 1  # format (the schema's codes)
comptime _VTK = 2


def _coordinates(file: MeshText, top: Int) -> Int:
    """The coordinates a point has: three, less those that are 0 in every point, and no fewer than a cell has dimensions."""
    var d = 3
    while d > top:  # small-loop(the axes)
        for k in range(file.nodes()):  # once a file: ends at the first that is not 0
            if file.points[3 * k + d - 1] != Float32(0):
                return d
        d -= 1
    return d


def read_mesh(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("read_mesh")
    var given = a[unsafe_offset=_A_PATH] != 0
    var content = a[unsafe_offset=_A_DOFS]
    if given == (content != 0):
        raise Error("TypeError: mojolearn.fem.read_mesh: give the file's path, or its bytes as content, not " + ("both" if given else "neither"))
    var data = List[UInt8]()
    if given:
        data = corpus_run_read(fn_text(a[unsafe_offset=_A_PATH], q[unsafe_offset=_Q_PATH_COUNT]))
    else:
        data.extend(fn_lent[DType.uint8](content, q[unsafe_offset=_ints_of(_A_DOFS) + 2]))
    var file = mesh_parsed(data)
    var top = file.top()
    var kind = file.cells[top].kind
    var order = file.cells[top].degree
    var per = file.cells[top].per
    var count = file.cells[top].count()
    var nv = fem_vertices(kind)
    var nfv = fem_facet_vertices(kind)
    var d = _coordinates(file, top)
    fem_sized(who, count * per)
    # the vertices: the nodes that are a cell's corner, in the file's order
    var number = List[Int32](length=file.nodes(), fill=Int32(-1))
    for t in range(count):  # once a file: the cells' corners
        for v in range(nv):  # small-loop(a cell's corners)
            number[file.cells[top].nodes[t * per + v]] = Int32(0)
    var points = List[Float32]()
    var vertices = 0
    for k in range(file.nodes()):  # once a file: the vertices numbered
        if number[k] >= Int32(0):
            number[k] = Int32(vertices)
            vertices += 1
            for c in range(d):  # small-loop(the coordinates)
                points.append(file.points[3 * k + c])
    var cells = List[Int32](capacity=count * nv)
    for t in range(count):  # once a file: the cells by the vertices' numbers, in this library's order
        for v in range(nv):  # small-loop(a cell's corners)
            cells.append(number[file.cells[top].nodes[t * per + mesh_corner(kind, v)]])
    var el = fem_element(kind, order)
    var geo = fem_element(kind, 1)
    var r = FemRun(el, geo, 1, 0)
    r.set(FQ_D, d)
    var points_at = r.take(Int(points.unsafe_ptr()), len(points), False)
    _ = len(points)  # read through its address above
    var cells_at = r.put_ints(cells^)
    r.mesh(points_at, vertices, cells_at, count)
    var more = List[MeshMore]()
    var tags_at = r.put_ints(file.cells[top].tags.copy())
    more.append(MeshMore(String("cell_tags"), FemPart(tags_at, count), [count], False))
    if order == 2:
        var bent = _bent(r, file, top, d)
        more.append(MeshMore(String("geometry"), bent, [bent.count // d, d], True))
    if d == top:  # (on a curve or a surface there is no side to turn a cell to)
        r.step[FE_ORIENT](count, 512 * count, r.get(FQ_CELLS))
    var facets = FemPart(0, 0)
    var facet_tags = FemPart(0, 0)
    ref marks = file.cells[top - 1]
    if marks.count() > 0:
        var table = List[Int32](capacity=marks.count() * nfv)
        for t in range(marks.count()):  # once a file: the facets by the vertices' numbers
            for v in range(nfv):  # small-loop(a facet's vertices)
                var vertex = number[marks.nodes[t * marks.per + mesh_corner(marks.kind, v)]]
                if vertex < Int32(0):
                    raise _refused(who, "facet " + String(t) + " of the file has a node that is no cell's corner")
                table.append(vertex)
        facets.count = len(table)
        facets.at = r.put_ints(table^)
        facet_tags = FemPart(r.put_ints(marks.tags.copy()), marks.count())
    else:
        var edge = r.boundary(False)
        facets = edge[0]
        facet_tags = edge[1]
    _checked(r, who)
    return _mesh_answer(r, FemPart(points_at, vertices * d), FemPart(cells_at, count * nv), facets, facet_tags, more)


def _bent(mut r: FemRun, file: MeshText, top: Int, d: Int) raises -> FemPart:
    """Where the degree 2 nodes of the file's cells stand, in the order function_space numbers them."""
    ref cells = file.cells[top]
    var nv = fem_vertices(cells.kind)
    var middles = mesh_middles(cells.kind, file.vtk)
    var nodes = List[Int32](capacity=len(cells.nodes))
    for t in range(cells.count()):  # once a file: the cells' nodes in this library's order
        for v in range(nv):  # small-loop(a cell's corners)
            nodes.append(Int32(cells.nodes[t * cells.per + mesh_corner(cells.kind, v)]))
        for k in range(len(middles)):  # small-loop(its other nodes)
            nodes.append(Int32(cells.nodes[t * cells.per + middles[k]]))
    var places = List[Float32](capacity=file.nodes() * d)
    for k in range(file.nodes()):  # once a file: the nodes' coordinates
        for c in range(d):  # small-loop(the coordinates)
            places.append(file.points[3 * k + c])
    var nodes_at = r.put_ints(nodes^)
    var places_at = r.take(Int(places.unsafe_ptr()), len(places), False)
    _ = len(places)  # read through its address above
    r.number()
    var count = r.nodes()
    var holder = r.m.take_ints(count)
    r.step[FE_PLACES](count, count, holder, 1, 0, 1, FR_NO_CELL)
    r.step[FR_HOLDER](cells.count(), 2 * cells.count() * r.nb, r.get(FQ_DOFMAP), r.nb, holder)
    var to = r.m.take_ints(count * d)
    r.step[FR_BEND](cells.count(), 4 * cells.count() * r.nb, nodes_at, places_at, holder, to)
    return FemPart(to, count * d)


# ---------------------------------------------------------------- writing


def _whole_rows(x: FnArray, per: Int, bound: Int, who: String, name: String) raises -> List[Int32]:
    """The rows of cells or facets, each number below `bound`."""
    var got = List[Int32](capacity=max(x.count(), 1))
    got.extend(fn_lent[DType.int32](x.address, x.count()))
    for k in range(len(got)):  # once a file: a look at each vertex
        if got[k] < Int32(0) or Int(got[k]) >= bound:
            raise Error("IndexError: mojolearn.fem." + who + ": " + name + " names vertex " + String(Int(got[k])) + ", which points does not have")
    return got^


def _tag_rows(x: FnArray, count: Int, who: String, name: String) raises -> List[Int32]:
    """A number a row; zeros where none were given."""
    if not x.given():
        return List[Int32](length=count, fill=Int32(0))
    if x.rank() > 1 or x.count() != count:
        raise _refused(who, name + " holds one number for each of the " + String(count) + " rows, not " + String(x.count()))
    var got = List[Int32](capacity=max(count, 1))
    got.extend(fn_lent[DType.int32](x.address, count))
    return got^


def _table(x: FnArray, rows: Int, who: String, name: String, mut cols: Int) raises -> List[Float32]:
    """point_data or cell_data: `cols` numbers a row (0: none was given)."""
    cols = 0
    var got = List[Float32]()
    if not x.given():
        return got^
    if x.rank() < 1 or x.rank() > 2 or x.dims[0] != rows or x.count() < 1:
        raise _refused(who, name + " holds a number or a row of numbers for each of " + String(rows))
    cols = x.count() // rows
    got.extend(fn_lent[DType.float32](x.address, x.count()))
    return got^


def write_mesh(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("write_mesh")
    var path = fn_text(a[unsafe_offset=_A_PATH], q[unsafe_offset=_Q_PATH_COUNT])
    var given = a[unsafe_offset=_A_PATH] != 0
    var format = q[unsafe_offset=_Q_FORMAT]
    if format == 0:
        format = _MSH if path.lower().endswith(".msh") else (_VTK if path.lower().endswith(".vtk") else 0)
    if format == 0:
        raise _refused(who, "format is 'msh' or 'vtk': the path does not end in .msh or .vtk, which say it")
    var points = _arr(a, q, _A_POINTS)
    var cells = _arr(a, q, _A_CELLS)
    if not points.given() or points.rank() < 1 or points.rank() > 2:
        raise _refused(who, "points holds a row a vertex, (N, dim); (N,) for points on a line")
    if not cells.given() or cells.rank() != 2:
        raise _refused(who, "cells holds a row a cell, the numbers of its vertices")
    var d = points.dims[1] if points.rank() == 2 else 1
    var vertices = points.dims[0]
    var kind = _form_kind(q, who, d, cells.dims[1])
    var mesh = MeshGiven(d, kind)
    mesh.points.extend(fn_lent[DType.float32](points.address, vertices * d))
    mesh.cells = _whole_rows(cells, cells.dims[1], vertices, who, String("cells"))
    mesh.cell_tags = _tag_rows(_arr(a, q, _A_MARKED), cells.dims[0], who, String("cell_tags"))
    var facets = _arr(a, q, _A_FACETS)
    var facet_tags = _arr(a, q, _A_TAGS)
    if facets.given():
        var nfv = fem_facet_vertices(kind)
        if not ((facets.rank() == 2 and facets.dims[1] == nfv) or (facets.rank() == 1 and nfv == 1)):
            raise _refused(who, "facets holds a row a facet, the numbers of its " + String(nfv) + " vertices")
        mesh.facets = _whole_rows(facets, nfv, vertices, who, String("facets"))
        mesh.facet_tags = _tag_rows(facet_tags, facets.dims[0], who, String("facet_tags"))
    elif facet_tags.given():
        raise _refused(who, "facet_tags are the numbers of facets, which is None")
    var cols = 0
    mesh.point_data = _table(_arr(a, q, _A_X), vertices, who, String("point_data"), cols)
    mesh.point_cols = cols
    mesh.cell_data = _table(_arr(a, q, _A_ALONG), cells.dims[0], who, String("cell_data"), cols)
    mesh.cell_cols = cols
    if format == _MSH:
        for k in range(2):  # small-loop(the two tables)
            var wide = mesh.point_cols if k == 0 else mesh.cell_cols
            if wide != 0 and wide != 1 and wide != 3 and wide != 9:
                raise _refused(who, "a .msh file holds 1, 3 or 9 numbers a row of data, not " + String(wide) + "; a .vtk file any count")
    var data = msh_written(mesh) if format == _MSH else vtk_written(mesh)
    var names: List[String] = [String("content")]
    var dtypes: List[Int] = [FN_U8]
    var fields = FnResult(names^, dtypes^)
    if given:
        corpus_run_write_bytes(path, data)
    else:
        fn_lent[DType.uint8](fields.alloc(0, [len(data)]), len(data)).copy_from(Span(data))
    return fields.mint()
