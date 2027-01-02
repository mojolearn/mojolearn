# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS OF mojolearn.fem OVER A MESH AND ITS NAMED FORMS (lane w1234, 2026-12-31): the operations 0 to 13 but 4 of the table
"mojolearn.fem.functions.v2" (fem/table_entry.mojo; core/schema/functions/fem.json describes the public functions over it).

THE OPERATIONS: 0 create_interval, 1 create_rectangle, 2 create_box, 3 create_mesh, (4 refine: fem/refine.mojo,) 5 function_space, 6 locate_dofs,
7 quadrature, 8 tabulate, 9 assemble_matrix, 10 assemble_vector, 11 assemble_operator, 12 assemble_vjp, 13 dirichlet_bc.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (the first fifteen; fem/table_entry.mojo states the others): 0 points (tabulate's too), 1 cells, 2 facets, 3 facet_tags, 4 dofmap, 5 coefficient,
    6 velocity, 7 lmbda, 8 args, 9 grad (dirichlet_bc's b), 10 dofs, 11 the box's two corners (float64), 12 the cells an axis
    (int64), 13 values, 14 A (a sparse descriptor)
  ints (the first 166): of array k its dtype word at 10 k, its rank at 10 k + 1, its extents from 10 k + 2 on (A: its rows and
    columns at 142 and 143); 150 cell_type (its code + 1; 0: None), 151 degree, 152 block_size, 153 quadrature_degree is
    given, 154 form, 155 tag is given, 156 tag, 157 coefficient_on (0: None, 1 cells, 2 vertices), 158 the program's
    handle (0: none), 159 nx, 160 diagonal, 161 component is given, 162 component, 163 quadrature_degree, 164 the caller keeps
    the answers on the device (the schema's "device_answers": the mesh generators, which are lent no array, and
    assemble_operator, whose RESULT then owns the operator's numbers), 165 dtype (0 None, 1 float32, 2 float64)
  floats: none read
THE WORD W of a call's numbers (lane S10b; fem/run.mojo): float32, or float64 where dtype asks for it. The caller's arrays are float32 or
float64 in either, turned once as they are taken. locate_dofs answers whole numbers, from points in the dtype they came in;
assemble_operator's words hold numbers of the word (operators/words.mojo).
THE RESULT: a RESULT this entry mints. An array answered where the call was lent one on the device stays there.

WHERE IT RUNS: every step on this library's column (fem/run.mojo), the caller's arrays read where they lie; the host reads
counts and flags. assemble_operator makes its two factors there too; a session's stay there, in a slot that the operator's words
name (operators/held.mojo), and a caller that frees the RESULT once it has read it is given words that hold them, which come home
in one read. quadrature is a table of a few numbers made here.

CARE: once per call. No state: a second binary compiling this file holds nothing."""
from core.d64_words import dw
from core.device_lent import LentAnswers, lent_home_counted, on_device_array
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import (
    FN_F64, FN_I32, FN_I64, FN_TEXT, FN_U32, FnArray, FnIntPtr, FnResult, field_text, fn_array, fn_lent,
)
from core.lent_sparse import HomeSparse
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray
from core.sparse_admit import (
    SPARSE_CSR, SPARSE_DESC_WORDS, SPARSE_LAYOUT_BIT, SPARSE_ONE_BASED, sparse_admit_csr32, sparse_desc_read,
)
from fem.reference import (
    FK_HEXAHEDRON, FK_INTERVAL, FK_QUADRILATERAL, FK_TETRAHEDRON, FK_TRIANGLE, fem_cell_shape,
    fem_default_degree, fem_dim, fem_element, fem_facet_vertices, fem_gauss_count, fem_grid_cells, fem_is_simplex, fem_kind_name,
    fem_kind_of, fem_rule, fem_vertices,
)
from fem.refine_cells import FR_HELD, FR_HOLDER, FR_NO_CELL
from fem.run import FemMatrix, FemPart, FemRunOf, fem_sized
from fem.words import (
    FB_DIAGONAL, FB_FACET_NONE, FB_FACET_TWICE, FB_FOLDED, FB_INDEX, FB_LOOKUP, FB_MATRIX, FB_NUMBER, FB_PLACE, FB_REPEATED, FB_UNUSED, FB_VOLUME,
    FE_ADVECTION, FE_ADVECTION_PULL, FE_CSR_ORDER, FE_CSR_RANGE,
    FE_CHECK_INDEX, FE_CHECK_NUMBERS, FE_ELASTICITY, FE_ELASTICITY_PULL, FE_GRID_CELLS, FE_GRID_POINTS, FE_MASS,
    FE_MASS_PULL, FE_MOST, FE_NEUMANN, FE_NEUMANN_PULL, FE_ORIENT, FE_PLACES, FE_ROBIN, FE_ROBIN_PULL, FE_SOURCE, FE_SOURCE_PULL,
    FE_STIFFNESS, FE_STIFFNESS_PULL, FE_TABULATE, FM_CELL, FM_CONSTANT, FM_NONE, FM_VERTEX, FQ_BOX, FQ_BS, FQ_CBAR,
    FQ_CELLS, FQ_CELLS_N, FQ_COEF_COMPS, FQ_COEF_MODE, FQ_D, FQ_DOFMAP, FQ_FACETS, FQ_FACETS_N,
    FQ_KIND, FQ_LAM, FQ_LAM_MODE, FQ_LBAR, FQ_NODES_N, FQ_NV, FQ_NX, FQ_NY, FQ_NZ, FQ_PER,
    FQ_POINTS, FQ_PROGRAM, FQ_SHAPE, FQ_TAGS, FQ_VBAR, FQ_VEL, FQ_VEL_MODE, FQ_VERTS_N,
)
from formats.sparse_make_run import _At
from operators.held import held_slot_of
from operators.words import HELD_SPARSE, OperatorView, held_numbers, operator_held, operator_matrix, operator_product, operator_turned
from autograd.program_literals import ProgramLiterals
from optimize.fn_shared import opt_objective_plan_wide
from optimize.stepper_call import STEPPER_FLOAT64, stepper_dtype, stepper_plan
from usermodel.lower import um_plan_header
from usermodel.words import UH_D, UH_NIN, UH_OUTN, uh_in_size

comptime FEM_CREATE_INTERVAL = 0
comptime FEM_CREATE_RECTANGLE = 1
comptime FEM_CREATE_BOX = 2
comptime FEM_CREATE_MESH = 3
comptime FEM_FUNCTION_SPACE = 5
comptime FEM_LOCATE_DOFS = 6
comptime FEM_QUADRATURE = 7
comptime FEM_TABULATE = 8
comptime FEM_ASSEMBLE_MATRIX = 9
comptime FEM_ASSEMBLE_VECTOR = 10
comptime FEM_ASSEMBLE_OPERATOR = 11
comptime FEM_ASSEMBLE_VJP = 12
comptime FEM_DIRICHLET_BC = 13

comptime _A_POINTS = 0
comptime _A_CELLS = 1
comptime _A_FACETS = 2
comptime _A_TAGS = 3
comptime _A_DOFMAP = 4
comptime _A_COEF = 5
comptime _A_VEL = 6
comptime _A_LAM = 7
comptime _A_ARGS = 8
comptime _A_GRAD = 9
comptime _A_DOFS = 10
comptime _A_CORNERS = 11
comptime _A_COUNTS = 12
comptime _A_VALUES = 13
comptime _A_MATRIX = 14
comptime _Q_CELL_TYPE = 150
comptime _Q_DEGREE = 151
comptime _Q_BS = 152
comptime _Q_RULE_GIVEN = 153
comptime _Q_FORM = 154
comptime _Q_TAG_GIVEN = 155
comptime _Q_TAG = 156
comptime _Q_ON = 157
comptime _Q_PROGRAM = 158
comptime _Q_NX = 159
comptime _Q_DIAGONAL = 160
comptime _Q_COMPONENT_GIVEN = 161
comptime _Q_COMPONENT = 162
comptime _Q_RULE = 163
comptime _Q_ANSWERS = 164
comptime _Q_DTYPE = 165

# what the functions of a form given as a program read beside those (fem/form_entry.mojo; module note)
comptime _A_STATE = 15
comptime _A_FIELDS = 16
comptime _A_GEOMETRY = 17
comptime _A_ALONG = 18
comptime _A_SPACES = 19
comptime _A_X_CELLS = 20
comptime _A_MARKED = 21
comptime _A_X = 22
comptime _A_PATH = 23
comptime _Q_BOUNDARY_PROGRAM = 270
comptime _Q_INTERIOR_PROGRAM = 271
comptime _Q_PRECONDITIONER_PROGRAM = 272
comptime _Q_ELEMENT = 273
comptime _Q_FIELDS_ON = 274
comptime _Q_LINEAR_SOLVER = 275
comptime _Q_PRECONDITIONER = 276
comptime _Q_MAXITER = 277
comptime _Q_LINEAR_MAXITER = 278
comptime _Q_METHOD = 279
comptime _Q_PATH_COUNT = 280
comptime _Q_FORMAT = 281
comptime _Q_EDGE = 282
comptime _F_RTOL = 0
comptime _F_ATOL = 1
comptime _F_XTOL = 2
comptime _F_LINEAR_RTOL = 3
comptime _F_THETA = 4

#: the forms (the schema's codes)
comptime _F_MASS = 0
comptime _F_STIFFNESS = 1
comptime _F_ADVECTION = 2
comptime _F_ELASTICITY = 3
comptime _F_ROBIN = 4
comptime _F_SOURCE = 5
comptime _F_NEUMANN = 6

#: the highest degree a rule is asked for: 16 Gauss points a direction
comptime _RULE_MOST = 30


def _refused(who: String, text: String) -> Error:
    return Error("ValueError: mojolearn.fem." + who + ": " + text)


@always_inline
def _ints_of(k: Int) -> Int:
    """Where array k's numbers stand among the ints: its dtype word, its rank, its extents."""
    return 10 * k if k < _A_STATE else 170 + 10 * (k - _A_STATE)


def _arr(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> FnArray:
    """Array k of the request (module note)."""
    return fn_array(a, q, k, _ints_of(k) + 1, _ints_of(k))


def _checked[W: DType, //](mut r: FemRunOf[W], who: String) raises:
    """The flags the steps raised, in words. Reads FB_COUNT numbers."""
    var flags = r.flags()
    if flags[FB_MATRIX] != 0:
        raise _refused(who, "A's indptr and indices do not describe a csr matrix of its shape: indptr starts at 0, does not "
                       + "decrease and ends at the number of stored values, and every column index lies inside the matrix")
    if flags[FB_INDEX] != 0:
        raise Error("IndexError: mojolearn.fem." + who + ": a cell, a facet, dofmap, dofs or x_cells names a vertex, an unknown "
                    + "or a cell that does not exist")
    if flags[FB_NUMBER] != 0:
        raise _refused(who, "the points, the coefficients and the gradient must not contain infs or NaNs")
    if flags[FB_VOLUME] != 0:
        raise _refused(who, "a cell or a tagged facet has no extent, or a cell's vertices are in an order that turns it "
                       + "inside out (a quadrilateral's and a hexahedron's vertices are in the order of the tensor product; "
                       + "fem.create_mesh puts a simplex's in order)")
    if flags[FB_LOOKUP] != 0:
        raise _refused(who, "a facet has an edge or a face that no cell has")
    if flags[FB_FACET_TWICE] != 0:
        raise _refused(who, "a facet with the tag lies between two cells: a boundary form and locate_dofs take facets of one "
                       + "cell")
    if flags[FB_FACET_NONE] != 0:
        raise _refused(who, "a facet with the tag is no facet of a cell, or is given twice")
    if flags[FB_DIAGONAL] != 0:
        raise _refused(who, "A stores no diagonal entry in the row of an unknown of dofs")
    if flags[FB_REPEATED] != 0:
        raise _refused(who, "dofs names an unknown twice")
    if flags[FB_UNUSED] != 0:
        raise _refused(who, "a point is no cell's vertex: its unknown would have an empty row in every matrix; leave it out")
    if flags[FB_FOLDED] != 0:
        raise _refused(who, "more than two cells have one facet: a form between cells has two sides")
    if flags[FB_PLACE] != 0:
        raise _refused(who, "a place of x is so far outside the cell that x_cells names for it that the cell's map does not reach it")


def _degree_checked(who: String, kind: Int, degree: Int) raises:
    """An element there is: degree 1 or 2, and 3 on a simplex."""
    if degree < 1 or degree > 3:
        raise _refused(who, "degree is 1, 2 or 3, got " + String(degree))
    if degree == 3 and not fem_is_simplex(kind):
        raise _refused(who, "degree 3 is an element of intervals, triangles and tetrahedra; " + fem_kind_name(kind) + " cells have 1 and 2")


def _by_vertices(a: FnIntPtr, q: FnIntPtr, k: Int, vertices: Int, cells: Int) raises -> Bool:
    """Whether coefficient array k is given a number (a row) a vertex, by its length (`_field` refuses what is unclear)."""
    var x = _arr(a, q, k)
    if not x.given() or x.rank() < 1 or q[unsafe_offset=_Q_ON] == 1:
        return False
    return x.dims[0] == vertices and x.count() > 1 and (x.dims[0] != cells or q[unsafe_offset=_Q_ON] == 2)


def _rule_degree(a: FnIntPtr, q: FnIntPtr, kind: Int, degree: Int, vertices: Int, cells: Int, who: String) raises -> Int:
    """The degree the call's rules are exact to: the caller's, or the form's own (fem/reference.mojo `fem_default_degree`)."""
    if q[unsafe_offset=_Q_RULE_GIVEN] == 0:
        var form = q[unsafe_offset=_Q_FORM]  # (0 of a function without a form, which gives no coefficient)
        var more = 0
        if form == _F_ADVECTION:
            more = 1 if _by_vertices(a, q, _A_COEF, vertices, cells) and _by_vertices(a, q, _A_VEL, vertices, cells) else 0
        elif (form == _F_MASS or form == _F_ROBIN) and fem_is_simplex(kind):
            more = 1 if _by_vertices(a, q, _A_COEF, vertices, cells) else 0
        return fem_default_degree(kind, degree, more)
    var asked = q[unsafe_offset=_Q_RULE]
    if asked < 0 or asked > _RULE_MOST:
        raise _refused(who, "quadrature_degree is from 0 to " + String(_RULE_MOST) + ", got " + String(asked))
    return asked


def _open[W: DType](a: FnIntPtr, q: FnIntPtr, who: String, degree: Int, bs: Int) raises -> FemRunOf[W]:
    """The run of a call over the caller's mesh: its points and cells in the arena, checked."""
    var points = _arr(a, q, _A_POINTS)
    var cells = _arr(a, q, _A_CELLS)
    var cells_there = on_device_array(cells)
    if not points.given() or points.rank() < 1 or points.rank() > 2:
        raise _refused(who, "points holds a row a vertex, (N, dim); (N,) for points on a line")
    if not cells.given() or cells.rank() != 2:
        raise _refused(who, "cells holds a row a cell, the numbers of its vertices")
    var d = points.dims[1] if points.rank() == 2 else 1
    var vertices = points.dims[0]
    var count = cells.dims[0]
    var nv = cells.dims[1]
    var kind = q[unsafe_offset=_Q_CELL_TYPE] - 1
    if kind < 0:
        kind = fem_kind_of(d, nv)
        if kind < 0:
            raise _refused(who, "no cell has " + String(nv) + " vertices of " + String(d) + " coordinates: an interval has 2 "
                           + "of 1, a triangle 3 of 2, a quadrilateral 4 of 2, a tetrahedron 4 of 3, a hexahedron 8 of 3")
    elif fem_dim(kind) != d or fem_vertices(kind) != nv:
        raise _refused(who, "a mesh of " + fem_kind_name(kind) + " cells has " + String(fem_vertices(kind)) + " vertices a "
                       + "cell and points of " + String(fem_dim(kind)) + " coordinates; cells has " + String(nv)
                       + " and points " + String(d))
    if vertices < 1 or count < 1:
        raise _refused(who, "a mesh has at least one vertex and one cell")
    _degree_checked(who, kind, degree)
    if bs < 1 or bs > 8:
        raise _refused(who, "block_size is from 1 to 8, got " + String(bs))
    fem_sized(who, vertices * d)
    fem_sized(who, count * nv)
    var el = fem_element(kind, degree)
    var geo = fem_element(kind, 1)
    var r = FemRunOf[W](el, geo, bs, _rule_degree(a, q, kind, degree, vertices, count, who))
    var points_at = r.taken(points)
    var cells_at = r.take(cells.address, count * nv, cells_there)
    r.mesh(points_at, vertices, cells_at, count)
    return r^


def _put[W: DType, //](mut r: FemRunOf[W], mut fields: FnResult, mut answers: LentAnswers, which: Int, shape: List[Int], part: FemPart,
         dtype: Int) raises:
    """Field `which` of the RESULT: the numbers of `part`, on the device where the call was lent an array."""
    var to = answers.alloc(fields, which, shape)
    r.give(part, to, answers.there, dtype)


struct MeshMore(Copyable, Movable):
    """An array that a mesh is answered with beside its own (fem/refine.mojo, fem/mesh_file.mojo): whole numbers, or (`numbers`) numbers of the call."""
    var name: String
    var part: FemPart
    var shape: List[Int]
    var numbers: Bool

    def __init__(out self, var name: String, part: FemPart, var shape: List[Int], numbers: Bool):
        self.name = name^
        self.part = part
        self.shape = shape^
        self.numbers = numbers


def _mesh_answer[W: DType, //](mut r: FemRunOf[W], points: FemPart, cells: FemPart, facets: FemPart, tags: FemPart, more: List[MeshMore]) raises -> Int:
    """A mesh by its arrays."""
    var kind = r.get(FQ_KIND)
    var d = r.get(FQ_D)
    var nv = r.get(FQ_NV)
    var nfv = fem_facet_vertices(kind)
    var names: List[String] = [String("points"), String("cells"), String("facets"), String("facet_tags")]
    var dtypes: List[Int] = [stepper_dtype[W](), FN_I32, FN_I32, FN_I32]
    for k in range(len(more)):  # small-loop(the arrays beside a mesh's own)
        names.append(more[k].name.copy())
        dtypes.append(stepper_dtype[W]() if more[k].numbers else FN_I32)
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(r.lent)
    _put(r, fields, answers, 0, [points.count // d, d], points, stepper_dtype[W]())
    _put(r, fields, answers, 1, [cells.count // nv, nv], cells, MEMBER_I32)
    _put(r, fields, answers, 2, [facets.count // nfv, nfv], facets, MEMBER_I32)
    _put(r, fields, answers, 3, [tags.count], tags, MEMBER_I32)
    for k in range(len(more)):  # small-loop(as above)
        _put(r, fields, answers, 4 + k, more[k].shape, more[k].part, stepper_dtype[W]() if more[k].numbers else MEMBER_I32)
    answers.give(fields)
    var kinds: List[String] = [fem_kind_name(kind)]
    fields.fields.append(field_text(String("cell_type"), kinds))
    return fields.mint()


# ---------------------------------------------------------------- the meshes


def _create[W: DType](operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """create_interval, create_rectangle, create_box."""
    var names: List[String] = [String("create_interval"), String("create_rectangle"), String("create_box")]
    var who = names[operation].copy()
    var kind = FK_INTERVAL
    var asked = q[unsafe_offset=_Q_CELL_TYPE] - 1
    if operation == FEM_CREATE_RECTANGLE:
        if asked != FK_TRIANGLE and asked != FK_QUADRILATERAL:
            raise _refused(who, "cell_type is 'triangle' or 'quadrilateral'")
        kind = asked
    elif operation == FEM_CREATE_BOX:
        if asked != FK_TETRAHEDRON and asked != FK_HEXAHEDRON:
            raise _refused(who, "cell_type is 'tetrahedron' or 'hexahedron'")
        kind = asked
    var d = fem_dim(kind)
    var corners = _arr(a, q, _A_CORNERS)
    var box: List[Float64] = [0.0, 1.0]  # (create_interval's points=None)
    if corners.given() or operation != FEM_CREATE_INTERVAL:
        if not corners.given() or corners.count() != 2 * d:
            raise _refused(who, "points holds the two opposite corners, " + String(2 * d) + " numbers")
        box.clear()
        box.extend(fn_lent[DType.float64](corners.address, 2 * d))
    var n: List[Int] = [0, 0, 0]
    if operation == FEM_CREATE_INTERVAL:
        n[0] = q[unsafe_offset=_Q_NX]
    else:
        var counts = _arr(a, q, _A_COUNTS)
        if not counts.given() or counts.count() != d:
            raise _refused(who, "n holds the number of cells along each of the " + String(d) + " axes")
        var given = fn_lent[DType.int64](counts.address, d)
        for k in range(d):  # small-loop(the axes)
            n[k] = Int(given[k])
    var words = List[UInt64](length=6, fill=dw(0.0))
    var vertices = 1
    var boxes = 1
    var most = 1.0e300 if W == DType.uint64 else 3.0e38  # (and a coordinate times a count of cells stays finite)
    for k in range(d):  # small-loop(the axes)
        if n[k] < 1 or n[k] > 1 << 20:
            raise _refused(who, "an axis has from 1 to 1048576 cells, got " + String(n[k]))
        if not (box[d + k] > box[k]) or not (abs(box[k]) <= most) or not (abs(box[d + k]) <= most):
            raise _refused(who, "the second corner is above the first on every axis, and both are finite numbers of dtype")
        words[k] = dw(box[k])
        words[3 + k] = dw(box[d + k])
        vertices *= n[k] + 1
        boxes *= n[k]
    var cut = fem_grid_cells(kind, q[unsafe_offset=_Q_DIAGONAL] != 0)
    var nv = fem_vertices(kind)
    var per = len(cut) // nv
    fem_sized(who, vertices * d)
    fem_sized(who, boxes * per * nv * 4)
    var el = fem_element(kind, 1)
    var r = FemRunOf[W](el, el, 1, 1)
    # a session on a device keeps the mesh where it is made (core/function_call.mojo FUNCTION_KEEPS_THERE writes the int;
    # a CPU library and a standalone caller never do): the corners and the counts are numbers of the call, read above
    r.lent = q[unsafe_offset=_Q_ANSWERS] != 0
    var table = List[Int32](capacity=len(cut))
    for k in range(len(cut)):  # small-loop(the cells of one box)
        table.append(Int32(cut[k]))
    var table_at = r.put_ints(table^)
    var box_at = r.put_words(words^)
    r.set(FQ_SHAPE, table_at)
    r.set(FQ_PER, per)
    r.set(FQ_NX, n[0])
    r.set(FQ_NY, n[1])
    r.set(FQ_NZ, n[2])
    r.set(FQ_BOX, box_at)
    var cells = boxes * per
    var points_at = r.numbers(vertices * d)
    var cells_at = r.m.take_ints(cells * nv)
    r.set(FQ_POINTS, points_at)
    r.set(FQ_VERTS_N, vertices)
    r.set(FQ_CELLS, cells_at)
    r.set(FQ_CELLS_N, cells)
    r.step[FE_GRID_POINTS](vertices, 16 * vertices * d)
    r.step[FE_GRID_CELLS](cells, 8 * cells * nv)
    var edge = r.boundary(True)
    return _mesh_answer(r, FemPart(points_at, vertices * d), FemPart(cells_at, cells * nv), edge[0], edge[1],
                        List[MeshMore]())


def _create_mesh[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("create_mesh")
    var r = _open[W](a, q, who, 1, 1)
    var cells = r.get(FQ_CELLS_N)
    # (a simplex put in order; a quadrilateral or hexahedron looked at in every corner)
    r.step[FE_ORIENT](cells, 64 * cells * (1 if fem_is_simplex(r.get(FQ_KIND)) else r.get(FQ_NV)), r.get(FQ_CELLS))
    r.all_used()
    var edge = r.boundary(False)
    _checked(r, who)
    return _mesh_answer(r, FemPart(r.get(FQ_POINTS), r.get(FQ_VERTS_N) * r.get(FQ_D)),
                        FemPart(r.get(FQ_CELLS), cells * r.get(FQ_NV)), edge[0], edge[1], List[MeshMore]())


def _narrow(values: List[Int]) -> List[Int32]:
    var got = List[Int32](capacity=len(values))
    for k in range(len(values)):  # small-loop(an element's table)
        got.append(Int32(values[k]))
    return got^


def _given_facets[W: DType, //](mut r: FemRunOf[W], a: FnIntPtr, q: FnIntPtr, who: String) raises -> Bool:
    """The caller's facets and their tags into the arena and the description; False: none were given."""
    var facets = _arr(a, q, _A_FACETS)
    var facets_there = on_device_array(facets)
    if not facets.given():
        return False
    var nfv = r.nfv
    var fits = (facets.rank() == 2 and facets.dims[1] == nfv) or (facets.rank() == 1 and nfv == 1)
    if not fits:
        raise _refused(who, "facets holds a row a facet, the numbers of its " + String(nfv) + " vertices")
    var count = facets.dims[0]
    fem_sized(who, count * nfv)
    var at = r.take(facets.address, count * nfv, facets_there)
    var tags = _arr(a, q, _A_TAGS)
    var tags_there = on_device_array(tags)
    var tags_at = 0
    if tags.given():
        if tags.count() != count or tags.rank() > 1:
            raise _refused(who, "facet_tags holds one number a facet: " + String(count) + ", not " + String(tags.count()))
        tags_at = r.take(tags.address, count, tags_there)
    else:
        tags_at = r.put_ints(List[Int32](length=count, fill=Int32(1)))
    r.set(FQ_FACETS, at)
    r.set(FQ_FACETS_N, count)
    r.set(FQ_TAGS, tags_at)
    return True


# ---------------------------------------------------------------- the spaces


def _dofmap_given[W: DType, //](mut r: FemRunOf[W], a: FnIntPtr, q: FnIntPtr, who: String, nb: Int) raises -> Tuple[Int, Int]:
    """(the caller's dofmap of `nb` nodes a cell in the arena, checked (-1: none was given), its nodes)."""
    var given = _arr(a, q, _A_DOFMAP)
    var given_there = on_device_array(given)
    if not given.given():
        return (-1, 0)
    var cells = r.get(FQ_CELLS_N)
    if given.rank() != 2 or given.dims[0] != cells or given.dims[1] != nb:
        raise _refused(who, "dofmap holds the " + String(nb) + " nodes of each of the " + String(cells)
                       + " cells, as fem.function_space answers it")
    var at = r.take(given.address, cells * nb, given_there)
    r.step[FE_CHECK_INDEX](cells, 2 * cells * nb, at, nb, 2147483647)
    var most = r.zeros(1)
    r.step[FE_MOST](cells * nb, cells * nb, at, most)
    return (at, Int(r.m.run.ints(most, 1)[0]) + 1)


def _space[W: DType, //](mut r: FemRunOf[W], a: FnIntPtr, q: FnIntPtr, who: String, degree: Int) raises:
    """The element's nodes on every cell: the caller's dofmap, the cells' own vertices (degree 1), or numbered here."""
    var given = _dofmap_given(r, a, q, who, r.nb)
    if given[0] >= 0:
        fem_sized(who, given[1] * r.get(FQ_BS))
        r.set(FQ_DOFMAP, given[0])
        r.set(FQ_NODES_N, given[1])
    elif degree >= 2:
        r.number()
        _ = r.nodes()


def _function_space[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("function_space")
    var degree = q[unsafe_offset=_Q_DEGREE]
    var r = _open[W](a, q, who, degree, 1)
    var cells = r.get(FQ_CELLS_N)
    var count = r.get(FQ_VERTS_N)
    if degree >= 2:
        r.number()
        count = r.nodes()
    var points = r.node_points()
    # of every node the least cell that holds it (a point that is no cell's vertex: -1)
    var holder = r.m.take_ints(count)
    r.step[FE_PLACES](count, count, holder, 1, 0, 1, FR_NO_CELL)
    r.step[FR_HOLDER](cells, 2 * cells * r.nb, r.get(FQ_DOFMAP), r.nb, holder)
    r.step[FR_HELD](count, count, holder)
    _checked(r, who)
    var names: List[String] = [String("dofmap"), String("dof_points"), String("num_dofs"), String("dof_cells")]
    var dtypes: List[Int] = [FN_I32, stepper_dtype[W](), FN_I64, FN_I32]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(r.lent)
    _put(r, fields, answers, 0, [cells, r.nb], FemPart(r.get(FQ_DOFMAP), cells * r.nb), MEMBER_I32)
    _put(r, fields, answers, 1, [count, r.get(FQ_D)], points, stepper_dtype[W]())
    _put(r, fields, answers, 3, [count], FemPart(holder, count), MEMBER_I32)
    answers.give(fields)
    fields.alloc_ints(2, List[Int](), [count])
    return fields.mint()


def _tagged[W: DType, //](mut r: FemRunOf[W], a: FnIntPtr, q: FnIntPtr, who: String) raises:
    """The facets a boundary form or locate_dofs reads: those with the tag, or all of those given."""
    var asked = _tag_asked(r, a, q, who)
    r.tagged(r.get(FQ_FACETS), r.get(FQ_FACETS_N), r.get(FQ_TAGS), asked[0], asked[1])


def _tag_asked[W: DType, //](mut r: FemRunOf[W], a: FnIntPtr, q: FnIntPtr, who: String) raises -> Tuple[Int, Bool]:
    """The caller's facets in the arena; (the tag asked for, whether every facet counts)."""
    if not _given_facets(r, a, q, who):
        raise _refused(who, "facets is needed: the facets of the boundary, as fem.create_mesh answers them")
    var every = q[unsafe_offset=_Q_TAG_GIVEN] == 0
    if not every and a[unsafe_offset=_A_TAGS] == 0:
        raise _refused(who, "tag names facets by facet_tags, which is None")
    var tag = 0 if every else q[unsafe_offset=_Q_TAG]
    if tag < -2147483648 or tag > 2147483647:  # (it is compared as an int32 word)
        raise _refused(who, "tag is a number facet_tags can hold, an int32, got " + String(tag))
    return (tag, every)


def _locate[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """W: the word the caller's points came in, of which nothing but finiteness is read."""
    var who = String("locate_dofs")
    var degree = q[unsafe_offset=_Q_DEGREE]
    var bs = q[unsafe_offset=_Q_BS]
    if bs < 1 or bs > 8:
        raise _refused(who, "block_size is from 1 to 8, got " + String(bs))
    var r = _open[W](a, q, who, degree, 1)
    _space(r, a, q, who, degree)
    fem_sized(who, r.get(FQ_NODES_N) * bs)
    _tagged(r, a, q, who)
    var component = q[unsafe_offset=_Q_COMPONENT] if q[unsafe_offset=_Q_COMPONENT_GIVEN] != 0 else -1
    if component >= bs:
        raise _refused(who, "component " + String(component) + " of unknowns with block_size " + String(bs))
    var found = r.marked(bs, component)
    _checked(r, who)
    var names: List[String] = [String("dofs")]
    var dtypes: List[Int] = [FN_I32]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(r.lent)
    _put(r, fields, answers, 0, [found.count], found, MEMBER_I32)
    answers.give(fields)
    return fields.mint()


def _quadrature(q: FnIntPtr) raises -> Int:
    var who = String("quadrature")
    var kind = q[unsafe_offset=_Q_CELL_TYPE] - 1
    var degree = q[unsafe_offset=_Q_DEGREE]
    if kind < 0:
        raise _refused(who, "cell_type is needed")
    if degree < 0 or degree > _RULE_MOST:
        raise _refused(who, "degree is from 0 to " + String(_RULE_MOST) + ", got " + String(degree))
    var shape = fem_cell_shape(kind)
    var rule = fem_rule(shape, fem_gauss_count(shape, degree))
    var d = fem_dim(kind)
    var count = rule.count()
    var names: List[String] = [String("points"), String("weights")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var points = fn_lent[DType.uint64](fields.alloc(0, [count, d]), count * d)
    var weights = fn_lent[DType.uint64](fields.alloc(1, [count]), count)
    for k in range(count):  # small-loop(the rule's points)
        for j in range(d):  # small-loop(the axes)
            points[k * d + j] = rule.points[3 * k + j]
        weights[k] = rule.weights[k]
    return fields.mint()


def _tabulate[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("tabulate")
    var kind = q[unsafe_offset=_Q_CELL_TYPE] - 1
    var degree = q[unsafe_offset=_Q_DEGREE]
    if kind < 0:
        raise _refused(who, "cell_type is needed")
    _degree_checked(who, kind, degree)
    var d = fem_dim(kind)
    var x = _arr(a, q, _A_POINTS)
    var fits = x.given() and ((x.rank() == 2 and x.dims[1] == d) or (x.rank() == 1 and d == 1))
    if not fits:
        raise _refused(who, "points holds a row a point of the reference cell, (P, " + String(d) + ")")
    var count = x.dims[0]
    var el = fem_element(kind, degree)
    var geo = fem_element(kind, 1)
    var r = FemRunOf[W](el, geo, 1, 0)
    fem_sized(who, count * r.nb * d)
    var at = r.taken(x)
    r.step[FE_CHECK_NUMBERS](count * d, count * d, at)
    var values = r.numbers(count * r.nb)
    var slopes = r.numbers(count * r.nb * d)
    r.step[FE_TABULATE](count, 64 * count * r.nb, at, values, slopes)
    _checked(r, who)
    var names: List[String] = [String("values"), String("gradients")]
    var dtypes: List[Int] = [stepper_dtype[W](), stepper_dtype[W]()]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(r.lent)
    _put(r, fields, answers, 0, [count, r.nb], FemPart(values, count * r.nb), stepper_dtype[W]())
    _put(r, fields, answers, 1, [count, r.nb, d], FemPart(slopes, count * r.nb * d), stepper_dtype[W]())
    answers.give(fields)
    return fields.mint()


# ---------------------------------------------------------------- the forms


def _field[W: DType, //](mut r: FemRunOf[W], k: Int, a: FnIntPtr, q: FnIntPtr, comps: Int, who: String, name: String) raises -> Tuple[Int, Int]:
    """Coefficient array k of the request: (how it is given (FM_*), where it stands in the arena). `comps` numbers a place:
    one number for all the mesh, one a cell, or one a vertex."""
    var x = _arr(a, q, k)
    if not x.given():
        return (FM_NONE, 0)
    var cells = r.get(FQ_CELLS_N)
    var vertices = r.get(FQ_VERTS_N)
    var on = q[unsafe_offset=_Q_ON]
    var count = x.count()
    var mode = -1
    if x.rank() <= 1 and count == comps:
        mode = FM_CONSTANT
    elif (x.rank() == 1 and comps == 1) or (x.rank() == 2 and x.dims[1] == comps):
        var rows = x.dims[0]
        if rows == cells and rows == vertices and on == 0:
            raise _refused(who, name + " has " + String(rows) + " rows, and the mesh as many cells as vertices: say "
                           + "coefficient_on='cells' or 'vertices'")
        if rows == cells and on != 2:
            mode = FM_CELL
        elif rows == vertices and on != 1:
            mode = FM_VERTEX
    if mode < 0:
        raise _refused(who, name + " is " + ("one number" if comps == 1 else String(comps) + " numbers") + " for all the mesh, "
                       + "for each of the " + String(cells) + " cells or for each of the " + String(vertices) + " vertices")
    var at = r.taken(x)
    r.step[FE_CHECK_NUMBERS](count, count, at)
    return (mode, at)


def _form_run[W: DType](a: FnIntPtr, q: FnIntPtr, who: String) raises -> FemRunOf[W]:
    """The run of a form: the mesh, the space, the coefficients, the tagged facets and the program's values."""
    var form = q[unsafe_offset=_Q_FORM]
    var degree = q[unsafe_offset=_Q_DEGREE]
    var bs = q[unsafe_offset=_Q_BS]
    var d = q[unsafe_offset=10 * _A_POINTS + 3] if q[unsafe_offset=10 * _A_POINTS + 1] == 2 else 1
    if form == _F_ELASTICITY:
        if bs != 1 and bs != d:
            raise _refused(who, "'elasticity' has one unknown a coordinate, " + String(d) + " a node; block_size is "
                           + String(bs))
        bs = d
    if form == _F_ADVECTION and bs != 1:
        raise _refused(who, "'advection' is a form of one unknown a node; block_size is " + String(bs))
    var r = _open[W](a, q, who, degree, bs)
    _space(r, a, q, who, degree)
    var over_facets = form == _F_ROBIN or form == _F_NEUMANN
    var comps = bs if form == _F_SOURCE or form == _F_NEUMANN else 1
    var held = _field(r, _A_COEF, a, q, comps, who, String("coefficient"))
    r.coefficient(held[0], held[1], comps)
    if form == _F_ELASTICITY:
        var lam = _field(r, _A_LAM, a, q, 1, who, String("lmbda"))
        r.set(FQ_LAM_MODE, lam[0])
        r.set(FQ_LAM, lam[1])
    elif a[unsafe_offset=_A_LAM] != 0:
        raise _refused(who, "lmbda is read by 'elasticity' alone")
    if form == _F_ADVECTION:
        var vel = _field(r, _A_VEL, a, q, d, who, String("velocity"))
        if vel[0] == FM_NONE:
            raise _refused(who, "'advection' needs velocity")
        r.set(FQ_VEL_MODE, vel[0])
        r.set(FQ_VEL, vel[1])
    elif a[unsafe_offset=_A_VEL] != 0:
        raise _refused(who, "velocity is read by 'advection' alone")
    if over_facets:
        _tagged(r, a, q, who)
    else:
        if a[unsafe_offset=_A_FACETS] != 0 or a[unsafe_offset=_A_TAGS] != 0 or q[unsafe_offset=_Q_TAG_GIVEN] != 0:
            raise _refused(who, "facets, facet_tags and tag are read by 'robin' and 'neumann' alone")
        r.tagged_none()
    var handle = q[unsafe_offset=_Q_PROGRAM]
    var args = _arr(a, q, _A_ARGS)
    if handle != 0:
        var wrong = String("program must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")
        var wide = ProgramLiterals()  # the numbers of the program as they were written: a float64 call reads them
        var plan = opt_objective_plan_wide(handle, String("mojolearn.fem.") + who, wrong, wide)
        var numbers = args.count() if args.given() else 0
        if um_plan_header(plan, UH_NIN) < 1 or um_plan_header(plan, uh_in_size(0)) != d:
            raise _refused(who, "the program's first input is the point, " + String(d) + " values")
        if um_plan_header(plan, UH_D) - d != numbers:
            raise _refused(who, "args holds " + String(numbers) + " numbers; the program takes "
                           + String(um_plan_header(plan, UH_D) - d) + " after the point")
        if um_plan_header(plan, UH_OUTN) != 1:
            raise _refused(who, "the program answers one number at a point, not " + String(um_plan_header(plan, UH_OUTN)))
        var args_at = r.taken(args)
        r.step[FE_CHECK_NUMBERS](numbers, numbers, args_at)
        var words = List[Scalar[W]]()
        stepper_plan(words, plan, wide)
        r.program(words^, args_at, numbers, over_facets)
    elif args.given():
        raise _refused(who, "args are the numbers of program, which is None")
    return r^


def _matrix_of[W: DType, //](mut r: FemRunOf[W], form: Int) raises -> FemMatrix:
    if form == _F_MASS:
        return r.matrix[FE_MASS]()
    if form == _F_STIFFNESS:
        return r.matrix[FE_STIFFNESS]()
    if form == _F_ADVECTION:
        return r.matrix[FE_ADVECTION]()
    if form == _F_ELASTICITY:
        return r.matrix[FE_ELASTICITY]()
    return r.matrix[FE_ROBIN]()


def _entries_of[W: DType, //](mut r: FemRunOf[W], form: Int) raises -> _At:
    if form == _F_MASS:
        return r.entries[FE_MASS]()
    if form == _F_STIFFNESS:
        return r.entries[FE_STIFFNESS]()
    if form == _F_ADVECTION:
        return r.entries[FE_ADVECTION]()
    if form == _F_ELASTICITY:
        return r.entries[FE_ELASTICITY]()
    return r.entries[FE_ROBIN]()


def _pull_of[W: DType, //](mut r: FemRunOf[W], form: Int, grad: Int) raises:
    if form == _F_MASS:
        r.pull[FE_MASS_PULL](grad)
    elif form == _F_STIFFNESS:
        r.pull[FE_STIFFNESS_PULL](grad)
    elif form == _F_ADVECTION:
        r.pull[FE_ADVECTION_PULL](grad)
    elif form == _F_ELASTICITY:
        r.pull[FE_ELASTICITY_PULL](grad)
    elif form == _F_ROBIN:
        r.pull[FE_ROBIN_PULL](grad)
    elif form == _F_SOURCE:
        r.pull[FE_SOURCE_PULL](grad)
    else:
        r.pull[FE_NEUMANN_PULL](grad)


def _matrix_form(q: FnIntPtr, who: String) raises -> Int:
    var form = q[unsafe_offset=_Q_FORM]
    if form < _F_MASS or form > _F_ROBIN:
        raise _refused(who, "form is 'mass', 'stiffness', 'advection', 'elasticity' or 'robin'")
    return form


def _assemble_matrix[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("assemble_matrix")
    var form = _matrix_form(q, who)
    var r = _form_run[W](a, q, who)
    var made = _matrix_of(r, form)
    if form == _F_ROBIN:
        r.hits()
    _checked(r, who)
    var names: List[String] = [String("format"), String("shape"), String("nnz"), String("data"), String("indices"),
                               String("indptr")]
    var dtypes: List[Int] = [FN_TEXT, FN_I64, FN_I64, stepper_dtype[W](), FN_I32, FN_I32]
    var fields = FnResult(names^, dtypes^)
    var formats: List[String] = [String("csr")]
    fields.fields.append(field_text(String("format"), formats))
    fields.alloc_ints(1, [2], [made.n, made.n])
    fields.alloc_ints(2, List[Int](), [made.nnz])
    var answers = LentAnswers(r.lent)
    _put(r, fields, answers, 3, [made.nnz], FemPart(made.data, made.nnz), stepper_dtype[W]())
    _put(r, fields, answers, 4, [made.nnz], FemPart(made.indices, made.nnz), MEMBER_I32)
    _put(r, fields, answers, 5, [made.n + 1], FemPart(made.indptr, made.n + 1), MEMBER_I32)
    answers.give(fields)
    return fields.mint()


def _assemble_vector[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("assemble_vector")
    var form = q[unsafe_offset=_Q_FORM]
    if form != _F_SOURCE and form != _F_NEUMANN:
        raise _refused(who, "form is 'source' or 'neumann'")
    var r = _form_run[W](a, q, who)
    var made = FemPart(0, 0)
    if form == _F_SOURCE:
        made = r.vector[FE_SOURCE]()
    else:
        made = r.vector[FE_NEUMANN]()
        r.hits()
    _checked(r, who)
    var names: List[String] = [String("b")]
    var dtypes: List[Int] = [stepper_dtype[W]()]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(r.lent)
    _put(r, fields, answers, 0, [made.count], made, stepper_dtype[W]())
    answers.give(fields)
    return fields.mint()


def _operator[W: DType, //](mut r: FemRunOf[W], made: FemPart, n: Int, order: Int, keeps: Bool, mut held: List[ResultArray]) raises -> List[UInt32]:
    """G^T B G as a linear operator's words, `made` its two factors (fem/run.mojo `factors`; n the unknowns of a cell). No
    matrix of the mesh is made, and no sum of entries. Where the caller `keeps` the RESULT on a GPU the factors stay there, in a
    slot that the field appended to `held` owns, and the words name them (operators/held.mojo); else the words hold them, which
    come home in one read. Their numbers are the call's."""
    comptime WIDE = W == DType.uint64
    var rows = r.get(FQ_CELLS_N) * n
    var behind = r.factors_first(rows)  # B's words begin behind G's
    var g: List[UInt32]
    var b: List[UInt32]
    if keeps and not MEMBER_ROUTE_COLUMN_HOST:
        var slot = held_slot_of(r.place(made), made.count, held)
        g = operator_held(HELD_SPARSE, rows, order, slot[0], slot[1], rows, 0, WIDE)
        b = operator_held(HELD_SPARSE, rows, rows, slot[0], slot[1] + 4 * behind, rows * n, behind, WIDE)
    else:
        var home = r.m.run.ints(made.at, made.count)
        if r.lent:
            lent_home_counted()  # (made of what lies on the device: an array that comes home)
        var first = Int(home.unsafe_ptr())
        g = operator_matrix(rows, order, rows, first, first + 4 * (rows + 1), first + 4 * held_numbers(rows, rows, WIDE), WIDE)
        first += 4 * behind
        b = operator_matrix(rows, rows, rows * n, first, first + 4 * (rows + 1), first + 4 * held_numbers(rows, rows * n, WIDE), WIDE)
        _ = len(home)  # read through its address above
    var bg = operator_product(OperatorView(Int(b.unsafe_ptr()), len(b)), OperatorView(Int(g.unsafe_ptr()), len(g)))
    var turned = operator_turned(OperatorView(Int(g.unsafe_ptr()), len(g)))
    var whole = operator_product(OperatorView(Int(turned.unsafe_ptr()), len(turned)), OperatorView(Int(bg.unsafe_ptr()), len(bg)))
    _ = len(g)  # read through their addresses above
    _ = len(b)
    _ = len(bg)
    _ = len(turned)
    return whole^


def _assemble_operator[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("assemble_operator")
    var form = _matrix_form(q, who)
    var r = _form_run[W](a, q, who)
    var given = _entries_of(r, form)
    if form == _F_ROBIN:
        r.hits()
    var made = r.factors(given)
    _checked(r, who)
    var order = r.get(FQ_NODES_N) * r.get(FQ_BS)
    var held = List[ResultArray]()  # (the field that owns the factors a session keeps on the device)
    var words = _operator(r, made, r.nb * r.get(FQ_BS), order, q[unsafe_offset=_Q_ANSWERS] != 0, held)
    var names: List[String] = [String("operator"), String("shape")]
    var dtypes: List[Int] = [FN_U32, FN_I64]
    var fields = FnResult(names^, dtypes^)
    fn_lent[DType.uint32](fields.alloc(0, [len(words)]), len(words)).copy_from(Span(words))
    fields.alloc_ints(1, [2], [order, order])
    if len(held) > 0:
        fields.fields.append(held.pop())
    return fields.mint()


def _bar[W: DType, //](mut r: FemRunOf[W], mut fields: FnResult, mut answers: LentAnswers, which: Int, shape: List[Int], part: FemPart) raises:
    """A gradient the size of what was given; of what was not given, one zero.

    That zero is one word of host memory whatever the call was lent (lane w1278's doubt, settled by reading): it stands
    for the gradient of an argument the call did not have, which the rule's program sends to no tensor, so no node
    reads it; and a host field moves nothing until an operation reads it (a session counts the upload at that read:
    autograd/ops_api.mojo `function_records`, the lazy leaves). The row of fem.assemble_vjp in a session's record is
    therefore the same with it as without: nothing to place on the device, and no launch made to write a word nobody
    reads."""
    if part.count > 0:
        _put(r, fields, answers, which, shape, part, stepper_dtype[W]())
        return
    fn_lent[W](fields.alloc(which, [1]), 1)[0] = Scalar[W](0)  # (0 in either word)


def _assemble_vjp[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The gradient of a matrix's stored values or of a vector, back to what the form was assembled from."""
    var who = String("assemble_vjp")
    var form = q[unsafe_offset=_Q_FORM]
    if form < _F_MASS or form > _F_NEUMANN:
        raise _refused(who, "form is one of assemble_matrix's or of assemble_vector's")
    var r = _form_run[W](a, q, who)
    var over_facets = form == _F_ROBIN or form == _F_NEUMANN
    var order = r.get(FQ_NODES_N) * r.get(FQ_BS)
    var matrix = form <= _F_ROBIN
    var wanted = r.places() if matrix else order
    var grad = _arr(a, q, _A_GRAD)
    if not grad.given() or grad.count() != wanted:
        raise _refused(who, "grad holds one number for each of the " + String(wanted) + (" stored entries of the matrix"
                       if matrix else " numbers of the vector") + ", not " + String(grad.count()))
    var grad_at = r.taken(grad)
    r.step[FE_CHECK_NUMBERS](wanted, wanted, grad_at)
    _pull_of(r, form, grad_at)
    if over_facets:
        r.hits()
    var args_bar = FemPart(0, 0)
    if r.get(FQ_PROGRAM) != 0:
        args_bar = r.program_back(over_facets)
    var coef_bar = r.field_back(r.get(FQ_COEF_MODE), r.get(FQ_CBAR), r.get(FQ_COEF_COMPS))
    var lam_bar = r.field_back(r.get(FQ_LAM_MODE), r.get(FQ_LBAR), 1)
    var vel_bar = r.field_back(r.get(FQ_VEL_MODE), r.get(FQ_VBAR), r.get(FQ_D))
    var points_bar = r.points_back()
    _checked(r, who)
    var names: List[String] = [String("coefficient"), String("lmbda"), String("velocity"), String("points"), String("args")]
    var dtypes = List[Int](length=5, fill=stepper_dtype[W]())
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(r.lent)
    var slots: List[Int] = [_A_COEF, _A_LAM, _A_VEL, _A_POINTS, _A_ARGS]
    var bars: List[FemPart] = [coef_bar, lam_bar, vel_bar, points_bar, args_bar]
    for k in range(5):  # small-loop(the gradients answered)
        var like = _arr(a, q, slots[k])
        _bar(r, fields, answers, k, like.dims, bars[k])
    answers.give(fields)
    return fields.mint()


# ---------------------------------------------------------------- a constrained system


def _dirichlet[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("dirichlet_bc")
    var rows = q[unsafe_offset=10 * _A_MATRIX + 2]
    var cols = q[unsafe_offset=10 * _A_MATRIX + 3]
    if a[unsafe_offset=_A_MATRIX] == 0 or (q[unsafe_offset=10 * _A_MATRIX] & SPARSE_LAYOUT_BIT) == 0:
        raise _refused(who, "A is a csr matrix, as fem.assemble_matrix answers it: its pattern is kept, and a dense matrix "
                       + "has none")
    # A matrix whose arrays lie on the device (a session's, as fem.assemble_matrix left them there) is read where it lies:
    # `w` its descriptor's words, whose dtype words say which arrays those are. One in another form than the steps read
    # (wider places, places counted from 1) comes home first, counted (core/lent_sparse.mojo). A host matrix pays one test.
    var matrix_at = a[unsafe_offset=_A_MATRIX]
    var w = fn_lent[DType.int64](matrix_at, SPARSE_DESC_WORDS)
    var there = on_device(Int(w[5] | w[7] | w[9]))
    var home = HomeSparse()
    if there:
        if Int(w[0]) != SPARSE_CSR or rows != cols:
            raise _refused(who, "A is a square csr matrix, as fem.assemble_matrix answers it")
        var held_as = Int(w[5]) & 255
        var stored = ((held_as == MEMBER_F32 or held_as == MEMBER_F64) and (Int(w[7]) & 255) == MEMBER_I32
                      and (Int(w[9]) & 255) == MEMBER_I32 and (Int(w[10]) & SPARSE_ONE_BASED) == 0)
        if not stored:
            matrix_at = home.address_of(matrix_at)
            there = False
    var d = sparse_desc_read(matrix_at, rows, cols, who)
    if d.layout != SPARSE_CSR or rows != cols:
        raise _refused(who, "A is a square csr matrix, as fem.assemble_matrix answers it")
    if d.nnz > 0 and d.data == 0:
        raise _refused(who, "A needs its stored values")
    var n = rows
    var nnz = d.nnz
    var el = fem_element(FK_INTERVAL, 1)
    var r = FemRunOf[W](el, el, 1, 0)
    var indptr = 0
    var indices = 0
    var data = 0
    if there:
        # the structure is checked on the column, by the steps that make it safe to read (fem/words.mojo FE_CSR_RANGE,
        # FE_CSR_ORDER); what they find is one of the flags the call reads at its end
        fem_sized(who, n + 1)
        fem_sized(who, nnz)
        indptr = r.take(d.pointers, n + 1, on_device(Int(w[9])))
        indices = r.take(d.indices, nnz, on_device(Int(w[7])))
        data = r.take_numbers(d.data, nnz, Int(w[5]))
        r.step[FE_CSR_RANGE](n + 1, n + 1, indptr, nnz + 1)
        r.step[FE_CSR_RANGE](nnz, nnz, indices, n)
        r.step[FE_CSR_ORDER](n, 2 * n, indptr, n, nnz)
    else:
        # (the admission's values are float32's: a float64 call reads the caller's own, one a place of the same pattern)
        var own = W == DType.uint64
        if own and d.data_dtype != MEMBER_F32 and d.data_dtype != MEMBER_F64:
            raise _refused(who, "with dtype='float64' A's stored values are float64 or float32")
        var held = sparse_admit_csr32(d, who, not own, False, False)
        nnz = held.nnz
        indptr = r.take(held.block[0], n + 1, False)
        indices = r.take(held.block[1], nnz, False)
        data = r.take_numbers(d.data if own else held.block[2], nnz, d.data_dtype if own else MEMBER_F32)
        _ = held^  # read through its addresses above
    _ = len(home.words)  # the parts it brought home are read through the descriptor's addresses above
    var b = _arr(a, q, _A_GRAD)
    if not b.given() or b.count() != n:
        raise _refused(who, "b holds one number for each of A's " + String(n) + " rows")
    var b_at = r.taken(b)
    var dofs = _arr(a, q, _A_DOFS)
    var dofs_there = on_device_array(dofs)
    if not dofs.given() or dofs.rank() > 1:
        raise _refused(who, "dofs holds the numbers of the unknowns to hold, as fem.locate_dofs answers them")
    var count = dofs.count()
    var dofs_at = r.take(dofs.address, count, dofs_there)
    var values = _arr(a, q, _A_VALUES)
    var given = 0
    var values_at = 0
    if values.given():
        if values.count() == 1:
            given = 1
        elif values.count() == count and values.rank() <= 1:
            given = 2
        else:
            raise _refused(who, "values is one number, or one for each of the " + String(count) + " unknowns of dofs")
        values_at = r.taken(values)
        r.step[FE_CHECK_NUMBERS](values.count(), values.count(), values_at)
    r.step[FE_CHECK_NUMBERS](n, n, b_at)
    r.step[FE_CHECK_NUMBERS](nnz, nnz, data)
    var made = r.constrained(FemMatrix(indptr, indices, data, nnz, n), b_at, FemPart(dofs_at, count), values_at, given)
    _checked(r, who)
    var names: List[String] = [String("data"), String("b")]
    var dtypes: List[Int] = [stepper_dtype[W](), stepper_dtype[W]()]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(r.lent)
    _put(r, fields, answers, 0, [nnz], made[0], stepper_dtype[W]())
    _put(r, fields, answers, 1, [n], made[1], stepper_dtype[W]())
    answers.give(fields)
    return fields.mint()


def _with_dtype[W: DType](operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """An operation whose numbers are of the dtype asked for."""
    if operation <= FEM_CREATE_BOX:
        return _create[W](operation, a, q)
    if operation == FEM_CREATE_MESH:
        return _create_mesh[W](a, q)
    if operation == FEM_FUNCTION_SPACE:
        return _function_space[W](a, q)
    if operation == FEM_TABULATE:
        return _tabulate[W](a, q)
    if operation == FEM_ASSEMBLE_MATRIX:
        return _assemble_matrix[W](a, q)
    if operation == FEM_ASSEMBLE_VECTOR:
        return _assemble_vector[W](a, q)
    if operation == FEM_ASSEMBLE_OPERATOR:
        return _assemble_operator[W](a, q)
    if operation == FEM_ASSEMBLE_VJP:
        return _assemble_vjp[W](a, q)
    return _dirichlet[W](a, q)


def fem_named_call(operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The RESULT of one of this file's operations (fem/table_entry.mojo calls it, which has checked the request's layout)."""
    if operation == FEM_LOCATE_DOFS:
        # (its answer is whole numbers: the points are read as they came, a float64 mesh's not narrowed)
        if (_arr(a, q, _A_POINTS).dtype & ~DEVICE_ARRAY_BIT) == MEMBER_F64:
            return _locate[DType.uint64](a, q)
        return _locate[DType.float32](a, q)
    if operation == FEM_QUADRATURE:
        return _quadrature(q)
    if q[unsafe_offset=_Q_DTYPE] == STEPPER_FLOAT64:
        return _with_dtype[DType.uint64](operation, a, q)
    return _with_dtype[DType.float32](operation, a, q)
