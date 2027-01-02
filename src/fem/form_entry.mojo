# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS OF A FORM GIVEN AS PROGRAMS (lane S12, 2027-01-01): fem.assemble_residual, assemble_jacobian, residual_jvp and residual_vjp, over
fem/form_run.mojo. The request is the finite element table's (fem/table_entry.mojo states it); fem/fem_entry.mojo reads what the named
forms have too (the mesh, its facets, a dofmap).

THE WORD W of a call's numbers is float32, or float64 where dtype asks for it (fem/run.mojo), the way back's (`residual_vjp`) too.

WHERE IT RUNS: every step on this library's column; the host reads flags and the counts that size the answers.
CARE: once per call. No state."""
from core.device_lent import LentAnswers, on_device_array
from core.fn_entry_kit import FN_I32, FN_I64, FN_TEXT, FnArray, FnIntPtr, FnResult, field_text, fn_lent
from core.member_dtypes import MEMBER_I32
from fem.fem_entry import (
    _A_ALONG, _A_ARGS, _A_CELLS, _A_FACETS, _A_FIELDS, _A_GEOMETRY, _A_GRAD, _A_POINTS, _A_SPACES, _A_STATE, _A_TAGS, _Q_BOUNDARY_PROGRAM,
    _Q_BS, _Q_CELL_TYPE, _Q_DEGREE, _Q_ELEMENT, _Q_FIELDS_ON, _Q_INTERIOR_PROGRAM, _Q_PROGRAM, _Q_RULE, _Q_RULE_GIVEN, _Q_TAG_GIVEN, _RULE_MOST,
    _arr, _bar, _checked, _degree_checked, _dofmap_given, _put, _refused, _tag_asked,
)
from fem.form_run import FormRunOf
from fem.form_words import FORM_COMPONENTS, FORM_FIELDS, FP_BETWEEN, FP_BOUNDARY, FP_CELLS, form_inputs, form_sides
from fem.reference import (
    FK_INTERVAL, FK_TRIANGLE, fem_default_degree, fem_dim, fem_element, fem_is_simplex, fem_kind_name, fem_kind_of, fem_vertices,
)
from fem.run import FemPart, FemRunOf, fem_sized
from fem.words import FE_CHECK_NUMBERS, FM_CELL, FM_CONSTANT, FM_NONE, FM_VERTEX, FQ_CELLS_N, FQ_D
from autograd.program_literals import ProgramLiterals
from optimize.fn_shared import opt_objective_plan_wide
from optimize.stepper_call import stepper_dtype, stepper_plan
from usermodel.lower import um_plan_header
from usermodel.words import UH_D, UH_NIN, UH_OUTN, uh_in_size


def _part_name(p: Int) -> String:
    return String("program") if p == FP_CELLS else String("boundary_program" if p == FP_BOUNDARY else "interior_program")


def _form_kind(q: FnIntPtr, who: String, d: Int, nv: Int) raises -> Int:
    """The cell of `nv` vertices with `d` coordinates each: a cell of d dimensions, or one of fewer, a curve or a surface."""
    var kind = q[unsafe_offset=_Q_CELL_TYPE] - 1
    if kind >= 0:
        if fem_vertices(kind) != nv or fem_dim(kind) > d or d > 3:
            raise _refused(who, "a mesh of " + fem_kind_name(kind) + " cells has " + String(fem_vertices(kind)) + " vertices a cell and points of "
                           + String(fem_dim(kind)) + " coordinates or more, up to 3; cells has " + String(nv) + " and points " + String(d))
        return kind
    kind = fem_kind_of(d, nv)
    if kind < 0 and nv == 2 and (d == 2 or d == 3):
        kind = FK_INTERVAL
    if kind < 0 and nv == 3 and d == 3:
        kind = FK_TRIANGLE
    if kind < 0:
        raise _refused(who, "no cell has " + String(nv) + " vertices of " + String(d) + " coordinates: an interval has 2, a triangle 3, a "
                       + "quadrilateral 4 of 2, a tetrahedron 4 of 3, a hexahedron 8 of 3")
    return kind


def _spaces(a: FnIntPtr, q: FnIntPtr, who: String, kind: Int, mut degrees: List[Int], mut comps: List[Int]) raises:
    """A field a row of `spaces`, its degree and its components; without one, one field of degree and block_size."""
    var rows = _arr(a, q, _A_SPACES)
    if not rows.given():
        degrees.append(q[unsafe_offset=_Q_DEGREE])
        comps.append(q[unsafe_offset=_Q_BS])
    else:
        if rows.rank() != 2 or rows.dims[1] != 2 or rows.dims[0] < 1 or rows.dims[0] > FORM_FIELDS:
            raise _refused(who, "spaces holds a row a field, its degree and its components, for up to " + String(FORM_FIELDS) + " fields")
        if q[unsafe_offset=_Q_DEGREE] != 1 or q[unsafe_offset=_Q_BS] != 1:
            raise _refused(who, "spaces states every field's degree and components; degree and block_size are those of one field without it")
        var given = fn_lent[DType.int64](rows.address, rows.count())
        for f in range(rows.dims[0]):  # small-loop(the fields)
            degrees.append(Int(given[2 * f]))
            comps.append(Int(given[2 * f + 1]))
    var total = 0
    for f in range(len(degrees)):  # small-loop(the fields)
        _degree_checked(who, kind, degrees[f])
        if comps[f] < 1:
            raise _refused(who, "a field has at least one component")
        total += comps[f]
    if total > FORM_COMPONENTS:
        raise _refused(who, "the fields have " + String(total) + " components together; a form has up to " + String(FORM_COMPONENTS))


def _plan_of[W: DType](handle: Int, who: String, p: Int, gd: Int, comps: Int, given: Int, args: Int, mut cols: Int) raises -> List[Scalar[W]]:
    """Part p's program, admitted: what it takes and answers counted (fem/form_words.mojo); in `cols` the answers of a component. W: the word of
    the call, in which the program's own numbers stand."""
    var name = _part_name(p)
    var numbers = ProgramLiterals()
    var plan = opt_objective_plan_wide(handle, String("mojolearn.fem.") + who, name
                                       + " must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program", numbers)
    var takes = form_inputs(gd, comps, given, p)
    if um_plan_header(plan, UH_NIN) < 1 or um_plan_header(plan, uh_in_size(0)) != gd:
        raise _refused(who, "the first input of " + name + " is the point, " + String(gd) + " values")
    if um_plan_header(plan, UH_D) != takes + args:
        var asked = String(gd) + " of the point, "
        if p == FP_BETWEEN:
            asked += String(comps) + " of u and " + String(comps * gd) + " of its gradient on each side, " + String(gd) + " of the normal, 1 height"
        else:
            asked += String(comps) + " of u, " + String(comps * gd) + " of its gradient"
            if p == FP_BOUNDARY:
                asked += ", " + String(gd) + " of the normal, 1 height"
        raise _refused(who, name + " takes " + String(um_plan_header(plan, UH_D)) + " numbers; a point has " + String(takes) + " (" + asked + ", "
                       + String(form_sides(p) * given) + " of the given fields) and args " + String(args))
    var rows = form_sides(p) * comps
    var answers = um_plan_header(plan, UH_OUTN)
    if answers != rows and answers != rows * (1 + gd):
        raise _refused(who, name + " answers " + String(answers) + " numbers; it answers " + String(rows) + ", the coefficient of each component of "
                       + "the test function, or " + String(rows * (1 + gd)) + ", a row a component: that coefficient and the " + String(gd)
                       + " of the test function's gradient")
    cols = answers // rows
    var words = List[Scalar[W]](capacity=len(plan))
    stepper_plan(words, plan, numbers)
    return words^


def form_opened[W: DType](a: FnIntPtr, q: FnIntPtr, who: String, bare: Bool = False) raises -> FormRunOf[W]:
    """The form of a call: its mesh, its spaces, the given fields, the items and the programs, checked. Waits for the flags once. `bare`: a space
    alone, with no program. W: the word of the call's numbers, as which the caller's arrays are taken."""
    var points = _arr(a, q, _A_POINTS)
    var cells = _arr(a, q, _A_CELLS)
    var cells_there = on_device_array(cells)
    if not points.given() or points.rank() < 1 or points.rank() > 2:
        raise _refused(who, "points holds a row a vertex, (N, dim); (N,) for points on a line")
    if not cells.given() or cells.rank() != 2:
        raise _refused(who, "cells holds a row a cell, the numbers of its vertices")
    var gd = points.dims[1] if points.rank() == 2 else 1
    var vertices = points.dims[0]
    var count = cells.dims[0]
    if vertices < 1 or count < 1:
        raise _refused(who, "a mesh has at least one vertex and one cell")
    var kind = _form_kind(q, who, gd, cells.dims[1])
    var degrees = List[Int]()
    var comps = List[Int]()
    _spaces(a, q, who, kind, degrees, comps)
    var most = 1
    var total = 0
    for f in range(len(degrees)):  # small-loop(the fields)
        most = max(most, degrees[f])
        total += comps[f]
    var shape = _arr(a, q, _A_GEOMETRY)
    var curve = 2 if shape.given() else 1
    var exact = fem_default_degree(kind, most, 1 + (2 if curve == 2 else 0))
    if q[unsafe_offset=_Q_RULE_GIVEN] != 0:
        exact = q[unsafe_offset=_Q_RULE]
        if exact < 0 or exact > _RULE_MOST:
            raise _refused(who, "quadrature_degree is from 0 to " + String(_RULE_MOST) + ", got " + String(exact))
    fem_sized(who, vertices * gd)
    fem_sized(who, count * cells.dims[1])
    var r = FemRunOf[W](fem_element(kind, max(most, curve)), fem_element(kind, 1), 1, exact)
    r.set(FQ_D, gd)
    var points_at = r.taken(points)
    var cells_at = r.take(cells.address, count * cells.dims[1], cells_there)
    r.mesh(points_at, vertices, cells_at, count)
    var dofmap = _dofmap_given(r, a, q, who, fem_element(kind, most).nb)
    var form = FormRunOf[W](r^, kind, gd, degrees, comps, exact, curve)
    if curve == 2:
        var found = form.numbered(2)
        if shape.rank() != 2 or shape.dims[0] != found[1] or shape.dims[1] != gd:
            raise _refused(who, "geometry holds the coordinates of the " + String(found[1]) + " nodes of the element of degree 2, (nodes, "
                           + String(gd) + "), as fem.function_space(degree=2) lists them in dof_points")
        var shape_at = form.r.taken(shape)
        form.r.step[FE_CHECK_NUMBERS](shape.count(), shape.count(), shape_at)
        form.curved(shape_at, found[0], found[1])
    var apart = q[unsafe_offset=_Q_ELEMENT] != 0
    if apart and dofmap[0] >= 0:
        raise _refused(who, "dofmap is a continuous space's: with element='DG' every cell has nodes of its own")
    form.space(dofmap[0], dofmap[1], apart)
    _fields(form, a, q, who)
    if q[unsafe_offset=_Q_INTERIOR_PROGRAM] != 0:
        form.pairs()
    if q[unsafe_offset=_Q_BOUNDARY_PROGRAM] != 0:
        var asked = _tag_asked(form.r, a, q, who)
        form.tagged(asked[0], asked[1])
    elif a[unsafe_offset=_A_FACETS] != 0 or a[unsafe_offset=_A_TAGS] != 0 or q[unsafe_offset=_Q_TAG_GIVEN] != 0:
        raise _refused(who, "facets, facet_tags and tag are read by boundary_program alone")
    _checked(form.r, who)  # (the facets' cells are read by every step from here on)
    if bare:
        return form^
    var args = _arr(a, q, _A_ARGS)
    form.args_n = args.count() if args.given() else 0
    form.args = form.r.take_numbers(args.address, form.args_n, args.dtype)
    form.r.step[FE_CHECK_NUMBERS](form.args_n, form.args_n, form.args)
    var given = form.given_n()
    var programs: List[Int] = [q[unsafe_offset=_Q_PROGRAM], q[unsafe_offset=_Q_BOUNDARY_PROGRAM], q[unsafe_offset=_Q_INTERIOR_PROGRAM]]
    var any = False
    for p in range(3):  # small-loop(the parts)
        if programs[p] == 0:
            continue
        any = True
        var cols = 1
        var plan = _plan_of[W](programs[p], who, p, gd, total, given, form.args_n, cols)
        form.program(p, plan^, form_sides(p) * total * cols, cols)
    if not any:
        raise _refused(who, "a form has at least one of program, boundary_program and interior_program")
    form.open_vector()
    return form^


def _fields[W: DType, //](mut form: FormRunOf[W], a: FnIntPtr, q: FnIntPtr, who: String) raises:
    """The given fields: (m,) numbers for all the mesh, (E, m) a cell, or (nodes, m) a node of the first field."""
    var x = _arr(a, q, _A_FIELDS)
    var on = q[unsafe_offset=_Q_FIELDS_ON]
    if not x.given():
        if on != 0:
            raise _refused(who, "fields_on says whose the rows of fields are, which is None")
        return
    var cells = form.r.get(FQ_CELLS_N)
    var nodes = form.nodes[0]
    var mode = FM_CONSTANT
    var numbers = x.count()
    if x.rank() == 2:
        numbers = x.dims[1]
        if x.dims[0] == cells and x.dims[0] == nodes and on == 0:
            raise _refused(who, "fields has " + String(cells) + " rows, and the mesh as many cells as nodes: say fields_on='cells' or 'nodes'")
        if x.dims[0] == cells and on != 2:
            mode = FM_CELL
        elif x.dims[0] == nodes and on != 1:
            mode = FM_VERTEX
        else:
            mode = FM_NONE
    if mode == FM_NONE or x.rank() > 2 or numbers < 1:
        raise _refused(who, "fields holds (m,) numbers for all the mesh, a row of m for each of the " + String(cells) + " cells, or a row of m for each of "
                       + "the " + String(nodes) + " nodes of the first field")
    var at = form.r.taken(x)
    form.r.step[FE_CHECK_NUMBERS](x.count(), x.count(), at)
    form.given(mode, at, numbers)


def form_taken[W: DType, //](mut form: FormRunOf[W], a: FnIntPtr, q: FnIntPtr, who: String, k: Int, name: String) raises -> Int:
    """An array of one number an unknown, in the arena: where it stands."""
    var x = _arr(a, q, k)
    if not x.given() or x.count() != form.unknowns:
        raise _refused(who, name + " holds one number for each of the " + String(form.unknowns) + " unknowns, not " + String(x.count() if x.given() else 0))
    var at = form.r.taken(x)
    form.r.step[FE_CHECK_NUMBERS](form.unknowns, form.unknowns, at)
    return at


def _one[W: DType, //](mut form: FormRunOf[W], name: String, part: FemPart) raises -> Int:
    """A RESULT of one vector of the call's numbers."""
    var names: List[String] = [name.copy()]
    var dtypes: List[Int] = [stepper_dtype[W]()]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(form.r.lent)
    _put(form.r, fields, answers, 0, [part.count], part, stepper_dtype[W]())
    answers.give(fields)
    return fields.mint()


def form_number[W: DType](address: Int, x: Float64):
    """x as the one number of an answer's words W at a host address."""
    comptime if W == DType.uint64:
        fn_lent[DType.float64](address, 1)[0] = x
    else:
        fn_lent[DType.float32](address, 1)[0] = Float32(x)


def assemble_residual[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("assemble_residual")
    var form = form_opened[W](a, q, who)
    var u = form_taken(form, a, q, who, _A_STATE, String("u"))
    var to = form.r.numbers(form.unknowns)
    form.residual(u, to)
    _checked(form.r, who)
    return _one(form, String("R"), FemPart(to, form.unknowns))


def assemble_jacobian[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The derivative of the residual in u, a csr matrix in the pattern of the mesh."""
    var who = String("assemble_jacobian")
    var form = form_opened[W](a, q, who)
    var u = form_taken(form, a, q, who, _A_STATE, String("u"))
    var made = form.open_matrix(False)
    form.evaluate(u)
    form.matrix(made)
    var data = form.r.narrow(made.stored, made.nnz)
    _checked(form.r, who)
    var names: List[String] = [String("format"), String("shape"), String("nnz"), String("data"), String("indices"), String("indptr")]
    var dtypes: List[Int] = [FN_TEXT, FN_I64, FN_I64, stepper_dtype[W](), FN_I32, FN_I32]
    var fields = FnResult(names^, dtypes^)
    var formats: List[String] = [String("csr")]
    fields.fields.append(field_text(String("format"), formats))
    fields.alloc_ints(1, [2], [form.unknowns, form.unknowns])
    fields.alloc_ints(2, List[Int](), [made.nnz])
    var answers = LentAnswers(form.r.lent)
    _put(form.r, fields, answers, 3, [made.nnz], data, stepper_dtype[W]())
    _put(form.r, fields, answers, 4, [made.nnz], FemPart(made.line + made.entries, made.nnz), MEMBER_I32)
    _put(form.r, fields, answers, 5, [form.unknowns + 1], FemPart(made.indptr, form.unknowns + 1), MEMBER_I32)
    answers.give(fields)
    return fields.mint()


def residual_jvp[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The Jacobian times v, by the programs' tangents."""
    var who = String("residual_jvp")
    var form = form_opened[W](a, q, who)
    var u = form_taken(form, a, q, who, _A_STATE, String("u"))
    var v = form_taken(form, a, q, who, _A_ALONG, String("v"))
    var to = form.r.numbers(form.unknowns)
    form.open_along()
    form.evaluate(u)
    form.along(v, to)
    _checked(form.r, who)
    return _one(form, String("jv"), FemPart(to, form.unknowns))


def gradients_answered[W: DType, //](mut form: FormRunOf[W], a: FnIntPtr, q: FnIntPtr, who: String, var names: List[String], first: FemPart,
                                     like_first: FnArray) raises -> Int:
    """The RESULT of a way back, after `FormRunOf.back`, in the call's numbers: `first` of the shape of `like_first`, then the gradients in
    fields, args, points and geometry, each of the shape of what was given, one 0 for what was not. With a curved geometry its nodes take the gradient and points none."""
    var given = _arr(a, q, _A_FIELDS)
    var fields_bar = form.given_gradient(given.dims[0] if given.rank() == 2 else 1)
    var args_bar = form.args_gradient()
    var place_bar = form.place_gradient()
    return gradients_put(form, a, q, who, names^, first, like_first, fields_bar, args_bar, place_bar)


def gradients_put[W: DType, //](mut form: FormRunOf[W], a: FnIntPtr, q: FnIntPtr, who: String, var names: List[String], first: FemPart,
                                like_first: FnArray, fields_bar: FemPart, args_bar: FemPart, place_bar: FemPart) raises -> Int:
    """`gradients_answered` of gradients that are made."""
    var given = _arr(a, q, _A_FIELDS)
    _checked(form.r, who)
    var dtypes = List[Int](length=5, fill=stepper_dtype[W]())
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(form.r.lent)
    _bar(form.r, fields, answers, 0, like_first.dims, first)
    _bar(form.r, fields, answers, 1, given.dims, fields_bar)
    _bar(form.r, fields, answers, 2, _arr(a, q, _A_ARGS).dims, args_bar)
    var shape = _arr(a, q, _A_GEOMETRY)
    var none = FemPart(0, 0)
    _bar(form.r, fields, answers, 3, _arr(a, q, _A_POINTS).dims, none if shape.given() else place_bar)
    _bar(form.r, fields, answers, 4, shape.dims, place_bar if shape.given() else none)
    answers.give(fields)
    return fields.mint()


def residual_vjp[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The gradient of grad . R in u and in everything else R was made from."""
    var who = String("residual_vjp")
    var form = form_opened[W](a, q, who)
    var u = form_taken(form, a, q, who, _A_STATE, String("u"))
    var w = form_taken(form, a, q, who, _A_GRAD, String("grad"))
    var to = form.r.numbers(form.unknowns)
    form.open_along()
    form.open_back()
    form.evaluate(u)
    form.back(w, to)
    var names: List[String] = [String("u"), String("fields"), String("args"), String("points"), String("geometry")]
    return gradients_answered(form, a, q, who, names^, FemPart(to, form.unknowns), _arr(a, q, _A_STATE))
