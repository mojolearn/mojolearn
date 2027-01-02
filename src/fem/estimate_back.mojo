# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BACK THROUGH AN ERROR ESTIMATE (lane w1484, 2027-01-02): fem.estimate_error_vjp, the gradient of the number grad . eta in the unknowns, the given fields,
the programs' numbers and the mesh. fem/adjoint_cells.mojo states the mathematics and holds the steps; the estimate itself is fem/estimate.mojo's, run
first. The residual's divergence is a derivative of the cells' program along a direction, so its gradient has second derivatives of the program: one pass of
fem/form_program.mojo PV_BACK_ALONG an axis makes them, for every program, linear or not.

WHAT IS REUSED. What reaches the programs' inputs is put where fem/form_run.mojo `back` leaves it (a part's `back`), so its own steps take it to the
unknowns, the fields and the nodes; the cells' program on a facet between cells is given the place of an interior program, whose inputs hold the same
numbers. The steps of this lane add what those do not know: the directions' own gradient, the weights', the normals' and h's.

WHERE IT RUNS: every step on this library's column; the host reads the flags. CARE: once a call; the launches of a cell's part are one an axis. No state."""
from core.fn_entry_kit import FnIntPtr
from fem.estimate import CellErrors, cell_errors, recovered_errors, recovery_asked
from fem.fem_entry import _A_FIELDS, _A_GRAD, _A_STATE, _arr, _refused
from fem.form_entry import form_opened, form_taken, gradients_put
from fem.form_program import PV_BACK, PV_BACK_ALONG
from fem.form_run import FormPart, FormRunOf
from fem.form_words import (
    FA_AXIS_BACK, FA_CELL_PLACE, FA_CELL_SEED, FA_DIVIDE, FA_FACET_PLACE, FA_FACET_SEED, FA_FACET_TURN, FA_RECOVERED, FA_SLOPES, FA_WEIGHT, FG_COMPS,
    FG_GD, FG_GIVEN_MODE, FG_GIVEN_N, FG_PART, FM_BACK, FM_INPUTS, FP_BETWEEN, FP_BOUNDARY, FP_CELLS, FT_COLS, FT_IN, FT_OUT, FT_WORDS, FX_ALONG_AXIS,
    form_inputs, form_slopes,
)
from fem.run import FemPart, fem_sized
from fem.words import FE_CHECK_NUMBERS, FM_VERTEX, FQ_CELLS_N
from formats.sparse_make_run import _At


def _to_programs[W: DType, //](mut form: FormRunOf[W], u: Int, found: CellErrors, s: Int, to_args: Int, turned: Int) raises:
    """What reaches the cells' program's inputs in the cells (`turned` at: the directions', axis after axis) and, from the cells' numbers s, args."""
    var gd = form.spec[FG_GD]
    var one = form.parts[FP_CELLS].copy()
    var cells = one.items
    var answers = cells * one.nq * one.outs
    var width = cells * one.nq * one.width
    var seeds = form.r.numbers((1 + gd) * answers)
    form.step[FA_CELL_SEED](cells, cells * one.nq * 512, one.answers, found.moved, s, seeds, answers)
    var back = form.r.numbers(width)
    var scratch = form.r.numbers(cells * 4 * one.slots)
    one.scratch = scratch
    form.sweep[PV_BACK](one, seeds, back, to_args)
    for k in range(gd):  # driver-loop: over the axes
        form.step[FX_ALONG_AXIS](cells, cells * one.nq * 4096, u, turned + k * width, k)
        form.sweep[PV_BACK_ALONG](one, seeds + (1 + k) * answers, turned + k * width, to_args, back)
    form.parts[FP_CELLS].back = back


def _facets_back[W: DType, //, P: Int](mut form: FormRunOf[W], u: Int, trace: FormPart, s: Int, to_args: Int, zeros: Int) raises -> Int:
    """What reaches the programs' inputs at the facets of part P, left as the part's own; the word at of what reached the facets' a_c. `to_args`: a row a
    side, then, of the boundary, one a facet."""
    var items = form.parts[P].items
    var nq = trace.nq
    var comps = form.spec[FG_COMPS]
    var apart = form.r.m.take_words(items * nq * comps)
    var seeds = form.r.numbers(trace.items * nq * trace.outs)
    var others = 0
    var cols = 1
    comptime if P == FP_BOUNDARY:
        others = form.r.numbers(items * nq * form.parts[P].outs)
        cols = form.spec[FG_PART + P * FT_WORDS + FT_COLS]
    form.step[FA_FACET_SEED + P](items, items * nq * 4096, trace.answers, s, seeds, apart, form.parts[P].answers, cols, others)
    var traced = form.r.numbers(trace.items * nq * trace.width)
    form.sweep[PV_BACK](trace, seeds, traced, to_args)
    comptime if P == FP_BOUNDARY:
        var back = form.r.numbers(items * nq * form.parts[P].width)
        form.sweep[PV_BACK](form.parts[P].copy(), others, back, to_args + trace.items * form.args_n)
        form.parts[P].back = back
    else:  # (no program stands here: the part is described as one that answers a number a component of each side, all 0)
        var width = form_inputs(form.spec[FG_GD], comps, form.spec[FG_GIVEN_N], P)
        var inputs = form.r.numbers(items * nq * width)
        var back = form.r.numbers(items * nq * width)
        form.parts[P].asked = True
        form.parts[P].width = width
        form.parts[P].outs = 2 * comps
        form.parts[P].slopes = form_slopes(form.spec[FG_GD], comps, P)
        form.parts[P].inputs = inputs
        form.parts[P].back = back
        form.parts[P].answers = zeros
        form.set_part(P, FT_IN, width)
        form.set_part(P, FT_OUT, 2 * comps)
        form.set_part(P, FT_COLS, 1)
        form.step[FM_INPUTS + P](items, items * nq * 4096, u, inputs, 0)
    form.step[FA_FACET_TURN + P](items, 8 * items * nq * form.parts[P].width, traced, form.parts[P].back, apart, trace.answers)
    form.parts[P].along = zeros
    return apart


def _to_unknowns[W: DType, //, P: Int](mut form: FormRunOf[W]) raises:
    if form.parts[P].asked:
        form.step[FM_BACK + P](form.parts[P].items, 4096 * form.parts[P].items * form.parts[P].nq, form.parts[P].back, form.values + form.parts[P].first)


def _place_more[W: DType, //, P: Int](mut form: FormRunOf[W], trace: FormPart, s: Int, apart: Int, to: Int) raises:
    """What the facets' measure, the - side's normal and h give the nodes, added to the part's entries at `to`."""
    var cols = form.spec[FG_PART + P * FT_WORDS + FT_COLS]
    form.step[FA_FACET_PLACE + P](form.parts[P].items, form.parts[P].items * trace.nq * 4096, trace.answers, s, apart, to, form.parts[P].answers, cols)


def estimate_error_vjp[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The gradient of grad . eta in u and in everything else the estimate was made from."""
    var who = String("estimate_error_vjp")
    var recovered = recovery_asked(a, q, who)
    var form = form_opened[W](a, q, who, recovered)
    var u = form_taken(form, a, q, who, _A_STATE, String("u"))
    var cells = form.r.get(FQ_CELLS_N)
    var g = _arr(a, q, _A_GRAD)
    if not g.given() or g.count() != cells:
        raise _refused(who, "grad holds one number for each of the " + String(cells) + " cells, not " + String(g.count() if g.given() else 0))
    var g_at = form.r.taken(g)
    form.r.step[FE_CHECK_NUMBERS](cells, cells, g_at)
    var to = form.r.numbers(form.unknowns)
    var fields_bar = FemPart(0, 0)
    var args_bar = FemPart(0, 0)
    var place_bar = FemPart(0, 0)
    if recovered:
        place_bar = _recovered_back(form, u, g_at, to)
    else:
        var given = _arr(a, q, _A_FIELDS)
        var made = _residual_back(form, u, g_at, to, given.dims[0] if given.rank() == 2 else 1, who)
        fields_bar = made[0]
        args_bar = made[1]
        place_bar = made[2]
    var names: List[String] = [String("u"), String("fields"), String("args"), String("points"), String("geometry")]
    return gradients_put(form, a, q, who, names^, FemPart(to, form.unknowns), _arr(a, q, _A_STATE), fields_bar, args_bar, place_bar)


def _weights[W: DType, //](mut form: FormRunOf[W], squares: Int, g: Int, cells: Int) raises -> Int:
    """What reached eta^2 of every cell: word at."""
    var s = form.r.m.take_words(cells)
    form.step[FA_WEIGHT](cells, 32 * cells, squares, g, s)
    return s


def _residual_back[W: DType, //](mut form: FormRunOf[W], u: Int, g: Int, to: Int, places: Int, who: String) raises -> Tuple[FemPart, FemPart, FemPart]:
    """(the gradient in fields, in args, in the geometry's nodes) of the residual's estimate; u's to `to`."""
    var found = cell_errors(form, u, who)
    var gd = form.spec[FG_GD]
    var cells = form.r.get(FQ_CELLS_N)
    var s = _weights(form, found.squares, g, cells)
    var pairs = form.parts[FP_BETWEEN].items
    var edge = form.parts[FP_BOUNDARY].items if form.parts[FP_BOUNDARY].asked else 0
    var nq = form.parts[FP_CELLS].nq
    var width = cells * nq * form.parts[FP_CELLS].width
    comptime EACH = FormRunOf[W].EACH
    fem_sized(who, EACH * (1 + gd) * cells * nq * form.parts[FP_CELLS].outs)
    fem_sized(who, EACH * gd * width)
    fem_sized(who, EACH * cells * 4 * form.parts[FP_CELLS].slots)  # (`_to_programs`' scratch, twice the forward's)
    var turned = form.r.numbers(gd * width)
    # a direction that is 0, which fem/form_cells.mojo `fm_place` reads beside what reached the inputs
    var nothing = max(width, edge * form.parts[FP_BOUNDARY].nq * form.parts[FP_BOUNDARY].width)
    nothing = max(nothing, pairs * form.parts[FP_BETWEEN].nq * form_inputs(gd, form.spec[FG_COMPS], form.spec[FG_GIVEN_N], FP_BETWEEN))
    var zeros = form.r.zero_numbers(nothing)
    var rows = cells + 2 * edge + 2 * pairs  # of args' numbers: the cells, the boundary's sides and facets, the sides between cells
    var to_args = form.r.numbers(rows * max(form.args_n, 1))
    _to_programs(form, u, found, s, to_args, turned)
    form.parts[FP_CELLS].along = zeros
    var at_boundary = 0
    var at_between = 0
    if edge > 0:
        at_boundary = _facets_back[FP_BOUNDARY](form, u, found.boundary, s, to_args + cells * form.args_n, zeros)
    elif form.parts[FP_BOUNDARY].asked:  # (no facet has the tag)
        form.parts[FP_BOUNDARY].along = zeros
        form.parts[FP_BOUNDARY].back = zeros
    if pairs > 0:
        at_between = _facets_back[FP_BETWEEN](form, u, found.between, s, to_args + (cells + 2 * edge) * form.args_n, zeros)
    # from the programs' inputs to the unknowns and the nodes, by the form's own steps, and what those do not know
    form.open_vector()
    _to_unknowns[FP_CELLS](form)
    _to_unknowns[FP_BOUNDARY](form)
    _to_unknowns[FP_BETWEEN](form)
    var nodes = form.place_opened()
    form.place_steps(nodes.value)
    var cell_nodes = nodes.value + form.parts[FP_CELLS].first_entry
    form.step[FA_CELL_PLACE](cells, cells * nq * 2048, form.parts[FP_CELLS].answers, found.moved, s, cell_nodes, cells * nq * form.parts[FP_CELLS].outs)
    if edge > 0:
        _place_more[FP_BOUNDARY](form, found.boundary, s, at_boundary, nodes.value + form.parts[FP_BOUNDARY].first_entry)
    if pairs > 0:
        _place_more[FP_BETWEEN](form, found.between, s, at_between, nodes.value + form.parts[FP_BETWEEN].first_entry)
    var moving = form.spec[FG_GIVEN_MODE] == FM_VERTEX  # (fields by nodes: the directions hold their slopes)
    var given = _At(0, 0, 0, 0)
    var cell_fields = -1
    if moving:
        given = form.given_opened()
        cell_fields = given.value + form.parts[FP_CELLS].first_entry
    for k in range(gd):  # driver-loop: over the axes
        form.step[FA_AXIS_BACK](cells, cells * nq * 8192, turned + k * width, form.values + form.parts[FP_CELLS].first, k, cell_nodes, cell_fields, u)
    form.gather(to)
    var fields_bar = form.given_closed(given, places) if moving else form.given_gradient(places)
    var args_bar = form.args_gradient_of(to_args, rows)
    return (fields_bar, args_bar, form.place_closed(nodes))


def _recovered_back[W: DType, //](mut form: FormRunOf[W], u: Int, g: Int, to: Int) raises -> FemPart:
    """The gradient in the geometry's nodes of the recovered gradient's estimate; u's to `to`."""
    var found = recovered_errors(form, u)
    var cells = form.r.get(FQ_CELLS_N)
    var cols = 1 + form.spec[FG_GD]
    var s = _weights(form, found.squares, g, cells)
    form.parts[FP_CELLS].asked = True  # (its items' places in the unknowns and the nodes; no program)
    form.open_vector()
    var nodes = form.place_opened()
    var work = cells * form.locals * cols * 2048
    var reached = form.r.m.take_words(found.entries)
    form.step[FA_RECOVERED](cells, cells * form.parts[FP_CELLS].nq * 4096, u, found.table, s, reached, form.values, nodes.value)
    var back = form.r._dense(_At(found.entries, found.rows, found.rows + found.entries, reached), form.unknowns * cols)
    form.step[FA_DIVIDE](form.unknowns, 4 * form.unknowns * cols, back, cols, found.table)
    form.step[FA_SLOPES](cells, work, u, back, found.places, form.values, nodes.value)
    form.gather(to)
    return form.place_closed(nodes)
