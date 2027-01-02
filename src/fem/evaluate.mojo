# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FINITE ELEMENT FUNCTION AT PLACES (lane S12, 2027-01-01): fem.evaluate, its values and gradients at points whose cells are known, and fem.evaluate_vjp,
the way back (fem/evaluate_cells.mojo states both). At the nodes of a finer mesh, whose cells know their parents, it is the transfer of a solution.

WHERE IT RUNS: every step on this library's column; the host reads the flags.
CARE: once per call; the places are found once and read by every step. No state."""
from core.device_lent import LentAnswers, on_device_array
from core.fn_entry_kit import FN_F32, FnIntPtr, FnResult
from fem.evaluate_cells import FV_LOCATE, FV_TO_PLACES, FV_TO_UNKNOWNS, FV_VALUES
from fem.fem_entry import _A_GEOMETRY, _A_GRAD, _A_POINTS, _A_STATE, _A_X, _A_X_CELLS, _arr, _bar, _checked, _put, _refused
from fem.form_entry import form_opened, form_taken
from fem.form_run import FormRunOf
from fem.form_words import FG_COMPS, FG_GD, FG_NG
from fem.run import FemPart, fem_sized
from fem.words import FE_CHECK_INDEX, FE_CHECK_NUMBERS, FQ_CELLS_N
from formats.sparse_make_run import _At
from optimize.stepper_call import stepper_dtype


struct _Places(ImplicitlyCopyable, Movable):
    """The places of a call in the arena: how many, their cells at, their reference points' word at."""
    var count: Int
    var cells: Int
    var inside: Int

    def __init__(out self, count: Int, cells: Int, inside: Int):
        self.count = count
        self.cells = cells
        self.inside = inside


def _placed[W: DType, //](mut form: FormRunOf[W], a: FnIntPtr, q: FnIntPtr, who: String) raises -> _Places:
    """x and x_cells, checked and found in their cells."""
    var gd = form.spec[FG_GD]
    var x = _arr(a, q, _A_X)
    var held = _arr(a, q, _A_X_CELLS)
    var held_there = on_device_array(held)
    var fits = x.given() and ((x.rank() == 2 and x.dims[1] == gd) or (x.rank() == 1 and gd == 1))
    if not fits:
        raise _refused(who, "x holds a row a place, (P, " + String(gd) + ")")
    var count = x.dims[0]
    if not held.given() or held.rank() != 1 or held.count() != count:
        raise _refused(who, "x_cells holds the number of the cell of each of the " + String(count) + " places")
    fem_sized(who, count * form.locals * 3)
    var at = form.r.taken(x)
    form.r.step[FE_CHECK_NUMBERS](count * gd, count * gd, at)
    var cells = form.r.take(held.address, count, held_there)
    form.r.step[FE_CHECK_INDEX](count, 2 * count, cells, 1, form.r.get(FQ_CELLS_N))
    form.room_for(count)
    var inside = form.r.m.take_words(3 * count)
    form.step[FV_LOCATE](count, 4096 * count, at, cells, inside)
    return _Places(count, cells, inside)


def evaluate[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("evaluate")
    var form = form_opened[W](a, q, who, True)
    var u = form_taken(form, a, q, who, _A_STATE, String("u"))
    var found = _placed(form, a, q, who)
    var gd = form.spec[FG_GD]
    var comps = form.spec[FG_COMPS]
    var count = found.count
    var values = form.r.numbers(count * comps)
    var slopes = form.r.numbers(count * comps * gd)
    form.step[FV_VALUES](count, 256 * count * form.locals, u, found.cells, found.inside, values, slopes)
    _checked(form.r, who)
    var names: List[String] = [String("values"), String("gradients")]
    var dtypes: List[Int] = [stepper_dtype[W](), stepper_dtype[W]()]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(form.r.lent)
    _put(form.r, fields, answers, 0, [count, comps], FemPart(values, count * comps), stepper_dtype[W]())
    _put(form.r, fields, answers, 1, [count, comps, gd], FemPart(slopes, count * comps * gd), stepper_dtype[W]())
    answers.give(fields)
    return fields.mint()


def evaluate_vjp(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The gradient of grad . values in u, x and the mesh. Of a float32 call."""
    var who = String("evaluate_vjp")
    var form = form_opened[DType.float32](a, q, who, True)
    var u = form_taken(form, a, q, who, _A_STATE, String("u"))
    var found = _placed(form, a, q, who)
    var gd = form.spec[FG_GD]
    var count = found.count
    var g = _arr(a, q, _A_GRAD)
    var g_there = on_device_array(g)
    var wanted = count * form.spec[FG_COMPS]
    if not g.given() or g.count() != wanted:
        raise _refused(who, "grad holds one number for each of the " + String(wanted) + " values, not " + String(g.count() if g.given() else 0))
    var g_at = form.r.take(g.address, wanted, g_there)
    form.r.step[FE_CHECK_NUMBERS](wanted, wanted, g_at)
    # to the unknowns
    var many = count * form.locals
    var values = form.r.m.take_words(many)
    var rows = form.r.m.take_ints(many)
    var columns = form.r.zeros(many)
    form.step[FV_TO_UNKNOWNS](count, 256 * many, g_at, found.cells, found.inside, values, rows)
    var u_bar = form.r.narrow(form.r._dense(_At(many, rows, columns, values), form.unknowns), form.unknowns)
    # to the places and the map's nodes
    many = count * form.spec[FG_NG] * gd
    var x_bar = form.r.m.take_ints(count * gd)
    values = form.r.m.take_words(many)
    rows = form.r.m.take_ints(many)
    columns = form.r.zeros(many)
    form.step[FV_TO_PLACES](count, 256 * many, g_at, found.cells, found.inside, u, x_bar, values, rows)
    var order = form.geometry_nodes * gd
    var map_bar = form.r.narrow(form.r._dense(_At(many, rows, columns, values), order), order)
    _checked(form.r, who)
    var names: List[String] = [String("u"), String("x"), String("points"), String("geometry")]
    var dtypes: List[Int] = [FN_F32, FN_F32, FN_F32, FN_F32]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(form.r.lent)
    var shape = _arr(a, q, _A_GEOMETRY)
    var none = FemPart(0, 0)
    _bar(form.r, fields, answers, 0, _arr(a, q, _A_STATE).dims, u_bar)
    _bar(form.r, fields, answers, 1, _arr(a, q, _A_X).dims, FemPart(x_bar, count * gd))
    _bar(form.r, fields, answers, 2, _arr(a, q, _A_POINTS).dims, none if shape.given() else map_bar)
    _bar(form.r, fields, answers, 3, shape.dims, map_bar if shape.given() else none)
    answers.give(fields)
    return fields.mint()
