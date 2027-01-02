# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE A SOLUTION IS WRONG, AND WHICH CELLS TO CUT (lane S12, 2027-01-01): fem.estimate_error, an indicator a cell by the residual of the strong equation
or by a recovered gradient (fem/error_cells.mojo states both), and fem.mark_cells, W. Doerfler's choice (SIAM J. Numer. Anal. 33 (1996) 1106): the
fewest cells that hold the part theta of the sum of the squares.

THE CHOICE ON THE DEVICE. The cells are sorted by their size, the largest first, equal ones in their order; the squares are added in runs, the runs' sums
again (fem/run.mojo `_fold`'s order). The host goes down that tree: of the sums at the top it reads those of one run, finds the one in which the part
is reached and reads the run under it, FE_RUN numbers a level and no array of the cells.

THE MARGIN of the choice (`_margin`, where it is asked for alone): the choice is a step function of the errors. The set is the first m of the sorted cells, so
it changes where a cell that is left passes the last one taken, or where the sum of the first m - 1 squares reaches the part asked, or that of the first
m no longer does. A gradient taken with the marked cells held is exact until one of those happens.

CARE: once a call; a launch set an axis for the divergence. No state."""
from core.d64_words import D64, dadd, ddiv, dge, dgt, dmul, dsqrt, dsub, dv, dw
from core.device_lent import LentAnswers, on_device_array
from core.fn_entry_kit import FN_F64, FN_I32, FnIntPtr, FnResult, fn_lent
from core.fn_f5_shared import F5FloatPtr
from core.member_dtypes import MEMBER_I32
from fem.fem_entry import (
    _A_ARGS, _A_FIELDS, _A_GRAD, _A_STATE, _F_THETA, _Q_BOUNDARY_PROGRAM, _Q_METHOD, _Q_PROGRAM, _arr, _checked, _put, _refused,
)
from fem.form_entry import form_number, form_opened, form_taken
from fem.form_program import PV_ALONG, PV_VALUES
from fem.form_run import FormPart, FormRunOf
from fem.form_words import (
    FG_GD, FG_PART, FP_BETWEEN, FP_BOUNDARY, FP_CELLS, FT_COLS, FT_WORDS, FX_ALONG_AXIS, FX_BOUNDARY_JUMP, FX_CELL_SUM, FX_DIVIDE,
    FX_JUMP, FX_KEY, FX_MARK, FX_NODE_SLOPES, FX_RECOVERED, FX_ROOT, FX_SQUARES, FX_TRACE,
)
from fem.reference import FK_INTERVAL, fem_element
from fem.run import FemPart, FemRun
from fem.words import FE_CHECK_NUMBERS, FE_FOLD, FE_RUN, FQ_CELLS_N, FQ_KIND
from formats.sparse_make_run import _At
from optimize.stepper_call import stepper_dtype

comptime _RESIDUAL = 0  # method (the schema's codes)
comptime _RECOVERY = 1


struct CellErrors(Movable):
    """eta^2 of every cell, and what it was made from, in the arena: of the residual the answers' moves along the axes and the cells' program on the facets
    between cells and on the boundary's; of the recovered gradient the nodes' places, the places of the sums over the cells at a node, and those sums divided."""
    var squares: Int         # word at
    var moved: Int           # at
    var between: FormPart
    var boundary: FormPart
    var places: Int          # word at
    var rows: Int            # at: `entries` rows, their columns behind them
    var entries: Int
    var table: Int           # word at

    def __init__(out self):
        self.squares = 0
        self.moved = 0
        self.between = FormPart()
        self.boundary = FormPart()
        self.places = 0
        self.rows = 0
        self.entries = 0
        self.table = 0


def cell_errors[W: DType, //](mut form: FormRunOf[W], u: Int, who: String) raises -> CellErrors:
    """eta^2 of every cell by the residual."""
    var found = CellErrors()
    var gd = form.spec[FG_GD]
    var cells = form.r.get(FQ_CELLS_N)
    var one = form.parts[FP_CELLS].copy()
    if not one.asked or form.spec[FG_PART + FP_CELLS * FT_WORDS + FT_COLS] != 1 + gd:
        raise _refused(who, "method='residual' reads the flux: a program that answers a row a component, [f0, f1]")
    form.pairs()
    var pairs = form.parts[FP_BETWEEN].items
    var edge = form.parts[FP_BOUNDARY].items if form.parts[FP_BOUNDARY].asked else 0
    _checked(form.r, who)
    form.room_for(max(cells, max(pairs, edge)))
    form.evaluate(u)
    var count = cells + 2 * pairs + edge
    var values = form.r.m.take_words(count)
    var rows = form.r.m.take_ints(2 * count)
    # in the cells: f0 less the divergence of f1
    var answers = cells * one.nq * one.outs
    var along = form.r.numbers(cells * one.nq * one.width)
    var moved = form.r.numbers(gd * answers)
    for k in range(gd):  # driver-loop: over the axes
        form.step[FX_ALONG_AXIS](cells, cells * one.nq * 4096, u, along, k)
        form.sweep[PV_ALONG](one.copy(), moved + k * answers, along)
    form.step[FX_CELL_SUM](cells, cells * one.nq * 512, one.answers, moved, values, rows, rows + count, answers)
    found.moved = moved
    # on the facets: the cells' program at their points, from each side
    if pairs > 0:
        var trace = _traced(form, form.parts[FP_BETWEEN].nq, 2 * pairs)
        form.step[FX_TRACE + FP_BETWEEN](pairs, pairs * trace.nq * 2048, u, trace.inputs)
        form.sweep[PV_VALUES](trace.copy(), trace.answers)
        form.step[FX_JUMP](pairs, pairs * trace.nq * 1024, trace.answers, values + cells, rows + cells, rows + count + cells, -1, 1)
        found.between = trace^
    if edge > 0:
        var trace = _traced(form, form.parts[FP_BOUNDARY].nq, edge)
        form.step[FX_TRACE + FP_BOUNDARY](edge, edge * trace.nq * 2048, u, trace.inputs)
        form.sweep[PV_VALUES](trace.copy(), trace.answers)
        var first = cells + 2 * pairs
        form.step[FX_BOUNDARY_JUMP](edge, edge * trace.nq * 1024, trace.answers, values + first, rows + first, rows + count + first,
                                    form.parts[FP_BOUNDARY].answers, form.spec[FG_PART + FP_BOUNDARY * FT_WORDS + FT_COLS])
        found.boundary = trace^
    found.squares = form.r._dense(_At(count, rows, rows + count, values), cells)
    return found^


def _traced[W: DType, //](mut form: FormRunOf[W], nq: Int, items: Int) raises -> FormPart:
    """The cells' program over `items` sides of facets, nq points each: room for its inputs and answers."""
    var one = form.parts[FP_CELLS].copy()
    one.items = items
    one.nq = nq
    var inputs = form.r.numbers(items * nq * one.width)
    var answers = form.r.numbers(items * nq * one.outs)
    var scratch = form.r.numbers(items * 2 * one.slots)
    one.inputs = inputs
    one.answers = answers
    one.scratch = scratch
    return one^


def recovered_errors[W: DType, //](mut form: FormRunOf[W], u: Int) raises -> CellErrors:
    """eta^2 of every cell by the recovered gradient."""
    var found = CellErrors()
    var gd = form.spec[FG_GD]
    var cells = form.r.get(FQ_CELLS_N)
    form.room_for(cells)
    var places = List[UInt64]()
    for f in range(len(form.degrees)):  # small-loop(the fields)
        var el = fem_element(form.r.get(FQ_KIND), form.degrees[f])
        places.extend(Span(el.places))
    var places_at = form.r.put_words(places^)
    var cols = 1 + gd
    var count = cells * form.locals * cols
    var values = form.r.m.take_words(count)
    var rows = form.r.m.take_ints(2 * count)
    form.step[FX_NODE_SLOPES](cells, count * 2048, u, values, rows, rows + count, places_at)
    var table = form.r._dense(_At(count, rows, rows + count, values), form.unknowns * cols)
    form.step[FX_DIVIDE](form.unknowns, 4 * form.unknowns * cols, table, cols)
    var squares = form.r.m.take_words(cells)
    form.step[FX_RECOVERED](cells, cells * form.parts[FP_CELLS].nq * 2048, u, table, squares)
    found.squares = squares
    found.places = places_at
    found.rows = rows
    found.entries = count
    found.table = table
    return found^


def recovery_asked(a: FnIntPtr, q: FnIntPtr, who: String) raises -> Bool:
    """Whether the estimate is the recovered gradient's; what the method does not read is refused."""
    var method = q[unsafe_offset=_Q_METHOD]
    if method == _RESIDUAL and q[unsafe_offset=_Q_PROGRAM] == 0:
        raise _refused(who, "method='residual' needs program; method='recovery' reads u alone")
    if method == _RECOVERY and (q[unsafe_offset=_Q_PROGRAM] != 0 or q[unsafe_offset=_Q_BOUNDARY_PROGRAM] != 0 or a[unsafe_offset=_A_ARGS] != 0
                                or a[unsafe_offset=_A_FIELDS] != 0):
        raise _refused(who, "program, boundary_program, fields and args are read by method='residual' alone: 'recovery' reads u and the mesh")
    return method == _RECOVERY


def estimate_error[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("estimate_error")
    var recovered = recovery_asked(a, q, who)
    var form = form_opened[W](a, q, who, recovered)
    var u = form_taken(form, a, q, who, _A_STATE, String("u"))
    var squares = 0
    if recovered:
        squares = recovered_errors(form, u).squares
    else:
        squares = cell_errors(form, u, who).squares
    var cells = form.r.get(FQ_CELLS_N)
    var eta = form.r.numbers(cells)
    form.step[FX_ROOT](cells, 16 * cells, squares, eta)
    var total = form.r.m.take_words(1)
    form.r._fold(squares, cells, 1, 0, total)
    var sum = form.r.m.run.words(total, 1)[0]
    _checked(form.r, who)
    var names: List[String] = [String("eta"), String("total")]
    var dtypes: List[Int] = [stepper_dtype[W](), stepper_dtype[W]()]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(form.r.lent)
    _put(form.r, fields, answers, 0, [cells], FemPart(eta, cells), stepper_dtype[W]())
    answers.give(fields)
    form_number[W](fields.alloc(1, List[Int]()), dv(dsqrt(sum)))
    return fields.mint()


def mark_cells(a: FnIntPtr, q: FnIntPtr, f: F5FloatPtr) raises -> Int:
    var who = String("mark_cells")
    var theta = f[unsafe_offset=_F_THETA]
    if not (theta > 0.0 and theta <= 1.0):
        raise _refused(who, "theta is above 0 and at most 1, got " + String(theta))
    var eta = _arr(a, q, _A_GRAD)
    var there = on_device_array(eta)
    if not eta.given() or eta.rank() > 1 or eta.count() < 1:
        raise _refused(who, "eta holds one number a cell, as fem.estimate_error answers it")
    var n = eta.count()
    var el = fem_element(FK_INTERVAL, 1)
    var r = FemRun(el, el, 1, 0)
    var at = r.take(eta.address, n, there)
    r.step[FE_CHECK_NUMBERS](n, n, at)
    _checked(r, who)
    var key = r.m.take_words(n)
    r.step[FX_KEY](n, n, at, key)
    var order = r.m.order(key, n)
    # the tree of sums: level 0 the squares in that order, then the sums of FE_RUN of the level before
    var levels = List[Int]()
    var counts = List[Int]()
    var squares = r.m.take_words(n)
    r.step[FX_SQUARES](n, 4 * n, at, order, squares)
    levels.append(squares)
    counts.append(n)
    while counts[len(counts) - 1] > FE_RUN:  # driver-loop: over the rounds of the fold
        var many = counts[len(counts) - 1]
        var runs = (many + FE_RUN - 1) // FE_RUN
        var sums = r.m.take_words(runs)
        r.step[FE_FOLD](runs, 2 * many, levels[len(levels) - 1], many, sums, 1, 0)
        levels.append(sums)
        counts.append(runs)
    var top = r.m.run.words(levels[len(levels) - 1], counts[len(counts) - 1])
    var whole = dw(0.0)
    for k in range(len(top)):  # small-loop(one run of sums)
        whole = dadd(whole, top[k])
    var asked = dmul(dw(theta), whole)
    var reached = dw(0.0)  # what the cells before `first` hold
    var first = 0
    for level in range(len(levels) - 1, -1, -1):  # driver-loop: over the levels of the tree, down
        var here = top.copy()
        if level < len(levels) - 1:
            here = r.m.run.words(levels[level] + first, min(FE_RUN, counts[level] - first))
        var k = 0
        while k + 1 < len(here) and not dge(dadd(reached, here[k]), asked):  # small-loop(one run of sums)
            reached = dadd(reached, here[k])
            k += 1
        first += k
        if level > 0:
            first *= FE_RUN
    var taken = min(first + 1, n) if dgt(whole, dw(0.0)) else 0  # (no error anywhere: nothing to cut)
    var marked = r.m.take_ints(n)
    # (the whole of the sum is held by all cells with an error, those too whose squares its last digit does not show)
    r.step[FX_MARK](n, n, order, n if theta == 1.0 else taken, marked, at)
    var names: List[String] = [String("marked")]
    var dtypes: List[Int] = [FN_I32]
    var wanted = q[unsafe_offset=_Q_METHOD] != 0  # (return_margin: fem/table_entry.mojo)
    var margin = List[Float64]()
    if wanted:
        names.append(String("margin"))
        dtypes.append(FN_F64)
        margin = _margin(r, squares, n, first, reached, asked, whole, theta == 1.0)
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(r.lent)
    _put(r, fields, answers, 0, [n], FemPart(marked, n), MEMBER_I32)
    answers.give(fields)
    if wanted:
        fn_lent[DType.float64](fields.alloc(1, [2]), 2).copy_from(Span(margin))
    return fields.mint()


def _margin(mut r: FemRun, squares: Int, n: Int, last: Int, before: D64, asked: D64, whole: D64, every: Bool) raises -> List[Float64]:
    """How far the choice is from another one, each number 0 or above and a part of the whole: [the least error taken less the largest one left, over the
    total error; how far the sum of the squares taken is from ending a cell sooner or later, over the sum of all]. `squares` the sorted squares' word
    at, `last` the place of the last cell taken, `before` what the cells before it hold; `every`: theta is 1, and the last is the last with an
    error: the second number is its part of the sum, or 0 where a cell without an error is left. No cell left: the first is the least error taken.
    The host reads two of the squares, and of `every` one a halving of the cells.

    WHY BOTH ABOVE 2 |d| KEEP THE SET, d the change of the vector p = eta / total (of length 1 before and after): a taken and a left cell come nearer by
    at most sqrt 2 |d|; and a sum of p^2 over any set of cells moves by at most |d| (|p| + |p'|) = 2 |d|."""
    var margin: List[Float64] = [0.0, 0.0]
    if not dgt(whole, dw(0.0)):
        return margin^
    var place = last
    if every:
        var low = 0
        var high = n  # (the first square, the largest, is above 0)
        while high - low > 1:  # driver-loop: over the halvings of the sorted cells
            var middle = (low + high) // 2
            if dgt(r.m.run.words(squares + middle, 1)[0], dw(0.0)):
                low = middle
            else:
                high = middle
        place = low
    var held = r.m.run.words(squares + place, min(2, n - place))
    var mine = held[0]
    var left = held[1] if len(held) > 1 else dw(0.0)
    margin[0] = dv(ddiv(dsub(dsqrt(mine), dsqrt(left)), dsqrt(whole)))
    var slack = mine
    if every:  # (no part is asked for)
        if place + 1 < n:  # (a cell without an error is left, and is taken as soon as it has one)
            slack = dw(0.0)
    else:
        slack = dsub(asked, before)
        var over = dsub(dadd(before, mine), asked)
        if dgt(slack, over):
            slack = over
        if dgt(dw(0.0), slack):  # (the runs' sums round otherwise than the sum of their cells)
            slack = dw(0.0)
    margin[1] = dv(ddiv(slack, whole))
    return margin^
