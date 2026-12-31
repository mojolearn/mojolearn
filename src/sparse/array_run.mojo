# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PLANS OF AN OPERATION ON SPARSE MATRICES (lane w1238, 2026-12-31), over the steps of sparse/array_body.mojo and the one
conversion of formats/sparse_make_run.mojo. A plan sends the matrices' arrays once, runs its steps on the column, and reads back
the counts it needs for the next step and the answer.

TWO FORMS a plan works in, whatever the format given:
  cells     every number stored, in stored order, with its row and its column (a table of diagonals has cells outside the matrix,
            whose column is -1; a block has zeros)
  lines     the canonical entries: by row (or by column), ascending across it, one a place. A csr or csc matrix that has them so
            already is read as it is; any other is sorted, a stable sort by a whole-number key, so equal places keep their order
THE ANSWER takes the format its type has (`Lines` in the order it is in, or `SparseMaker.answer`).

ON THE DEVICE (audit w1238a). What a session has there is copied into the arena there (`Made.there`, `Numbers.there`,
`Positions.there`), and the answer of a plan that was given one such array stays (`Made.stays`): no array crosses. A plan reads back
the counts that size its next step, the offsets of the diagonals it makes, and one word of a check.

WHAT REPEATS. Entries stored twice at one place are added, in the order they are stored; the csr and csc answers are canonical.
CARE: once per call; no plan loops over a matrix' numbers on the host but the one check that its lines ascend. No state."""
from core.device_lent import words_home
from core.fn_entry_kit import FN_I32, FN_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.step_run import StepInts
from formats.sparse_lent import LP_COL, LP_ROW, Numbers
from formats.sparse_make_body import (
    KEEP_NONZERO, KEEP_VALID, MK_DENSE_CELL, MK_KEY_LINE, MK_LINES_OF, MK_MOST, MK_SPREAD, MK_ZERO_INTS, MK_ZERO_WORDS, scan_room,
)
from formats.sparse_make_run import (
    _At, Entries, Made, Place, SP_BSR, SP_COO, SP_CSC, SP_CSR, SP_DIA, SparseMaker, count_checked, given, lent_room, shape_checked,
)
from formats.sparse_values import values_dtype_is_real
from sparse.array_body import (
    AR_ADD, AR_BSR_CELL, AR_COMPARE, AR_COMPARE_AT, AR_COUNT, AR_COUNTED, AR_CROP, AR_DENSE, AR_DIA_CELL, AR_DIAGONAL, AR_DIVIDE,
    AR_DIVIDED, AR_EXPAND, AR_FIND, AR_FUNCTION, AR_LAST, AR_LINE_ARGMAX, AR_LINE_ARGMIN, AR_LINE_SUM, AR_MAXIMUM, AR_MINIMUM, AR_MULTIPLY,
    AR_NARROW, AR_NONZERO, AR_OVER_ONE, AR_PAIR, AR_PICK, AR_PRODUCT_PULL, AR_RESHAPE, AR_RUN, AR_RUN_ARGMAX, AR_RUN_ARGMIN, AR_RUN_SUM,
    AR_SCALE, AR_SPREAD, AR_STARTS, AR_SUBTRACT, AR_TERM, AR_WHOLE, AR_WHOLE_POWER, AR_WRAPPED, CMP_EQUAL, CMP_GREATER_EQUAL,
    CMP_LESS_EQUAL, ArrayBody,
)

comptime ArrayMaker = SparseMaker[ArrayBody]
comptime COMPARISONS = 6


struct Lines(ImplicitlyCopyable, Movable):
    """The canonical entries by line: where the lines' offsets, the entries' rows, their columns and values stand."""
    var e: _At
    var pointers: Int
    var by_column: Bool

    def __init__(out self, e: _At, pointers: Int, by_column: Bool):
        self.e = e
        self.pointers = pointers
        self.by_column = by_column

    def across(self) -> Int:
        """Where the places across a line stand: the columns, or by column the rows."""
        return self.e.row if self.by_column else self.e.col


struct Positions(Movable):
    """Positions along an axis of `bound`: the host's, counted from its start and checked (sparse/array_entry.mojo `_positions`), or
    `count` of them at a device address in the dtype `given`, which the plan counts and checks there."""
    var here: List[Int32]
    var there: Int
    var given: Int
    var count: Int
    var bound: Int
    var name: String

    def __init__(out self, var here: List[Int32], there: Int, given: Int, count: Int, bound: Int, var name: String):
        self.here = here^
        self.there = there
        self.given = given
        self.count = count
        self.bound = bound
        self.name = name^


def positions_at(mut m: ArrayMaker, p: Positions, sent: Int) raises -> Int:
    """Where the positions stand: at `sent`, or the device's, a negative one counted from the axis' end."""
    if p.there == 0 or p.count == 0:
        return sent
    var at: Int
    if p.given == FN_I32:
        at = m.lend_ints(p.there, p.count)
    else:
        # (a number outside an int32 is outside every axis: it is cut to one that is not one of 0 .. bound - 1)
        var wide = m.lend_words(p.there, p.count, FN_I64, FN_I64)
        at = m.take_ints(p.count)
        m.run.run[AR_NARROW](p.count, 2 * p.count, StepInts(wide, at))
    var flag = m.take_ints(1)
    m.run.run[MK_ZERO_INTS](1, 1, StepInts(flag))
    m.run.run[AR_WRAPPED](p.count, 2 * p.count, StepInts(at, p.bound, flag, p.count))
    var wrong = Int(m.run.ints(flag, 1)[0])
    if wrong != 0:
        var first = p.count - wrong
        var number = Int(words_home[DType.int32](p.there + 4 * first, 1)[0]) if p.given == FN_I32 else Int(
            words_home[DType.int64](p.there + 8 * first, 1)[0])
        raise Error("IndexError: " + p.name + " index (" + String(number) + ") out of range")
    return at


def _as_many(mut m: ArrayMaker, at: Int, have: Int, count: Int) raises -> Int:
    """`count` whole numbers: those at `at`, or the one there as often."""
    if have == count:
        return at
    var made = m.take_ints(count)
    m.run.run[AR_SPREAD](count, count, StepInts(at, made))
    return made


def cells(mut m: ArrayMaker, p: Place) raises -> _At:
    """The numbers stored, as cells (module note); of a dense matrix on the device those that are not zero."""
    if p.numbers == 0 or (p.format != SP_DIA and p.format != SP_BSR):
        return m.arrived(p)
    var row = m.take_ints(2 * p.numbers)
    if p.format == SP_DIA:
        m.run.run[AR_DIA_CELL](p.numbers, 4 * p.numbers, StepInts(p.width, p.rows, p.cols, p.offsets, row, row + p.numbers))
        return _At(p.numbers, row, row + p.numbers, p.value)
    var blocks = p.numbers // (p.height * p.width)
    var lines = m.take_ints(blocks)
    m.run.run[MK_LINES_OF](blocks, 20 * blocks, StepInts(p.pointers, p.rows // p.height, lines))
    m.run.run[AR_BSR_CELL](p.numbers, 6 * p.numbers, StepInts(lines, p.minor, p.height, p.width, row, row + p.numbers))
    return _At(p.numbers, row, row + p.numbers, p.value)


def entries(mut m: ArrayMaker, p: Place) raises -> _At:
    """The cells that are entries: of a table of diagonals those inside the matrix that are not zero, as the reference reads
    one; of every other format all of them."""
    var e = cells(m, p)
    if p.format == SP_DIA and e.count > 0:
        e = m.kept(e, KEEP_VALID)
        e = m.kept(e, KEEP_NONZERO)
    return e


def ordered(mut m: ArrayMaker, e: _At, rows: Int, cols: Int, by_column: Bool = False) raises -> Lines:
    """Entries as lines."""
    var major = cols if by_column else rows
    if e.count == 0:
        var starts = m.take_ints(major + 1)
        m.run.run[MK_ZERO_INTS](major + 1, major + 1, StepInts(starts))
        return Lines(e, starts, by_column)
    var made = m.lines(e, major, rows if by_column else cols, by_column)
    return Lines(made[0], made[1], by_column)


def lines(mut m: ArrayMaker, p: Place, by_column: Bool = False) raises -> Lines:
    """A matrix as lines: as it is where it stands so."""
    if p.canonical and p.format == (SP_CSC if by_column else SP_CSR):
        return Lines(cells(m, p), p.pointers, by_column)
    var e = entries(m, p)
    return ordered(m, e, p.rows, p.cols, by_column)


def lines_only(mut m: ArrayMaker, p: Place) raises -> Lines:
    """`lines` by row for a step that reads no entry's row: a canonical csr matrix makes nothing."""
    if p.canonical and p.format == SP_CSR:
        return Lines(_At(p.numbers, 0, p.minor, p.value), p.pointers, False)
    return lines(m, p)


def answer_of(mut m: ArrayMaker, l: Lines, rows: Int, cols: Int, format: Int, height: Int = 0, width: Int = 0) raises -> Made:
    """Lines as a matrix of the format: a csr (by row) or csc (by column) one and a coo one as they stand."""
    if format == SP_COO:
        return m.answer(l.e, rows, cols, SP_COO)
    if format != (SP_CSC if l.by_column else SP_CSR):
        return m.answer(l.e, rows, cols, format, height, width)
    var made = m.opened(format, rows, cols)
    m.lined(made, l.pointers, (cols if l.by_column else rows) + 1, l.across(), l.e)
    m.settled()
    return made^


def numbers_of(mut m: ArrayMaker, at: Int, count: Int, dtype: Int) raises -> Numbers:
    """The end of a plan that answers numbers alone. Waits."""
    var made = m.give_numbers(at, count, dtype)
    m.settled()
    return made^


def opened(a: Made, real: Bool, mut p: Place, numbers: Bool = True) raises -> ArrayMaker:
    """The arena of one matrix, and room for what most plans make of it. Not `numbers`: a plan that reads its places alone."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    p = given(a, ints, words)
    var more = lent_room(a)
    var m = ArrayMaker(ints^, words^, 4 * p.numbers + more, p.numbers + more, real)
    m.lent(a, p, numbers)
    return m^


def opened(a: Made, b: Made, real: Bool, mut p: Place, mut q: Place) raises -> ArrayMaker:
    var ints = List[Int32]()
    var words = List[UInt64]()
    p = given(a, ints, words)
    q = given(b, ints, words)
    var more = lent_room(a) + lent_room(b)
    var m = ArrayMaker(ints^, words^, 4 * (p.numbers + q.numbers) + more, p.numbers + q.numbers + more, real)
    m.lent(a, p)
    m.lent(b, q)
    return m^


struct LineOrder(Movable):
    """The numbers of a matrix taken by line, none added to another: where the lines' offsets, each one's place across its line, and
    which number of the stored ones it is stand in the arena they were made in, which this owns."""
    var arena: ArrayMaker
    var pointers: Int
    var across: Int
    var order: Int

    def __init__(out self, var arena: ArrayMaker, pointers: Int, across: Int, order: Int):
        self.arena = arena^
        self.pointers = pointers
        self.across = across
        self.order = order

    def address(mut self, at: Int) -> Int:
        return places_address(self.arena, at)


def places_address(mut m: ArrayMaker, at: Int) -> Int:
    """The address of int32 word `at` of an arena, on the column it is on. The arena is named after the last read through it."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return Int(m.run.i.unsafe_ptr()) + 4 * at
    else:
        return Int(m.run.on_i[0].unsafe_ptr()) + 4 * at


def line_order(a: Made, by_column: Bool) raises -> LineOrder:
    """The stored numbers by row (by column), ascending across it, equal places in stored order. Reads the places alone: `a` may
    come without its numbers. Not of a table of diagonals, whose cells need not be in the matrix."""
    var major = a.cols if by_column else a.rows
    var p = Place(0, 0, 0)
    var m = opened(a, True, p, False)
    var starts = m.take_ints(major + 1)
    if p.numbers == 0:
        m.run.run[MK_ZERO_INTS](major + 1, major + 1, StepInts(starts))
        return LineOrder(m^, starts, starts, starts)
    var e = cells(m, p)
    var minor = a.rows if by_column else a.cols
    var key = m.take_words(e.count)
    m.run.run[MK_KEY_LINE](e.count, 2 * e.count,
                           StepInts(e.col if by_column else e.row, e.row if by_column else e.col, minor, key))
    var order = m.order(key, e.count)
    var across = m.take_ints(e.count)
    m.run.run[AR_PICK](e.count, 2 * e.count, StepInts(e.row if by_column else e.col, order, across))
    m.run.run[AR_STARTS](major + 1, 64 * (major + 1), StepInts(key, order, minor, starts, e.count))
    return LineOrder(m^, starts, across, order)


# ---------------------------------------------------------------- one matrix


def converted(a: Made, real: Bool, format: Int, sorted: Bool = False, height: Int = 0, width: Int = 0) raises -> Made:
    """The matrix in another format; `sorted`: a coo answer by row and then by column, one entry a place."""
    var p = Place(0, 0, 0)
    var m = opened(a, real, p)
    if (format == SP_CSR or format == SP_CSC or format == SP_COO) and (format != SP_COO or sorted):
        return answer_of(m, lines(m, p, format == SP_CSC), a.rows, a.cols, format)
    var e = entries(m, p)
    return m.answer(e, a.rows, a.cols, format, height, width)


def turned(a: Made, real: Bool) raises -> Made:
    """The transpose: a csr matrix' arrays read as a csc one's and the reverse, a coo one's rows and columns exchanged, a table of
    diagonals and blocks made again. Arrays on the device are still `a`'s: its owner outlives the answer's last use."""
    var made = Made(a.format, a.cols, a.rows)
    made.stays = a.stays
    made.dtype = a.dtype
    if a.format == SP_COO:
        made.row = a.col.copy()
        made.col = a.row.copy()
        made.data = a.data.copy()
        made.data_shape = a.data_shape.copy()
        made.there = a.there
        made.there.put(LP_ROW, a.there.col, a.there.n_col)
        made.there.put(LP_COL, a.there.row, a.there.n_row)
        return made^
    if a.format == SP_CSR or a.format == SP_CSC:
        made.format = SP_CSC if a.format == SP_CSR else SP_CSR
        made.indices = a.indices.copy()
        made.indptr = a.indptr.copy()
        made.data = a.data.copy()
        made.data_shape = a.data_shape.copy()
        made.there = a.there
        return made^
    var p = Place(0, 0, 0)
    var m = opened(a, real, p)
    var e = entries(m, p)
    var other = _At(e.count, e.col, e.row, e.value)
    if a.format == SP_BSR:
        return m.answer(other, a.cols, a.rows, SP_BSR, a.data_shape[2], a.data_shape[1])
    return m.answer(other, a.cols, a.rows, SP_DIA)


def without_zeros(a: Made, real: Bool) raises -> Made:
    """`eliminate_zeros`, in the matrix' own format: a block goes only when all of it is zero."""
    var p = Place(0, 0, 0)
    var m = opened(a, real, p)
    var e = entries(m, p)
    e = m.kept(e, KEEP_NONZERO)
    if a.format == SP_COO:
        return m.answer(e, a.rows, a.cols, SP_COO)
    if a.format == SP_BSR and e.count > 0:
        return m.answer(e, a.rows, a.cols, SP_BSR, a.data_shape[1], a.data_shape[2])
    return m.answer(e, a.rows, a.cols, a.format)


def nonzero_places(a: Made, real: Bool) raises -> Made:
    """`nonzero`: the rows and the columns of the numbers stored that are not zero, in stored order, as a coo matrix' places."""
    var p = Place(0, 0, 0)
    var m = opened(a, real, p)
    var e = entries(m, p)
    e = m.kept(e, KEEP_NONZERO)
    var made = m.opened(SP_COO, a.rows, a.cols)
    m.give_places(made, LP_ROW, e.row, e.count)
    m.give_places(made, LP_COL, e.col, e.count)
    m.settled()
    return made^


def _table(mut m: ArrayMaker, l: Lines, count: Int, cols: Int) raises -> Int:
    """Where the dense matrix of the lines stands, `count` words by rows."""
    var table = m.take_words(count)
    m.run.run[MK_ZERO_WORDS](count, count, StepInts(table))
    m.run.run[AR_DENSE](l.e.count, 4 * l.e.count, StepInts(l.e.row, l.e.col, l.e.value, table, cols))
    return table


def dense(a: Made, real: Bool) raises -> Numbers:
    """`toarray`: rows x columns, by rows; entries at one place added."""
    count_checked("toarray", a.rows * a.cols)
    var p = Place(0, 0, 0)
    var m = opened(a, real, p)
    var l = lines(m, p)
    return numbers_of(m, _table(m, l, a.rows * a.cols, a.cols), a.rows * a.cols, a.dtype)


def _alone(a: Made, real: Bool, mut at: Int) raises -> ArrayMaker:
    """The arena of the matrix' numbers alone, which stand at `at`, with room for as many answers."""
    var n = a.numbers()
    var m = ArrayMaker(List[Int32](), a.data.copy(), 0, 2 * n if a.there.data != 0 else n, real)
    m.stays = a.stays
    m.dtype = a.dtype
    at = m.lend_words(a.there.data, n, a.there.given, a.dtype) if a.there.data != 0 else 0
    return m^


def mapped[STEP: Int](a: Made, real: Bool, dtype: Int, word: Int = 0) raises -> Numbers:
    """A step of the numbers alone (AR_ABS .. AR_DIVIDED, a function) over the matrix' own, in its stored order, as numbers of
    `dtype`."""
    var at = 0
    var m = _alone(a, real, at)
    var n = a.numbers()
    var into = m.take_words(n)
    if real:
        m.run.run[STEP](n, 8 * n, StepInts(at, into, word))
    else:
        comptime if STEP >= AR_FUNCTION:
            raise Error("RuntimeError: mojolearn core: a function of float64 numbers over whole ones")
        else:
            m.run.run[STEP + AR_WHOLE](n, 8 * n, StepInts(at, into, word))
    return numbers_of(m, into, n, dtype)


def recast_there(a: Made) raises -> Made:
    """The matrix with its numbers, which lie on the device in another dtype, in `a.dtype`."""
    var at = 0
    var m = _alone(a, values_dtype_is_real(a.dtype), at)
    return with_numbers(a, numbers_of(m, at, a.numbers(), a.dtype))


def greatest_there(address: Int, count: Int) raises -> Int:
    """The greatest of `count` int32 numbers at a device address, or 0 where all are below it."""
    var m = ArrayMaker(List[Int32](), List[UInt64](), count + 1, 0, True)
    var at = m.lend_ints(address, count)
    var most = m.take_ints(1)
    m.run.run[MK_ZERO_INTS](1, 1, StepInts(most))
    m.run.run[MK_MOST](count, count, StepInts(at, most))
    return Int(m.run.ints(most, 1)[0])


def powered_below(a: Made, n: Int, dtype: Int) raises -> Numbers:
    """The matrix' float64 numbers to the whole power -n, n >= 1: 1 over the products. A stored zero answers an infinity."""
    var at = 0
    var m = _alone(a, True, at)
    var count = a.numbers()
    var into = m.take_words(count)
    m.run.run[AR_WHOLE_POWER](count, 8 * count, StepInts(at, into, n))
    m.run.run[AR_OVER_ONE](count, 4 * count, StepInts(into))
    return numbers_of(m, into, count, dtype)


def scaled(a: Made, other: Numbers, down: Int, across: Int, divide: Bool, real: Bool) raises -> Made:
    """Each entry times (divided by) the number of `other` at its place: `down` and `across` are its words between two rows and two
    columns, 0 along an axis it repeats. In the matrix' own format and pattern."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var sent = len(words)
    words.extend(Span(other.words))
    var more = lent_room(a)
    var m = ArrayMaker(ints^, words^, 4 * p.numbers + more, p.numbers + more, real)
    m.lent(a, p)
    var at = m.numbers(other, sent)
    var e = cells(m, p)
    if a.format == SP_DIA:  # (a cell outside the matrix has no number of `other`)
        e = m.kept(e, KEEP_VALID)
    var into = m.take_words(e.count)
    var q = StepInts(e.row, e.col, e.value, at, down, across, into)
    if divide:
        m.run.run[AR_DIVIDE](e.count, 6 * e.count, q)
    elif real:
        m.run.run[AR_SCALE](e.count, 6 * e.count, q)
    else:
        m.run.run[AR_SCALE + AR_WHOLE](e.count, 6 * e.count, q)
    if a.format == SP_DIA:
        return m.answer(_At(e.count, e.row, e.col, into), a.rows, a.cols, SP_DIA)
    return with_numbers(a, numbers_of(m, into, e.count, a.dtype))


def with_numbers(a: Made, var numbers: Numbers) -> Made:
    """The matrix with other numbers in the places it stores. Its places on the device are still `a`'s (`turned`)."""
    var made = Made(a.format, a.rows, a.cols)
    made.stays = a.stays
    made.dtype = numbers.dtype
    made.data_shape = a.data_shape.copy()
    made.indices = a.indices.copy()
    made.indptr = a.indptr.copy()
    made.row = a.row.copy()
    made.col = a.col.copy()
    made.offsets = a.offsets.copy()
    made.there = a.there
    made.take_numbers(numbers^)
    return made^


# ---------------------------------------------------------------- folds

comptime FOLD_SUM = 0
comptime FOLD_MAX = 1
comptime FOLD_MIN = 2


def _line_step[FOLD: Int](mut m: ArrayMaker, count: Int, work: Int, q: StepInts) raises:
    if m.real:
        m.run.run[AR_LINE_SUM + FOLD](count, work, q)
    else:
        m.run.run[AR_LINE_SUM + FOLD + AR_WHOLE](count, work, q)


def _run_step[FOLD: Int](mut m: ArrayMaker, count: Int, work: Int, q: StepInts, integers: Bool) raises:
    if m.real and not integers:
        m.run.run[AR_RUN_SUM + FOLD](count, work, q)
    else:
        m.run.run[AR_RUN_SUM + FOLD + AR_WHOLE](count, work, q)


def whole_fold[FOLD: Int](mut m: ArrayMaker, at: Int, count: Int, integers: Bool = False) raises -> Int:
    """Where the fold of `count` >= 1 words stands: in runs of AR_RUN, the runs' answers again: one order on every column, and no
    thread runs over more than a run. `integers`: the words are whole numbers in a float matrix' arena."""
    var here = at
    var left = count
    while left > 1:  # driver-loop: over the rounds of the fold (log512 of the words)
        var runs = (left + AR_RUN - 1) // AR_RUN
        var into = m.take_words(runs)
        _run_step[FOLD](m, runs, 4 * left, StepInts(here, left, into), integers)
        here = into
        left = runs
    return here


comptime AXIS_ALL = -1

comptime COUNT_NO = 0
comptime COUNT_STORED = 1
comptime COUNT_NONZERO = 2


def folded[FOLD: Int](a: Made, real: Bool, axis: Int, dtype: Int, count: Int = COUNT_NO, divisor: UInt64 = 0) raises -> Numbers:
    """The fold over the rows (`axis` 0: a number a column), over the columns (1: a number a row) or over everything (AXIS_ALL: one
    number), in `dtype`. A greatest or least takes the zeros of the cells without an entry in; `count`: of 1 an entry stored, or not
    zero (whole numbers); `divisor`, a float64's word: each number divided by it (a mean)."""
    var by_column = axis == 0
    var p = Place(0, 0, 0)
    var m: ArrayMaker
    if count == COUNT_STORED:
        # (with a 1 for every number stored, what is stored twice at a place counts twice; everything else asks the value there)
        var one: List[UInt64] = [UInt64(1)]
        m = opened(with_numbers(a, Numbers(one^, FN_I64)), False, p, False)
        var ones = m.take_words(p.numbers)
        m.run.run[MK_SPREAD](p.numbers, p.numbers, StepInts(p.value, ones))
        p.value = ones
    else:
        m = opened(a, real, p)
    var l = lines(m, p, by_column)
    if count == COUNT_NONZERO:
        var ones = m.take_words(l.e.count)
        if real:
            m.run.run[AR_NONZERO](l.e.count, 2 * l.e.count, StepInts(l.e.value, ones))
        else:
            m.run.run[AR_NONZERO + AR_WHOLE](l.e.count, 2 * l.e.count, StepInts(l.e.value, ones))
        l.e.value = ones
        m.real = False
    var major = a.cols if by_column else a.rows
    var across = a.rows if by_column else a.cols
    var into = m.take_words(max(major, 1))
    _line_step[FOLD](m, major, 2 * l.e.count + major, StepInts(l.pointers, l.e.value, into, -1 if FOLD == FOLD_SUM else across))
    if axis == AXIS_ALL:
        if major == 0:
            m.run.run[MK_ZERO_WORDS](1, 1, StepInts(into))
        else:
            into = whole_fold[FOLD](m, into, major)
        major = 1
    if divisor != 0:
        var to = m.take_words(major)
        m.run.run[AR_DIVIDED](major, 2 * major, StepInts(into, to, Int(divisor)))
        into = to
    return numbers_of(m, into, major, dtype)


def extremes[FOLD: Int](a: Made, real: Bool, axis: Int, explicit: Bool) raises -> Made:
    """`max` and `min` over an axis: the greatest (least) number of each column (0) or row (1) as a coo matrix of one row or one
    column, a zero being no entry; `explicit`: of the numbers stored alone."""
    var by_column = axis == 0
    var p = Place(0, 0, 0)
    var m = opened(a, real, p)
    var l = lines(m, p, by_column)
    var major = a.cols if by_column else a.rows
    var value = m.take_words(major)
    _line_step[FOLD](m, major, 2 * l.e.count + major,
                     StepInts(l.pointers, l.e.value, value, -1 if explicit else (a.rows if by_column else a.cols)))
    var line = m.take_ints(2 * major)
    m.run.run[MK_DENSE_CELL](major, 2 * major, StepInts(1, line, line + major))  # (the line, and the one place across it)
    var e = m.kept(_At(major, line + major if by_column else line, line if by_column else line + major, value), KEEP_NONZERO)
    return m.answer(e, 1 if by_column else a.rows, a.cols if by_column else 1, SP_COO)


def extreme[FOLD: Int](a: Made, real: Bool, dtype: Int) raises -> Numbers:
    """The greatest (least) of the numbers stored alone, 0 for none."""
    var p = Place(0, 0, 0)
    var m = opened(a, real, p)
    var l = lines(m, p)
    var into = l.e.value
    if l.e.count == 0:
        into = m.take_words(1)
        m.run.run[MK_ZERO_WORDS](1, 1, StepInts(into))
    else:
        into = whole_fold[FOLD](m, into, l.e.count)
    return numbers_of(m, into, 1, dtype)


def diagonal_of(a: Made, real: Bool, k: Int, dtype: Int, summed: Bool = False) raises -> Numbers:
    """The k-th diagonal, 0 where nothing is stored: as many numbers as the matrix has there, or, `summed`, their sum in
    `whole_fold`'s order (0 for none)."""
    var length = max(min(a.rows + min(k, 0), a.cols - max(k, 0)), 0)
    var p = Place(0, 0, 0)
    var m = opened(a, real, p)
    var l = lines(m, p)
    var into = m.take_words(max(length, 1))
    m.run.run[MK_ZERO_WORDS](max(length, 1), max(length, 1), StepInts(into))
    if length > 0:
        m.run.run[AR_DIAGONAL](l.e.count, 2 * l.e.count, StepInts(l.e.row, l.e.col, l.e.value, into, k))
    if summed:
        return numbers_of(m, whole_fold[FOLD_SUM](m, into, max(length, 1)), 1, dtype)
    return numbers_of(m, into, length, dtype)


def _arg_step[STEP: Int](mut m: ArrayMaker, count: Int, work: Int, q: StepInts) raises:
    if m.real:
        m.run.run[STEP](count, work, q)
    else:
        m.run.run[STEP + AR_WHOLE](count, work, q)


def arg_folded(a: Made, real: Bool, axis: Int, greatest: Bool) raises -> Numbers:
    """`argmax` (`argmin`): the first place of the greatest (least) number of each column (axis 0) or row (1), or of everything, the
    cells counted by rows (AXIS_ALL); a cell without an entry is a 0 there. The axis is not empty. int64."""
    var by_column = axis == 0
    var p = Place(0, 0, 0)
    var m = opened(a, real, p)
    var l = lines(m, p, by_column)
    var major = a.cols if by_column else a.rows
    var across = a.rows if by_column else a.cols
    var best = m.take_words(max(major, 1))
    var place = m.take_words(max(major, 1))
    var q = StepInts(l.pointers, l.across(), l.e.value, across, best, place, across if axis == AXIS_ALL else 0)
    var work = 4 * l.e.count + 4 * major
    if greatest:
        _arg_step[AR_LINE_ARGMAX](m, major, work, q)
    else:
        _arg_step[AR_LINE_ARGMIN](m, major, work, q)
    if axis != AXIS_ALL:
        return numbers_of(m, place, major, FN_I64)
    var left = major
    while left > 1:  # driver-loop: over the rounds of the fold (log512 of the rows)
        var runs = (left + AR_RUN - 1) // AR_RUN
        var to = m.take_words(runs)
        var at = m.take_words(runs)
        var r = StepInts(best, place, left, to, at)
        if greatest:
            _arg_step[AR_RUN_ARGMAX](m, runs, 4 * left, r)
        else:
            _arg_step[AR_RUN_ARGMIN](m, runs, 4 * left, r)
        best = to
        place = at
        left = runs
    return numbers_of(m, place, 1, FN_I64)


# ---------------------------------------------------------------- two matrices


def joined_format(format: Int) -> Int:
    """The format of what is made of a matrix and another operand: the matrix' own, and csr for one by its entries' places, as the
    reference's coo answers."""
    return SP_CSR if format == SP_COO else format


def joined(a: Made, b: Made, operation: Int, real: Bool) raises -> Made:
    """A + B, A - B, A * B, the greater and the lesser of the two, place by place (`operation` AR_ADD .. AR_MINIMUM), or 1 where a
    comparison of the two holds (AR_COMPARE + CMP_*, one that does not hold between two zeros): the places either stores, a result of
    zero left out, in `joined_format` of A's."""
    var format = joined_format(a.format)
    var p = Place(0, 0, 0)
    var q = Place(0, 0, 0)
    var m = opened(a, b, real, p, q)
    var by_column = a.format == SP_CSC
    var x = lines(m, p, by_column)
    var y = lines(m, q, by_column)
    var count = x.e.count + y.e.count
    count_checked("add", count)
    var minor = a.rows if by_column else a.cols
    var height = a.data_shape[1] if a.format == SP_BSR else 0
    var width = a.data_shape[2] if a.format == SP_BSR else 0
    if operation >= AR_COMPARE:
        m.dtype = FN_I32
    if count == 0:
        return m.answer(_At(0, 0, 0, 0), a.rows, a.cols, format, height, width)
    var row = m.take_ints(2 * count)
    var value = m.take_words(count)
    m.laid(x.e, row, row + count, value)
    m.laid(y.e, row + x.e.count, row + count + x.e.count, value + x.e.count)
    var key = m.take_words(count)
    m.run.run[MK_KEY_LINE](count, 2 * count,
                           StepInts(row + count if by_column else row, row if by_column else row + count, minor, key))
    var order = m.order(key, count)
    var head = m.heads(key, order, count)
    var to = m.take_ints(2 * count)
    var made = m.take_words(count)
    var s = StepInts(order, head[0], row, value, x.e.count, to, count, made)
    var work = 10 * count
    if operation == AR_ADD:
        _join[AR_ADD](m, count, work, s)
    elif operation == AR_SUBTRACT:
        _join[AR_SUBTRACT](m, count, work, s)
    elif operation == AR_MULTIPLY:
        _join[AR_MULTIPLY](m, count, work, s)
    elif operation == AR_MAXIMUM:
        _join[AR_MAXIMUM](m, count, work, s)
    elif operation == AR_MINIMUM:
        _join[AR_MINIMUM](m, count, work, s)
    else:
        comptime for C in range(COMPARISONS):  # (the six comparisons, one launched)
            if operation == AR_COMPARE + C:
                _join[AR_COMPARE + C](m, count, work, s)
        m.real = False
    var e = m.kept(_At(head[1], to, to + count, made), KEEP_NONZERO)
    return m.answer(e, a.rows, a.cols, format, height if e.count > 0 else 0, width if e.count > 0 else 0)


def _join[STEP: Int](mut m: ArrayMaker, count: Int, work: Int, q: StepInts) raises:
    if m.real:
        m.run.run[STEP](count, work, q)
    else:
        m.run.run[STEP + AR_WHOLE](count, work, q)


def holds_of_zeros(comparison: Int) -> Bool:
    """Whether a comparison (CMP_*) holds between two cells without an entry."""
    return comparison == CMP_EQUAL or comparison == CMP_LESS_EQUAL or comparison == CMP_GREATER_EQUAL


def _compared(mut m: ArrayMaker, comparison: Int, count: Int, x: Int, y: Int, step: Int) raises -> Int:
    """Where the `count` answers (1 or 0) stand of the words at x and those at y, `step` apart. The arena holds integers after it."""
    var made = m.take_words(count)
    comptime for C in range(COMPARISONS):  # (the six comparisons, one launched)
        if comparison == C:
            _join[AR_COMPARE_AT + C](m, count, 2 * count, StepInts(x, y, made, step))
    m.real = False
    m.dtype = FN_I32
    return made


def compared_cells(a: Made, b: Made, comparison: Int, real: Bool) raises -> Made:
    """1 at every cell where the comparison holds between A and B, a cell without an entry being 0: for the comparisons that hold
    between zeros, whose answer has most cells. In A's format; as many words are made as the matrix has cells."""
    var count = a.rows * a.cols
    count_checked("compare", count)
    var p = Place(0, 0, 0)
    var q = Place(0, 0, 0)
    var m = opened(a, b, real, p, q)
    var x = _table(m, lines(m, p), count, a.cols)
    var y = _table(m, lines(m, q), count, a.cols)
    return _full_answer(m, a, _compared(m, comparison, count, x, y, 1), count)


def _full_answer(mut m: ArrayMaker, a: Made, value: Int, count: Int) raises -> Made:
    """A word a cell, by rows, as a matrix of `joined_format` of A's, the zeros left out."""
    var row = m.take_ints(2 * count)
    m.run.run[MK_DENSE_CELL](count, 2 * count, StepInts(max(a.cols, 1), row, row + count))
    var e = m.kept(_At(count, row, row + count, value), KEEP_NONZERO)
    var blocks = a.format == SP_BSR and e.count > 0
    return m.answer(e, a.rows, a.cols, joined_format(a.format), a.data_shape[1] if blocks else 0, a.data_shape[2] if blocks else 0)


def compared_number(a: Made, number: UInt64, comparison: Int, everywhere: Bool, real: Bool) raises -> Made:
    """1 where the comparison holds between A's number and `number`, in A's format. `everywhere`: it holds at a cell without an entry,
    so every cell is asked."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var y = len(words)
    words.append(number)
    var more = lent_room(a)
    var m = ArrayMaker(ints^, words^, 4 * p.numbers + more, p.numbers + more, real)
    m.lent(a, p)
    var l = lines(m, p)
    if everywhere:
        var count = a.rows * a.cols
        count_checked("compare", count)
        var x = _table(m, l, count, a.cols)
        return _full_answer(m, a, _compared(m, comparison, count, x, y, 0), count)
    var made = _compared(m, comparison, l.e.count, l.e.value, y, 0)
    var e = m.kept(_At(l.e.count, l.e.row, l.e.col, made), KEEP_NONZERO)
    var blocks = a.format == SP_BSR and e.count > 0
    return m.answer(e, a.rows, a.cols, joined_format(a.format), a.data_shape[1] if blocks else 0, a.data_shape[2] if blocks else 0)


def _products(mut m: ArrayMaker, x: _At, y: Lines) raises -> _At:
    """The products of every entry (i, k) of X with every entry (k, j) of Y, at (i, j): by X's entries, for each by Y's line k."""
    if x.count == 0 or y.e.count == 0:
        return _At(0, 0, 0, 0)
    var counts = m.take_ints(scan_room(x.count))
    var wide = m.take_words(x.count)
    m.run.run[AR_COUNT](x.count, 4 * x.count, StepInts(x.col, y.pointers, counts, wide))
    # (the scan counts in int32, so the sum is asked in 64 bits first)
    count_checked("matmul", Int(m.run.words(whole_fold[FOLD_SUM](m, wide, x.count, True), 1)[0]))
    var total = m.scan(counts, x.count)
    if total == 0:
        return _At(0, 0, 0, 0)
    var pairs = m.take_ints(2 * total)
    m.run.run[AR_EXPAND](total, 20 * total, StepInts(counts, x.count, x.col, y.pointers, pairs, total))
    var row = m.take_ints(2 * total)
    var value = m.take_words(total)
    var q = StepInts(pairs, total, x.row, x.value, y.across(), y.e.value, row, value)
    if m.real:
        m.run.run[AR_TERM](total, 6 * total, q)
    else:
        m.run.run[AR_TERM + AR_WHOLE](total, 6 * total, q)
    return _At(total, row, row + total, value)


def multiplied(a: Made, b: Made, real: Bool) raises -> Made:
    """A @ B in `joined_format` of A's: the products by A's entries (its rows ascending) and then B's, those of one place added in
    that order."""
    shape_checked("matmul", a.rows, b.cols)
    var p = Place(0, 0, 0)
    var q = Place(0, 0, 0)
    var m = opened(a, b, real, p, q)
    var x = lines(m, p)
    var y = lines(m, q)
    var e = _products(m, x.e, y)
    var height = 0
    var width = 0
    if a.format == SP_BSR and b.format == SP_BSR and e.count > 0:
        height = a.data_shape[1]
        width = b.data_shape[2]
    return m.answer(e, a.rows, b.cols, joined_format(a.format), height, width)


def multiplied_pull(a: Made, b: Made, g: Made, real: Bool, dtype: Int) raises -> Numbers:
    """The gradient of the sum of G * (A @ B) in the numbers A stores, in `dtype`: of its number at (i, k) the sum over B's line k of
    G(i, j) B(k, j), columns ascending; 0 for a number outside the matrix."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var q = given(b, ints, words)
    var r = given(g, ints, words)
    var more = lent_room(a) + lent_room(b) + lent_room(g)
    var m = ArrayMaker(ints^, words^, 4 * (p.numbers + q.numbers + r.numbers) + more, 2 * p.numbers + q.numbers + more, real)
    m.lent(a, p, False)
    m.lent(b, q)
    m.lent(g, r)
    var e = cells(m, p)
    var y = lines_only(m, q)
    var c = lines_only(m, r)
    var pairs = m.take_words(e.count)
    m.run.run[AR_PAIR](e.count, 2 * e.count, StepInts(e.row, e.col, pairs))
    var into = m.take_words(e.count)
    m.run.run[AR_PRODUCT_PULL](e.count, 40 * (e.count + y.e.count),
                               StepInts(pairs, into, y.pointers, y.e.col, y.e.value, c.pointers, c.e.col, c.e.value))
    return numbers_of(m, into, e.count, dtype)


# ---------------------------------------------------------------- places


def taken(a: Made, rows: Positions, every_row: Bool, cols: Positions, every_col: Bool, real: Bool, format: Int) raises -> Made:
    """The rows and the columns named, in the order they are named and as often: P A Q with P and Q matrices of ones, so a choice
    is the product's own steps."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var high = a.rows if every_row else rows.count
    var wide = a.cols if every_col else cols.count
    var row_sent = len(ints)
    ints.extend(Span(rows.here))
    var col_sent = len(ints)
    ints.extend(Span(cols.here))
    var one = len(words)
    words.append(whole_one(real))
    var most = max(rows.count, cols.count)
    var more = lent_room(a)
    var m = ArrayMaker(ints^, words^, 4 * p.numbers + 4 * most + more, p.numbers + most + more, real)
    m.lent(a, p)
    # P's entries (t, rows[t]), Q's (cols[t], t)
    var counted = m.take_ints(most)
    m.run.run[AR_COUNTED](most, most, StepInts(counted))
    var ones = m.take_words(most)
    m.run.run[MK_SPREAD](most, most, StepInts(one, ones))
    var l = lines(m, p)
    if not every_row:
        var at = positions_at(m, rows, row_sent)
        var e = _products(m, _At(rows.count, counted, at, ones), l)
        l = ordered(m, e, high, a.cols)
    if not every_col:
        var at = positions_at(m, cols, col_sent)
        var q = ordered(m, _At(cols.count, at, counted, ones), a.cols, wide)
        # (a column named twice: its two places in Q are different columns, so nothing is added)
        l = ordered(m, _products(m, l.e, q), high, wide)
    return answer_of(m, l, high, wide, format)


def whole_one(real: Bool) -> UInt64:
    return UInt64(0x3FF0000000000000) if real else UInt64(1)


def found(a: Made, rows: Positions, cols: Positions, real: Bool) raises -> Numbers:
    """The numbers at (rows[t], cols[t]), 0 where nothing is stored; one position goes with every one of the other axis."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var row_sent = len(ints)
    ints.extend(Span(rows.here))
    var col_sent = len(ints)
    ints.extend(Span(cols.here))
    var n = rows.count if cols.count == 1 else cols.count
    var more = lent_room(a)
    var m = ArrayMaker(ints^, words^, 4 * p.numbers + 2 * n + more, p.numbers + n + more, real)
    m.lent(a, p)
    var r = _as_many(m, positions_at(m, rows, row_sent), rows.count, n)
    var c = _as_many(m, positions_at(m, cols, col_sent), cols.count, n)
    var l = lines_only(m, p)
    var into = m.take_words(n)
    m.run.run[AR_FIND](n, 30 * n, StepInts(l.pointers, l.e.col, l.e.value, r, c, into))
    return numbers_of(m, into, n, a.dtype)


def sampled(a: Made, b: Made, real: Bool, dtype: Int) raises -> Numbers:
    """B's number at every place A stores, in stored order; 0 where it stores none, and for a cell of a table of diagonals outside the
    matrix, whose column -1 no line holds. No number of A is read."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var q = given(b, ints, words)
    var more = lent_room(a) + lent_room(b)
    var m = ArrayMaker(ints^, words^, 4 * (p.numbers + q.numbers) + more, p.numbers + q.numbers + more, real)
    m.lent(a, p, False)
    m.lent(b, q)
    var e = cells(m, p)
    var l = lines_only(m, q)
    var into = m.take_words(e.count)
    m.run.run[AR_FIND](e.count, 30 * e.count, StepInts(l.pointers, l.e.col, l.e.value, e.row, e.col, into))
    return numbers_of(m, into, e.count, dtype)


def replaced(a: Made, rows: Positions, cols: Positions, numbers: Numbers, real: Bool, drop_zeros: Bool) raises -> Made:
    """The matrix with numbers[t] at (rows[t], cols[t]), the last one named at a place, or the one number at each; `drop_zeros`: a
    number set to zero is no entry (a dictionary's and a list of lists' rule)."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var n = rows.count if cols.count == 1 else cols.count
    var row_sent = len(ints)
    ints.extend(Span(rows.here))
    var col_sent = len(ints)
    ints.extend(Span(cols.here))
    var sent = len(words)
    words.extend(Span(numbers.words))
    var more = lent_room(a)
    var m = ArrayMaker(ints^, words^, 6 * (p.numbers + n) + more, 3 * (p.numbers + n) + more, real)
    m.lent(a, p)
    var l = lines(m, p)  # (what the matrix stores twice is added before it is replaced)
    var count = l.e.count + n
    var height = a.data_shape[1] if a.format == SP_BSR else 0
    var width = a.data_shape[2] if a.format == SP_BSR else 0
    if count == 0:
        return m.answer(_At(0, 0, 0, 0), a.rows, a.cols, a.format, height, width)
    count_checked("set", count)
    var r = _as_many(m, positions_at(m, rows, row_sent), rows.count, n)
    var c = _as_many(m, positions_at(m, cols, col_sent), cols.count, n)
    var news = m.numbers(numbers, sent)
    if numbers.count != n:
        var one = news
        news = m.take_words(n)
        m.run.run[MK_SPREAD](n, n, StepInts(one, news))
    var row = m.take_ints(2 * count)
    var value = m.take_words(count)
    m.laid(l.e, row, row + count, value)
    m.laid(_At(n, r, c, news), row + l.e.count, row + count + l.e.count, value + l.e.count)
    var key = m.take_words(count)
    m.run.run[MK_KEY_LINE](count, 2 * count, StepInts(row, row + count, a.cols, key))
    var order = m.order(key, count)
    var head = m.heads(key, order, count)
    var to = m.take_ints(2 * count)
    var made = m.take_words(count)
    m.run.run[AR_LAST](count, 6 * count, StepInts(order, head[0], row, value, 0, to, count, made))
    var e = _At(head[1], to, to + count, made)
    if drop_zeros:
        e = m.kept(e, KEEP_NONZERO)
    if e.count == 0:
        height = 0
        width = 0
    return m.answer(e, a.rows, a.cols, a.format, height, width)


def reshaped(a: Made, rows: Int, cols: Int, real: Bool, crop: Bool) raises -> Made:
    """`reshape`: the cells by rows in another shape of as many; `crop` (`resize`): the entries inside another shape."""
    var p = Place(0, 0, 0)
    var m = opened(a, real, p)
    var e = entries(m, p)
    if e.count > 0 and crop:
        var col = m.take_ints(e.count)
        m.run.run[AR_CROP](e.count, 3 * e.count, StepInts(e.row, e.col, rows, cols, col))
        e = m.kept(_At(e.count, e.row, col, e.value), KEEP_VALID)
    elif e.count > 0:
        var to = m.take_ints(2 * e.count)
        m.run.run[AR_RESHAPE](e.count, 4 * e.count, StepInts(e.row, e.col, a.cols, cols, to, to + e.count))
        e = _At(e.count, to, to + e.count, e.value)
    var height = a.data_shape[1] if a.format == SP_BSR else 0
    var width = a.data_shape[2] if a.format == SP_BSR else 0
    if height > 0 and (rows % height != 0 or cols % width != 0):
        height = 1  # (blocks that do not fill the new shape: cells)
        width = 1
    return m.answer(e, rows, cols, a.format, height if e.count > 0 else 0, width if e.count > 0 else 0)


def made_of(var e: Entries, format: Int, real: Bool, sorted: Bool, height: Int = 0, width: Int = 0) raises -> Made:
    """Entries of the host (a dense matrix' or a caller's), or a matrix that lies on the device, as a matrix of the format."""
    if len(e.lent) > 0:
        return converted(e.lent[0], real, format, sorted, height, width)
    var a = Made(SP_COO, e.rows, e.cols)
    a.data_shape = [len(e.value)]
    swap(a.row, e.row)
    swap(a.col, e.col)
    swap(a.data, e.value)
    return converted(a, real, format, sorted, height, width)
