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

WHAT REPEATS. Entries stored twice at one place are added, in the order they are stored; the csr and csc answers are canonical.
CARE: once per call; no plan loops over a matrix' numbers on the host but the one check that its lines ascend. No state."""
from core.host_column import host_items
from core.step_run import StepInts
from formats.sparse_make_body import (
    KEEP_NONZERO, KEEP_VALID, MK_KEY_LINE, MK_ZERO_INTS, MK_ZERO_WORDS, scan_room,
)
from formats.sparse_make_run import (
    _At, Entries, Made, SP_BSR, SP_COO, SP_CSC, SP_CSR, SP_DIA, SparseMaker, count_checked, shape_checked,
)
from sparse.array_body import (
    AR_ADD, AR_BSR_CELL, AR_COPY, AR_COUNT, AR_CROP, AR_DENSE, AR_DIA_CELL, AR_DIAGONAL, AR_DIVIDE, AR_DIVIDED, AR_EXPAND, AR_FIND,
    AR_LAST, AR_LINE_SUM, AR_LINES_OF, AR_MAXIMUM, AR_MINIMUM, AR_MULTIPLY, AR_NONZERO, AR_PAIR, AR_PICK, AR_PRODUCT_PULL,
    AR_RESHAPE, AR_RUN, AR_RUN_SUM, AR_SCALE, AR_STARTS, AR_SUBTRACT, AR_TERM, AR_WHOLE, ArrayBody,
)

comptime ArrayMaker = SparseMaker[ArrayBody]


struct Place(ImplicitlyCopyable, Movable):
    """Where a matrix' arrays stand in the arena, after `given`."""
    var format: Int
    var rows: Int
    var cols: Int
    var numbers: Int  # how many numbers `data` has
    var value: Int
    var pointers: Int  # csr, csc, bsr
    var minor: Int  # the indices, or a coo's columns
    var major: Int  # a coo's rows
    var offsets: Int
    var height: Int  # a block's shape; of a dia, how many diagonals and the table's width
    var width: Int
    var canonical: Bool

    def __init__(out self, format: Int, rows: Int, cols: Int):
        self.format = format
        self.rows = rows
        self.cols = cols
        self.numbers = 0
        self.value = 0
        self.pointers = 0
        self.minor = 0
        self.major = 0
        self.offsets = 0
        self.height = 1
        self.width = 1
        self.canonical = False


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


def _ascends(made: Made) -> Bool:
    """Whether every line of a csr or csc matrix has its indices strictly ascending."""
    var lines = len(made.indptr) - 1
    var wrong = List[UInt8](length=max(lines, 1), fill=UInt8(0))

    def line(r: Int) {mut wrong, imm made}:
        for k in range(Int(made.indptr[r]) + 1, Int(made.indptr[r + 1])):  # line r
            if made.indices[k] <= made.indices[k - 1]:
                wrong[r] = 1
                return

    host_items(line, lines, 2 * len(made.indices) + lines)
    for r in range(lines):  # small-loop(a verdict a line, one compare)
        if wrong[r] != 0:
            return False
    return True


def given(made: Made, mut ints: List[Int32], mut words: List[UInt64]) -> Place:
    """A matrix' arrays behind the words the host sends."""
    var p = Place(made.format, made.rows, made.cols)
    p.numbers = 1  # (by the shape: a plan of places alone is given a matrix without its numbers)
    for k in range(len(made.data_shape)):  # small-loop(the array's axes: at most 3)
        p.numbers *= made.data_shape[k]
    p.value = len(words)
    words.extend(Span(made.data))
    if made.format == SP_COO:
        p.major = len(ints)
        ints.extend(Span(made.row))
        p.minor = len(ints)
        ints.extend(Span(made.col))
    elif made.format == SP_DIA:
        p.offsets = len(ints)
        ints.extend(Span(made.offsets))
        p.height = made.data_shape[0]
        p.width = made.data_shape[1]
    else:
        p.pointers = len(ints)
        ints.extend(Span(made.indptr))
        p.minor = len(ints)
        ints.extend(Span(made.indices))
        if made.format == SP_BSR:
            p.height = made.data_shape[1]
            p.width = made.data_shape[2]
        else:
            p.canonical = _ascends(made)
    return p


def cells(mut m: ArrayMaker, p: Place) raises -> _At:
    """The numbers stored, as cells (module note)."""
    if p.numbers == 0 or p.format == SP_COO:
        return _At(p.numbers, p.major, p.minor, p.value)
    if p.format == SP_CSR or p.format == SP_CSC:
        var major = m.take_ints(p.numbers)
        m.run.run[AR_LINES_OF](p.numbers, 20 * p.numbers,
                               StepInts(p.pointers, p.rows if p.format == SP_CSR else p.cols, major))
        if p.format == SP_CSR:
            return _At(p.numbers, major, p.minor, p.value)
        return _At(p.numbers, p.minor, major, p.value)
    var row = m.take_ints(2 * p.numbers)
    if p.format == SP_DIA:
        m.run.run[AR_DIA_CELL](p.numbers, 4 * p.numbers, StepInts(p.width, p.rows, p.cols, p.offsets, row, row + p.numbers))
        return _At(p.numbers, row, row + p.numbers, p.value)
    var blocks = p.numbers // (p.height * p.width)
    var lines = m.take_ints(blocks)
    m.run.run[AR_LINES_OF](blocks, 20 * blocks, StepInts(p.pointers, p.rows // p.height, lines))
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
    var made = Made(format, rows, cols)
    made.indptr = m.run.ints(l.pointers, (cols if l.by_column else rows) + 1)
    made.indices = m.run.ints(l.across(), l.e.count)
    made.data = m.run.words(l.e.value, l.e.count)
    made.data_shape = [l.e.count]
    return made^


def opened(a: Made, real: Bool, mut p: Place) raises -> ArrayMaker:
    """The arena of one matrix, and room for what most plans make of it."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    p = given(a, ints, words)
    return ArrayMaker(ints^, words^, 4 * p.numbers, p.numbers, real)


def opened(a: Made, b: Made, real: Bool, mut p: Place, mut q: Place) raises -> ArrayMaker:
    var ints = List[Int32]()
    var words = List[UInt64]()
    p = given(a, ints, words)
    q = given(b, ints, words)
    return ArrayMaker(ints^, words^, 4 * (p.numbers + q.numbers), p.numbers + q.numbers, real)


struct LineOrder(Movable):
    """The numbers of a matrix taken by line, none added to another: the lines' offsets, each one's place across its line, and which
    number of the stored ones it is."""
    var pointers: List[Int32]
    var across: List[Int32]
    var order: List[Int32]

    def __init__(out self, var pointers: List[Int32], var across: List[Int32], var order: List[Int32]):
        self.pointers = pointers^
        self.across = across^
        self.order = order^


def line_order(a: Made, by_column: Bool) raises -> LineOrder:
    """The stored numbers by row (by column), ascending across it, equal places in stored order. Reads the places alone: `a` may
    come without its numbers. Not of a table of diagonals, whose cells need not be in the matrix."""
    var major = a.cols if by_column else a.rows
    var p = Place(0, 0, 0)
    var m = opened(a, True, p)
    var e = cells(m, p)
    if e.count == 0:
        return LineOrder(List[Int32](length=major + 1, fill=Int32(0)), List[Int32](), List[Int32]())
    var minor = a.rows if by_column else a.cols
    var key = m.take_words(e.count)
    m.run.run[MK_KEY_LINE](e.count, 2 * e.count,
                           StepInts(e.col if by_column else e.row, e.row if by_column else e.col, minor, key))
    var order = m.order(key, e.count)
    var across = m.take_ints(e.count)
    m.run.run[AR_PICK](e.count, 2 * e.count, StepInts(e.row if by_column else e.col, order, across))
    var starts = m.take_ints(major + 1)
    m.run.run[AR_STARTS](major + 1, 64 * (major + 1), StepInts(key, order, minor, starts, e.count))
    return LineOrder(m.run.ints(starts, major + 1), m.run.ints(across, e.count), m.run.ints(order, e.count))


def cell_places(a: Made, mut row: List[Int32], mut col: List[Int32]) raises:
    """The row and the column of every number stored, in stored order (a cell outside the matrix: column -1)."""
    var p = Place(0, 0, 0)
    var m = opened(a, True, p)
    var e = cells(m, p)
    row = m.run.ints(e.row, e.count)
    col = m.run.ints(e.col, e.count)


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
    diagonals and blocks made again."""
    var made = Made(a.format, a.cols, a.rows)
    if a.format == SP_COO:
        made.row = a.col.copy()
        made.col = a.row.copy()
        made.data = a.data.copy()
        made.data_shape = a.data_shape.copy()
        return made^
    if a.format == SP_CSR or a.format == SP_CSC:
        made.format = SP_CSC if a.format == SP_CSR else SP_CSR
        made.indices = a.indices.copy()
        made.indptr = a.indptr.copy()
        made.data = a.data.copy()
        made.data_shape = a.data_shape.copy()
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


def dense(a: Made, real: Bool) raises -> List[UInt64]:
    """`toarray`: rows x columns, by rows; entries at one place added."""
    count_checked("toarray", a.rows * a.cols)
    var p = Place(0, 0, 0)
    var m = opened(a, real, p)
    var l = lines(m, p)
    var cells_ = a.rows * a.cols
    var table = m.take_words(cells_)
    m.run.run[MK_ZERO_WORDS](cells_, cells_, StepInts(table))
    m.run.run[AR_DENSE](l.e.count, 4 * l.e.count, StepInts(l.e.row, l.e.col, l.e.value, table, a.cols))
    return m.run.words(table, cells_)


def mapped[STEP: Int](a: Made, real: Bool, word: Int = 0) raises -> List[UInt64]:
    """A step of the numbers alone (AR_ABS .. AR_DIVIDED) over the matrix' own, in its stored order."""
    var n = len(a.data)
    var m = ArrayMaker(List[Int32](), a.data.copy(), 0, n, real)
    var into = m.take_words(n)
    if real:
        m.run.run[STEP](n, 8 * n, StepInts(0, into, word))
    else:
        m.run.run[STEP + AR_WHOLE](n, 8 * n, StepInts(0, into, word))
    return m.run.words(into, n)


def scaled(a: Made, other: List[UInt64], down: Int, across: Int, divide: Bool, real: Bool) raises -> Made:
    """Each entry times (divided by) the number of `other` at its place: `down` and `across` are its words between two rows and two
    columns, 0 along an axis it repeats. In the matrix' own format and pattern."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var at = len(words)
    words.extend(Span(other))
    var m = ArrayMaker(ints^, words^, 4 * p.numbers, p.numbers, real)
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
    var made = with_numbers(a, m.run.words(into, e.count))
    return made^


def with_numbers(a: Made, var data: List[UInt64]) -> Made:
    """The matrix with other numbers in the places it stores."""
    var made = Made(a.format, a.rows, a.cols)
    made.data = data^
    made.data_shape = a.data_shape.copy()
    made.indices = a.indices.copy()
    made.indptr = a.indptr.copy()
    made.row = a.row.copy()
    made.col = a.col.copy()
    made.offsets = a.offsets.copy()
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


def whole_fold[FOLD: Int](mut m: ArrayMaker, at: Int, count: Int, integers: Bool = False) raises -> UInt64:
    """The fold of `count` >= 1 words in runs of AR_RUN, the runs' answers again: one order on every column, and no thread runs
    over more than a run. `integers`: the words are whole numbers in a float matrix' arena."""
    var here = at
    var left = count
    while left > 1:  # driver-loop: over the rounds of the fold (log512 of the words)
        var runs = (left + AR_RUN - 1) // AR_RUN
        var into = m.take_words(runs)
        _run_step[FOLD](m, runs, 4 * left, StepInts(here, left, into), integers)
        here = into
        left = runs
    return m.run.words(here, 1)[0]


comptime AXIS_ALL = -1

comptime COUNT_NO = 0
comptime COUNT_STORED = 1
comptime COUNT_NONZERO = 2


def folded[FOLD: Int](a: Made, real: Bool, axis: Int, count: Int = COUNT_NO, divisor: UInt64 = 0) raises -> List[UInt64]:
    """The fold over the rows (`axis` 0: a number a column), over the columns (1: a number a row) or over everything (AXIS_ALL: one
    number). A greatest or least takes the zeros of the cells without an entry in; `count`: of 1 an entry stored, or not zero (whole
    numbers); `divisor`, a float64's word: each number divided by it (a mean)."""
    var by_column = axis == 0
    # (with a 1 for every number stored, what is stored twice at a place counts twice; everything else asks the value there)
    var stored = count == COUNT_STORED
    var source = with_numbers(a, List[UInt64](length=len(a.data), fill=UInt64(1)) if stored else a.data.copy())
    var p = Place(0, 0, 0)
    var m = opened(source, real and not stored, p)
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
    var made: List[UInt64]
    if axis == AXIS_ALL:
        if major == 0:
            return [UInt64(0)]
        made = [whole_fold[FOLD](m, into, major)]
        if divisor != 0:
            var one = ArrayMaker(List[Int32](), made^, 0, 1, True)
            var to = one.take_words(1)
            one.run.run[AR_DIVIDED](1, 1, StepInts(0, to, Int(divisor)))
            return one.run.words(to, 1)
        return made^
    if divisor != 0:
        var to = m.take_words(major)
        m.run.run[AR_DIVIDED](major, 2 * major, StepInts(into, to, Int(divisor)))
        into = to
    return m.run.words(into, major)


def diagonal_of(a: Made, real: Bool, k: Int) raises -> List[UInt64]:
    """The k-th diagonal, 0 where nothing is stored; as many numbers as the matrix has there."""
    var length = max(min(a.rows + min(k, 0), a.cols - max(k, 0)), 0)
    var p = Place(0, 0, 0)
    var m = opened(a, real, p)
    var l = lines(m, p)
    var into = m.take_words(length)
    m.run.run[MK_ZERO_WORDS](length, length, StepInts(into))
    if length > 0:
        m.run.run[AR_DIAGONAL](l.e.count, 2 * l.e.count, StepInts(l.e.row, l.e.col, l.e.value, into, k))
    return m.run.words(into, length)


def total_of(var words: List[UInt64], real: Bool) raises -> UInt64:
    """The sum of the words in `whole_fold`'s order; 0 for none."""
    var n = len(words)
    if n == 0:
        return UInt64(0)
    var m = ArrayMaker(List[Int32](), words^, 0, n, real)
    return whole_fold[FOLD_SUM](m, 0, n)


# ---------------------------------------------------------------- two matrices


def joined(a: Made, b: Made, operation: Int, real: Bool) raises -> Made:
    """A + B, A - B, A * B, the greater and the lesser of the two, place by place (`operation` AR_ADD .. AR_MINIMUM): the places either
    stores, a result of zero left out, in A's format."""
    var p = Place(0, 0, 0)
    var q = Place(0, 0, 0)
    var m = opened(a, b, real, p, q)
    var by_column = a.format == SP_CSC
    var x = lines(m, p, by_column)
    var y = lines(m, q, by_column)
    var count = x.e.count + y.e.count
    count_checked("add", count)
    var major = a.cols if by_column else a.rows
    var minor = a.rows if by_column else a.cols
    var height = a.data_shape[1] if a.format == SP_BSR else 0
    var width = a.data_shape[2] if a.format == SP_BSR else 0
    if count == 0:
        return m.answer(_At(0, 0, 0, 0), a.rows, a.cols, a.format, height, width)
    var row = m.take_ints(2 * count)
    var value = m.take_words(count)
    _behind(m, x.e, row, count, value, 0)
    _behind(m, y.e, row, count, value, x.e.count)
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
    else:
        _join[AR_MINIMUM](m, count, work, s)
    var e = m.kept(_At(head[1], to, to + count, made), KEEP_NONZERO)
    return m.answer(e, a.rows, a.cols, a.format, height if e.count > 0 else 0, width if e.count > 0 else 0)


def _join[STEP: Int](mut m: ArrayMaker, count: Int, work: Int, q: StepInts) raises:
    if m.real:
        m.run.run[STEP](count, work, q)
    else:
        m.run.run[STEP + AR_WHOLE](count, work, q)


def _behind(mut m: ArrayMaker, e: _At, row: Int, count: Int, value: Int, first: Int) raises:
    """The entries e copied to the places from `first` on of a list of `count`."""
    m.run.run[AR_COPY](e.count, 3 * e.count,
                       StepInts(e.row, e.col, e.value, row + first, row + count + first, value + first))


def _products(mut m: ArrayMaker, x: _At, y: Lines) raises -> _At:
    """The products of every entry (i, k) of X with every entry (k, j) of Y, at (i, j): by X's entries, for each by Y's line k."""
    if x.count == 0 or y.e.count == 0:
        return _At(0, 0, 0, 0)
    var counts = m.take_ints(scan_room(x.count))
    var wide = m.take_words(x.count)
    m.run.run[AR_COUNT](x.count, 4 * x.count, StepInts(x.col, y.pointers, counts, wide))
    # (the scan counts in int32, so the sum is asked in 64 bits first)
    count_checked("matmul", Int(whole_fold[FOLD_SUM](m, wide, x.count, True)))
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
    """A @ B in A's format: the products by A's entries (its rows ascending) and then B's, those of one place added in that order."""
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
    if a.format == SP_COO:
        return answer_of(m, ordered(m, e, a.rows, b.cols), a.rows, b.cols, SP_COO)
    return m.answer(e, a.rows, b.cols, a.format, height, width)


def multiplied_pull(a: Made, b: Made, g: Made, real: Bool) raises -> List[UInt64]:
    """The gradient of the sum of G * (A @ B) in the numbers A stores: of its number at (i, k) the sum over B's line k of G(i, j)
    B(k, j), columns ascending; 0 for a number outside the matrix."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var q = given(b, ints, words)
    var r = given(g, ints, words)
    var m = ArrayMaker(ints^, words^, 4 * (p.numbers + q.numbers + r.numbers), 2 * p.numbers + q.numbers, real)
    var e = cells(m, p)
    var y = lines_only(m, q)
    var c = lines_only(m, r)
    var pairs = m.take_words(e.count)
    m.run.run[AR_PAIR](e.count, 2 * e.count, StepInts(e.row, e.col, pairs))
    var into = m.take_words(e.count)
    m.run.run[AR_PRODUCT_PULL](e.count, 40 * (e.count + y.e.count),
                               StepInts(pairs, into, y.pointers, y.e.col, y.e.value, c.pointers, c.e.col, c.e.value))
    return m.run.words(into, e.count)


# ---------------------------------------------------------------- places


def taken(a: Made, rows: List[Int32], every_row: Bool, cols: List[Int32], every_col: Bool, real: Bool, format: Int) raises -> Made:
    """The rows and the columns named, in the order they are named and as often: P A Q with P and Q matrices of ones, so a choice
    is the product's own steps."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var one = whole_one(real)
    var high = a.rows if every_row else len(rows)
    var wide = a.cols if every_col else len(cols)
    # P's entries (t, rows[t]), Q's (cols[t], t)
    var picks = len(rows) + len(cols)
    var places = len(ints)
    ints.extend(Span(_counted(len(rows))))
    ints.extend(Span(rows))
    ints.extend(Span(cols))
    ints.extend(Span(_counted(len(cols))))
    var ones = len(words)
    words.extend(Span(List[UInt64](length=max(len(rows), len(cols)), fill=one)))
    var m = ArrayMaker(ints^, words^, 4 * p.numbers + 4 * picks, p.numbers, real)
    var l = lines(m, p)
    if not every_row:
        var e = _products(m, _At(len(rows), places, places + len(rows), ones), l)
        l = ordered(m, e, high, a.cols)
    if not every_col:
        var at = places + 2 * len(rows)
        var q = ordered(m, _At(len(cols), at, at + len(cols), ones), a.cols, wide)
        # (a column named twice: its two places in Q are different columns, so nothing is added)
        l = ordered(m, _products(m, l.e, q), high, wide)
    return answer_of(m, l, high, wide, format)


def whole_one(real: Bool) -> UInt64:
    return UInt64(0x3FF0000000000000) if real else UInt64(1)


def _counted(n: Int) -> List[Int32]:
    var made = List[Int32](length=n, fill=Int32(0))

    def one(k: Int) {mut made}:
        made[k] = Int32(k)

    host_items(one, n, n)
    return made^


def found(a: Made, rows: List[Int32], cols: List[Int32], real: Bool) raises -> List[UInt64]:
    """The numbers at (rows[t], cols[t]), 0 where nothing is stored."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var at = len(ints)
    var n = len(rows)
    ints.extend(Span(rows))
    ints.extend(Span(cols))
    var m = ArrayMaker(ints^, words^, 4 * p.numbers, p.numbers + n, real)
    var l = lines_only(m, p)
    var into = m.take_words(n)
    m.run.run[AR_FIND](n, 30 * n, StepInts(l.pointers, l.e.col, l.e.value, at, at + n, into))
    return m.run.words(into, n)


def replaced(a: Made, rows: List[Int32], cols: List[Int32], numbers: List[UInt64], real: Bool, drop_zeros: Bool) raises -> Made:
    """The matrix with numbers[t] at (rows[t], cols[t]), the last one named at a place; `drop_zeros`: a number set to zero is no entry
    (a dictionary's and a list of lists' rule)."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var n = len(rows)
    var at = len(ints)
    ints.extend(Span(rows))
    ints.extend(Span(cols))
    var news = len(words)
    words.extend(Span(numbers))
    var m = ArrayMaker(ints^, words^, 6 * (p.numbers + n), 3 * (p.numbers + n), real)
    var l = lines(m, p)  # (what the matrix stores twice is added before it is replaced)
    var count = l.e.count + n
    var height = a.data_shape[1] if a.format == SP_BSR else 0
    var width = a.data_shape[2] if a.format == SP_BSR else 0
    if count == 0:
        return m.answer(_At(0, 0, 0, 0), a.rows, a.cols, a.format, height, width)
    count_checked("set", count)
    var row = m.take_ints(2 * count)
    var value = m.take_words(count)
    _behind(m, l.e, row, count, value, 0)
    _behind(m, _At(n, at, at + n, news), row, count, value, l.e.count)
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


def made_of(e: Entries, format: Int, real: Bool, sorted: Bool, height: Int = 0, width: Int = 0) raises -> Made:
    """Entries of the host (a dense matrix' or a caller's) as a matrix of the format."""
    var a = Made(SP_COO, e.rows, e.cols)
    a.row = e.row.copy()
    a.col = e.col.copy()
    a.data = e.value.copy()
    a.data_shape = [len(e.value)]
    return converted(a, real, format, sorted, height, width)
