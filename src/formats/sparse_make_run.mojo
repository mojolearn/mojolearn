# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SPARSE MATRICES MADE AND PUT IN A FORMAT (lane w1000, 2026-12-28): the plans of scipy.sparse's constructors over the steps of
formats/sparse_make_body.mojo. A plan sends what the caller gave once, makes the entries, keeps some of them, and leaves the
matrix in the format asked for: 'coo' (the entries as made), 'csr' / 'csc' (lines ascending, repeated entries summed in the
order given), 'dia' or 'bsr'. The host says how many items a step has and reads back only the counts it needs for that and,
at the end, the answer. The CPU column runs the same steps over its cores.

THE ORDER of the entries is the reference's (scipy/sparse/_construct.py, read for behaviour): kron goes through A's entries
and, for each, B's; a stack through its blocks, row by row; a random matrix through its draws. Bits: an entry is an IEEE
product or a sum in a stated order (core/d64_words.mojo) or an integer, so every column has the same words.

CARE: once per call; one upload; the arena grows by doubling when a count is known, a device copy each time. No state."""
from max.gpu.host import DeviceContext
from core.device_sort64 import device_sort_ids64
from core.host_column import host_items
from core.host_sort64 import host_sort_ids64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.step_run import StepBody, StepInts, StepRun
from std.memory import bitcast
from formats.sparse_make_body import (
    KEEP_LOWER, KEEP_NONZERO, KEEP_UPPER, KEEP_VALID, KEY_BASE, MK_CELL, MK_DIAGONALS, MK_HEAD, MK_KEY, MK_KEY_DIAGONAL,
    MK_KEY_LINE, MK_KRON, MK_KRONSUM, MK_KRON_WHOLE, MK_MARK, MK_MERGE, MK_MERGE_WHOLE, MK_MOST, MK_POINTERS, MK_RANDOM, MK_RANDOM_WHOLE,
    MK_SCAN_ADD, MK_SCAN_PART, MK_SHIFT, MK_TAKE, MK_TO_BLOCKS, MK_TO_DIAGONALS, MK_ZERO_INTS, MK_ZERO_WORDS,
    MakeBody, SCAN_PART, pack_pair, scan_room,
)

comptime SP_CSR = 0
comptime SP_CSC = 1
comptime SP_COO = 2
comptime SP_DIA = 3
comptime SP_BSR = 4
comptime SP_OWN = 5  #: format=None: the entry names the function's own (sparse_make_entry.mojo `_format`)

comptime _I32_MAX = 2147483647
comptime _DEVICE = not MEMBER_ROUTE_COLUMN_HOST


struct Entries(Copyable, Movable):
    """A matrix as the host holds it: its shape and its entries in stored order. `real`: the values are float64 bits, else
    int64's."""
    var rows: Int
    var cols: Int
    var row: List[Int32]
    var col: List[Int32]
    var value: List[UInt64]
    var real: Bool

    def __init__(out self, rows: Int, cols: Int, real: Bool):
        self.rows = rows
        self.cols = cols
        self.row = List[Int32]()
        self.col = List[Int32]()
        self.value = List[UInt64]()
        self.real = real

    def count(self) -> Int:
        return len(self.value)


struct Made(Movable):
    """A matrix in its format, by the reference's names: csr and csc `indices` and `indptr`; coo `row` and `col`; dia `offsets`
    and a table `data` of `data_shape`; bsr `indices`, `indptr` and blocks (count, rows, columns)."""
    var format: Int
    var rows: Int
    var cols: Int
    var data: List[UInt64]
    var data_shape: List[Int]
    var indices: List[Int32]
    var indptr: List[Int32]
    var row: List[Int32]
    var col: List[Int32]
    var offsets: List[Int32]

    def __init__(out self, format: Int, rows: Int, cols: Int):
        self.format = format
        self.rows = rows
        self.cols = cols
        self.data = List[UInt64]()
        self.data_shape = [0]
        self.indices = List[Int32]()
        self.indptr = List[Int32]()
        self.row = List[Int32]()
        self.col = List[Int32]()
        self.offsets = List[Int32]()


def shape_checked(who: String, rows: Int, cols: Int) raises:
    if rows < 0 or cols < 0:
        raise Error("ValueError: mojolearn.sparse." + who + ": the shape's numbers are not negative, got (" + String(rows) + ", "
                    + String(cols) + ")")
    if rows > _I32_MAX - 1 or cols > _I32_MAX - 1:
        raise Error("ValueError: mojolearn.sparse." + who + ": a matrix of (" + String(rows) + ", " + String(cols)
                    + ") has more rows or columns than its int32 indices count")


def count_checked(who: String, count: Int) raises:
    if count > _I32_MAX - 1:
        raise Error("ValueError: mojolearn.sparse." + who + ": " + String(count) + " entries are more than int32 offsets count")


struct _At(ImplicitlyCopyable, Movable):
    """The entries at hand: how many, and where their rows, columns and values stand."""
    var count: Int
    var row: Int
    var col: Int
    var value: Int

    def __init__(out self, count: Int, row: Int, col: Int, value: Int):
        self.count = count
        self.row = row
        self.col = col
        self.value = value


struct SparseMaker[B: StepBody = MakeBody](Movable):
    """One call's arena and its steps. `ints` and `words` say how much of each is taken. `B`: the body whose steps run over it, one
    that has MakeBody's (the matrix types add their own to them: sparse/array_body.mojo)."""
    var run: StepRun[Self.B, _DEVICE]
    var ints: Int
    var words: Int
    var room_ints: Int
    var room_words: Int
    var real: Bool

    def __init__(out self, var ints: List[Int32], var words: List[UInt64], more_ints: Int, more_words: Int, real: Bool) raises:
        """What the host sends, and room for what the first steps make."""
        self.ints = len(ints)
        self.words = len(words)
        self.room_ints = max(self.ints + more_ints, 1)
        self.room_words = max(self.words + more_words, 1)
        self.real = real
        var ctx = List[DeviceContext]()
        comptime if _DEVICE:
            ctx.append(sequence_ctx())
        self.run = StepRun[Self.B, _DEVICE](ctx^, ints^, self.room_ints, words^, self.room_words)

    # ---- room

    def take_ints(mut self, count: Int) raises -> Int:
        """Where `count` more int32 words stand (uncleared)."""
        var at = self.ints
        self.ints += count
        if self.ints > self.room_ints:
            var room = max(self.ints, 2 * self.room_ints)
            comptime if _DEVICE:
                var wide = self.run.ctx[0].enqueue_create_buffer[DType.int32](room)
                var part = wide.create_sub_buffer[DType.int32](0, self.room_ints)
                self.run.ctx[0].enqueue_copy(dst_buf=part, src_buf=self.run.on_i[0])
                self.run.ctx[0].synchronize()
                _ = part^
                self.run.on_i[0] = wide^
            else:
                self.run.i.resize(room, Int32(0))
            self.room_ints = room
        return at

    def take_words(mut self, count: Int) raises -> Int:
        var at = self.words
        self.words += count
        if self.words > self.room_words:
            var room = max(self.words, 2 * self.room_words)
            comptime if _DEVICE:
                var wide = self.run.ctx[0].enqueue_create_buffer[DType.uint64](room)
                var part = wide.create_sub_buffer[DType.uint64](0, self.room_words)
                self.run.ctx[0].enqueue_copy(dst_buf=part, src_buf=self.run.on_u[0])
                self.run.ctx[0].synchronize()
                _ = part^
                self.run.on_u[0] = wide^
            else:
                self.run.u.resize(room, UInt64(0))
            self.room_words = room
        return at

    # ---- the shared steps

    def scan(mut self, at: Int, n: Int) raises -> Int:
        """The n >= 1 counts at `at` (with `scan_room(n)` words) as offsets, the total after them; the total. The parts' totals
        stand after it and are scanned the same way, so no thread runs over more than SCAN_PART numbers."""
        var places: List[Int] = [at]
        var counts: List[Int] = [n]
        while counts[len(counts) - 1] > SCAN_PART:  # driver-loop: over the rounds of the scan (log512 of the counts)
            var here = places[len(places) - 1]
            var held = counts[len(counts) - 1]
            var parts = (held + SCAN_PART - 1) // SCAN_PART
            self.run.run[MK_SCAN_PART](parts, 4 * held, StepInts(here, held, here + held + 1))
            places.append(here + held + 1)
            counts.append(parts)
        var last = len(counts) - 1
        # (one part: its total stands after its counts)
        self.run.run[MK_SCAN_PART](1, 4 * counts[last], StepInts(places[last], counts[last], places[last] + counts[last]))
        for r in range(last - 1, -1, -1):  # driver-loop: over the rounds back
            self.run.run[MK_SCAN_ADD](counts[r] + 1, 4 * counts[r], StepInts(places[r], counts[r], places[r + 1]))
        return Int(self.run.ints(at + n, 1)[0])

    def order(mut self, key: Int, n: Int) raises -> Int:
        """The stable order of the n keys at word `key`; where it stands."""
        var at = self.take_ints(n)
        if n == 0:
            return at
        comptime if _DEVICE:
            var keys = self.run.on_u[0].create_sub_buffer[DType.uint64](key, n)
            var ids = self.run.on_i[0].create_sub_buffer[DType.uint32](at, n)
            # the places sorted are 0 .. n - 1, below 2^31 (`count_checked`), so a word is the same number read as uint32,
            # which the sort writes, and as int32, which the steps read; the keys are uint64 words (`sort_key`)
            device_sort_ids64(self.run.ctx[0], keys, n, ids)  # (it waits)
            _ = keys^
            _ = ids^
        else:
            var keys = List[Float64](length=n, fill=0.0)
            ref src = self.run.u

            def one(k: Int) {mut keys, imm src, imm key}:
                keys[k] = bitcast[DType.float64](src[key + k])

            host_items(one, n, n)
            var got = host_sort_ids64(keys.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), n)
            _ = len(keys)  # read through its address above
            ref into = self.run.i

            def keep(k: Int) {mut into, imm got, imm at}:
                into[at + k] = Int32(got[k])

            host_items(keep, n, n)
        return at

    def heads(mut self, key: Int, order: Int, n: Int) raises -> Tuple[Int, Int]:
        """(where the offsets of the distinct keys stand, how many there are)."""
        var flags = self.take_ints(scan_room(n))
        self.run.run[MK_HEAD](n, 4 * n, StepInts(key, order, flags))
        return (flags, self.scan(flags, n))

    def kept(mut self, e: _At, what: Int, k: Int = 0) raises -> _At:
        """The entries that `what` keeps (KEEP_*), in their order."""
        if e.count == 0:
            return e
        var flags = self.take_ints(scan_room(e.count))
        self.run.run[MK_MARK](e.count, 4 * e.count, StepInts(what, e.row, e.col, e.value, flags, k, 1 if self.real else 0))
        var left = self.scan(flags, e.count)
        if left == e.count:
            return e
        var row = self.take_ints(2 * left)
        var value = self.take_words(left)
        self.run.run[MK_TAKE](e.count, 4 * e.count, StepInts(flags, e.row, e.col, e.value, row, row + left, value))
        return _At(left, row, row + left, value)

    def lines(mut self, e: _At, major: Int, minor: Int, by_column: Bool) raises -> Tuple[_At, Int]:
        """(the entries by line and then across it, repeated ones summed; where the lines' offsets stand). `by_column`: the
        lines are the columns."""
        var key = self.take_words(e.count)
        self.run.run[MK_KEY_LINE](e.count, 2 * e.count,
                                  StepInts(e.col if by_column else e.row, e.row if by_column else e.col, minor, key))
        var order = self.order(key, e.count)
        var head = self.heads(key, order, e.count)
        var row = self.take_ints(2 * e.count)
        var value = self.take_words(e.count)
        var q = StepInts(order, head[0], e.row, e.col, e.value, row, e.count, value)
        if self.real:
            self.run.run[MK_MERGE](e.count, 8 * e.count, q)
        else:
            self.run.run[MK_MERGE_WHOLE](e.count, 8 * e.count, q)
        var starts = self.take_ints(major + 1)
        self.run.run[MK_POINTERS](major + 1, 64 * (major + 1), StepInts(key, order, head[0], minor, starts, e.count))
        return (_At(head[1], row, row + e.count, value), starts)

    # ---- the formats

    def answer(mut self, given: _At, rows: Int, cols: Int, format: Int, block_rows: Int = 0, block_cols: Int = 0) raises -> Made:
        """The entries as a matrix of the format; for 'bsr' of the block shape given, or of the reference's estimate."""
        var made = Made(format, rows, cols)
        if format == SP_COO:
            made.row = self.run.ints(given.row, given.count)
            made.col = self.run.ints(given.col, given.count)
            made.data = self.run.words(given.value, given.count)
            made.data_shape = [given.count]
            return made^
        if given.count == 0:
            _empty(made)
            return made^
        var by_column = format == SP_CSC
        var merged = self.lines(given, cols if by_column else rows, rows if by_column else cols, by_column)
        var e = merged[0]
        if format == SP_CSR or format == SP_CSC:
            made.indptr = self.run.ints(merged[1], (cols if by_column else rows) + 1)
            made.indices = self.run.ints(e.row if by_column else e.col, e.count)
            made.data = self.run.words(e.value, e.count)
            made.data_shape = [e.count]
        elif format == SP_DIA:
            self._diagonals(made, e)
        else:
            self._blocks(made, e, block_rows, block_cols)
        return made^

    def _diagonals(mut self, mut made: Made, e: _At) raises:
        """The reference's todia: the diagonals ascending, a table as wide as the last column that holds an entry."""
        var most = self.take_ints(1)
        self.run.run[MK_ZERO_INTS](1, 1, StepInts(most))
        self.run.run[MK_MOST](e.count, e.count, StepInts(e.col, most))
        var width = Int(self.run.ints(most, 1)[0]) + 1
        var key = self.take_words(e.count)
        self.run.run[MK_KEY_DIAGONAL](e.count, 2 * e.count, StepInts(e.row, e.col, made.rows, key))
        var order = self.order(key, e.count)
        var head = self.heads(key, order, e.count)
        var lines = head[1]
        count_checked("todia", lines * width)
        var names = self.take_words(lines)
        var table = self.take_words(lines * width)
        self.run.run[MK_ZERO_WORDS](lines * width, lines * width, StepInts(table))
        self.run.run[MK_TO_DIAGONALS](e.count, 4 * e.count, StepInts(key, order, head[0], e.col, e.value, names, table, width))
        var held = self.run.words(names, lines)
        for k in range(lines):  # small-loop(the answer's diagonals)
            made.offsets.append(Int32(Int(held[k] - KEY_BASE) - made.rows))
        made.data = self.run.words(table, lines * width)
        made.data_shape = [lines, width]

    def _block_count(mut self, made: Made, e: _At, height: Int, width: Int) raises -> Int:
        """How many blocks of that shape hold an entry."""
        var ints = self.ints
        var words = self.words
        var key = self.take_words(e.count)
        self.run.run[MK_KEY](e.count, 4 * e.count, StepInts(e.row, e.col, made.cols // width, key, height, width))
        var order = self.order(key, e.count)
        var count = self.heads(key, order, e.count)[1]
        self.ints = ints  # (the count is all that is kept)
        self.words = words
        return count

    def _block_shape(mut self, made: Made, e: _At) raises -> Int:
        """The side of the square blocks that the reference's estimate_blocksize chooses, an efficiency of 0.7 asked for."""
        var filled = List[Float64](length=7, fill=0.0)
        for side in [2, 3]:  # small-loop(the block sides tried)
            if made.rows % side == 0 and made.cols % side == 0:
                filled[side] = Float64(e.count) / Float64(side * side * self._block_count(made, e, side, side))
        if filled[2] > 0.85 and filled[3] > 0.85:
            return 6 if Float64(e.count) / Float64(36 * self._block_count(made, e, 6, 6)) > 0.7 else 3
        if made.rows % 4 == 0 and made.cols % 4 == 0:
            if Float64(e.count) / Float64(16 * self._block_count(made, e, 4, 4)) > 0.7:
                return 4
        return 3 if filled[3] > 0.7 else (2 if filled[2] > 0.7 else 1)

    def _blocks(mut self, mut made: Made, e: _At, block_rows: Int, block_cols: Int) raises:
        var height = block_rows
        var width = block_cols
        if height == 0:
            height = self._block_shape(made, e)
            width = height
        var key = self.take_words(e.count)
        self.run.run[MK_KEY](e.count, 4 * e.count, StepInts(e.row, e.col, made.cols // width, key, height, width))
        var order = self.order(key, e.count)
        var head = self.heads(key, order, e.count)
        var blocks = head[1]
        var size = height * width
        count_checked("tobsr", blocks * size)
        var names = self.take_ints(blocks)
        var table = self.take_words(blocks * size)
        self.run.run[MK_ZERO_WORDS](blocks * size, blocks * size, StepInts(table))
        self.run.run[MK_TO_BLOCKS](e.count, 8 * e.count,
                                   StepInts(order, head[0], e.row, e.col, e.value, names, table, pack_pair(height, width)))
        var lines = made.rows // height
        var starts = self.take_ints(lines + 1)
        self.run.run[MK_POINTERS](lines + 1, 64 * (lines + 1),
                                  StepInts(key, order, head[0], made.cols // width, starts, e.count))
        made.indptr = self.run.ints(starts, lines + 1)
        made.indices = self.run.ints(names, blocks)
        made.data = self.run.words(table, blocks * size)
        made.data_shape = [blocks, height, width]


def _empty(mut made: Made):
    """A matrix without an entry, as the reference makes it: a bsr one has blocks of 1 x 1, whatever B's shape was."""
    if made.format == SP_CSR or made.format == SP_CSC:
        made.indptr = List[Int32](length=(made.rows if made.format == SP_CSR else made.cols) + 1, fill=Int32(0))
    elif made.format == SP_DIA:
        made.data_shape = [0, 0]
    else:
        made.indptr = List[Int32](length=made.rows + 1, fill=Int32(0))
        made.data_shape = [0, 1, 1]


# ---------------------------------------------------------------- the constructors


def _maker(a: Entries) raises -> SparseMaker:
    """The arena of one matrix: its rows, then its columns; its values."""
    var ints = a.row.copy()
    ints.extend(Span(a.col))
    return SparseMaker(ints^, a.value.copy(), 0, 0, a.real)


def _maker(a: Entries, b: Entries, made: Int) raises -> SparseMaker:
    """The arena of two matrices, one after the other, with room for `made` entries."""
    var ints = a.row.copy()
    ints.extend(Span(a.col))
    ints.extend(Span(b.row))
    ints.extend(Span(b.col))
    var words = a.value.copy()
    words.extend(Span(b.value))
    return SparseMaker(ints^, words^, 2 * made, made, a.real)


def make_from(a: Entries, format: Int, transposed: Bool = False) raises -> Made:
    """The matrix itself, or its transpose, in the format."""
    var n = a.count()
    var m = _maker(a)
    if transposed:
        return m.answer(_At(n, n, 0, 0), a.cols, a.rows, format)
    return m.answer(_At(n, 0, n, 0), a.rows, a.cols, format)


def make_part(a: Entries, what: Int, k: Int, format: Int) raises -> Made:
    """`tril` (KEEP_LOWER) and `triu` (KEEP_UPPER)."""
    var n = a.count()
    var m = _maker(a)
    var e = m.kept(_At(n, 0, n, 0), what, k)
    return m.answer(e, a.rows, a.cols, format)


def make_found(a: Entries) raises -> Made:
    """`find`: the entries by row and then by column, the repeated ones summed and the zeros left out, as coo."""
    var n = a.count()
    var m = _maker(a)
    var e = _At(n, 0, n, 0)
    if n > 0:
        e = m.lines(e, a.rows, a.cols, False)[0]
        e = m.kept(e, KEEP_NONZERO)
    return m.answer(e, a.rows, a.cols, SP_COO)


def make_kron(a: Entries, b: Entries, format: Int) raises -> Made:
    """`kron`: entry (i, j) of A times all of B, at (i * B's rows, j * B's columns). As 'bsr' a B that is at least half full is
    one block of the answer."""
    var na = a.count()
    var nb = b.count()
    shape_checked("kron", a.rows * b.rows, a.cols * b.cols)
    count_checked("kron", na * nb)
    var rows = a.rows * b.rows
    var cols = a.cols * b.cols
    var count = na * nb
    var m = _maker(a, b, count)
    var row = m.take_ints(2 * count)
    var value = m.take_words(count)
    if count > 0:
        var q = StepInts(nb, 0, na, 2 * na, pack_pair(b.rows, b.cols), 0, na, row)
        if a.real:
            m.run.run[MK_KRON](count, 8 * count, q)
        else:
            m.run.run[MK_KRON_WHOLE](count, 8 * count, q)
    var full = 2 * nb >= b.rows * b.cols
    return m.answer(_At(count, row, row + count, value), rows, cols, format, b.rows if full else 0, b.cols if full else 0)


def make_kronsum(a: Entries, b: Entries, format: Int) raises -> Made:
    """`kronsum`: kron(I, A) + kron(B, I), the sums that are zero left out."""
    var na = a.count()
    var nb = b.count()
    shape_checked("kronsum", a.rows * b.rows, a.rows * b.rows)
    var count = na * b.rows + nb * a.rows
    count_checked("kronsum", count)
    var order = a.rows * b.rows
    var m = _maker(a, b, count)
    var row = m.take_ints(2 * count)
    var value = m.take_words(count)
    var e = _At(count, row, row + count, value)
    if count > 0:
        m.run.run[MK_KRONSUM](count, 8 * count, StepInts(na, nb, a.rows, b.rows, 0, 0, row, value))
        e = m.lines(e, order, order, False)[0]
        e = m.kept(e, KEEP_NONZERO)
    return m.answer(e, order, order, format)


def make_stack(blocks: List[Entries], first_row: List[Int], first_col: List[Int], rows: Int, cols: Int, real: Bool,
               format: Int, who: String) raises -> Made:
    """The blocks, each with its first row and column in a rows x cols matrix: the stacks and the block matrices."""
    shape_checked(who, rows, cols)
    var ints = List[Int32]()
    var words = List[UInt64]()
    var starts: List[Int32] = [Int32(0)]
    for k in range(len(blocks)):  # driver-loop: over the blocks
        words.extend(Span(blocks[k].value))
        count_checked(who, len(words))
        starts.append(Int32(len(words)))
    var count = len(words)
    for k in range(len(blocks)):  # driver-loop: over the blocks
        ints.extend(Span(blocks[k].row))
    for k in range(len(blocks)):  # driver-loop: over the blocks
        ints.extend(Span(blocks[k].col))
    ints.extend(Span(starts))
    for k in range(len(blocks)):  # driver-loop: over the blocks
        ints.append(Int32(first_row[k]))
    for k in range(len(blocks)):  # driver-loop: over the blocks
        ints.append(Int32(first_col[k]))
    var m = SparseMaker(ints^, words^, 0, 0, real)
    if count > 0:
        m.run.run[MK_SHIFT](count, 8 * count, StepInts(2 * count, len(blocks), 0, count))
    return m.answer(_At(count, 0, count, 0), rows, cols, format)


def make_table(var table: List[UInt64], width: Int, offsets: List[Int], rows: Int, cols: Int, real: Bool, format: Int,
               who: String) raises -> Made:
    """`spdiags`: entry c of line j of the table stands in column c of diagonal offsets[j]; what falls outside the matrix, and
    the zeros, are no entries. As 'dia' the table itself."""
    shape_checked(who, rows, cols)
    count_checked(who, len(table))
    if format == SP_DIA:
        var made = Made(SP_DIA, rows, cols)
        made.data_shape = [len(offsets), width]
        made.data = table^
        for k in range(len(offsets)):  # small-loop(the diagonals)
            made.offsets.append(Int32(offsets[k]))
        return made^
    var ints = _narrow(offsets)
    var cells = len(table)
    var m = SparseMaker(ints^, table^, 3 * cells, 0, real)
    return m.answer(_table_entries(m, 0, 0, width, cells, rows, cols, format), rows, cols, format)


def _table_entries(mut m: SparseMaker, offsets: Int, table: Int, width: Int, cells: Int, rows: Int, cols: Int,
                   format: Int) raises -> _At:
    """The entries of a table of diagonals. A coo answer has them row by row, as the reference's, which goes through csr; the
    other formats order them themselves."""
    var row = m.take_ints(2 * cells)
    m.run.run[MK_CELL](cells, 4 * cells, StepInts(width, rows, cols, offsets, table, row, row + cells, 1 if m.real else 0))
    var e = m.kept(_At(cells, row, row + cells, table), KEEP_VALID)
    if format == SP_COO and e.count > 0:
        e = m.lines(e, rows, cols, False)[0]
    return e


def _narrow(values: List[Int]) -> List[Int32]:
    var got = List[Int32](capacity=len(values))
    for k in range(len(values)):  # small-loop(the diagonals)
        got.append(Int32(values[k]))
    return got^


def make_diagonals(var numbers: List[UInt64], starts: List[Int], offsets: List[Int], rows: Int, cols: Int, real: Bool,
                   format: Int) raises -> Made:
    """`diags`: diagonal j is numbers[starts[j]] .. numbers[starts[j + 1] - 1], or one number for all of it."""
    shape_checked("diags", rows, cols)
    var width = 0
    for j in range(len(offsets)):  # small-loop(the diagonals)
        width = max(width, min(rows + offsets[j], cols - offsets[j]) + max(0, offsets[j]))
    var cells = width * len(offsets)
    count_checked("diags", cells)
    var ints = _narrow(offsets)
    ints.extend(Span(_narrow(starts)))
    var m = SparseMaker(ints^, numbers^, 3 * cells, cells, real)
    var table = m.take_words(cells)
    m.run.run[MK_DIAGONALS](cells, 4 * cells, StepInts(width, rows, cols, 0, len(offsets), 0, table))
    if format == SP_DIA:
        var made = Made(SP_DIA, rows, cols)
        made.data = m.run.words(table, cells)
        made.data_shape = [len(offsets), width]
        made.offsets = _narrow(offsets)
        return made^
    return m.answer(_table_entries(m, 0, table, width, cells, rows, cols, format), rows, cols, format)


def make_random(rows: Int, cols: Int, count: Int, seed: Int, real: Bool, format: Int) raises -> Made:
    """`count` entries at places drawn without repetition, their values uniform in [0, 1) or, whole, over every integer."""
    shape_checked("random", rows, cols)
    count_checked("random", count)
    var cells = rows * cols
    var half = 1
    while (1 << (2 * half)) < cells:  # small-loop(at most 31: the bits of half a place)
        half += 1
    var m = SparseMaker(List[Int32](), List[UInt64](), 2 * count, count, real)
    var row = m.take_ints(2 * count)
    var value = m.take_words(count)
    var q = StepInts(rows, half, cells, seed, row, row + count, value)
    if real:
        m.run.run[MK_RANDOM](count, 2000 * count, q)
    else:
        m.run.run[MK_RANDOM_WHOLE](count, 2000 * count, q)
    return m.answer(_At(count, row, row + count, value), rows, cols, format)
