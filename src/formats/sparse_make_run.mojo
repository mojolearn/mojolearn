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

ON THE DEVICE (audit w1238a). A matrix whose arrays a session has there is copied into the arena there (`given`, then `lent`), and
the answer of a call that was lent one stays: `SparseMaker.answer` leaves each array in words of its own (`Made.there`,
`Made.owned`) and brings home the counts alone. The offsets of a table of diagonals, one a diagonal, are the host's always.

CARE: once per call; one upload; the arena grows by doubling when a count is known, a device copy each time. No state."""
from max.gpu.host import DeviceContext
from core.device_result import DeviceAnswer
from core.device_sort64 import device_sort_ids64
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32
from core.host_column import host_items
from core.host_sort64 import host_sort_ids64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.step_run import StepBody, StepInts, StepRun
from core.transfer import transfer_upload_into
from std.memory import bitcast
from formats.sparse_lent import LP_COL, LP_INDICES, LP_INDPTR, LP_ROW, LentParts, Numbers, words_copy
from formats.sparse_make_body import (
    KEEP_LOWER, KEEP_NONZERO, KEEP_UPPER, KEEP_VALID, KEY_BASE, MK_CANON, MK_CELL, MK_COPY, MK_COPY_WORDS, MK_CUT, MK_DENSE_CELL, MK_DIAGONALS,
    MK_FROM_F32, MK_FROM_I32, MK_HEAD, MK_KEY, MK_KEY_DIAGONAL, MK_KEY_LINE, MK_KRON, MK_KRONSUM, MK_KRON_WHOLE, MK_LINES_OF, MK_MARK,
    MK_MERGE, MK_MERGE_WHOLE, MK_MOST, MK_POINTERS, MK_RANDOM, MK_RANDOM_WHOLE, MK_REAL_OF, MK_ROUND, MK_SCAN_ADD, MK_SCAN_PART,
    MK_SHIFT, MK_TAKE, MK_TO_BLOCKS, MK_TO_DIAGONALS, MK_TO_F32, MK_TO_I32, MK_WRAP, MK_ZERO_INTS, MK_ZERO_WORDS,
    MakeBody, SCAN_PART, pack_pair, scan_room,
)
from formats.sparse_values import values_dtype_is_real

comptime SP_CSR = 0
comptime SP_CSC = 1
comptime SP_COO = 2
comptime SP_DIA = 3
comptime SP_BSR = 4
comptime SP_OWN = 5  #: format=None: the entry names the function's own (sparse_make_entry.mojo `_format`)
comptime SP_DENSE = 8  #: a dense matrix on the device: `data` alone, by rows (6 and 7 are the matrix types' dok and lil)

comptime _I32_MAX = 2147483647
comptime _DEVICE = not MEMBER_ROUTE_COLUMN_HOST


struct Entries(Movable):
    """A matrix as the host holds it: its shape and its entries in stored order. `real`: the values are float64 bits, else
    int64's. One that a session has on the device holds no entry but the matrix itself (`lent`: one, or none)."""
    var rows: Int
    var cols: Int
    var row: List[Int32]
    var col: List[Int32]
    var value: List[UInt64]
    var real: Bool
    var lent: List[Made]
    var whole: Bool  # of a dense one on the device: its zeros are entries too

    def __init__(out self, rows: Int, cols: Int, real: Bool):
        self.rows = rows
        self.cols = cols
        self.row = List[Int32]()
        self.col = List[Int32]()
        self.value = List[UInt64]()
        self.real = real
        self.lent = List[Made]()
        self.whole = False

    def count(self) -> Int:
        return len(self.value)


struct Made(Movable):
    """A matrix in its format, by the reference's names: csr and csc `indices` and `indptr`; coo `row` and `col`; dia `offsets`
    and a table `data` of `data_shape`; bsr `indices`, `indptr` and blocks (count, rows, columns).

    An array that lies on the device is an empty list here and an address in `there`; `owned` holds those a plan of this call
    made. `stays`: what is made of the matrix is left on the device, its numbers in `dtype`."""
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
    var there: LentParts
    var owned: List[DeviceAnswer]
    var stays: Bool
    var dtype: Int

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
        self.there = LentParts()
        self.owned = List[DeviceAnswer]()
        self.stays = False
        self.dtype = FN_F64

    def numbers(self) -> Int:
        """How many numbers `data` has, by its shape: they may be on the device, or not asked for."""
        var n = 1
        for k in range(len(self.data_shape)):  # small-loop(the array's axes: at most 3)
            n *= self.data_shape[k]
        return n

    def held(self, part: Int) -> Int:
        """How many elements an array of places (LP_*) has, wherever it lies."""
        if part == LP_INDICES:
            return self.there.n_indices if self.there.indices != 0 else len(self.indices)
        if part == LP_INDPTR:
            return self.there.n_indptr if self.there.indptr != 0 else len(self.indptr)
        if part == LP_ROW:
            return self.there.n_row if self.there.row != 0 else len(self.row)
        return self.there.n_col if self.there.col != 0 else len(self.col)

    def put(mut self, part: Int, var values: List[Int32]):
        """An array of places on the host."""
        if part == LP_INDICES:
            self.indices = values^
        elif part == LP_INDPTR:
            self.indptr = values^
        elif part == LP_ROW:
            self.row = values^
        else:
            self.col = values^

    def take_numbers(mut self, var numbers: Numbers):
        """`data`, here or there."""
        swap(self.data, numbers.words)
        self.there.data = numbers.there
        self.there.given = numbers.given
        while len(numbers.owned) > 0:  # small-loop(at most one)
            self.owned.append(numbers.owned.pop())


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


struct Place(ImplicitlyCopyable, Movable):
    """Where a matrix' arrays stand in the arena, after `given` and, of those on the device, `SparseMaker.lent`."""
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
    var given: Int  # of a dense matrix: the dtype its numbers have in the arena, and the one its entries are to have
    var dtype: Int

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
        self.given = FN_F64
        self.dtype = FN_F64


def _ascends(made: Made) -> Bool:
    """Whether every line of a csr or csc matrix has its indices strictly ascending. One on the device was asked when its places
    were checked (formats/sparse_lent.mojo `lent_lines_fault`)."""
    if made.there.places():
        return made.there.ascends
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
    """A matrix' arrays behind the words the host sends. One that lies on the device adds nothing: `SparseMaker.lent` puts it."""
    var p = Place(made.format, made.rows, made.cols)
    p.numbers = made.numbers()  # (by the shape: a plan of places alone is given a matrix without its numbers)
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
    elif made.format != SP_DENSE:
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


def lent_room(made: Made) -> Int:
    """The int32 words the arrays of `made` that lie on the device take in the arena; as many 64-bit words are enough for them."""
    if not made.stays:
        return 0
    return made.there.n_indices + made.there.n_indptr + made.there.n_row + made.there.n_col + (
        made.numbers() if made.there.data != 0 else 0)


struct SparseMaker[B: StepBody](Movable):
    """One call's arena and its steps. `ints` and `words` say how much of each is taken. `B`: the body whose steps run over it, one
    that has MakeBody's (the matrix types add their own to them: sparse/array_body.mojo). `stays`: the answer's arrays are left on
    the device, its numbers in `dtype`."""
    var run: StepRun[Self.B, _DEVICE]
    var ints: Int
    var words: Int
    var room_ints: Int
    var room_words: Int
    var real: Bool
    var stays: Bool
    var dtype: Int

    def __init__(out self, var ints: List[Int32], var words: List[UInt64], more_ints: Int, more_words: Int, real: Bool) raises:
        """What the host sends, and room for what the first steps make."""
        self.ints = len(ints)
        self.words = len(words)
        self.room_ints = max(self.ints + more_ints, 1)
        self.room_words = max(self.words + more_words, 1)
        self.real = real
        self.stays = False
        self.dtype = FN_F64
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

    # ---- arrays on the device (module note). Every copy and step is enqueued on the arena's queue

    def lend_ints(mut self, address: Int, count: Int) raises -> Int:
        """Where the `count` 32-bit words at device `address` stand now."""
        var at = self.take_ints(count)
        comptime if _DEVICE:
            words_copy[DType.int32](self.run.ctx[0], Int(self.run.on_i[0].unsafe_ptr()) + 4 * at, address, count)
        return at

    def lend_words(mut self, address: Int, count: Int, given: Int, dtype: Int) raises -> Int:
        """Where the `count` numbers of dtype `given` at device `address` stand now, as values of `dtype`."""
        var at = self.take_words(count)
        comptime if _DEVICE:
            if count < 1:
                return at
            if given == FN_F32 or given == FN_I32:
                var bits = self.lend_ints(address, count)
                if given == FN_F32:
                    self.run.run[MK_FROM_F32](count, 2 * count, StepInts(bits, at))
                else:
                    self.run.run[MK_FROM_I32](count, count, StepInts(bits, at))
            else:
                words_copy[DType.uint64](self.run.ctx[0], Int(self.run.on_u[0].unsafe_ptr()) + 8 * at, address, count)
            self.recast(at, count, given, dtype)
        return at

    def recast(mut self, at: Int, count: Int, given: Int, dtype: Int) raises:
        """The `count` words at `at`, values of dtype `given`, as values of `dtype` (formats/sparse_matrix.mojo `_recast`)."""
        comptime if _DEVICE:
            if count < 1 or given == dtype:
                return
            var q = StepInts(at, at)
            var real = values_dtype_is_real(dtype)
            if values_dtype_is_real(given) and not real:
                self.run.run[MK_CUT](count, 2 * count, q)
            elif real and not values_dtype_is_real(given):
                self.run.run[MK_REAL_OF](count, 2 * count, q)
            if dtype == FN_F32:
                self.run.run[MK_ROUND](count, 2 * count, q)
            elif dtype == FN_I32:
                self.run.run[MK_WRAP](count, count, q)

    def numbers(mut self, given: Numbers, sent: Int) raises -> Int:
        """Where the numbers of an argument stand: at `sent`, which the host's upload had them at, or a copy of the device's."""
        return self.lend_words(given.there, given.count, given.given, given.dtype) if given.there != 0 else sent

    def put_ints(mut self, values: List[Int32]) raises -> Int:
        """Where a few whole numbers of the host, known after the arena was made, stand now. Waits."""
        var at = self.take_ints(len(values))
        comptime if _DEVICE:
            if len(values) > 0:
                var part = self.run.on_i[0].create_sub_buffer[DType.int32](at, len(values))
                transfer_upload_into[DType.int32](self.run.ctx[0], part, values, len(values))
                _ = part^
        else:
            for k in range(len(values)):  # small-loop(three numbers a block)
                self.run.i[at + k] = values[k]
        return at

    def lent(mut self, a: Made, mut p: Place, numbers: Bool = True) raises:
        """The arrays of `a` that lie on the device, into the arena, where `p` says from here on; without its `numbers` for a plan
        that reads its places alone. A dense matrix' stay values of their own dtype until its zeros are left out."""
        comptime if _DEVICE:
            if not a.stays:
                return
            self.stays = True
            self.dtype = a.dtype
            p.given = a.there.given
            p.dtype = a.dtype
            if a.there.data != 0 and numbers:
                p.value = self.lend_words(a.there.data, p.numbers, a.there.given, a.there.given if a.format == SP_DENSE else a.dtype)
            if a.there.indices != 0:
                p.minor = self.lend_ints(a.there.indices, a.there.n_indices)
            if a.there.indptr != 0:
                p.pointers = self.lend_ints(a.there.indptr, a.there.n_indptr)
            if a.there.row != 0:
                p.major = self.lend_ints(a.there.row, a.there.n_row)
            if a.there.col != 0:
                p.minor = self.lend_ints(a.there.col, a.there.n_col)

    def arrived(mut self, p: Place, whole: Bool = False) raises -> _At:
        """The numbers a csr, csc, coo or dense matrix stores, as entries in stored order: of a dense one those that are not zero,
        or, `whole`, all."""
        if p.numbers == 0 or p.format == SP_COO:
            return _At(p.numbers, p.major, p.minor, p.value)
        if p.format == SP_DENSE:
            var row = self.take_ints(2 * p.numbers)
            self.run.run[MK_DENSE_CELL](p.numbers, 2 * p.numbers, StepInts(p.cols, row, row + p.numbers))
            var e = _At(p.numbers, row, row + p.numbers, p.value)
            if not whole:
                var real = self.real
                self.real = values_dtype_is_real(p.given)  # (a zero is asked of the numbers as they are given)
                e = self.kept(e, KEEP_NONZERO)
                self.real = real
            self.recast(e.value, e.count, p.given, p.dtype)
            return e
        var major = self.take_ints(p.numbers)
        self.run.run[MK_LINES_OF](p.numbers, 20 * p.numbers, StepInts(p.pointers, p.rows if p.format == SP_CSR else p.cols, major))
        if p.format == SP_CSR:
            return _At(p.numbers, major, p.minor, p.value)
        return _At(p.numbers, p.minor, major, p.value)

    def laid(mut self, e: _At, row: Int, col: Int, value: Int) raises:
        """The entries copied to the places named."""
        self.run.run[MK_COPY](e.count, 3 * e.count, StepInts(e.row, e.col, e.value, row, col, value))

    def give_places(mut self, mut made: Made, part: Int, at: Int, count: Int) raises:
        """`count` int32 words of the arena as an array of places (LP_*) of an answer: brought home, or left on the device."""
        comptime if _DEVICE:
            if self.stays and count > 0:
                var words = DeviceAnswer(self.run.ctx[0], (count + 1) // 2 * 8)
                words_copy[DType.int32](self.run.ctx[0], words.address, Int(self.run.on_i[0].unsafe_ptr()) + 4 * at, count)
                made.there.put(part, words.address, count)
                made.owned.append(words^)
                return
        made.put(part, self.run.ints(at, count))

    def give_numbers(mut self, at: Int, count: Int, dtype: Int) raises -> Numbers:
        """`count` 64-bit words of the arena, the answer's last use of them, as numbers of `dtype`: brought home, or left on the
        device in that dtype, a NaN as the one quiet NaN."""
        comptime if _DEVICE:
            if self.stays and count > 0:
                var ctx = self.run.ctx[0].copy()
                var wide = dtype != FN_F32 and dtype != FN_I32
                var words = DeviceAnswer(ctx, count * 8 if wide else (count + 1) // 2 * 8)
                if wide:
                    if dtype == FN_F64:
                        self.run.run[MK_CANON](count, count, StepInts(at, at))
                    words_copy[DType.uint64](ctx, words.address, Int(self.run.on_u[0].unsafe_ptr()) + 8 * at, count)
                else:
                    var bits = self.take_ints(count)
                    if dtype == FN_F32:
                        self.run.run[MK_TO_F32](count, count, StepInts(at, bits))
                    else:
                        self.run.run[MK_TO_I32](count, count, StepInts(at, bits))
                    words_copy[DType.int32](ctx, words.address, Int(self.run.on_i[0].unsafe_ptr()) + 4 * bits, count)
                var made = Numbers(words.address, dtype, dtype, count)
                made.owned.append(words^)
                return made^
        return Numbers(self.run.words(at, count), dtype)

    def settled(mut self) raises:
        """Waits for the copies that leave an answer on the device: the arena goes after it."""
        comptime if _DEVICE:
            if self.stays:
                self.run.ctx[0].synchronize()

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
        """The entries as a matrix of the format; for 'bsr' of the block shape given, or of the reference's estimate. Waits: the
        arena may go."""
        var made = self.opened(format, rows, cols)
        if format == SP_COO:
            self.give_places(made, LP_ROW, given.row, given.count)
            self.give_places(made, LP_COL, given.col, given.count)
            made.take_numbers(self.give_numbers(given.value, given.count, self.dtype))
            made.data_shape = [given.count]
            self.settled()
            return made^
        if given.count == 0:
            _empty(made)
            return made^
        var by_column = format == SP_CSC
        var merged = self.lines(given, cols if by_column else rows, rows if by_column else cols, by_column)
        var e = merged[0]
        if format == SP_CSR or format == SP_CSC:
            self.lined(made, merged[1], (cols if by_column else rows) + 1, e.row if by_column else e.col, e)
        elif format == SP_DIA:
            self._diagonals(made, e)
        else:
            self._blocks(made, e, block_rows, block_cols)
        self.settled()
        return made^

    def opened(self, format: Int, rows: Int, cols: Int) -> Made:
        """An answer without its arrays, left where this call's answers are."""
        var made = Made(format, rows, cols)
        made.stays = self.stays
        made.dtype = self.dtype
        return made^

    def lined(mut self, mut made: Made, pointers: Int, offsets: Int, across: Int, e: _At) raises:
        """The arrays of a csr or csc answer: `offsets` offsets at `pointers`, the entries' places across a line at `across`."""
        self.give_places(made, LP_INDPTR, pointers, offsets)
        self.give_places(made, LP_INDICES, across, e.count)
        made.take_numbers(self.give_numbers(e.value, e.count, self.dtype))
        made.data_shape = [e.count]
        made.there.ascends = True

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
        made.take_numbers(self.give_numbers(table, lines * width, self.dtype))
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
        self.give_places(made, LP_INDPTR, starts, lines + 1)
        self.give_places(made, LP_INDICES, names, blocks)
        made.take_numbers(self.give_numbers(table, blocks * size, self.dtype))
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


comptime Maker = SparseMaker[MakeBody]


def _sent(a: Entries, mut ints: List[Int32], mut words: List[UInt64]) -> Place:
    """One of several matrices behind the words the host sends (`given`), its entries as they are listed."""
    if len(a.lent) > 0:
        return given(a.lent[0], ints, words)
    var p = Place(SP_COO, a.rows, a.cols)
    p.numbers = a.count()
    p.value = len(words)
    words.extend(Span(a.value))
    p.major = len(ints)
    ints.extend(Span(a.row))
    p.minor = len(ints)
    ints.extend(Span(a.col))
    return p


def _arrived(mut m: Maker, a: Entries, sent: Place) raises -> _At:
    """Where that matrix' entries stand once the arena is made."""
    var p = sent
    if len(a.lent) > 0:
        m.lent(a.lent[0], p)
    return m.arrived(p, a.whole)


def _maker(a: Entries, mut e: _At) raises -> Maker:
    """The arena of one matrix: its rows, then its columns; its values. `e`: where its entries stand."""
    if len(a.lent) == 0:
        var n = a.count()
        e = _At(n, 0, n, 0)
        var ints = a.row.copy()
        ints.extend(Span(a.col))
        return Maker(ints^, a.value.copy(), 0, 0, a.real)
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a.lent[0], ints, words)
    var m = Maker(ints^, words^, 4 * lent_room(a.lent[0]), lent_room(a.lent[0]), a.real)
    m.lent(a.lent[0], p)
    e = m.arrived(p, a.whole)
    return m^


struct _Pair(ImplicitlyCopyable, Movable):
    """Two matrices' entries one after the other: how many each has, where A's rows stand (its columns, B's rows and B's columns
    after them) and where A's values do (B's after them, the last words taken)."""
    var na: Int
    var nb: Int
    var at: Int
    var word: Int

    def __init__(out self, na: Int, nb: Int, at: Int, word: Int):
        self.na = na
        self.nb = nb
        self.at = at
        self.word = word


def _maker(a: Entries, b: Entries, made: Int, mut both: _Pair) raises -> Maker:
    """The arena of two matrices, one after the other, with room for `made` entries."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    if len(a.lent) == 0 and len(b.lent) == 0:
        ints.extend(Span(a.row))
        ints.extend(Span(a.col))
        ints.extend(Span(b.row))
        ints.extend(Span(b.col))
        words.extend(Span(a.value))
        words.extend(Span(b.value))
        both = _Pair(a.count(), b.count(), 0, 0)
        return Maker(ints^, words^, 2 * made, made, a.real)
    var first = _sent(a, ints, words)
    var second = _sent(b, ints, words)
    var m = Maker(ints^, words^, 0, 0, a.real)
    var x = _arrived(m, a, first)
    var y = _arrived(m, b, second)
    var at = m.take_ints(2 * (x.count + y.count))
    var word = m.take_words(x.count + y.count)
    both = _Pair(x.count, y.count, at, word)
    m.laid(x, both.at, both.at + x.count, both.word)
    m.laid(y, both.at + 2 * x.count, both.at + 2 * x.count + y.count, both.word + x.count)
    return m^


def make_from(a: Entries, format: Int, transposed: Bool = False) raises -> Made:
    """The matrix itself, or its transpose, in the format."""
    var e = _At(0, 0, 0, 0)
    var m = _maker(a, e)
    if transposed:
        return m.answer(_At(e.count, e.col, e.row, e.value), a.cols, a.rows, format)
    return m.answer(e, a.rows, a.cols, format)


def make_part(a: Entries, what: Int, k: Int, format: Int) raises -> Made:
    """`tril` (KEEP_LOWER) and `triu` (KEEP_UPPER)."""
    var e = _At(0, 0, 0, 0)
    var m = _maker(a, e)
    e = m.kept(e, what, k)
    return m.answer(e, a.rows, a.cols, format)


def make_found(a: Entries) raises -> Made:
    """`find`: the entries by row and then by column, the repeated ones summed and the zeros left out, as coo."""
    var e = _At(0, 0, 0, 0)
    var m = _maker(a, e)
    if e.count > 0:
        e = m.lines(e, a.rows, a.cols, False)[0]
        e = m.kept(e, KEEP_NONZERO)
    return m.answer(e, a.rows, a.cols, SP_COO)


def make_kron(a: Entries, b: Entries, format: Int) raises -> Made:
    """`kron`: entry (i, j) of A times all of B, at (i * B's rows, j * B's columns). As 'bsr' a B that is at least half full is
    one block of the answer."""
    shape_checked("kron", a.rows * b.rows, a.cols * b.cols)
    count_checked("kron", a.count() * b.count())
    var rows = a.rows * b.rows
    var cols = a.cols * b.cols
    var both = _Pair(0, 0, 0, 0)
    var m = _maker(a, b, a.count() * b.count(), both)
    var na = both.na
    var nb = both.nb
    var count = na * nb
    count_checked("kron", count)  # (a matrix on the device is counted when it has arrived)
    var row = m.take_ints(2 * count)
    var value = m.take_words(count)
    if count > 0:
        var q = StepInts(nb, both.at, na, both.at + 2 * na, pack_pair(b.rows, b.cols), both.word, both.word + na, row)
        if a.real:
            m.run.run[MK_KRON](count, 8 * count, q)
        else:
            m.run.run[MK_KRON_WHOLE](count, 8 * count, q)
    var full = 2 * nb >= b.rows * b.cols
    return m.answer(_At(count, row, row + count, value), rows, cols, format, b.rows if full else 0, b.cols if full else 0)


def make_kronsum(a: Entries, b: Entries, format: Int) raises -> Made:
    """`kronsum`: kron(I, A) + kron(B, I), the sums that are zero left out."""
    shape_checked("kronsum", a.rows * b.rows, a.rows * b.rows)
    var sent = a.count() * b.rows + b.count() * a.rows
    count_checked("kronsum", sent)
    var order = a.rows * b.rows
    var both = _Pair(0, 0, 0, 0)
    var m = _maker(a, b, sent, both)
    var count = both.na * b.rows + both.nb * a.rows
    count_checked("kronsum", count)  # (a matrix on the device is counted when it has arrived)
    var row = m.take_ints(2 * count)
    var value = m.take_words(count)
    var e = _At(count, row, row + count, value)
    if count > 0:
        m.run.run[MK_KRONSUM](count, 8 * count, StepInts(both.na, both.nb, a.rows, b.rows, both.at, both.word, row, value))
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
        if len(blocks[k].lent) > 0:
            return _stack_there(blocks, first_row, first_col, rows, cols, real, format, who)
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
    var m = Maker(ints^, words^, 0, 0, real)
    if count > 0:
        m.run.run[MK_SHIFT](count, 8 * count, StepInts(2 * count, len(blocks), 0, count))
    return m.answer(_At(count, 0, count, 0), rows, cols, format)


def _stack_there(blocks: List[Entries], first_row: List[Int], first_col: List[Int], rows: Int, cols: Int, real: Bool,
                 format: Int, who: String) raises -> Made:
    """`make_stack` where a block lies on the device: the same steps, the blocks' entries laid one after another when they have
    arrived and their counts are known."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var places = List[Place]()
    for k in range(len(blocks)):  # driver-loop: over the blocks
        places.append(_sent(blocks[k], ints, words))
    var m = Maker(ints^, words^, 0, 0, real)
    var here = List[_At]()
    var starts: List[Int32] = [Int32(0)]
    var count = 0
    for k in range(len(blocks)):  # driver-loop: over the blocks
        here.append(_arrived(m, blocks[k], places[k]))
        count += here[k].count
        count_checked(who, count)
        starts.append(Int32(count))
    for k in range(len(blocks)):  # driver-loop: over the blocks
        starts.append(Int32(first_row[k]))
    for k in range(len(blocks)):  # driver-loop: over the blocks
        starts.append(Int32(first_col[k]))
    var row = m.take_ints(2 * count)
    var value = m.take_words(count)
    for k in range(len(blocks)):  # driver-loop: over the blocks
        var first = Int(starts[k])
        m.laid(here[k], row + first, row + count + first, value + first)
    var at = m.put_ints(starts)
    m.run.run[MK_SHIFT](count, 8 * count, StepInts(at, len(blocks), row, row + count))
    return m.answer(_At(count, row, row + count, value), rows, cols, format)


#: `keeps` of a call whose answer comes home
comptime MAKE_HOME = -1


def make_table(var table: Numbers, width: Int, offsets: List[Int], rows: Int, cols: Int, real: Bool, format: Int,
               who: String) raises -> Made:
    """`spdiags`: entry c of line j of the table stands in column c of diagonal offsets[j]; what falls outside the matrix, and
    the zeros, are no entries. As 'dia' the table itself."""
    shape_checked(who, rows, cols)
    count_checked(who, table.count)
    var there = table.there != 0
    if format == SP_DIA:
        var made = Made(SP_DIA, rows, cols)
        made.stays = there
        made.dtype = table.dtype
        made.data_shape = [len(offsets), width]
        made.take_numbers(table^)
        for k in range(len(offsets)):  # small-loop(the diagonals)
            made.offsets.append(Int32(offsets[k]))
        return made^
    var ints = _narrow(offsets)
    var cells = table.count
    var words = List[UInt64]()
    swap(words, table.words)
    var m = Maker(ints^, words^, 3 * cells, 0, real)
    m.stays = there
    m.dtype = table.dtype
    var at = m.numbers(table, 0)
    return m.answer(_table_entries(m, 0, at, width, cells, rows, cols, format), rows, cols, format)


def _table_entries(mut m: Maker, offsets: Int, table: Int, width: Int, cells: Int, rows: Int, cols: Int,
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


def make_diagonals(var numbers: List[Numbers], starts: List[Int], offsets: List[Int], rows: Int, cols: Int, real: Bool,
                   format: Int, keeps: Int = MAKE_HOME) raises -> Made:
    """`diags`: diagonal j is numbers starts[j] .. starts[j + 1] - 1 of the lists of numbers one after another, or one number for
    all of it. keeps: the dtype of an answer that stays on the device though no number lies there (`MAKE_HOME`: it does not)."""
    shape_checked("diags", rows, cols)
    var width = 0
    for j in range(len(offsets)):  # small-loop(the diagonals)
        width = max(width, min(rows + offsets[j], cols - offsets[j]) + max(0, offsets[j]))
    var cells = width * len(offsets)
    count_checked("diags", cells)
    var ints = _narrow(offsets)
    ints.extend(Span(_narrow(starts)))
    var words = List[UInt64]()
    var there = False
    for j in range(len(numbers)):  # driver-loop: over the diagonals
        there = there or numbers[j].there != 0
        words.extend(Span(numbers[j].words))
    var m = Maker(ints^, words^, 3 * cells, cells + (starts[len(starts) - 1] if there else 0), real)
    var first = 0
    if there:  # (the numbers one after another, those of the host copied to their place among the device's)
        m.stays = True
        m.dtype = numbers[0].dtype
        first = m.words
        var before = 0
        for j in range(len(numbers)):  # driver-loop: over the diagonals
            var at = m.numbers(numbers[j], before)
            if numbers[j].there == 0:
                var to = m.take_words(numbers[j].count)
                m.run.run[MK_COPY_WORDS](numbers[j].count, numbers[j].count, StepInts(at, to))
                before += numbers[j].count
    elif keeps != MAKE_HOME:
        m.stays = True
        m.dtype = keeps
    var table = m.take_words(cells)
    m.run.run[MK_DIAGONALS](cells, 4 * cells, StepInts(width, rows, cols, 0, len(offsets), first, table))
    if format == SP_DIA:
        var made = m.opened(SP_DIA, rows, cols)
        made.take_numbers(m.give_numbers(table, cells, m.dtype))
        made.data_shape = [len(offsets), width]
        made.offsets = _narrow(offsets)
        m.settled()
        return made^
    return m.answer(_table_entries(m, 0, table, width, cells, rows, cols, format), rows, cols, format)


def make_random(rows: Int, cols: Int, count: Int, seed: Int, real: Bool, format: Int, keeps: Int = MAKE_HOME) raises -> Made:
    """`count` entries at places drawn without repetition, their values uniform in [0, 1) or, whole, over every integer.
    keeps: as `make_diagonals`'."""
    shape_checked("random", rows, cols)
    count_checked("random", count)
    var cells = rows * cols
    var half = 1
    while (1 << (2 * half)) < cells:  # small-loop(at most 31: the bits of half a place)
        half += 1
    var m = Maker(List[Int32](), List[UInt64](), 2 * count, count, real)
    if keeps != MAKE_HOME:
        m.stays = True
        m.dtype = keeps
    var row = m.take_ints(2 * count)
    var value = m.take_words(count)
    var q = StepInts(rows, half, cells, seed, row, row + count, value)
    if real:
        m.run.run[MK_RANDOM](count, 2000 * count, q)
    else:
        m.run.run[MK_RANDOM_WHOLE](count, 2000 * count, q)
    return m.answer(_At(count, row, row + count, value), rows, cols, format)
