# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL OF LISTS AND MATRICES ON THIS LIBRARY'S COLUMN: `ListArena[B, NAME]`, its arena and its steps, over a family's body `B` that
holds the steps of the sparse constructors (below OT_FIRST) and those over lists and matrices (formats/list_cells.mojo `matrix_step`, the
kinds below 32) beside its own. The optimal transport calls (ot/run.mojo `OtRun`) and the time series calls (tsml/run.mojo `TsRun`) are
the two. The arena, its growth, the stable sort and the widening of a float32 array that lies on the device are the sparse constructors'
own (formats/sparse_make_run.mojo `SparseMaker`). `NAME` is the module's, for a refusal's words.

A CALL: the caller's arrays are copied into the arena where they lie (one lent on the device by a device copy) and widened to
binary64 there; the steps are queued; the host reads the few numbers it goes on by (has every problem halted, is a value none) and,
at the end, the answers, or leaves them in device words where the call was lent an array (core/device_lent.mojo).

`mark` and `back` give the room of a finished part of a call to the next: a loop over subproblems takes its room once.

CARE: once per call; host loops are over the rounds of an iteration and small lists. LIFETIMES: the arena owns every buffer a step
reads; a view made for a copy is named after the wait that ends it. Cut out of ot/run.mojo by the lanes w1361 and w1393 (2026-12-31),
the methods unchanged, so that a second family runs them and not a copy, and here beside the arena they stand on, so that an edit of a
transport's words or steps rebuilds no other family. No state: a second binary compiling this file holds nothing."""
from core.d64_words import dcanon, dv, dw
from core.device_lent import LentAnswers, answer_land, answer_words, on_device_array
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32, FnArray, FnResult, fn_lent
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.step_run import StepBody, StepInts
from formats.list_words import (
    OF_COUNT, OF_NEGATIVE, OF_NUMBER, OK_CHECK, OK_FILL, OK_FILL_INTS, OK_FOLD, OK_MAP, OK_PRODUCT, OK_TURN, OK_WITH, OM_ABS,
    OT_BITS, OT_FIRST, OT_FOLD, OW_MUL,
)
from formats.sparse_make_body import MK_COPY_WORDS, MK_FROM_F32, MK_TO_F32
from formats.sparse_make_run import SparseMaker

comptime _DEVICE = not MEMBER_ROUTE_COLUMN_HOST
comptime _MOST = 2147483646


def ot_sized(who: String, count: Int) raises:
    """A count of words that one call's 32-bit places hold, or the refusal."""
    if count < 0 or count > _MOST:
        raise Error("ValueError: mojolearn." + who + ": " + String(count) + " numbers are more than one call's 32-bit places hold")


struct ListMark(ImplicitlyCopyable, Movable):
    """How much of the arena was taken."""
    var ints: Int
    var words: Int

    def __init__(out self, ints: Int, words: Int):
        self.ints = ints
        self.words = words


struct ListArena[B: StepBody, NAME: StaticString](Movable):
    """One call's arena and steps (module note)."""
    var m: SparseMaker[Self.B]
    #: an array of the call was lent where it lies on the device: the answers stay there
    var lent: Bool

    def __init__(out self, ints: Int, words: Int) raises:
        """Room for so many int32 and 64-bit words at first; it grows by doubling."""
        self.lent = False
        self.m = SparseMaker[Self.B](List[Int32](length=OF_COUNT, fill=Int32(0)), List[UInt64](length=1, fill=UInt64(0)), ints, words,
                                     True)

    # ---- the steps

    def step[KIND: Int, BITS: Int = 0](mut self, count: Int, work: Int, a0: Int = 0, a1: Int = 0, a2: Int = 0, a3: Int = 0,
                                       a4: Int = 0, a5: Int = 0, a6: Int = 0) raises:
        """Items 0 .. count - 1 of a step; `work` its scalar operations in all, about (they size the host's split)."""
        self.m.run.run[OT_FIRST + KIND * OT_BITS + BITS](count, work, StepInts(a0, a1, a2, a3, a4, a5, a6))

    def mark(self) -> ListMark:
        return ListMark(self.m.ints, self.m.words)

    def back(mut self, mark: ListMark):
        """What was taken since the mark is free again; the steps queued on it run before any that is given the room."""
        self.m.ints = mark.ints
        self.m.words = mark.words

    # ---- numbers in

    def array(mut self, given: FnArray) raises -> Int:
        """The numbers of a float32 or float64 array of the caller's as 64-bit words: the word they stand at. Waits."""
        var x = given.copy()
        var there = on_device_array(x)
        var count = x.count()
        ot_sized(String(Self.NAME), count)
        if there and count > 0:
            self.lent = True
            return self.m.lend_words(x.address, count, x.dtype, FN_F64)
        var at = self.m.take_words(count)
        if count < 1:
            return at
        if x.dtype != FN_F32:
            comptime if _DEVICE:
                var own = self.m.run.on_u[0].create_sub_buffer[DType.uint64](at, count)
                self.m.run.ctx[0].enqueue_copy(dst_buf=own, src_ptr=MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=x.address))
                self.m.run.ctx[0].synchronize()
                _ = own^  # a view, read by the copy the wait ended
            else:
                fn_lent[DType.uint64](Int(self.m.run.u.unsafe_ptr()) + 8 * at, count).copy_from(fn_lent[DType.uint64](x.address, count))
            return at
        var bits = self.whole(x.address, count)
        self.m.run.run[MK_FROM_F32](count, 2 * count, StepInts(bits, at))
        return at

    def whole(mut self, address: Int, count: Int) raises -> Int:
        """`count` 32-bit words of the host's in the arena: where they stand. Waits."""
        var at = self.m.take_ints(count)
        if count < 1:
            return at
        comptime if _DEVICE:
            var own = self.m.run.on_i[0].create_sub_buffer[DType.int32](at, count)
            self.m.run.ctx[0].enqueue_copy(dst_buf=own, src_ptr=MutPointer[Int32, MutAnyOrigin](unsafe_from_address=address))
            self.m.run.ctx[0].synchronize()
            _ = own^  # a view, read by the copy the wait ended
        else:
            fn_lent[DType.int32](Int(self.m.run.i.unsafe_ptr()) + 4 * at, count).copy_from(fn_lent[DType.int32](address, count))
        return at

    def labels(mut self, given: FnArray) raises -> Int:
        """An array of the caller's of 32-bit words (int32 numbers, or a float32 array's bits) in the arena: where it stands."""
        var x = given.copy()
        if on_device_array(x) and x.count() > 0:
            self.lent = True
            return self.m.lend_ints(x.address, x.count())
        return self.whole(x.address, x.count())

    def table(mut self, values: List[Int]) raises -> Int:
        """A few whole numbers of the host's (a description) in the arena: where they stand. Waits."""
        var words = List[Int32](capacity=len(values))
        for k in range(len(values)):  # small-loop(a description's numbers)
            ot_sized(String(Self.NAME), values[k])
            words.append(Int32(values[k]))
        return self.m.put_ints(words)

    def numbers(mut self, values: List[Float64]) raises -> Int:
        """A few numbers of the host's in the arena: the word they stand at. Waits."""
        var count = len(values)
        var at = self.m.take_words(count)
        comptime if _DEVICE:
            var words = List[UInt64](capacity=count)
            for k in range(count):  # small-loop(a few numbers)
                words.append(dw(values[k]))
            var own = self.m.run.on_u[0].create_sub_buffer[DType.uint64](at, count)
            self.m.run.ctx[0].enqueue_copy(dst_buf=own, src_ptr=MutPointer[UInt64, MutAnyOrigin](
                unsafe_from_address=Int(words.unsafe_ptr())))
            self.m.run.ctx[0].synchronize()
            _ = own^  # a view, read by the copy the wait ended
            _ = len(words)
        else:
            for k in range(count):  # small-loop(a few numbers)
                self.m.run.u[at + k] = dw(values[k])
        return at

    def fill(mut self, at: Int, count: Int, value: Float64) raises:
        """`count` words from `at` on become one number, which goes with the launch: no upload and no wait."""
        self.step[OK_FILL](count, count, at, Int(dw(value)))

    def number(mut self, value: Float64) raises -> Int:
        return self.filled(1, value)

    def filled(mut self, count: Int, value: Float64) raises -> Int:
        """`count` words of one number."""
        var at = self.m.take_words(count)
        self.fill(at, count, value)
        return at

    def filled_ints(mut self, count: Int, value: Int) raises -> Int:
        var at = self.m.take_ints(count)
        self.step[OK_FILL_INTS](count, count, at, value)
        return at

    def settle(mut self) raises:
        """Waits: every copy and step queued so far has run, and what they read outside the arena may go."""
        comptime if _DEVICE:
            self.m.run.ctx[0].synchronize()

    # ---- numbers out

    def read(mut self, at: Int, count: Int) raises -> List[Float64]:
        """A few numbers of the arena on the host. Waits."""
        var words = self.m.run.words(at, count)
        var made = List[Float64](capacity=count)
        for k in range(count):  # small-loop(a few numbers)
            made.append(dv(dcanon(words[k])))
        return made^

    def read_ints(mut self, at: Int, count: Int) raises -> List[Int]:
        var words = self.m.run.ints(at, count)
        var made = List[Int](capacity=count)
        for k in range(count):  # small-loop(a few numbers)
            made.append(Int(words[k]))
        return made^

    def checked(mut self, who: String, what: String) raises:
        """The refusal of what the checks of values found. Waits."""
        var flags = self.m.run.ints(0, OF_COUNT)
        if flags[OF_NUMBER] != 0:
            raise Error("ValueError: mojolearn." + who + ": " + what + " must not contain infs or NaNs")
        if flags[OF_NEGATIVE] != 0:
            raise Error("ValueError: mojolearn." + who + ": the weights must not be negative")

    def check(mut self, at: Int, count: Int, weights: Bool = False) raises:
        """The numbers looked at on the column; `checked` says what was found."""
        if weights:
            self.step[OK_CHECK, 1](count, 2 * count, at)
        else:
            self.step[OK_CHECK](count, count, at)

    def give(mut self, mut fields: FnResult, mut answers: LentAnswers, which: Int, shape: List[Int], at: Int) raises:
        """Field `which` of the RESULT: the numbers from word `at` on, each rounded to float32 once, on the device where the call was
        lent an array. Waits."""
        var to = answers.alloc(fields, which, shape)
        var count = 1
        for k in range(len(shape)):  # small-loop(the field's axes)
            count *= shape[k]
        if count < 1:
            return
        var held = self.mark()
        var bits = self.m.take_ints(count)
        self.m.run.run[MK_TO_F32](count, 2 * count, StepInts(at, bits))
        self._land(bits, count, to, answers.there)
        self.back(held)

    def give_ints(mut self, mut fields: FnResult, mut answers: LentAnswers, which: Int, shape: List[Int], at: Int) raises:
        """`give` of int32 words (or of a float32 array's bits, its NaNs already the one quiet NaN)."""
        var to = answers.alloc(fields, which, shape)
        var count = 1
        for k in range(len(shape)):  # small-loop(the field's axes)
            count *= shape[k]
        if count > 0:
            self._land(at, count, to, answers.there)

    def give_at(mut self, address: Int, count: Int, at: Int, ints: Bool, there: Bool = False) raises:
        """`give` (`ints`: `give_ints`) of `count` numbers into the caller's own memory at `address`, its host memory or (`there`) the
        device's: no field is made. Waits."""
        if count < 1:
            return
        if ints:
            self._land(at, count, address, there)
            return
        var held = self.mark()
        var bits = self.m.take_ints(count)
        self.m.run.run[MK_TO_F32](count, 2 * count, StepInts(at, bits))
        self._land(bits, count, address, there)
        self.back(held)

    def _land(mut self, at: Int, count: Int, address: Int, there: Bool) raises:
        comptime if _DEVICE:
            if there:
                var words = answer_words[DType.int32](self.m.run.ctx[0], address, count, True)
                var own = self.m.run.on_i[0].create_sub_buffer[DType.int32](at, count)
                self.m.run.ctx[0].enqueue_copy(dst_buf=words, src_buf=own)
                # (whole words: MK_TO_F32 left the one quiet NaN, so nothing is left to publish)
                answer_land(self.m.run.ctx[0], words, address, count, True, FN_I32)
                self.m.run.ctx[0].synchronize()
                _ = own^  # views, read by the copy the wait ended
                _ = words^
                return
        var made = self.m.run.ints(at, count)
        fn_lent[DType.int32](address, count).copy_from(Span(made))

    # ---- lists and matrices

    def folded[MOST: Bool = False](mut self, at: Int, count: Int, lists: Int = 1) raises -> Int:
        """The sum (`MOST`: the greatest) of each of `lists` lists of `count` >= 1 numbers, one after another from word `at` on: the
        word they stand at. In runs of OT_FOLD, the runs' sums again."""
        var from_ = at
        var left = count
        while True:  # driver-loop: over the rounds of the fold (log256 of the numbers)
            var runs = (left + OT_FOLD - 1) // OT_FOLD
            var to = self.m.take_words(lists * runs)
            self.step[OK_FOLD, 1 if MOST else 0](lists * runs, 2 * lists * left, from_, left, to)
            from_ = to
            left = runs
            if left == 1:
                return to

    def inner(mut self, x: Int, y: Int, count: Int) raises -> Int:
        """The inner product of two lists: its word."""
        var each = self.m.take_words(count)
        self.step[OK_WITH, OW_MUL](count, count, x, y, each)
        return self.folded(each, count)

    def greatest(mut self, at: Int, count: Int) raises -> Int:
        """The greatest magnitude of a list: its word."""
        var size = self.m.take_words(count)
        self.step[OK_MAP, OM_ABS](count, count, at, size)
        return self.folded[True](size, count)

    def turned(mut self, at: Int, rows: Int, columns: Int) raises -> Int:
        """The transpose of a rows x columns matrix: its word."""
        var to = self.m.take_words(rows * columns)
        self.step[OK_TURN](rows * columns, rows * columns, at, to, rows, columns)
        return to

    def product(mut self, a: Int, b: Int, rows: Int, columns: Int, across: Int) raises -> Int:
        """A B' of two matrices of `across` columns: its word."""
        var to = self.m.take_words(rows * columns)
        self.step[OK_PRODUCT](rows * columns, 2 * rows * columns * across, a, b, to, rows, columns, across)
        return to

    def joined[OP: Int](mut self, x: Int, y: Int, count: Int, by: Int = 0) raises -> Int:
        """The numbers x and y joined one by one (formats/list_words.mojo OW_*): their word."""
        var to = self.m.take_words(count)
        self.step[OK_WITH, OP](count, 4 * count, x, y, to, by)
        return to

    def mapped[OP: Int](mut self, x: Int, count: Int) raises -> Int:
        """A function of each number (OM_*): their word."""
        var to = self.m.take_words(count)
        self.step[OK_MAP, OP](count, 16 * count, x, to)
        return to

    def copied(mut self, at: Int, to: Int, count: Int) raises:
        self.m.run.run[MK_COPY_WORDS](count, count, StepInts(at, to))
