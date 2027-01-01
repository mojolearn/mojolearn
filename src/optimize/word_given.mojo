# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARRAYS OF A CALL THAT RUNS ON A COLUMN OF 64-BIT WORDS (optimize/word_column.mojo): where a given one lies, a record's settings on the host, whole
numbers between an int32 array and the column, and the answers. What the bandits (bandits/) and reinforcement learning (rl/) each wrote for themselves.

WHOLE NUMBERS (an arm, a state, an action) are int32 outside and 64-bit whole numbers in the column, never a float: `WordIds` widens them where the column
runs, or narrows an answer's, in one launch on the session's queue; on the host across its cores.

Once an array of a call. No state: a second binary compiling this file holds nothing."""
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, answer_land, answer_words, lent_home, lent_marks, lent_words
from core.fn_f5_shared import f5_addr, f5_count, f5_field, f5_lent, f5_mint, f5_singles, f5_words32
from core.host_column import host_items
from core.host_finite_scan import host_all_finite_f32
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_store import ResultArray
from core.session_context import sequence_ctx
from max.gpu.host import DeviceBuffer
from optimize.word_column import IntegerP, WORD_TPB, WordColumn, WordP, word_grid


struct WordGiven(ImplicitlyCopyable, Movable):
    """An array of numbers where it lies (address 0: none): `wide` float64, `there` on the device."""

    var address: Int
    var wide: Bool
    var there: Bool

    def __init__(out self, address: Int = 0, wide: Bool = False, there: Bool = False):
        self.address = address
        self.wide = wide
        self.there = there


def word_numbers(x: WordGiven, first: Int, count: Int) raises -> List[Float64]:
    """`count` numbers of a record from number `first` on, on the host: what the launches are laid out by. One that lies on the device brings them home,
    counted."""
    var numbers = List[Float64](capacity=count)
    if x.wide:
        var home = lent_home[DType.float64](x.address + 8 * first, count) if x.there else f5_lent[DType.float64](x.address + 8 * first, count)
        for k in range(count):  # small-loop(the settings)
            numbers.append(home[k])
        return numbers^
    var home = lent_home[DType.float32](x.address + 4 * first, count) if x.there else f5_lent[DType.float32](x.address + 4 * first, count)
    for k in range(count):  # small-loop(the settings)
        numbers.append(Float64(home[k]))
    return numbers^


def word_finite(x: WordGiven, count: Int) raises -> Bool:
    """Whether `count` float32 numbers are finite: one scan where they lie."""
    if count < 1:
        return True
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return host_all_finite_f32(f5_singles(x.address), count)
    else:
        if x.there:
            return (lent_marks(sequence_ctx(), x.address, count) & (LENT_NAN | LENT_INFINITE)) == 0
        return host_all_finite_f32(f5_singles(x.address), count)


# ---------------------------------------------------------------- whole numbers between an array and a column


def word_widen_kernel(src: IntegerP, dst: WordP, count: Int64):
    var t = launch_tid()
    if t < Int(count):
        dst[unsafe_offset=t] = UInt64(Int(src[unsafe_offset=t]))


def word_narrow_kernel(src: WordP, dst: IntegerP, count: Int64):
    var t = launch_tid()
    if t < Int(count):
        dst[unsafe_offset=t] = Int32(Int(src[unsafe_offset=t]))


struct WordIds(Movable):
    """Whole numbers between int32 arrays and a column's words. It holds what the queued copies and launches read: its owner names it after the column's
    next wait (`held`)."""

    var hosts: List[List[UInt64]]
    var words: List[DeviceBuffer[DType.uint64]]
    var integers: List[DeviceBuffer[DType.int32]]

    def __init__(out self):
        self.hosts = List[List[UInt64]]()
        self.words = List[DeviceBuffer[DType.uint64]]()
        self.integers = List[DeviceBuffer[DType.int32]]()

    def load[C: WordColumn](mut self, mut c: C, at: Int, x: WordGiven, count: Int) raises:
        """The `count` whole numbers of x as words from `at` on; nothing where x was not given."""
        if count < 1 or x.address == 0:
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var made = List[UInt64](length=count, fill=UInt64(0))
            var to = made.unsafe_ptr()
            var src = f5_words32(x.address)

            def one(i: Int) {imm to, imm src}:
                to[unsafe_offset=i] = UInt64(Int(src[unsafe_offset=i]))

            host_items(one, count, count)
            c.load(at, Int(made.unsafe_ptr()), count, True, False)
            self.hosts.append(made^)
        else:
            var ctx = sequence_ctx()
            var src = lent_words[DType.int32](ctx, x.address, count, x.there)
            var made = ctx.enqueue_create_buffer[DType.uint64](count)
            ctx.enqueue_function[word_widen_kernel](src.unsafe_ptr(), made.unsafe_ptr(), Int64(count), grid_dim=(word_grid(count), 1, 1),
                                                    block_dim=(WORD_TPB, 1, 1))
            c.load(at, Int(made.unsafe_ptr()), count, True, True)
            self.integers.append(src^)
            self.words.append(made^)

    def give[C: WordColumn](mut self, mut c: C, at: Int, count: Int, to: WordGiven) raises:
        """The `count` whole numbers from word `at` on into the int32 answer `to`; the column's `finish` ends it."""
        if count < 1 or to.address == 0:
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var made = List[UInt64](length=count, fill=UInt64(0))
            c.give(at, count, Int(made.unsafe_ptr()), True, False)
            var src = made.unsafe_ptr()
            var dst = f5_words32(to.address)

            def one(i: Int) {imm src, imm dst}:
                dst[unsafe_offset=i] = Int32(Int(src[unsafe_offset=i]))

            host_items(one, count, count)
            self.hosts.append(made^)
        else:
            var ctx = sequence_ctx()
            var src = ctx.enqueue_create_buffer[DType.uint64](count)
            c.give(at, count, Int(src.unsafe_ptr()), True, True)
            var dst = answer_words[DType.int32](ctx, to.address, count, to.there)
            ctx.enqueue_function[word_narrow_kernel](src.unsafe_ptr(), dst.unsafe_ptr(), Int64(count), grid_dim=(word_grid(count), 1, 1),
                                                     block_dim=(WORD_TPB, 1, 1))
            answer_land[DType.int32](ctx, dst, to.address, count, to.there, MEMBER_I32)
            self.words.append(src^)
            self.integers.append(dst^)

    def held(self) -> Int:
        """How much it holds: what its owner names after the wait."""
        return len(self.hosts) + len(self.words) + len(self.integers)


# ---------------------------------------------------------------- the answers


struct WordAnswers(Movable):
    """The answers of a call: a field of the RESULT each, or, `there`, device words of the call's."""

    var made: LentAnswers
    var fields: List[ResultArray]

    def __init__(out self, there: Bool):
        self.made = LentAnswers(there)
        self.fields = List[ResultArray]()

    def add(mut self, name: String, shape: List[Int], dtype: Int = MEMBER_F32) raises -> WordGiven:
        """One more, and where it is written."""
        var wide = dtype == MEMBER_F64
        var count = f5_count(shape)
        if self.made.there and count > 0:
            return WordGiven(self.made.make(name.copy(), dtype, shape, (8 if wide else 4) * count, len(self.fields)), wide, True)
        var field = f5_field(name.copy(), dtype, shape, False)
        var at = f5_addr(field)
        self.fields.append(field^)
        return WordGiven(at, wide, False)

    def put(mut self, var field: ResultArray):
        """A field the host has."""
        self.fields.append(field^)

    def mint(mut self, result: Int) raises:
        var own = List[ResultArray]()
        swap(own, self.fields)
        self.made.give_into(own)
        f5_mint(own^, result)
