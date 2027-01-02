# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE RUN OF 64-BIT WORDS AND A FAMILY'S LAUNCHES OVER IT, EACH UNIT WITH WORDS OF ITS OWN (lane w1325): what the orthogonal distance
regression (odr/), the Bayesian optimization (bayesopt/) and the identification of dynamics (sindy/) each wrote for themselves. A
driver is written against `WordColumn`; `WordHost[B]` runs a launch's units across the host's cores, `WordDevice[B]` one GPU thread a
unit; the unit is one function, the family's body B (`WordBody.unit`), so both make the same words. A unit writes words that no other
unit of its launch reads or writes.

WHAT A COLUMN HOLDS: the words, whose places the driver lays out before it makes it; the programs' plans, in 64-bit words; float32
words (a program's plan again, or the searches'); int32 words and a table of uint32 words, of the families that have them.

WHICH OF THE THREE FORMS. core/cell_call.mojo: each array of a call where its owner has it, no words of a unit's own. core/step_run.mojo: one
buffer of int32 and one of 64-bit words, no words of a unit's own. This one: a unit has a scratch (a program's values and adjoints, a small
matrix), which a slice of one buffer holds: more units than it holds run as consecutive ranges, which change no word.

ON THE DEVICE every launch is on the session's context, so an array a session lends is read where it lies and an answer stays there. One
kernel a launch, chosen at compile time. Every float64 is its 64-bit word: no kernel here holds a float64 type but where core/d64_words.mojo
takes the device's double unit.

LIFETIMES: a buffer a queued launch reads is a field; a list or an upload a queued copy or launch reads is held until the next wait. No state
outside a call: a second binary compiling this file holds nothing."""
from std.math import ceildiv
from std.memory import unsafe_memcpy
from core.d64_words import dfrom_f32, dto_f32
from core.device_lent import answer_land, answer_words, lent_words
from core.entry_table import EntryRef
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.points_ask import PointsAsk, points_launch
from core.session_context import sequence_ctx
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.quad_words import QuadArgs
from optimize.words import opt_range

comptime WordP = MutPointer[UInt64, MutAnyOrigin]
comptime SingleP = MutPointer[Float32, MutAnyOrigin]
comptime IntegerP = MutPointer[Int32, MutAnyOrigin]
comptime TableP = MutPointer[UInt32, MutAnyOrigin]

comptime WORD_TPB = 64


@always_inline
def word_grid(n: Int) -> Int:
    return ceildiv(max(n, 1), WORD_TPB)


trait WordBody:
    @staticmethod
    def unit[CELL: Int, KIND: Int](u: Int, a: QuadArgs, plans: WordP, singles: SingleP, words: WordP, integers: IntegerP, table: TableP, own: WordP,
                                   own_singles: SingleP):
        """Unit u of the launch CELL: `own` and `own_singles` its own words."""
        ...


trait WordColumn(Deinitable, Movable):
    def __init__(out self, words: Int, singles: Int) raises:
        """A column of that many words of both widths, over no program."""
        ...

    def programs(mut self, var plans: List[UInt64], var singles: List[Float32]) raises:
        """The programs' plans, in 64-bit words and as the column's float32 words; before the first launch."""
        ...

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        """Words from the host, from `at` on."""
        ...

    def put_singles(mut self, at: Int, var values: List[Float32]) raises:
        """float32 words from the host, from `at` on."""
        ...

    def put_integers(mut self, var values: List[Int32]) raises:
        """The int32 words, all of them."""
        ...

    def put_table(mut self, var values: List[UInt32]) raises:
        """The table the launches after this read."""
        ...

    def load(mut self, at: Int, address: Int, count: Int, wide: Bool, there: Bool) raises:
        """`count` numbers at `address` (`wide`: float64, else float32; `there`: on the device; 0: none) as words from `at` on."""
        ...

    def give(mut self, at: Int, count: Int, address: Int, wide: Bool, there: Bool) raises:
        """`count` words from `at` on as float64 or float32 numbers at `address` (0: not asked)."""
        ...

    def run[CELL: Int, KIND: Int = 0](mut self, units: Int, slots: Int, singles: Int, work: Int, a: QuadArgs) raises:
        """The units of the launch CELL; `slots` and `singles` the 64-bit and the float32 words of one unit's own, `work` its operations (it
        sizes the host's tasks)."""
        ...

    def evaluate(mut self, entry: EntryRef, ask: PointsAsk) raises:
        """A program at many points, one launch of the composed unit (`entry`: composed/seam_points.mojo's, asked once a call; lane w1474). `ask`'s plan is a
        place among the programs' plans, its arrays are places of the column's words, and the units' own words are the column's: `run`'s ranges."""
        ...

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        """`count` words from `at`; waits."""
        ...

    def take_singles(mut self, at: Int, count: Int) raises -> List[Float32]:
        """`count` float32 words from `at`; waits."""
        ...

    def lend_room(mut self, count: Int) raises -> Int:
        """`count` float32 numbers of the column's own, on its side of the interconnect, to `give` to and lend: their address, good until the
        next `finish`."""
        ...

    def finish(mut self) raises:
        """Waits for everything asked."""
        ...


def _placed(ask: PointsAsk, plans: Int, words: Int) -> PointsAsk:
    """`ask` with its places among the column's plans and words as the addresses they have now."""
    var made = ask
    made.plan = plans + 8 * ask.plan
    made.x = words + 8 * ask.x
    made.args = words + 8 * ask.args
    made.y = words + 8 * ask.y
    made.slopes = words + 8 * ask.slopes
    return made


# ---------------------------------------------------------------- the device column


def word_unit_kernel[B: WordBody, CELL: Int, KIND: Int](
    plans: WordP, singles: SingleP, words: WordP, integers: IntegerP, table: TableP, scratch: WordP, scratch_singles: SingleP, units: Int64,
    first: Int64, slots: Int64, wide: Int64, i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64, i6: Int64, i7: Int64, i8: Int64,
    i9: Int64, i10: Int64,
):
    """Unit first + t of the launch on thread t, its own words slice t of the two scratches."""
    var t = launch_tid()
    if t >= Int(units):
        return
    var a = QuadArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), Int(i7), Int(i8), Int(i9), Int(i10))
    B.unit[CELL, KIND](Int(first) + t, a, plans, singles, words, integers, table, scratch.unsafe_offset(t * Int(slots)),
                       scratch_singles.unsafe_offset(t * Int(wide)))


def word_load_kernel(src: SingleP, words: WordP, at: Int64, count: Int64):
    var t = launch_tid()
    if t < Int(count):
        words[unsafe_offset=Int(at) + t] = dfrom_f32(src[unsafe_offset=t])


def word_give_kernel(words: WordP, dst: SingleP, at: Int64, count: Int64):
    var t = launch_tid()
    if t < Int(count):
        dst[unsafe_offset=t] = dto_f32(words[unsafe_offset=Int(at) + t])


struct WordDevice[B: WordBody](WordColumn):
    var ctx: DeviceContext
    var plans: DeviceBuffer[DType.uint64]
    var singles: DeviceBuffer[DType.float32]
    var words: DeviceBuffer[DType.uint64]
    var integers: DeviceBuffer[DType.int32]
    var table: DeviceBuffer[DType.uint32]
    var scratch: DeviceBuffer[DType.uint64]
    var scratch_singles: DeviceBuffer[DType.float32]
    #: what queued copies and launches read, held until the next wait
    var held: List[List[UInt64]]
    var held_singles: List[List[Float32]]
    var arrays: List[DeviceBuffer[DType.float32]]
    var doubles: List[DeviceBuffer[DType.uint64]]

    def __init__(out self, words: Int, singles: Int) raises:
        self.ctx = sequence_ctx()
        self.plans = self.ctx.enqueue_create_buffer[DType.uint64](1)
        self.singles = self.ctx.enqueue_create_buffer[DType.float32](max(singles, 1))
        self.words = self.ctx.enqueue_create_buffer[DType.uint64](max(words, 1))
        self.integers = self.ctx.enqueue_create_buffer[DType.int32](1)
        self.table = self.ctx.enqueue_create_buffer[DType.uint32](1)
        self.scratch = self.ctx.enqueue_create_buffer[DType.uint64](1)
        self.scratch_singles = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.held = List[List[UInt64]]()
        self.held_singles = List[List[Float32]]()
        self.arrays = List[DeviceBuffer[DType.float32]]()
        self.doubles = List[DeviceBuffer[DType.uint64]]()

    def programs(mut self, var plans: List[UInt64], var singles: List[Float32]) raises:
        # (before the first launch, so no launch reads the buffers they take the place of)
        if len(plans) > 0:
            self.plans = self.ctx.enqueue_create_buffer[DType.uint64](len(plans))
            self.ctx.enqueue_copy(dst_buf=self.plans, src_ptr=plans.unsafe_ptr())
            self.held.append(plans^)
        if len(singles) > 0:
            self.singles = self.ctx.enqueue_create_buffer[DType.float32](len(singles))
            self.ctx.enqueue_copy(dst_buf=self.singles, src_ptr=singles.unsafe_ptr())
            self.held_singles.append(singles^)

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        if len(values) == 0:
            return
        var part = self.words.create_sub_buffer[DType.uint64](at, len(values))
        self.ctx.enqueue_copy(dst_buf=part, src_ptr=values.unsafe_ptr())
        self.held.append(values^)

    def put_singles(mut self, at: Int, var values: List[Float32]) raises:
        if len(values) == 0:
            return
        var part = self.singles.create_sub_buffer[DType.float32](at, len(values))
        self.ctx.enqueue_copy(dst_buf=part, src_ptr=values.unsafe_ptr())
        self.held_singles.append(values^)

    def put_integers(mut self, var values: List[Int32]) raises:
        # (once a search: the launches before have ended, and the copy has read the list, at the one wait)
        self.ctx.synchronize()
        self.integers = self.ctx.enqueue_create_buffer[DType.int32](max(len(values), 1))
        if len(values) > 0:
            self.ctx.enqueue_copy(dst_buf=self.integers, src_ptr=values.unsafe_ptr())
        self.finish()
        _ = values^

    def put_table(mut self, var values: List[UInt32]) raises:
        # (once or twice a call, as `put_integers`)
        self.ctx.synchronize()
        self.table = self.ctx.enqueue_create_buffer[DType.uint32](max(len(values), 1))
        if len(values) > 0:
            self.ctx.enqueue_copy(dst_buf=self.table, src_ptr=values.unsafe_ptr())
        self.finish()
        _ = values^

    def load(mut self, at: Int, address: Int, count: Int, wide: Bool, there: Bool) raises:
        if count < 1 or address == 0:
            return
        if wide:
            var given = lent_words[DType.uint64](self.ctx, address, count, there)
            var part = self.words.create_sub_buffer[DType.uint64](at, count)
            self.ctx.enqueue_copy(dst_buf=part, src_buf=given)
            self.doubles.append(given^)
            return
        var src = lent_words[DType.float32](self.ctx, address, count, there)
        self.ctx.enqueue_function[word_load_kernel](src.unsafe_ptr(), self.words.unsafe_ptr(), Int64(at), Int64(count),
                                                    grid_dim=(word_grid(count), 1, 1), block_dim=(WORD_TPB, 1, 1))
        self.arrays.append(src^)

    def give(mut self, at: Int, count: Int, address: Int, wide: Bool, there: Bool) raises:
        if count < 1 or address == 0:
            return
        if wide:
            var made = answer_words[DType.uint64](self.ctx, address, count, there)
            var part = self.words.create_sub_buffer[DType.uint64](at, count)
            self.ctx.enqueue_copy(dst_buf=made, src_buf=part)
            answer_land[DType.uint64](self.ctx, made, address, count, there, MEMBER_F64)
            self.doubles.append(made^)
            return
        var dst = answer_words[DType.float32](self.ctx, address, count, there)
        self.ctx.enqueue_function[word_give_kernel](self.words.unsafe_ptr(), dst.unsafe_ptr(), Int64(at), Int64(count),
                                                    grid_dim=(word_grid(count), 1, 1), block_dim=(WORD_TPB, 1, 1))
        answer_land[DType.float32](self.ctx, dst, address, count, there, MEMBER_F32)
        self.arrays.append(dst^)

    def room(mut self, slots: Int, singles: Int) raises:
        """The scratches hold at least `slots` and `singles` words."""
        if len(self.scratch) < slots:
            self.ctx.synchronize()  # (a queued launch may still write the shorter one)
            self.scratch = self.ctx.enqueue_create_buffer[DType.uint64](slots)
        if len(self.scratch_singles) < singles:
            self.ctx.synchronize()
            self.scratch_singles = self.ctx.enqueue_create_buffer[DType.float32](singles)

    def run[CELL: Int, KIND: Int = 0](mut self, units: Int, slots: Int, singles: Int, work: Int, a: QuadArgs) raises:
        if units <= 0:
            return
        var own = 2 * slots + singles
        var span = opt_range(own, units) if own > 0 else units
        self.room(span * slots, span * singles)
        var first = 0
        while first < units:  # driver-loop: over the launch ranges (one unless there are very many units)
            var count = min(span, units - first)
            self.ctx.enqueue_function[word_unit_kernel[Self.B, CELL, KIND]](
                self.plans.unsafe_ptr(), self.singles.unsafe_ptr(), self.words.unsafe_ptr(), self.integers.unsafe_ptr(), self.table.unsafe_ptr(),
                self.scratch.unsafe_ptr(), self.scratch_singles.unsafe_ptr(), Int64(count), Int64(first), Int64(slots), Int64(singles),
                Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3), Int64(a.i4), Int64(a.i5), Int64(a.i6), Int64(a.i7), Int64(a.i8),
                Int64(a.i9), Int64(a.i10), grid_dim=(word_grid(count), 1, 1), block_dim=(WORD_TPB, 1, 1))
            first += count

    def evaluate(mut self, entry: EntryRef, ask: PointsAsk) raises:
        if ask.points < 1:
            return
        var held = _placed(ask, Int(self.plans.unsafe_ptr()), Int(self.words.unsafe_ptr()))
        var own = held.unit_words()
        held.room = opt_range(2 * own, held.units()) * own
        self.room(held.room, 0)
        held.words = Int(self.scratch.unsafe_ptr())
        points_launch(entry, held)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        var values = List[UInt64](length=max(count, 1), fill=UInt64(0))
        if count > 0:
            self.ctx.enqueue_copy(dst_ptr=values.unsafe_ptr(), src_buf=self.words.create_sub_buffer[DType.uint64](at, count))
        self.finish()
        return values^

    def take_singles(mut self, at: Int, count: Int) raises -> List[Float32]:
        var values = List[Float32](length=max(count, 1), fill=Float32(0))
        if count > 0:
            self.ctx.enqueue_copy(dst_ptr=values.unsafe_ptr(), src_buf=self.singles.create_sub_buffer[DType.float32](at, count))
        self.finish()
        return values^

    def lend_room(mut self, count: Int) raises -> Int:
        var made = self.ctx.enqueue_create_buffer[DType.float32](max(count, 1))
        var address = Int(made.unsafe_ptr())
        self.arrays.append(made^)
        return address

    def finish(mut self) raises:
        self.ctx.synchronize()
        self.held.clear()
        self.held_singles.clear()
        self.arrays.clear()
        self.doubles.clear()


# ---------------------------------------------------------------- the host column


struct WordHost[B: WordBody](WordColumn):
    """A launch is one split of its units into contiguous runs, one a task, each with its own words. HOST ONLY."""

    var plans: List[UInt64]
    var singles: List[Float32]
    var words: List[UInt64]
    var integers: List[Int32]
    var table: List[UInt32]
    var scratch: List[UInt64]
    var scratch_singles: List[Float32]
    #: what `lend_room` lent, held until the next `finish`
    var rooms: List[List[Float32]]

    def __init__(out self, words: Int, singles: Int) raises:
        self.plans = List[UInt64](length=1, fill=UInt64(0))
        self.singles = List[Float32](length=max(singles, 1), fill=Float32(0))
        self.words = List[UInt64](length=max(words, 1), fill=UInt64(0))
        self.integers = List[Int32](length=1, fill=Int32(0))
        self.table = List[UInt32](length=1, fill=UInt32(0))
        self.scratch = List[UInt64](length=1, fill=UInt64(0))
        self.scratch_singles = List[Float32](length=1, fill=Float32(0))
        self.rooms = List[List[Float32]]()

    def programs(mut self, var plans: List[UInt64], var singles: List[Float32]) raises:
        if len(plans) > 0:
            self.plans = plans^
        if len(singles) > 0:
            self.singles = singles^

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        if len(values) > 0:
            unsafe_memcpy(dest=self.words.unsafe_ptr().unsafe_offset(at), src=values.unsafe_ptr(), count=len(values))

    def put_singles(mut self, at: Int, var values: List[Float32]) raises:
        if len(values) > 0:
            unsafe_memcpy(dest=self.singles.unsafe_ptr().unsafe_offset(at), src=values.unsafe_ptr(), count=len(values))

    def put_integers(mut self, var values: List[Int32]) raises:
        self.integers = values^

    def put_table(mut self, var values: List[UInt32]) raises:
        self.table = values^

    def load(mut self, at: Int, address: Int, count: Int, wide: Bool, there: Bool) raises:
        if wide:
            self._moved[True, False](at, address, count)
        else:
            self._moved[False, False](at, address, count)

    def give(mut self, at: Int, count: Int, address: Int, wide: Bool, there: Bool) raises:
        if wide:
            self._moved[True, True](at, address, count)
        else:
            self._moved[False, True](at, address, count)

    def _moved[WIDE: Bool, OUT_OF: Bool](mut self, at: Int, address: Int, count: Int) raises:
        """The one body of the two."""
        if count < 1 or address == 0:
            return
        var words = Int(self.words.unsafe_ptr())
        var tasks = max(host_predict_task_count_work(count, count), 1)
        var chunk = host_predict_chunk(count, tasks)

        def task(t: Int) {imm words, imm address, imm at, imm count, imm chunk}:
            var own = WordP(unsafe_from_address=words).unsafe_offset(at)
            for e in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's numbers)
                comptime if WIDE and OUT_OF:
                    WordP(unsafe_from_address=address)[unsafe_offset=e] = own[unsafe_offset=e]
                elif WIDE:
                    own[unsafe_offset=e] = WordP(unsafe_from_address=address)[unsafe_offset=e]
                elif OUT_OF:
                    SingleP(unsafe_from_address=address)[unsafe_offset=e] = dto_f32(own[unsafe_offset=e])
                else:
                    own[unsafe_offset=e] = dfrom_f32(SingleP(unsafe_from_address=address)[unsafe_offset=e])

        host_parallelize(task, tasks)

    def run[CELL: Int, KIND: Int = 0](mut self, units: Int, slots: Int, singles: Int, work: Int, a: QuadArgs) raises:
        if units <= 0:
            return
        var tasks = max(host_predict_task_count_work(units, units * max(work, 1)), 1)
        var chunk = host_predict_chunk(units, tasks)
        if len(self.scratch) < tasks * slots:
            self.scratch.resize(tasks * slots, UInt64(0))
        if len(self.scratch_singles) < tasks * singles:
            self.scratch_singles.resize(tasks * singles, Float32(0))
        var plans = Int(self.plans.unsafe_ptr())
        var floats = Int(self.singles.unsafe_ptr())
        var words = Int(self.words.unsafe_ptr())
        var integers = Int(self.integers.unsafe_ptr())
        var table = Int(self.table.unsafe_ptr())
        var scratch = Int(self.scratch.unsafe_ptr())
        var scratch_singles = Int(self.scratch_singles.unsafe_ptr())

        def task(t: Int) {imm a, imm plans, imm floats, imm words, imm integers, imm table, imm scratch, imm scratch_singles, imm units, imm slots,
                          imm singles, imm chunk}:
            var own = WordP(unsafe_from_address=scratch).unsafe_offset(t * slots)
            var own_singles = SingleP(unsafe_from_address=scratch_singles).unsafe_offset(t * singles)
            for u in range(t * chunk, min((t + 1) * chunk, units)):  # native data loop (this task's units)
                Self.B.unit[CELL, KIND](u, a, WordP(unsafe_from_address=plans), SingleP(unsafe_from_address=floats), WordP(unsafe_from_address=words),
                                        IntegerP(unsafe_from_address=integers), TableP(unsafe_from_address=table), own, own_singles)

        host_parallelize(task, tasks)

    def evaluate(mut self, entry: EntryRef, ask: PointsAsk) raises:
        if ask.points < 1:
            return
        var held = _placed(ask, Int(self.plans.unsafe_ptr()), Int(self.words.unsafe_ptr()))
        held.tasks = max(host_predict_task_count_work(held.units(), held.units() * max(held.work, 1)), 1)
        if len(self.scratch) < held.tasks * held.unit_words():
            self.scratch.resize(held.tasks * held.unit_words(), UInt64(0))
        held.words = Int(self.scratch.unsafe_ptr())
        points_launch(entry, held)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        var values = List[UInt64](capacity=max(count, 1))
        for k in range(count):  # small-loop(the numbers the driver decides by)
            values.append(self.words[at + k])
        return values^

    def take_singles(mut self, at: Int, count: Int) raises -> List[Float32]:
        var values = List[Float32](capacity=max(count, 1))
        for k in range(count):  # small-loop(the searches' info rows)
            values.append(self.singles[at + k])
        return values^

    def lend_room(mut self, count: Int) raises -> Int:
        self.rooms.append(List[Float32](length=max(count, 1), fill=Float32(0)))
        return Int(self.rooms[len(self.rooms) - 1].unsafe_ptr())

    def finish(mut self) raises:
        self.rooms.clear()
