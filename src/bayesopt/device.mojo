# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.bayesopt ON THE DEVICE COLUMN: `BoDevice`, bayesopt/column.mojo's interface as launches on the session's context, so an array a session
lends is read where it lies and an answer stays there. One kernel a launch, chosen at compile time, one thread a unit (the host column's functions).
The driver brings home the searches' info rows and the few numbers it decides by. A unit's own words are a slice of one device buffer: more units
than it holds run as consecutive ranges, which change no word. Every float64 is its 64-bit word.

LIFETIMES: a buffer a queued launch reads is a field; a list or an upload a queued copy or launch reads is held until the next wait."""
from std.math import ceildiv
from core.d64_words import dfrom_f32, dto_f32
from core.device_lent import answer_land, answer_words, lent_words
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.session_context import sequence_ctx
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.linalg_body import PF, PI
from optimize.quad_words import QuadArgs
from optimize.words import opt_range
from randstreams.qmc import QmcWP
from bayesopt.cells import bo_cell
from bayesopt.column import BoColumn
from bayesopt.kernel import BW

comptime _TPB = 64


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), _TPB)


def bo_kernel_of[CELL: Int, KIND: Int](w: BW, s: PF, q: PI, table: QmcWP, scr: BW, one: PF, units: Int64, first: Int64, slots: Int64, wide: Int64,
                                       i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64, i6: Int64, i7: Int64):
    """Unit first + t of the launch on thread t, its own words slice t of `scr` and of `one`."""
    var t = launch_tid()
    if t >= Int(units):
        return
    var a = QuadArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), Int(i7))
    bo_cell[CELL, KIND](Int(first) + t, a, w, s, q, table, scr.unsafe_offset(t * Int(slots)), one.unsafe_offset(t * Int(wide)))


def bo_load_kernel(src: PF, w: BW, at: Int64, count: Int64):
    var t = launch_tid()
    if t < Int(count):
        w[unsafe_offset=Int(at) + t] = dfrom_f32(src[unsafe_offset=t])


def bo_give_kernel(w: BW, dst: PF, at: Int64, count: Int64):
    var t = launch_tid()
    if t < Int(count):
        dst[unsafe_offset=t] = dto_f32(w[unsafe_offset=Int(at) + t])


struct BoDevice(BoColumn):
    var ctx: DeviceContext
    var words: DeviceBuffer[DType.uint64]
    var singles: DeviceBuffer[DType.float32]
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
        self.words = self.ctx.enqueue_create_buffer[DType.uint64](max(words, 1))
        self.singles = self.ctx.enqueue_create_buffer[DType.float32](max(singles, 1))
        self.integers = self.ctx.enqueue_create_buffer[DType.int32](1)
        self.table = self.ctx.enqueue_create_buffer[DType.uint32](1)
        self.scratch = self.ctx.enqueue_create_buffer[DType.uint64](1)
        self.scratch_singles = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.held = List[List[UInt64]]()
        self.held_singles = List[List[Float32]]()
        self.arrays = List[DeviceBuffer[DType.float32]]()
        self.doubles = List[DeviceBuffer[DType.uint64]]()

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
        self.ctx.enqueue_function[bo_load_kernel](src.unsafe_ptr(), self.words.unsafe_ptr(), Int64(at), Int64(count),
                                                  grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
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
        self.ctx.enqueue_function[bo_give_kernel](self.words.unsafe_ptr(), dst.unsafe_ptr(), Int64(at), Int64(count),
                                                  grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
        answer_land[DType.float32](self.ctx, dst, address, count, there, MEMBER_F32)
        self.arrays.append(dst^)

    def run[CELL: Int, KIND: Int = 0](mut self, units: Int, slots: Int, singles: Int, work: Int, a: QuadArgs) raises:
        if units <= 0:
            return
        var own = 2 * slots + singles
        var span = opt_range(own, units) if own > 0 else units
        if len(self.scratch) < span * slots:
            self.ctx.synchronize()
            self.scratch = self.ctx.enqueue_create_buffer[DType.uint64](span * slots)
        if len(self.scratch_singles) < span * singles:
            self.ctx.synchronize()
            self.scratch_singles = self.ctx.enqueue_create_buffer[DType.float32](span * singles)
        var first = 0
        while first < units:  # driver-loop: over the launch ranges (one unless there are very many units)
            var count = min(span, units - first)
            self.ctx.enqueue_function[bo_kernel_of[CELL, KIND]](
                self.words.unsafe_ptr(), self.singles.unsafe_ptr(), self.integers.unsafe_ptr(), self.table.unsafe_ptr(), self.scratch.unsafe_ptr(),
                self.scratch_singles.unsafe_ptr(), Int64(count), Int64(first), Int64(slots), Int64(singles), Int64(a.i0), Int64(a.i1), Int64(a.i2),
                Int64(a.i3), Int64(a.i4), Int64(a.i5), Int64(a.i6), Int64(a.i7), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
            first += count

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

    def finish(mut self) raises:
        self.ctx.synchronize()
        self.held.clear()
        self.held_singles.clear()
        self.arrays.clear()
        self.doubles.clear()
