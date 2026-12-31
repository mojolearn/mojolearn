# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN IDENTIFICATION ON THE DEVICE COLUMN: `SindyDevice`, sindy/column.mojo's interface as launches on the session's context, so an array a
session lends is read where it lies. One kernel a launch, chosen at compile time, one thread a unit (the host column's functions). A
unit's own words are a slice of one device buffer: more units than it holds run as consecutive ranges, which change no word. Every
float64 is its 64-bit word: no kernel here holds a float64 type but where core/d64_words.mojo takes the device's double unit.

LIFETIMES: a buffer a queued launch reads is a field; a list or an upload a queued copy or launch reads is held until the next wait."""
from std.math import ceildiv
from core.d64_words import dfrom_f32, dto_f32
from core.device_lent import answer_land, answer_words, lent_words
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32
from core.session_context import sequence_ctx
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.quad_words import QuadArgs
from optimize.words import opt_range
from sindy.cells import PW, sindy_cell
from sindy.column import SindyColumn
from sindy.regress import regress_cell
from sindy.words import SC_STLSQ
from usermodel.arith import UF32P

comptime _TPB = 64


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), _TPB)


def sindy_kernel[CELL: Int](plan: PW, w: PW, scr: PW, units: Int64, first: Int64, slots: Int64, i0: Int64, i1: Int64, i2: Int64, i3: Int64,
                            i4: Int64, i5: Int64, i6: Int64, i7: Int64, i8: Int64, i9: Int64):
    """Unit first + t of the launch on thread t, its own words slice t of `scr`."""
    var t = launch_tid()
    if t >= Int(units):
        return
    var a = QuadArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), Int(i7), Int(i8), Int(i9))
    comptime if CELL >= SC_STLSQ:
        regress_cell[CELL](Int(first) + t, a, w, scr.unsafe_offset(t * Int(slots)))
    else:
        sindy_cell[CELL](Int(first) + t, a, plan, w, scr.unsafe_offset(t * Int(slots)))


def sindy_load_kernel(src: UF32P, w: PW, at: Int64, count: Int64):
    var t = launch_tid()
    if t < Int(count):
        w[unsafe_offset=Int(at) + t] = dfrom_f32(src[unsafe_offset=t])


def sindy_give_kernel(w: PW, dst: UF32P, at: Int64, count: Int64):
    var t = launch_tid()
    if t < Int(count):
        dst[unsafe_offset=t] = dto_f32(w[unsafe_offset=Int(at) + t])


struct SindyDevice(SindyColumn):
    var ctx: DeviceContext
    var plans: DeviceBuffer[DType.uint64]
    var words: DeviceBuffer[DType.uint64]
    var scratch: DeviceBuffer[DType.uint64]
    #: what queued copies and launches read, held until the next wait
    var held: List[List[UInt64]]
    var arrays: List[DeviceBuffer[DType.float32]]
    var doubles: List[DeviceBuffer[DType.uint64]]

    def __init__(out self, var plans: List[UInt64], words: Int) raises:
        self.ctx = sequence_ctx()
        self.plans = self.ctx.enqueue_create_buffer[DType.uint64](max(len(plans), 1))
        self.words = self.ctx.enqueue_create_buffer[DType.uint64](max(words, 1))
        self.scratch = self.ctx.enqueue_create_buffer[DType.uint64](1)
        self.held = List[List[UInt64]]()
        self.arrays = List[DeviceBuffer[DType.float32]]()
        self.doubles = List[DeviceBuffer[DType.uint64]]()
        if len(plans) > 0:
            self.ctx.enqueue_copy(dst_buf=self.plans, src_ptr=plans.unsafe_ptr())
            self.held.append(plans^)

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        if len(values) == 0:
            return
        var part = self.words.create_sub_buffer[DType.uint64](at, len(values))
        self.ctx.enqueue_copy(dst_buf=part, src_ptr=values.unsafe_ptr())
        self.held.append(values^)

    def load(mut self, at: Int, address: Int, count: Int, wide: Bool, there: Bool) raises:
        if count < 1:
            return
        if wide:
            var src = lent_words[DType.uint64](self.ctx, address, count, there)
            var part = self.words.create_sub_buffer[DType.uint64](at, count)
            self.ctx.enqueue_copy(dst_buf=part, src_buf=src)
            self.doubles.append(src^)
            return
        var src = lent_words[DType.float32](self.ctx, address, count, there)
        self.ctx.enqueue_function[sindy_load_kernel](src.unsafe_ptr(), self.words.unsafe_ptr(), Int64(at), Int64(count),
                                                     grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
        self.arrays.append(src^)

    def give(mut self, at: Int, count: Int, address: Int, there: Bool) raises:
        if count < 1 or address == 0:
            return
        var dst = answer_words[DType.float32](self.ctx, address, count, there)
        self.ctx.enqueue_function[sindy_give_kernel](self.words.unsafe_ptr(), dst.unsafe_ptr(), Int64(at), Int64(count),
                                                     grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
        answer_land[DType.float32](self.ctx, dst, address, count, there, MEMBER_F32)
        self.arrays.append(dst^)

    def run[CELL: Int](mut self, units: Int, slots: Int, work: Int, a: QuadArgs) raises:
        if units <= 0:
            return
        var span = opt_range(2 * slots, units) if slots > 0 else units
        if len(self.scratch) < span * slots:
            self.ctx.synchronize()
            self.scratch = self.ctx.enqueue_create_buffer[DType.uint64](span * slots)
        var first = 0
        while first < units:  # driver-loop: over the launch ranges (one unless there are very many units)
            var count = min(span, units - first)
            self.ctx.enqueue_function[sindy_kernel[CELL]](
                self.plans.unsafe_ptr(), self.words.unsafe_ptr(), self.scratch.unsafe_ptr(), Int64(count), Int64(first), Int64(slots),
                Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3), Int64(a.i4), Int64(a.i5), Int64(a.i6), Int64(a.i7), Int64(a.i8),
                Int64(a.i9), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
            first += count

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        var values = List[UInt64](length=max(count, 1), fill=UInt64(0))
        if count > 0:
            self.ctx.enqueue_copy(dst_ptr=values.unsafe_ptr(), src_buf=self.words.create_sub_buffer[DType.uint64](at, count))
        self.finish()
        return values^

    def room(mut self, count: Int) raises -> Int:
        var made = self.ctx.enqueue_create_buffer[DType.float32](max(count, 1))
        var address = Int(made.unsafe_ptr())
        self.arrays.append(made^)
        return address

    def finish(mut self) raises:
        self.ctx.synchronize()
        self.held.clear()
        self.arrays.clear()
        self.doubles.clear()
