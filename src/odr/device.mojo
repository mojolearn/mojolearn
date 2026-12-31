# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ORTHOGONAL DISTANCE REGRESSION ON THE DEVICE COLUMN: `OdrDevice`, odr/column.mojo's interface as launches on the session's context, so an
array a session lends is read where it lies. One kernel a launch, chosen at compile time, one thread a unit (the host column's functions). The
data goes up once; a step brings home the few numbers the driver decides by. A unit's own words are a slice of one device buffer: more units
than it holds run as consecutive ranges, which change no word. Every float64 is its 64-bit word: no kernel here holds a float64 type but
where core/d64_words.mojo takes the device's double unit.

LIFETIMES: a buffer a queued launch reads is a field; a list or an upload a queued copy or launch reads is held until the next wait."""
from std.math import ceildiv
from core.d64_words import dfrom_f32, dto_f32
from core.device_lent import answer_land, answer_words, lent_words
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.session_context import sequence_ctx
from max.gpu.host import DeviceBuffer, DeviceContext
from odr.adjoint_cells import adjoint_cell
from odr.cells import PW, odr_cell
from odr.column import OdrColumn
from odr.words import OC_ADJOINT
from optimize.quad_words import QuadArgs
from optimize.words import opt_range
from usermodel.arith import UF32P

comptime _TPB = 64


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), _TPB)


def odr_kernel[CELL: Int](plan: PW, singles: UF32P, w: PW, scr: PW, one: UF32P, units: Int64, first: Int64, slots: Int64, wide: Int64,
                          i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64, i6: Int64, i7: Int64, i8: Int64, i9: Int64,
                          i10: Int64):
    """Unit first + t of the launch on thread t, its own words slice t of `scr` and of `one`."""
    var t = launch_tid()
    if t >= Int(units):
        return
    var a = QuadArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), Int(i7), Int(i8), Int(i9), Int(i10))
    comptime if CELL >= OC_ADJOINT:
        adjoint_cell[CELL](Int(first) + t, a, singles, w, scr.unsafe_offset(t * Int(slots)), one.unsafe_offset(t * Int(wide)))
    else:
        odr_cell[CELL](Int(first) + t, a, plan, w, scr.unsafe_offset(t * Int(slots)))


def odr_load_kernel(src: UF32P, w: PW, at: Int64, lead: Int64, n: Int64):
    """Thread t: number t % lead of observation t // lead."""
    var t = launch_tid()
    if t >= Int(lead) * Int(n):
        return
    var i = t // Int(lead)
    w[unsafe_offset=Int(at) + t] = dfrom_f32(src[unsafe_offset=(t - i * Int(lead)) * Int(n) + i])


def odr_give_kernel(w: PW, dst: UF32P, at: Int64, lead: Int64, n: Int64):
    """Thread t: number t % lead of observation t // lead."""
    var t = launch_tid()
    if t >= Int(lead) * Int(n):
        return
    var i = t // Int(lead)
    dst[unsafe_offset=(t - i * Int(lead)) * Int(n) + i] = dto_f32(w[unsafe_offset=Int(at) + t])


def odr_turn_kernel(src: PW, dst: PW, base: Int64, lead: Int64, n: Int64, back: Int64):
    """`odr_load_kernel` (back 0) or `odr_give_kernel` (1) over 64-bit words, `base` the place in the column."""
    var t = launch_tid()
    if t >= Int(lead) * Int(n):
        return
    var i = t // Int(lead)
    var turned = (t - i * Int(lead)) * Int(n) + i
    if back != 0:
        dst[unsafe_offset=turned] = src[unsafe_offset=Int(base) + t]
    else:
        dst[unsafe_offset=Int(base) + t] = src[unsafe_offset=turned]


struct OdrDevice(OdrColumn):
    var ctx: DeviceContext
    var plans: DeviceBuffer[DType.uint64]
    var singles: DeviceBuffer[DType.float32]
    var words: DeviceBuffer[DType.uint64]
    var scratch: DeviceBuffer[DType.uint64]
    var scratch_singles: DeviceBuffer[DType.float32]
    #: what queued copies and launches read, held until the next wait
    var held: List[List[UInt64]]
    var arrays: List[DeviceBuffer[DType.float32]]
    var doubles: List[DeviceBuffer[DType.uint64]]

    def __init__(out self, var plans: List[UInt64], var singles: List[Float32], words: Int) raises:
        self.ctx = sequence_ctx()
        self.plans = self.ctx.enqueue_create_buffer[DType.uint64](max(len(plans), 1))
        self.singles = self.ctx.enqueue_create_buffer[DType.float32](max(len(singles), 1))
        if len(plans) > 0:
            self.ctx.enqueue_copy(dst_buf=self.plans, src_ptr=plans.unsafe_ptr())
        if len(singles) > 0:
            self.ctx.enqueue_copy(dst_buf=self.singles, src_ptr=singles.unsafe_ptr())
        self.words = self.ctx.enqueue_create_buffer[DType.uint64](words)
        self.scratch = self.ctx.enqueue_create_buffer[DType.uint64](1)
        self.scratch_singles = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.held = List[List[UInt64]]()
        self.arrays = List[DeviceBuffer[DType.float32]]()
        self.doubles = List[DeviceBuffer[DType.uint64]]()
        self.ctx.synchronize()
        _ = plans^  # read by the copies above
        _ = singles^

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        if len(values) == 0:
            return
        var part = self.words.create_sub_buffer[DType.uint64](at, len(values))
        self.ctx.enqueue_copy(dst_buf=part, src_ptr=values.unsafe_ptr())
        self.held.append(values^)

    def load(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        var count = lead * n
        if count < 1:
            return
        var src = lent_words[DType.float32](self.ctx, address, count, there)
        self.ctx.enqueue_function[odr_load_kernel](src.unsafe_ptr(), self.words.unsafe_ptr(), Int64(at), Int64(lead), Int64(n),
                                                   grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
        self.arrays.append(src^)

    def give(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        var count = lead * n
        if count < 1 or address == 0:
            return
        var dst = answer_words[DType.float32](self.ctx, address, count, there)
        self.ctx.enqueue_function[odr_give_kernel](self.words.unsafe_ptr(), dst.unsafe_ptr(), Int64(at), Int64(lead), Int64(n),
                                                   grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
        answer_land[DType.float32](self.ctx, dst, address, count, there, MEMBER_F32)
        self.arrays.append(dst^)

    def load_words(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        var count = lead * n
        if count < 1:
            return
        var src = lent_words[DType.uint64](self.ctx, address, count, there)
        self.ctx.enqueue_function[odr_turn_kernel](src.unsafe_ptr(), self.words.unsafe_ptr(), Int64(at), Int64(lead), Int64(n), Int64(0),
                                                   grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
        self.doubles.append(src^)

    def give_words(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        var count = lead * n
        if count < 1:
            return
        var dst = answer_words[DType.uint64](self.ctx, address, count, there)
        self.ctx.enqueue_function[odr_turn_kernel](self.words.unsafe_ptr(), dst.unsafe_ptr(), Int64(at), Int64(lead), Int64(n), Int64(1),
                                                   grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
        answer_land[DType.uint64](self.ctx, dst, address, count, there, MEMBER_F64)
        self.doubles.append(dst^)

    def run[CELL: Int](mut self, units: Int, slots: Int, singles: Int, work: Int, a: QuadArgs) raises:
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
            self.ctx.enqueue_function[odr_kernel[CELL]](
                self.plans.unsafe_ptr(), self.singles.unsafe_ptr(), self.words.unsafe_ptr(), self.scratch.unsafe_ptr(),
                self.scratch_singles.unsafe_ptr(), Int64(count), Int64(first), Int64(slots), Int64(singles), Int64(a.i0), Int64(a.i1),
                Int64(a.i2), Int64(a.i3), Int64(a.i4), Int64(a.i5), Int64(a.i6), Int64(a.i7), Int64(a.i8), Int64(a.i9), Int64(a.i10),
                grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
            first += count

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        var values = List[UInt64](length=max(count, 1), fill=UInt64(0))
        if count > 0:
            self.ctx.enqueue_copy(dst_ptr=values.unsafe_ptr(), src_buf=self.words.create_sub_buffer[DType.uint64](at, count))
        self.finish()
        return values^

    def finish(mut self) raises:
        self.ctx.synchronize()
        self.held.clear()
        self.arrays.clear()
        self.doubles.clear()
