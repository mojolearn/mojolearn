# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE QUADRATURE FUNCTIONS ON THE DEVICE COLUMN (lane w751): `QuadDevice`, optimize/quad_column.mojo's interface as
launches on the optimize family's process context. One kernel a launch, chosen at compile time, one thread a unit
(optimize/quad_cells.mojo `quad_cell`, the host column's function). The programs, the rule and the elements' words are
put once; a round puts its cells, launches, and takes the cells' answers, never the values. An evaluation's words are a
slice of one device buffer (at most OPT_WS_WORDS float32 words, two a 64-bit one: more units run as consecutive ranges,
which change no word). Every word is 64 bits, a float64's pattern: no kernel here holds a float64 type but where
core/d64_words.mojo takes the device's double unit.

LIFETIMES: a buffer a queued launch reads is a field; a list a queued copy reads is held until the next wait; `room` and
`sample` wait before they let a smaller buffer go."""
from max.gpu.host import DeviceBuffer, DeviceContext

from optimize.device import OPT_TPB, _down64, _gid, _grid, _opt_ctx, _up64
from optimize.density_cells import DN_FIRST, DN_LAST, density_cell
from optimize.program_cells import PG_FIRST, program_cell
from optimize.quad_cells import PW, quad_cell
from optimize.quad_column import QUAD_RAN_DEVICE, QuadColumn
from optimize.quad_words import QuadArgs
from optimize.words import opt_range
from randstreams.qmc import QmcTable, qmc_fill_device


def quad_kernel[CELL: Int](plan: PW, w: PW, x: PW, scr: PW, units: Int64, first: Int64, slots: Int64, i0: Int64,
                           i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64, i6: Int64, i7: Int64, i8: Int64,
                           i9: Int64, i10: Int64, i11: Int64, i12: Int64):
    """Unit first + t of the launch on thread t, its evaluation's words slice t of `scr`."""
    var t = _gid()
    if t >= Int(units):
        return
    var a = QuadArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), Int(i7), Int(i8), Int(i9), Int(i10),
                     Int(i11), Int(i12))
    comptime if CELL >= PG_FIRST:
        program_cell[CELL](Int(first) + t, a, plan, w, scr.unsafe_offset(t * Int(slots)))
    elif CELL >= DN_FIRST and CELL <= DN_LAST:
        density_cell[CELL](Int(first) + t, a, plan, w, scr.unsafe_offset(t * Int(slots)))
    else:
        quad_cell[CELL](Int(first) + t, a, plan, w, x, scr.unsafe_offset(t * Int(slots)))


struct QuadDevice(QuadColumn):
    comptime ASKS = False
    var ctx: DeviceContext
    var plans: DeviceBuffer[DType.uint64]
    var words: DeviceBuffer[DType.uint64]
    var points: DeviceBuffer[DType.uint64]
    var scratch: DeviceBuffer[DType.uint64]
    #: the lists queued copies read, held until the next wait
    var held: List[List[UInt64]]

    def __init__(out self, var plans: List[UInt64]) raises:
        self = Self(plans^, List[DeviceBuffer[DType.uint64]]())

    def __init__(out self, var plans: List[UInt64], asker: List[DeviceBuffer[DType.uint64]]) raises:
        if len(asker) > 0:
            self.ctx = asker[0].context()  # (one stream with the asker's launches: its buffers are read in their order)
        else:
            self.ctx = _opt_ctx()
        self.plans = _up64(self.ctx, Int(plans.unsafe_ptr()), len(plans))  # (a rule alone runs no program: one word)
        _ = plans^  # the upload has read it
        self.words = self.ctx.enqueue_create_buffer[DType.uint64](1)
        self.points = self.ctx.enqueue_create_buffer[DType.uint64](1)
        self.scratch = self.ctx.enqueue_create_buffer[DType.uint64](1)
        self.held = List[List[UInt64]]()

    def room(mut self, keep: Int, total: Int) raises:
        if total <= len(self.words):
            return
        var wider = self.ctx.enqueue_create_buffer[DType.uint64](total)
        if keep > 0:
            var src = self.words.create_sub_buffer[DType.uint64](0, keep)
            var dst = wider.create_sub_buffer[DType.uint64](0, keep)
            self.ctx.enqueue_copy(dst_buf=dst, src_buf=src)
            self.ctx.synchronize()
            _ = src^
            _ = dst^
        else:
            self.ctx.synchronize()
        self.held.clear()
        self.words = wider^

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        if len(values) == 0:
            return
        var part = self.words.create_sub_buffer[DType.uint64](at, len(values))
        self.ctx.enqueue_copy(dst_buf=part, src_ptr=values.unsafe_ptr())
        self.held.append(values^)

    def put_array(mut self, at: Int, address: Int, count: Int) raises:
        if count <= 0:
            return
        var part = self.words.create_sub_buffer[DType.uint64](at, count)
        self.ctx.enqueue_copy(dst_buf=part, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](
            unsafe_from_address=address))  # the caller's array, alive for the call

    def put_device(mut self, at: Int, src: DeviceBuffer[DType.uint64], count: Int) raises:
        if count <= 0:
            return
        var part = self.words.create_sub_buffer[DType.uint64](at, count)
        self.ctx.enqueue_copy(dst_buf=part, src_buf=src.create_sub_buffer[DType.uint64](0, count))

    def take_device(mut self, at: Int, count: Int, dst: DeviceBuffer[DType.uint64]) raises:
        if count > 0:
            var part = dst.create_sub_buffer[DType.uint64](0, count)
            self.ctx.enqueue_copy(dst_buf=part, src_buf=self.words.create_sub_buffer[DType.uint64](at, count))
        self.ctx.synchronize()
        self.held.clear()

    def sample(mut self, table: QmcTable, first: Int, n: Int, at: Int, total: Int) raises:
        if len(self.points) < total * table.d:
            self.ctx.synchronize()
            self.points = self.ctx.enqueue_create_buffer[DType.uint64](total * table.d)
        qmc_fill_device[DType.uint64](self.ctx, table, UInt64(first), n,
                                      rebind[PW](self.points.unsafe_ptr().unsafe_offset(at * table.d)))

    def run[CELL: Int](mut self, units: Int, slots: Int, work: Int, a: QuadArgs) raises:
        if units <= 0:
            return
        var span = opt_range(2 * slots, units) if slots > 0 else units
        if len(self.scratch) < span * slots:
            self.ctx.synchronize()
            self.scratch = self.ctx.enqueue_create_buffer[DType.uint64](span * slots)
        var first = 0
        while first < units:  # driver-loop: over the launch ranges of one round (one unless it is huge)
            var count = min(span, units - first)
            self.ctx.enqueue_function[quad_kernel[CELL]](
                self.plans.unsafe_ptr(), self.words.unsafe_ptr(), self.points.unsafe_ptr(), self.scratch.unsafe_ptr(),
                Int64(count), Int64(first), Int64(slots), Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3),
                Int64(a.i4), Int64(a.i5), Int64(a.i6), Int64(a.i7), Int64(a.i8), Int64(a.i9), Int64(a.i10),
                Int64(a.i11), Int64(a.i12), grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
            first += count

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        var values = List[UInt64](unsafe_uninit_length=max(count, 0))
        self.take_array(at, count, Int(values.unsafe_ptr()))
        return values^

    def take_array(mut self, at: Int, count: Int, address: Int) raises:
        if count > 0:
            var part = self.words.create_sub_buffer[DType.uint64](at, count)
            _down64(self.ctx, part, count, address)
        else:
            self.ctx.synchronize()
        self.held.clear()

    def ran(self) -> Int:
        return QUAD_RAN_DEVICE
