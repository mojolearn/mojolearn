# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DUMMY ESTIMATORS ON THE DEVICE COLUMN (audit w743a, 2026-12-23): `DmDevice`, x_prep/dummy_cells.mojo's interface
as launches on the core's process context: one kernel a launch, one thread a cell (`dm_cell`, the host column's function),
the launch a compile-time choice. y and the weights are uploaded once, an answer is copied out once, by `finish`. The
sort is core/stable_radix_sort.mojo. No host step over rows.

LIFETIMES: every buffer a queued launch reads is a field, or is named again after a wait."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.core_devctx_slot import CORE_DEVCTX_SLOT
from core.fold_x_device import fold_x_fill_at, fold_x_store_into
from core.fold_x_wide import fold_x_wide_store
from core.neural_context import process_ctx
from core.stable_radix_sort import stable_radix_bsum_len, stable_radix_counts_len, stable_radix_sort_pairs_u32
from core.transfer import transfer_download_list
from x_prep.dummy_cells import DM_RAN_DEVICE, DmArgs, DmColumn, DmU, DmW, dm_cell

comptime DM_TPB = 256


from core.launch_words import launch_tid as _tid


@always_inline
def _grid(units: Int) -> Int:
    return (units + DM_TPB - 1) // DM_TPB


def dm_kernel[CELL: Int](y: DmU, w: DmU, v: DmW, o: DmU, p: DmW, cells: Int64, cols: Int64, i0: Int64, i1: Int64,
                         i2: Int64, i3: Int64, i4: Int64, i5: Int64, s0: UInt64, s1: UInt64):
    var t = _tid()
    if t >= Int(cells):
        return
    var r = t // Int(cols)
    dm_cell[CELL](r, t - r * Int(cols), DmArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), s0, s1), y, w, v,
                  o, p)


def dm_key_kernel(v: DmW, keys: DmU, places: DmU, count: Int64):
    var t = _tid()
    if t < Int(count):
        keys[unsafe_offset=t] = v[unsafe_offset=t].cast[DType.uint32]()
        places[unsafe_offset=t] = UInt32(t)


def dm_place_kernel(places: DmU, v: DmW, at: Int64, count: Int64):
    var t = _tid()
    if t < Int(count):
        v[unsafe_offset=Int(at) + t] = places[unsafe_offset=t].cast[DType.uint64]()


def _uploaded(ctx: DeviceContext, source: Int, count: Int) raises -> DeviceBuffer[DType.uint32]:
    """The caller's 32-bit words, which it keeps until `finish`; one word that no cell reads when there are none. A negative
    `source` (lane w1132c) is the word of a hand-off slot that holds them (core/fold_x_word.mojo): copied there, as
    integers."""
    var buffer = ctx.enqueue_create_buffer[DType.uint32](max(count, 1))
    if source < 0:
        fold_x_fill_at(ctx, buffer, source, 0, count)
    elif count > 0:
        ctx.enqueue_copy(dst_buf=buffer, src_ptr=DmU(unsafe_from_address=source))
    return buffer^


struct DmDevice(DmColumn):
    var ctx: DeviceContext
    var y: DeviceBuffer[DType.uint32]
    var w: DeviceBuffer[DType.uint32]
    var v: DeviceBuffer[DType.uint64]
    var o: DeviceBuffer[DType.uint32]
    var p: DeviceBuffer[DType.uint64]
    #: the answers' addresses, 0 for none
    var narrow: Int
    var wide: Int
    #: uploaded tables, kept to `finish`'s wait
    var held: List[List[UInt64]]
    #: the sort's buffers and the size they were made for: made at the first sort, used by every output's, and held to
    #: `finish`'s wait (audit w761: six buffers and a wait an output)
    var sort_words: List[DeviceBuffer[DType.uint32]]
    var sort_sums: List[DeviceBuffer[DType.int32]]
    var sorted: Int

    def __init__(out self, y: Int, y_count: Int, weights: Int, weight_count: Int, narrow: Int, narrow_count: Int,
                 wide: Int, wide_count: Int, words: Int) raises:
        self.ctx = process_ctx[CORE_DEVCTX_SLOT]()
        self.y = _uploaded(self.ctx, y, y_count)
        self.w = _uploaded(self.ctx, weights, weight_count)
        self.v = self.ctx.enqueue_create_buffer[DType.uint64](max(words, 1))
        self.o = self.ctx.enqueue_create_buffer[DType.uint32](max(narrow_count, 1))
        self.p = self.ctx.enqueue_create_buffer[DType.uint64](max(wide_count, 1))
        self.narrow = narrow if narrow_count > 0 else 0
        self.wide = wide if wide_count > 0 else 0
        self.held = List[List[UInt64]]()
        self.sort_words = List[DeviceBuffer[DType.uint32]]()
        self.sort_sums = List[DeviceBuffer[DType.int32]]()
        self.sorted = 0

    def run[CELL: Int](mut self, rows: Int, cols: Int, work: Int, a: DmArgs) raises:
        var cells = rows * cols
        if cells <= 0:
            return
        self.ctx.enqueue_function[dm_kernel[CELL]](
            rebind[DmU](self.y.unsafe_ptr()), rebind[DmU](self.w.unsafe_ptr()), rebind[DmW](self.v.unsafe_ptr()),
            rebind[DmU](self.o.unsafe_ptr()), rebind[DmW](self.p.unsafe_ptr()), Int64(cells), Int64(cols),
            Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3), Int64(a.i4), Int64(a.i5), a.s0, a.s1,
            grid_dim=_grid(cells), block_dim=DM_TPB)

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        if len(values) == 0:
            return
        var part = self.v.create_sub_buffer[DType.uint64](at, len(values))
        self.ctx.enqueue_copy(dst_buf=part, src_ptr=values.unsafe_ptr())
        self.held.append(values^)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        if count <= 0:
            return List[UInt64]()
        var part = self.v.create_sub_buffer[DType.uint64](at, count)
        return transfer_download_list[DType.uint64](self.ctx, part, count)

    def order(mut self, count: Int, to: Int) raises:
        if count <= 0:
            return
        if self.sorted != count:
            if self.sorted > 0:
                self.ctx.synchronize()  # a sort of the last size may still run (no caller sorts two sizes)
            self.sort_words.clear()
            self.sort_sums.clear()
            for _ in range(4):  # small-loop(the keys, the places and the two they move to)
                self.sort_words.append(self.ctx.enqueue_create_buffer[DType.uint32](count))
            self.sort_sums.append(self.ctx.enqueue_create_buffer[DType.int32](stable_radix_counts_len(count)))
            self.sort_sums.append(self.ctx.enqueue_create_buffer[DType.int32](stable_radix_bsum_len(count)))
            self.sorted = count
        # handles of the held buffers: the sort takes six buffers it may change, which one list cannot lend at once
        var k = self.sort_words[0].copy()
        var q = self.sort_words[1].copy()
        var k_next = self.sort_words[2].copy()
        var q_next = self.sort_words[3].copy()
        var counts = self.sort_sums[0].copy()
        var sums = self.sort_sums[1].copy()
        self.ctx.enqueue_function[dm_key_kernel](
            rebind[DmW](self.v.unsafe_ptr()), rebind[DmU](k.unsafe_ptr()), rebind[DmU](q.unsafe_ptr()), Int64(count),
            grid_dim=_grid(count), block_dim=DM_TPB)
        stable_radix_sort_pairs_u32(self.ctx, count, 32, k, q, k_next, q_next, counts, sums)
        self.ctx.enqueue_function[dm_place_kernel](
            rebind[DmU](q.unsafe_ptr()), rebind[DmW](self.v.unsafe_ptr()), Int64(to), Int64(count),
            grid_dim=_grid(count), block_dim=DM_TPB)

    def finish(mut self) raises -> Int:
        if self.narrow < 0:
            # a hand-off slot (lane w1041; core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT): the float32 answer stays there, or
            # the int32 codes (lane w1132b; MEMBER_DEVICE_DST_CODES): four-byte words, copied as integers
            fold_x_store_into(self.ctx, self.narrow, self.o, len(self.o))
        elif self.narrow != 0:
            self.ctx.enqueue_copy(dst_ptr=DmU(unsafe_from_address=self.narrow), src_buf=self.o)
        if self.wide < 0:
            fold_x_wide_store(self.ctx, self.p, self.wide, len(self.p))  # (lane w1184: a slot of float64 words)
        elif self.wide != 0:
            self.ctx.enqueue_copy(dst_ptr=DmW(unsafe_from_address=self.wide), src_buf=self.p)
        self.ctx.synchronize()
        self.held.clear()
        return DM_RAN_DEVICE
