# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE FILTER DESIGN'S WORDS AND ITS STEPS ON A COLUMN (lane w793, 2026-12-23): `DesignRun[DEVICE]` holds the one run of
64-bit words of a call of firwin2, firls, remez or minimum_phase, on the device or on the host, and runs a step of
signal/design_cells.mojo over it, one thread an element or the elements split over the host's cores.

On the device the words go up once, the steps are queued on the signal family's one in-order queue, a kernel a step, and
only `take` waits. LIFETIMES: the run owns its buffer; every driver ends with a `take`, so no launch outlives it. No state
outside the call."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.neural_context import process_ctx
from core.transfer import transfer_upload_list
from signal.design import words_dw
from signal.design_cells import DESIGN_FOLD, StepArgs, design_cell
from signal.design_words import DW
from signal.device.sig_device import _SIG_DEVCTX_SLOT

comptime _TPB = 256


def design_kernel[CELL: Int](w: DW, units: Int64, i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64,
                             i6: Int64, i7: Int64, d0: UInt64, d1: UInt64, d2: UInt64, d3: UInt64, d4: UInt64):
    """Element e of the step on thread e."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e < Int(units):
        design_cell[CELL](e, w, StepArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), Int(i7), d0, d1,
                                         d2, d3, d4))


struct DesignRun[DEVICE: Bool](Movable):
    var words: List[UInt64]  # the host's; empty on the device
    var there: List[DeviceBuffer[DType.uint64]]  # the device's one buffer; empty on the host
    var ctx: List[DeviceContext]

    def __init__(out self, var given: List[UInt64], total: Int) raises:
        """`total` words, the first of them `given`; the others are written before they are read."""
        self.there = List[DeviceBuffer[DType.uint64]]()
        self.ctx = List[DeviceContext]()
        comptime if Self.DEVICE:
            self.words = List[UInt64]()
            self.ctx.append(process_ctx[_SIG_DEVCTX_SLOT]())
            self.there.append(transfer_upload_list[DType.uint64](self.ctx[0], given, len(given), total))
        else:
            self.words = given^
            self.words.resize(total, UInt64(0))

    def run[CELL: Int](mut self, units: Int, work: Int, a: StepArgs) raises:
        """The step CELL over its elements 0 .. units - 1; `work` the whole step's scalar operations, about (they size the
        host's split)."""
        if units < 1:
            return
        comptime if Self.DEVICE:
            self.ctx[0].enqueue_function[design_kernel[CELL]](
                self.there[0].unsafe_ptr(), Int64(units), Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3), Int64(a.i4),
                Int64(a.i5), Int64(a.i6), Int64(a.i7), a.d0, a.d1, a.d2, a.d3, a.d4,
                grid_dim=(units + _TPB - 1) // _TPB, block_dim=_TPB,
            )
        else:
            var w = words_dw(self.words)
            var tasks = max(host_predict_task_count_work(units, work), 1)
            var chunk = host_predict_chunk(units, tasks)

            def task(t: Int) {imm w, imm a, imm units, imm chunk}:
                for e in range(t * chunk, min((t + 1) * chunk, units)):  # this task's elements
                    design_cell[CELL](e, w, a)

            host_parallelize(task, tasks, work)

    def fold[CELL: Int](mut self, src: Int, count: Int, scratch: Int, keys: Int = 0) raises -> Int:
        """`count` words at `src` folded into one by a step of design_cells' folds; answers its place. `scratch`:
        `design_fold_words(count)` words of their own. `keys`: DC_WHERE_LEAST's, whose `src` may be -1."""
        var at = src
        var left = count
        var to = scratch
        while True:  # driver-loop: over the folds' levels (five for a million elements)
            var units = (left + DESIGN_FOLD - 1) // DESIGN_FOLD
            self.run[CELL](units, 2 * left, StepArgs(at, to, left, keys))
            at = to
            to += units
            left = units
            if left <= 1:
                return at

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        """`count` words from `at`; waits."""
        comptime if Self.DEVICE:
            var made = List[UInt64](length=count, fill=UInt64(0))
            var part = self.there[0].create_sub_buffer[DType.uint64](at, count)
            self.ctx[0].enqueue_copy(dst_ptr=made.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), src_buf=part)
            self.ctx[0].synchronize()
            _ = part^
            return made^
        else:
            var made = List[UInt64](capacity=count)
            made.extend(Span(self.words)[at : at + count])
            return made^


def design_fold_words(count: Int) -> Int:
    """The scratch of `DesignRun.fold`: count / 32, then a thirty-second of that, .., each rounded up."""
    return count // 16 + 8
