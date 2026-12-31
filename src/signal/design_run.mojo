# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE FILTER DESIGN'S WORDS AND ITS STEPS ON A COLUMN (lane w793, 2026-12-23): `DesignRun[DEVICE]` holds the one run of
64-bit words of a call of firwin2, firls, remez or minimum_phase, on the device or on the host, and runs a step of
signal/design_cells.mojo over it, one thread an element or the elements split over the host's cores.

On the device the words go up once, the steps are queued on the signal family's one in-order queue and only `take` waits. A
step of many elements is a kernel (`run`), or two of them one kernel (`run_blocks`); a sequence of small steps, each
waiting for the one before, is one launch of one team of threads (`team`: signal/design_steps.mojo), which meets at a
barrier that orders the device's memory. LIFETIMES: the run owns its buffer; every driver ends with a `take`, so no launch
outlives it. No state outside the call.

OF A CALL LENT AN ARRAY ON THE DEVICE (lane w890; a GPU column only): a run made empty (`DesignRun(total)`) takes the lent
words where they lie (`lend`) and a design's few numbers (`put`), and `land` leaves the answer on the device; it ends with
`land`, which waits, as another ends with `take`. A step of fewer elements than a block of threads is launched with one thread an
element and no idle ones."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import dcanon, dto_f32
from core.device_lent import LentAnswers, device_answer_end, device_view
from core.fn_entry_kit import FN_F32, FN_F64, FnResult
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.neural_context import process_ctx
from core.transfer import transfer_download_list, transfer_upload_list
from signal.design import words_dw
from signal.design_cells import DESIGN_BLOCK, StepArgs, design_cell
from signal.design_steps import DesignSteps, design_sequence
from signal.design_words import DW
from signal.device.sig_device import _SIG_DEVCTX_SLOT
from signal.form_cells import FC_FIRST, form_cell
from signal.form_steps import FQ_FIRST, form_sequence
from signal.line_cells import LC_FIRST, line_cell
from signal.peak_cells import PK_FIRST, peak_cell
from signal.pole_cells import PO_FIRST, PQ_FIRST, pole_cell, pole_sequence
from signal.samples_run import wide_kernel
from signal.system_cells import SC_FIRST, system_cell
from signal.window_cells import WC_FIRST, window_cell
from core.block_barrier import team_barrier as dev_barrier

comptime _TPB = 256


@always_inline
def _cell_of[CELL: Int](e: Int, w: DW, a: StepArgs):
    """A design's step, or one of signal/line_cells.mojo's (lane w804), signal/peak_cells.mojo's or signal/pole_cells.mojo's
    (lane w842), or a filter's form's or a linear system's, signal/form_cells.mojo's and signal/system_cells.mojo's (lane w1281):
    chosen when the step is compiled."""
    comptime if CELL >= WC_FIRST:  # (a short-time transform's window: signal/window_cells.mojo)
        window_cell[CELL](e, w, a)
    elif CELL >= SC_FIRST:
        system_cell[CELL](e, w, a)
    elif CELL >= FC_FIRST:
        form_cell[CELL](e, w, a)
    elif CELL >= PO_FIRST:
        pole_cell[CELL](e, w, a)
    elif CELL >= PK_FIRST:
        peak_cell[CELL](e, w, a)
    elif CELL >= LC_FIRST:
        line_cell[CELL](e, w, a)
    else:
        design_cell[CELL](e, w, a)


@always_inline
def _sequence_of[SEQUENCE: Int, S: DesignSteps](s: S, w: DW, a: StepArgs):
    """A design's sequence, or one of place_poles' or of a linear system's (signal/form_steps.mojo)."""
    comptime if SEQUENCE >= FQ_FIRST:
        form_sequence[SEQUENCE](s, w, a)
    elif SEQUENCE >= PQ_FIRST:
        pole_sequence[SEQUENCE](s, w, a)
    else:
        design_sequence[SEQUENCE](s, w, a)


def design_kernel[CELL: Int](w: DW, units: Int64, i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64,
                             i6: Int64, i7: Int64, d0: UInt64, d1: UInt64, d2: UInt64, d3: UInt64, d4: UInt64):
    """Element e of the step on thread e."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e < Int(units):
        _cell_of[CELL](e, w, StepArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), Int(i7), d0, d1,
                                      d2, d3, d4))


def design_blocks_kernel[CELL: Int, AFTER: Int](w: DW, units: Int64, i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64,
                                                i5: Int64):
    """Element e of CELL on thread e; then, on the first threads of each block of threads, AFTER over the DESIGN_BLOCKs of
    elements that this block has just made."""
    comptime blocks = _TPB // DESIGN_BLOCK
    var tid = Int(thread_idx.x)
    var e = Int(block_idx.x) * _TPB + tid
    var a = StepArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5))
    if e < Int(units):
        design_cell[CELL](e, w, a)
    dev_barrier()
    var b = Int(block_idx.x) * blocks + tid
    if tid < blocks and b * DESIGN_BLOCK < Int(units):
        design_cell[AFTER](b, w, a)


struct DesignTeam(DesignSteps, ImplicitlyCopyable, Movable):
    """One thread of the team that takes a sequence on the device: its elements of each step, then the barrier."""

    var me: Int
    var team: Int

    @always_inline
    def __init__(out self, me: Int, team: Int):
        self.me = me
        self.team = team

    @always_inline
    def step[CELL: Int](self, w: DW, units: Int, work: Int, a: StepArgs):
        for e in range(self.me, units, self.team):  # this thread's elements
            _cell_of[CELL](e, w, a)
        dev_barrier()


def design_team_kernel[SEQUENCE: Int](w: DW, i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64, i6: Int64,
                                      i7: Int64, d0: UInt64):
    """A sequence of steps on one block of threads."""
    _sequence_of[SEQUENCE](DesignTeam(Int(thread_idx.x), Int(block_dim.x)), w,
                           StepArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), Int(i7), d0=d0))


struct DesignCores(DesignSteps, ImplicitlyCopyable, Movable):
    """The host's steps: the elements of one over the cores."""

    def __init__(out self):
        pass

    def step[CELL: Int](self, w: DW, units: Int, work: Int, a: StepArgs):
        var tasks = max(host_predict_task_count_work(units, work), 1)
        var chunk = host_predict_chunk(units, tasks)

        def task(t: Int) {imm w, imm a, imm units, imm chunk}:
            for e in range(t * chunk, min((t + 1) * chunk, units)):  # this task's elements
                _cell_of[CELL](e, w, a)

        host_parallelize(task, tasks, work)


def design_narrow_kernel(src: DW, dst: MutPointer[Float32, MutAnyOrigin], count: Int64):
    """A float64 word as float32, rounded once."""
    var i = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if i < Int(count):
        dst.unsafe_store(i, dto_f32(dcanon(src.unsafe_load(i))))


struct DesignRun[DEVICE: Bool](Movable):
    var words: List[UInt64]  # the host's; empty on the device
    var there: List[DeviceBuffer[DType.uint64]]  # the device's one buffer; empty on the host
    var ctx: List[DeviceContext]
    #: parts of the buffer and the words put into them, read by queued copies and launches (`lend`, `put`)
    var parts: List[DeviceBuffer[DType.uint64]]

    def __init__(out self, var given: List[UInt64], total: Int) raises:
        """`total` words, the first of them `given`; the others are written before they are read."""
        self.there = List[DeviceBuffer[DType.uint64]]()
        self.ctx = List[DeviceContext]()
        self.parts = List[DeviceBuffer[DType.uint64]]()
        comptime if Self.DEVICE:
            self.words = List[UInt64]()
            self.ctx.append(process_ctx[_SIG_DEVCTX_SLOT]())
            self.there.append(transfer_upload_list[DType.uint64](self.ctx[0], given, len(given), total))
        else:
            self.words = given^
            self.words.resize(total, UInt64(0))

    def __init__(out self, total: Int) raises:
        """`total` words, each written before it is read (`lend`, `put`, a step)."""
        self.words = List[UInt64]()
        self.there = List[DeviceBuffer[DType.uint64]]()
        self.ctx = List[DeviceContext]()
        self.parts = List[DeviceBuffer[DType.uint64]]()
        self.ctx.append(process_ctx[_SIG_DEVCTX_SLOT]())
        self.there.append(self.ctx[0].enqueue_create_buffer[DType.uint64](total))

    def put(mut self, at: Int, values: List[UInt64]) raises:
        """`values` as the words from `at` on."""
        if len(values) == 0:
            return
        comptime if Self.DEVICE:
            var part = self.there[0].create_sub_buffer[DType.uint64](at, len(values))
            var up = transfer_upload_list[DType.uint64](self.ctx[0], values, len(values), len(values))
            self.ctx[0].enqueue_copy(dst_buf=part, src_buf=up)
            self.parts.append(part^)
            self.parts.append(up^)
        else:
            for i in range(len(values)):  # small-loop(a round's penalties: signal/line_run.mojo `Smoother`)
                self.words[at + i] = values[i]

    def clear(mut self, at: Int, count: Int) raises:
        """`count` words from `at` on are 0 before any step writes them (the host's words start as 0)."""
        comptime if Self.DEVICE:
            if count > 0:
                var part = self.there[0].create_sub_buffer[DType.uint64](at, count)
                self.ctx[0].enqueue_memset(part, UInt64(0))
                self.parts.append(part^)

    def lend(mut self, at: Int, address: Int, count: Int, dtype: Int) raises:
        """The `count` numbers of member dtype `dtype` (float32 or float64) at device `address` as the words from `at` on."""
        comptime if Self.DEVICE:
            var part = self.there[0].create_sub_buffer[DType.uint64](at, count)
            if dtype == FN_F64:
                var lent = device_view[DType.uint64](self.ctx[0], address, count)
                self.ctx[0].enqueue_copy(dst_buf=part, src_buf=lent)
                self.parts.append(lent^)
            else:
                var narrow = device_view[DType.float32](self.ctx[0], address, count)
                self.ctx[0].enqueue_function[wide_kernel](
                    narrow.unsafe_ptr(), part.unsafe_ptr(), Int64(count), grid_dim=(count + _TPB - 1) // _TPB,
                    block_dim=_TPB,
                )
                _ = narrow^  # a view: the lender owns the words the launch reads
            self.parts.append(part^)
        else:
            raise Error("RuntimeError: mojolearn core: a host run was lent an array on a device")

    def land(mut self, at: Int, count: Int, address: Int, dtype: Int) raises:
        """The `count` words from `at` on into device memory at `address`, as float32 or float64; waits."""
        comptime if Self.DEVICE:
            var part = self.there[0].create_sub_buffer[DType.uint64](at, count)
            if dtype == FN_F32:
                var made = device_view[DType.float32](self.ctx[0], address, count)
                self.ctx[0].enqueue_function[design_narrow_kernel](
                    part.unsafe_ptr(), made.unsafe_ptr(), Int64(count), grid_dim=(count + _TPB - 1) // _TPB,
                    block_dim=_TPB,
                )
                device_answer_end(self.ctx[0], address, count, dtype)
                _ = made^
            else:
                var made = device_view[DType.uint64](self.ctx[0], address, count)
                self.ctx[0].enqueue_copy(dst_buf=made, src_buf=part)
                device_answer_end(self.ctx[0], address, count, dtype)
                _ = made^
            _ = part^  # read by the launch or the copy above
        else:
            raise Error("RuntimeError: mojolearn core: a host run has no answer on a device")

    def vector(mut self, at: Int, count: Int, mut fields: FnResult, mut stay: LentAnswers) raises:
        """The `count` words from `at` on as field 0 of the call, float64: on the device where `stay` keeps the call's answers there
        (the caller hands them to `fields`), else in host memory; waits."""
        var dst = stay.alloc(fields, 0, [count])
        if stay.there:
            self.land(at, count, dst, FN_F64)
            return
        var made = self.take(at, count)
        var to = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst)
        for i in range(count):  # small-loop(a filter's taps)
            to[unsafe_offset=i] = made[i]

    def address(self, at: Int) -> Int:
        """The device address of word `at`."""
        return Int(self.there[0].unsafe_ptr()) + 8 * at

    def run[CELL: Int](mut self, units: Int, work: Int, a: StepArgs) raises:
        """The step CELL over its elements 0 .. units - 1; `work` the whole step's scalar operations, about (they size the
        host's split)."""
        if units < 1:
            return
        comptime if Self.DEVICE:
            self.ctx[0].enqueue_function[design_kernel[CELL]](
                self.there[0].unsafe_ptr(), Int64(units), Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3), Int64(a.i4),
                Int64(a.i5), Int64(a.i6), Int64(a.i7), a.d0, a.d1, a.d2, a.d3, a.d4,
                grid_dim=(units + _TPB - 1) // _TPB, block_dim=min(units, _TPB),
            )
        else:
            DesignCores().step[CELL](words_dw(self.words), units, work, a)

    def run_blocks[CELL: Int, AFTER: Int](mut self, units: Int, work: Int, a: StepArgs) raises:
        """The step CELL over its elements 0 .. units - 1, then the step AFTER, whose element b reads the elements of CELL
        from DESIGN_BLOCK b on, DESIGN_BLOCK of them, and no other. Both read the integers i0 .. i5 of `a` alone."""
        comptime assert _TPB % DESIGN_BLOCK == 0, "a block of threads makes whole blocks of elements"
        comptime if Self.DEVICE:
            self.ctx[0].enqueue_function[design_blocks_kernel[CELL, AFTER]](
                self.there[0].unsafe_ptr(), Int64(units), Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3), Int64(a.i4),
                Int64(a.i5), grid_dim=(units + _TPB - 1) // _TPB, block_dim=_TPB,
            )
        else:
            var w = words_dw(self.words)
            DesignCores().step[CELL](w, units, work, a)
            DesignCores().step[AFTER](w, (units + DESIGN_BLOCK - 1) // DESIGN_BLOCK, 4 * units, a)

    def team[SEQUENCE: Int](mut self, a: StepArgs) raises:
        """A sequence of steps (signal/design_steps.mojo), which reads the integers and the word d0 of `a`: one launch, or
        the host's cores step by step."""
        comptime if Self.DEVICE:
            self.ctx[0].enqueue_function[design_team_kernel[SEQUENCE]](
                self.there[0].unsafe_ptr(), Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3), Int64(a.i4), Int64(a.i5),
                Int64(a.i6), Int64(a.i7), a.d0,
                grid_dim=1, block_dim=_TPB,
            )
        else:
            _sequence_of[SEQUENCE](DesignCores(), words_dw(self.words), a)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        """`count` words from `at`; waits. They are the run's own words: an answer whose caller keeps host arrays, or the few that
        the host decides by (a status, a count, a norm), which a session does not count as an array brought home
        (core/device_lent.mojo `words_home`). A lent array that a host step reads whole comes by `few_words`, which is counted."""
        comptime if Self.DEVICE:
            var part = self.there[0].create_sub_buffer[DType.uint64](at, count)
            var made = transfer_download_list(self.ctx[0], part, count)
            _ = part^
            return made^
        else:
            var made = List[UInt64](capacity=count)
            made.extend(Span(self.words)[at : at + count])
            return made^
