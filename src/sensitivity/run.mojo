# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE THE STEPS OF A SENSITIVITY CALL RUN: `SensCall[DEVICE]`, the arrays of one call on the library's own column and the steps over
them (sensitivity/cells.mojo `sens_cell`): fixed chunks of a step's units across the host's cores, or one launch of a thread a unit.
Both make the same words. The form is orthopoly/run.mojo's, whose steps are fixed at compile time to that family's cells.

LIFETIMES. A host array is read and an answer written where the caller has it; on a GPU an array lent on the device is a view of its
words and any other is uploaded once, and an answer is written where it stays or downloaded once (core/device_lent.mojo). Every
array and every step's numbers belong to the call, which its caller ends with `finish`: the one wait of a call, after which they are
let go. An array a step no longer needs is let go by `drop`, which waits on a GPU: between the parts of a call that runs in parts.

The device context is the session's (core/session_context.mojo). No state: a second binary compiling this file holds nothing."""
from core.device_lent import answer_land, answer_words, lent_words
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F64
from core.session_context import sequence_ctx
from core.words_up import TailsP
from max.gpu import block_dim, grid_dim
from max.gpu.host import DeviceBuffer
from randstreams.qmc import QmcTable, qmc_fill_device, qmc_fill_host
from sensitivity.cells import sens_cell

comptime _TPB = 128
#: the grid's block bound (the kernel strides over the rest)
comptime _MAX_BLOCKS = 65535


def k_sensitivity[CELL: Int, KIND: Int](p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP, n: Int64):
    """One unit a thread, grid-stride."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = launch_tid()
    while i < Int(n):
        sens_cell[CELL, KIND](i, p, a, b, c, d0, d1)
        i += stride


struct SensWords[DEVICE: Bool](Movable):
    """`count` 64-bit words: the caller's own where they lie, or the call's."""
    var count: Int
    #: the caller's words on the host, or where an answer goes (0: the call's own)
    var address: Int
    #: an answer: 1 it is downloaded to `address`, 2 it stays there on the device; 0 none
    var answer: Int
    var own: List[UInt64]
    var held: List[DeviceBuffer[DType.uint64]]

    def __init__(out self, address: Int, count: Int, there: Bool, answer: Bool) raises:
        """`address` 0: words of the call's own, each written before it is read. `there`: the caller's lie on the device."""
        self.count = max(count, 1)
        self.address = address
        self.answer = 0
        if answer and count > 0:
            self.answer = 2 if there else 1
        self.own = List[UInt64]()
        self.held = List[DeviceBuffer[DType.uint64]]()
        comptime if Self.DEVICE:
            var ctx = sequence_ctx()
            if answer or address == 0:
                self.held.append(answer_words[DType.uint64](ctx, address, count, there and address != 0))
            else:
                self.held.append(lent_words[DType.uint64](ctx, address, count, there))
        else:
            if address == 0:
                self.own = List[UInt64](unsafe_uninit_length=self.count)

    @always_inline
    def at(self) -> TailsP:
        comptime if Self.DEVICE:
            return self.held[0].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        else:
            if self.address != 0:
                return TailsP(unsafe_from_address=self.address)
            return self.own.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


struct SensCall[DEVICE: Bool](Movable):
    """The arrays of one call, known by their number. Number 0 is one word that no step reads."""
    var kept: List[SensWords[Self.DEVICE]]
    #: the numbers of the steps so far, borrowed by the uploads until the wait
    var numbers: List[List[UInt64]]

    def __init__(out self) raises:
        self.kept = List[SensWords[Self.DEVICE]]()
        self.numbers = List[List[UInt64]]()
        self.kept.append(SensWords[Self.DEVICE](0, 1, False, False))

    def given(mut self, address: Int, count: Int, there: Bool) raises -> Int:
        """An array of the caller's, read."""
        self.kept.append(SensWords[Self.DEVICE](address, count, there, False))
        return len(self.kept) - 1

    def asked(mut self, address: Int, count: Int, there: Bool) raises -> Int:
        """An answer of the call, which `finish` hands over."""
        self.kept.append(SensWords[Self.DEVICE](address, count, there, True))
        return len(self.kept) - 1

    def room(mut self, count: Int) raises -> Int:
        """Words of the call's own."""
        return self.given(0, count, False)

    def says(mut self, var values: List[UInt64]) raises -> Int:
        """A step's numbers."""
        var address = Int(values.unsafe_ptr())
        var count = len(values)
        self.numbers.append(values^)
        return self.given(address, count, False)

    def fill(mut self, table: QmcTable, first: Int, n: Int, d: Int) raises -> Int:
        """Points first .. first + n - 1 of a quasi-random table (randstreams/qmc.mojo), by rows, as float64 words of the call's own."""
        var made = self.room(n * d)
        comptime if Self.DEVICE:
            qmc_fill_device[DType.uint64](sequence_ctx(), table, UInt64(first), n, self.kept[made].at())
        else:
            qmc_fill_host[DType.uint64](table, UInt64(first), n,
                                        MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(self.kept[made].at())))
        return made

    def run[CELL: Int, KIND: Int = 0](self, units: Int, work: Int, p: Int, a: Int, b: Int, c: Int, d0: Int, d1: Int = 0) raises:
        """The `units` of the step, each of about `work` operations (it sizes the host's tasks), on the arrays named."""
        if units <= 0:
            return
        var pp = self.kept[p].at()
        var ap = self.kept[a].at()
        var bp = self.kept[b].at()
        var cp = self.kept[c].at()
        var d0p = self.kept[d0].at()
        var d1p = self.kept[d1].at()
        comptime if Self.DEVICE:
            sequence_ctx().enqueue_function[k_sensitivity[CELL, KIND]](
                pp, ap, bp, cp, d0p, d1p, Int64(units), grid_dim=max(1, min(_MAX_BLOCKS, (units + _TPB - 1) // _TPB)), block_dim=_TPB)
        else:
            var total = units * max(work, 1)
            var tasks = max(host_predict_task_count_work(units, total), 1)
            var chunk = host_predict_chunk(units, tasks)

            def task(t: Int) {imm pp, imm ap, imm bp, imm cp, imm d0p, imm d1p, imm units, imm chunk}:
                for i in range(t * chunk, min((t + 1) * chunk, units)):  # parallel: this task's units
                    sens_cell[CELL, KIND](i, pp, ap, bp, cp, d0p, d1p)

            host_parallelize(task, tasks, total)

    def drop(mut self, count: Int) raises:
        """The arrays made after the first `count` are let go, once every step that reads them has ended."""
        comptime if Self.DEVICE:
            sequence_ctx().synchronize()
        while len(self.kept) > count:  # small-loop(the arrays of one part of a call)
            _ = self.kept.pop()

    def finish(mut self) raises:
        """The answers handed over and the call's work ended (one wait on a GPU, none on the host, where the answers were written in
        place); then the arrays and the numbers are let go."""
        comptime if Self.DEVICE:
            var ctx = sequence_ctx()
            for k in range(len(self.kept)):  # driver-loop: over the call's answers
                if self.kept[k].answer != 0:
                    answer_land(ctx, self.kept[k].held[0], self.kept[k].address, self.kept[k].count, self.kept[k].answer == 2, MEMBER_F64)
            ctx.synchronize()
        self.kept.clear()
        self.numbers.clear()
