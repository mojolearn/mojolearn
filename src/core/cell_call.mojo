# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL'S 64-BIT ARRAYS, EACH WHERE ITS OWNER HAS IT, AND A FAMILY'S STEPS OVER THEM: `CellCall[B, DEVICE]` runs a step of the
family's body `B` on the library's own column, fixed chunks of a step's units across the host's cores, or one launch of a thread
a unit. The body is written once (`CellBody.cell`), so both make the same words. The polynomials as values (orthopoly/), the
polynomial chaos expansions (pce/) and the sensitivity analyses (sensitivity/) are its users. core/step_run.mojo is the form for a
call whose arrays are one buffer.

LIFETIMES. A host array is read and an answer written where the caller has it; on a GPU an array lent on the device is a view
of its words and any other is uploaded once, and an answer is written where it stays or downloaded once (core/device_lent.mojo).
Every array and every step's numbers belong to the call, which its caller ends with `finish`: the one wait of a call (one more
for every array read home), after which they are let go.

The device context is the special functions' (core/session_queue.mojo SPECIAL_TABLES_CTX_SLOT), the session's own queue. No state:
a second binary compiling this file holds nothing."""
from core.device_lent import answer_land, answer_words, lent_words
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_dtypes import MEMBER_F64
from core.neural_context import process_ctx
from core.session_queue import SPECIAL_TABLES_CTX_SLOT, on_session_queue
from core.words_up import TailsP
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

comptime _TPB = 128
#: the grid's block bound (the kernel strides over the rest)
comptime _MAX_BLOCKS = 65535


trait CellBody:
    @staticmethod
    def cell[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
        """Unit i of the step CELL: it reads the step's numbers `p` and up to three arrays, and writes its own places of up to two."""
        ...


def k_cell_call[B: CellBody, CELL: Int, KIND: Int](p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP, n: Int64):
    """One unit a thread, grid-stride."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        B.cell[CELL, KIND](i, p, a, b, c, d0, d1)
        i += stride


struct CellWords[DEVICE: Bool](Movable):
    """`count` 64-bit words: the caller's own where they lie, or the call's."""
    var count: Int
    #: the caller's words on the host, or where an answer goes (0: the call's own)
    var address: Int
    #: an answer: 1 it is downloaded to `address`, 2 it stays there on the device; 0 none
    var answer: Int
    #: an answer's MEMBER dtype: float64, or int64, whose words hold no NaN to publish
    var dtype: Int
    var own: List[UInt64]
    var held: List[DeviceBuffer[DType.uint64]]

    def __init__(out self, ctxs: List[DeviceContext], address: Int, count: Int, there: Bool, answer: Bool, dtype: Int = MEMBER_F64) raises:
        """`address` 0: words of the call's own, each written before it is read. `there`: the caller's lie on the device.
        `ctxs`: the call's (`CellCall.ctxs`)."""
        self.count = max(count, 1)
        self.address = address
        self.dtype = dtype
        self.answer = 0
        if answer and count > 0:
            self.answer = 2 if there else 1
        self.own = List[UInt64]()
        self.held = List[DeviceBuffer[DType.uint64]]()
        comptime if Self.DEVICE:
            comptime assert on_session_queue(SPECIAL_TABLES_CTX_SLOT), "a lent array is read on the session's queue"
            if answer or address == 0:
                self.held.append(answer_words[DType.uint64](ctxs[0], address, count, there and address != 0))
            else:
                self.held.append(lent_words[DType.uint64](ctxs[0], address, count, there))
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


struct CellCall[B: CellBody, DEVICE: Bool](Movable):
    """The arrays of one call, known by their number. Number 0 is one word that no step reads."""
    var kept: List[CellWords[Self.DEVICE]]
    #: the numbers of the steps so far, borrowed by the uploads until the wait
    var numbers: List[List[UInt64]]
    #: the device context, found once for the call (lane w1410: every step and every array read the context's named slot and
    #: the thread's device plan again, in the loops over a polynomial's degrees and a table's columns); none on the host
    var ctxs: List[DeviceContext]

    def __init__(out self) raises:
        self.kept = List[CellWords[Self.DEVICE]]()
        self.numbers = List[List[UInt64]]()
        self.ctxs = List[DeviceContext]()
        comptime if Self.DEVICE:
            self.ctxs.append(process_ctx[SPECIAL_TABLES_CTX_SLOT]())
        self.kept.append(CellWords[Self.DEVICE](self.ctxs, 0, 1, False, False))

    def given(mut self, address: Int, count: Int, there: Bool) raises -> Int:
        """An array of the caller's, read."""
        self.kept.append(CellWords[Self.DEVICE](self.ctxs, address, count, there, False))
        return len(self.kept) - 1

    def asked(mut self, address: Int, count: Int, there: Bool, dtype: Int = MEMBER_F64) raises -> Int:
        """An answer of the call, which `finish` hands over: float64 words, or whole numbers as int64 words (MEMBER_I64)."""
        self.kept.append(CellWords[Self.DEVICE](self.ctxs, address, count, there, True, dtype))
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

    def place(self, k: Int) -> Int:
        """The address of array k's words on this column, for another run on the same queue; the call outlives that run."""
        return Int(self.kept[k].at())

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
            self.ctxs[0].enqueue_function[k_cell_call[Self.B, CELL, KIND]](
                pp, ap, bp, cp, d0p, d1p, Int64(units), grid_dim=max(1, min(_MAX_BLOCKS, (units + _TPB - 1) // _TPB)),
                block_dim=_TPB,
            )
        else:
            var total = units * max(work, 1)
            var tasks = max(host_predict_task_count_work(units, total), 1)
            var chunk = host_predict_chunk(units, tasks)

            def task(t: Int) {imm pp, imm ap, imm bp, imm cp, imm d0p, imm d1p, imm units, imm chunk}:
                for i in range(t * chunk, min((t + 1) * chunk, units)):  # parallel: this task's units
                    Self.B.cell[CELL, KIND](i, pp, ap, bp, cp, d0p, d1p)

            host_parallelize(task, tasks, total)

    def home(self, k: Int) raises -> List[Float64]:
        """The words of array k as numbers on the host; waits."""
        var found = List[Float64](length=self.kept[k].count, fill=0.0)
        comptime if Self.DEVICE:
            self.ctxs[0].enqueue_copy(dst_ptr=found.unsafe_ptr().unsafe_bitcast[UInt64](), src_buf=self.kept[k].held[0])
            self.ctxs[0].synchronize()
        else:
            var words = self.kept[k].at().unsafe_bitcast[Float64]()
            for i in range(len(found)):  # small-loop(the roots of one polynomial, the nodes of one rule)
                found[i] = words[unsafe_offset=i]
        return found^

    def homes(self, ks: List[Int]) raises -> List[List[Float64]]:
        """`home` of several arrays behind one wait."""
        var found = List[List[Float64]](capacity=len(ks))
        for k in ks:  # small-loop(the arrays of one answer)
            comptime if Self.DEVICE:
                found.append(List[Float64](length=self.kept[k].count, fill=0.0))
                self.ctxs[0].enqueue_copy(dst_ptr=found[len(found) - 1].unsafe_ptr().unsafe_bitcast[UInt64](),
                                          src_buf=self.kept[k].held[0])
            else:
                found.append(self.home(k))
        self.wait()  # (a list that moves into another place of `found` keeps its own words where they lie)
        return found^

    def wait(self) raises:
        """The steps so far ended, for a run on another queue that reads their words."""
        comptime if Self.DEVICE:
            self.ctxs[0].synchronize()

    def drop(mut self, count: Int) raises:
        """The arrays made after the first `count` are let go, once every step that reads them has ended (one wait on a GPU): between the
        parts of a call that runs in parts."""
        comptime if Self.DEVICE:
            self.ctxs[0].synchronize()
        while len(self.kept) > count:  # small-loop(the arrays of one part of a call)
            _ = self.kept.pop()

    def finish(mut self) raises:
        """The answers handed over and the call's work ended (one wait on a GPU, none on the host, where the answers were
        written in place); then the arrays and the numbers are let go."""
        comptime if Self.DEVICE:
            for k in range(len(self.kept)):  # driver-loop: over the call's answers
                if self.kept[k].answer != 0:
                    answer_land(self.ctxs[0], self.kept[k].held[0], self.kept[k].address, self.kept[k].count, self.kept[k].answer == 2,
                                self.kept[k].dtype)
            self.ctxs[0].synchronize()
        self.kept.clear()
        self.numbers.clear()
