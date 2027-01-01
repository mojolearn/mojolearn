# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ITERATION OF A MULTIGRID SOLVE (lane w1204, 2026-12-31): x += B (b - A x), B one cycle of the hierarchy, by the runner
every solver applies an operator with (operators/device.mojo, operators/host_run.mojo), the steps beside it
multigrid/solve_cells.mojo's. The vectors stand in one run's buffers (core/step_run.mojo), the cycle reads the residual and
writes the correction where they stand; ONE WORD is read a cycle, the residual's squared length, for the stopping test.

LIFETIMES. The runner and the run own what their launches read and are named after the last wait. No state."""
from std.math import isfinite
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import dsqrt64, dv, dw
from core.device_lent import answer_land, answer_words, lent_words
from core.device_write import DEVICE_ARRAY_BIT
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.sparse_admit import SparseCsr32, sparse_csr_descriptor
from core.step_run import StepInts, StepRun
from core.structured_context import STRUCTURED_CTX_SLOT
from core.fn_entry_kit import fn_lent
from multigrid.setup import MgCsr, mg_described
from multigrid.setup_cells import MG_FOLD
from multigrid.solve_cells import (
    SV_ADD, SV_FOLD, SV_RESIDUAL, SV_ROUND, SV_SQUARES, SV_START, SolveAt, SolveBody,
)
from operators.device import OperatorDevice
from operators.held import csr_turned
from operators.host_run import OperatorHost
from operators.steps import OperatorPlan
from operators.words import ON_ROWS, OpWords, OperatorView, held_address, node_entries, op_int
from usermodel.arith import UF32P, ufp

comptime _MOST = 2147483647


struct MgVector(ImplicitlyCopyable, Movable):
    """n float32 words of the caller's: on the device (`there`) or on the host; address 0: none."""
    var address: Int
    var there: Bool

    def __init__(out self, address: Int, there: Bool):
        self.address = address
        self.there = there

    def dtype(self) -> Int:
        """Its dtype word in a request."""
        return MEMBER_F32 | (DEVICE_ARRAY_BIT if self.there else 0)


struct MgSystem(Movable):
    """The square matrix A of a solve: on the host, or (lane w1332) its CSR arrays at three device addresses: the finest level's of a
    hierarchy that a session holds there (operators/held.mojo), whose owner keeps them past the call, or of its transpose, made here."""
    var rows: Int
    var entries: Int
    var host: MgCsr
    var there: List[Int]  # the offsets', the columns' and the values' addresses; empty: on the host
    var _whole: List[DeviceBuffer[DType.int32]]  # the transpose's own
    var _numbers: List[DeviceBuffer[DType.float32]]

    def __init__(out self, var host: MgCsr):
        self.rows = host.rows
        self.entries = host.entries()
        self.host = host^
        self.there = List[Int]()
        self._whole = List[DeviceBuffer[DType.int32]]()
        self._numbers = List[DeviceBuffer[DType.float32]]()

    def __init__(out self, p: OpWords, at: Int, turned: Bool) raises:
        """The matrix of the HELD_SPARSE node at word `at` of a checked operator, or its transpose."""
        self = Self(MgCsr(0, 0))
        self.rows = op_int(p, at + ON_ROWS)
        self.entries = node_entries(p, at)
        var first = held_address(p, at)
        var across = first + 4 * (self.rows + 1)
        self.there = [first, across, across + 4 * self.entries]
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if turned:
                var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
                var offsets = ctx.enqueue_create_buffer[DType.int32](1)  # (`csr_turned` makes the three)
                var columns = ctx.enqueue_create_buffer[DType.int32](1)
                var values = ctx.enqueue_create_buffer[DType.float32](1)
                csr_turned(ctx, self.rows, self.rows, self.entries, self.there[0], self.there[1], self.there[2], offsets, columns,
                           values)
                self.there = [Int(offsets.unsafe_ptr()), Int(columns.unsafe_ptr()), Int(values.unsafe_ptr())]
                self._whole.append(offsets^)
                self._whole.append(columns^)
                self._numbers.append(values^)

    def described(self) -> List[Int64]:
        """Its sparse descriptor as sparse.linalg's solvers read one; the arrays of one on the device say so by their dtype words
        (spectral/sparse_lent.mojo `lent_csr`)."""
        if len(self.there) == 0:
            return mg_described(self.host)
        var held = SparseCsr32()
        held.rows = self.rows
        held.cols = self.rows
        held.nnz = self.entries
        held.block = self.there.copy()
        var desc = List[Int64]()
        sparse_csr_descriptor(held, desc)
        for k in range(5, 10, 2):  # small-loop(the dtype words of the three arrays)
            desc[k] = desc[k] | Int64(DEVICE_ARRAY_BIT)
        return desc^

    def keep(self):
        """Named after the solve that reads it through its addresses."""
        pass


struct _Run[DEVICE: Bool](Movable):
    var run: StepRun[SolveBody, Self.DEVICE]
    var at: SolveAt
    var n: Int
    var e: Int
    var h: Int  # b is read as 2^-h b

    def __init__(out self, a: MgSystem, b: MgVector, x0: MgVector, who: String) raises:
        """A, b and the start on the column. Waits."""
        self.n = a.rows
        self.e = a.entries
        self.h = 0
        var at = SolveAt(self.n, self.e)
        if at.ints > _MOST:
            raise Error("ValueError: mojolearn.sparse.linalg." + who + ": A's entries pass the words a 32-bit index reaches")
        self.at = at
        var whole = len(a.there) > 0  # (A is on the device: nothing goes up with the run, and the vectors after it)
        var ints = List[Int32](capacity=0 if whole else at.ints)
        if not whole:
            ints.extend(Span(a.host.ptr))
            ints.extend(Span(a.host.idx))
            ints.extend(Span(a.host.val))
            if b.there:
                ints.resize(at.rest, Int32(0))
            else:
                ints.extend(fn_lent[DType.int32](b.address, self.n))
            if x0.address != 0 and not x0.there:
                ints.resize(at.step, Int32(0))
                ints.extend(fn_lent[DType.int32](x0.address, self.n))
        var ctx = List[DeviceContext]()
        comptime if Self.DEVICE:
            ctx.append(process_ctx[STRUCTURED_CTX_SLOT]())
        self.run = StepRun[SolveBody, Self.DEVICE](ctx^, ints^, at.ints, List[UInt64](), at.words)
        comptime if Self.DEVICE:
            if whole or b.there or x0.there:
                var queue = process_ctx[STRUCTURED_CTX_SLOT]()
                if whole:
                    self._take(queue, a.there[0], at.ptr, self.n + 1, True)
                    self._take(queue, a.there[1], at.idx, self.e, True)
                    self._take(queue, a.there[2], at.val, self.e, True)
                if whole or b.there:
                    self._take(queue, b.address, at.b, self.n, b.there)
                if x0.there or (whole and x0.address != 0):
                    self._take(queue, x0.address, at.step, self.n, x0.there)

    def _take(mut self, ctx: DeviceContext, address: Int, at: Int, count: Int, there: Bool) raises:
        """The caller's words at `address`, of the device (`there`) or the host, to the run's from `at` on, their bits as they are.
        Waits."""
        if count < 1:
            return
        var theirs = lent_words[DType.int32](ctx, address, count, there)
        var own = self.run.on_i[0].create_sub_buffer[DType.int32](at, count)
        ctx.enqueue_copy(dst_buf=own, src_buf=theirs)
        ctx.synchronize()
        _ = own^  # views, read by the copy the wait ended
        _ = theirs^

    def rows[STEP: Int](mut self, work: Int, a3: Int = 0) raises:
        self.run.run[STEP](self.n, work, StepInts(self.n, self.e, 0, a3, 0, self.h))

    def residual(mut self) raises:
        self.rows[SV_RESIDUAL](2 * self.e + self.n)

    def squared(mut self, src: Int) raises -> Float64:
        """The squared length of the n float32 words from `src` on. Reads one word."""
        var many = (self.n + MG_FOLD - 1) // MG_FOLD
        var from_ = self.at.sums
        self.run.run[SV_SQUARES](many, 2 * self.n, StepInts(self.n, self.e, src, from_, 0, self.h))
        while many > 1:  # driver-loop: over the levels of the fold
            var runs = (many + MG_FOLD - 1) // MG_FOLD
            self.run.run[SV_FOLD](runs, many, StepInts(self.n, self.e, from_, from_ + many, many, self.h))
            from_ += many
            many = runs
        return dv(self.run.words(from_, 1)[0])

    def place(mut self, at: Int) -> UF32P:
        """The run's words from `at` on as the cycle's float32 vector."""
        comptime if Self.DEVICE:
            return ufp(Int(self.run.on_i[0].unsafe_ptr())).unsafe_offset(at)
        else:
            return ufp(Int(self.run.i.unsafe_ptr())).unsafe_offset(at)


def multigrid_iterate[DEVICE: Bool](cycle: OperatorView, a: MgSystem, b: MgVector, x0: MgVector, tol: Float64, maxiter: Int,
                                    answer: MgVector, mut lengths: List[Float64], who: String) raises -> Int:
    """The solution of A x = b to `answer`: 0, or, where maxiter cycles did not bring the residual to tol |b| (tol, where b is
    0), how many were made. `lengths`: the residual's length before the first cycle and after each. (`answer.there`: device words, published.)"""
    var s = _Run[DEVICE](a, b, x0, who)
    var n = s.n
    var b_squared = s.squared(s.at.b)
    if not isfinite(b_squared):
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": b must not contain infs or NaNs")
    if b_squared > 0.0:
        s.h = _half_exponent(b_squared)  # (a float32's square is a normal float64)
    var scale = _two_to(s.h)
    # (of a b of zeros, which a start that is not 0 never reaches exactly, tol itself: PyAMG's rule)
    var target = tol * tol * (b_squared if b_squared > 0.0 else 1.0) / (scale * scale)
    s.rows[SV_START](n, 1 if x0.address != 0 else 0)
    s.residual()
    var now = s.squared(s.at.rest)
    lengths.append(dsqrt64(now) * scale)
    if not isfinite(now):
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": x0 must not contain infs or NaNs")
    var info = 0
    var first = now
    if now > target:
        var plan = OperatorPlan(cycle, False, 1, who)
        comptime if DEVICE:
            var turn = OperatorDevice(process_ctx[STRUCTURED_CTX_SLOT](), plan^)
            for k in range(maxiter):  # driver-loop: over the cycles
                turn.apply(1, s.place(s.at.rest), s.place(s.at.step))
                now = _stepped(s, scale, lengths)
                info = k + 1
                if now <= target or _lost(now, first):
                    break
            _ = turn^  # read by launches the last read's wait ended
        else:
            var turn = OperatorHost(plan^)
            for k in range(maxiter):  # driver-loop: over the cycles
                turn.apply(1, s.place(s.at.rest), s.place(s.at.step))
                now = _stepped(s, scale, lengths)
                info = k + 1
                if now <= target or _lost(now, first):
                    break
            _ = turn^
        if now <= target:
            info = 0
        elif info == 0:
            info = 1  # (no cycle was allowed)
    s.rows[SV_ROUND](n)
    comptime if DEVICE:
        if answer.there:
            var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
            var words = answer_words[DType.int32](ctx, answer.address, n, True)
            var own = s.run.on_i[0].create_sub_buffer[DType.int32](s.at.step, n)
            ctx.enqueue_copy(dst_buf=words, src_buf=own)
            answer_land(ctx, words, answer.address, n, True, MEMBER_F32)
            ctx.synchronize()
            _ = own^  # views, read by the copy the wait ended
            _ = words^
            return info
    var made = s.run.ints(s.at.step, n)
    fn_lent[DType.int32](answer.address, n).copy_from(Span(made))
    return info


def _stepped[DEVICE: Bool](mut s: _Run[DEVICE], scale: Float64, mut lengths: List[Float64]) raises -> Float64:
    """The correction added, and the new residual's squared length."""
    s.rows[SV_ADD](s.n)
    s.residual()
    var now = s.squared(s.at.rest)
    lengths.append(dsqrt64(now) * scale)
    return now


def _lost(now: Float64, first: Float64) -> Bool:
    """The iteration diverges: the residual is not finite, or 1e6 times what it began with."""
    return not (now <= 1e12 * first)


def _half_exponent(x: Float64) -> Int:
    """floor(log2(x) / 2) of a normal x > 0."""
    var exponent = Int((dw(x) >> 52) & UInt64(0x7FF)) - 1023
    return exponent >> 1


def _two_to(h: Int) -> Float64:
    return dv(UInt64(1023 + h) << 52)
