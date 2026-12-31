# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ITERATION OF A MULTIGRID SOLVE (lane w1204, 2026-12-31): x += B (b - A x), B one cycle of the hierarchy, by the runner
every solver applies an operator with (operators/device.mojo, operators/host_run.mojo), the steps beside it
multigrid/solve_cells.mojo's. The vectors stand in one run's buffers (core/step_run.mojo), the cycle reads the residual and
writes the correction where they stand; ONE WORD is read a cycle, the residual's squared length, for the stopping test.

LIFETIMES. The runner and the run own what their launches read and are named after the last wait. No state."""
from std.math import isfinite
from max.gpu.host import DeviceContext
from core.d64_words import dsqrt64, dv, dw
from core.device_lent import answer_land, answer_words, lent_words
from core.device_write import DEVICE_ARRAY_BIT
from core.member_dtypes import MEMBER_F32
from core.neural_context import process_ctx
from core.step_run import StepInts, StepRun
from core.structured_context import STRUCTURED_CTX_SLOT
from core.fn_entry_kit import fn_lent
from multigrid.setup import MgCsr
from multigrid.setup_cells import MG_FOLD
from multigrid.solve_cells import (
    SV_ADD, SV_FOLD, SV_RESIDUAL, SV_ROUND, SV_SQUARES, SV_START, SolveAt, SolveBody,
)
from operators.device import OperatorDevice
from operators.host_run import OperatorHost
from operators.steps import OperatorPlan
from operators.words import OperatorView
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


struct _Run[DEVICE: Bool](Movable):
    var run: StepRun[SolveBody, Self.DEVICE]
    var at: SolveAt
    var n: Int
    var e: Int
    var h: Int  # b is read as 2^-h b

    def __init__(out self, a: MgCsr, b: MgVector, x0: MgVector, who: String) raises:
        """A, b and the start on the column. Waits."""
        self.n = a.rows
        self.e = a.entries()
        self.h = 0
        var at = SolveAt(self.n, self.e)
        if at.ints > _MOST:
            raise Error("ValueError: mojolearn.sparse.linalg." + who + ": A's entries pass the words a 32-bit index reaches")
        self.at = at
        var ints = List[Int32](capacity=at.ints)
        ints.extend(Span(a.ptr))
        ints.extend(Span(a.idx))
        ints.extend(Span(a.val))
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
            if b.there or x0.there:
                var queue = process_ctx[STRUCTURED_CTX_SLOT]()
                if b.there:
                    self._take(queue, b.address, at.b)
                if x0.there:
                    self._take(queue, x0.address, at.step)

    def _take(mut self, ctx: DeviceContext, address: Int, at: Int) raises:
        """The caller's n device words at `address` to the run's from `at` on, their bits as they are. Waits."""
        var theirs = lent_words[DType.int32](ctx, address, self.n, True)
        var own = self.run.on_i[0].create_sub_buffer[DType.int32](at, self.n)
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


def multigrid_iterate[DEVICE: Bool](cycle: OperatorView, a: MgCsr, b: MgVector, x0: MgVector, tol: Float64, maxiter: Int,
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
