# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MiniBatchNMF's solver on the GPU column (lane w736, 2026-12-23): x_decomp/nmf_batch.mojo's statements on resident
matrices (`DKit`), the same cells on the same words, with NMF's one multiplicative update (x_decomp/nmf_dev.mojo).

The passes run as the bounded device loop (core/bounded_loop_device.mojo): W, H and the accumulators A and B are
written through `DKit.put_gated` alone, the stopping rule is a one-thread kernel over the summed words
(`nmf_batch_cost_f32`, `nmf_batch_track_f32`: the host column's functions), and the host reads the register block once
per NMF_CD_LOOP_CHUNK steps. A mini-batch is a view of X's rows and of W's: nothing is copied per step. A solve of W
for a fixed H is a bounded loop of its own, so with fresh restarts, where each step waits for its solve, the host
reads the pass's registers once a step. GPU binding only."""
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.bounded_loop import LoopTimers
from core.bounded_loop_device import LoopRegisters, LoopStep, bounded_device_loop, loop_lap
from core.step_gate import STEP_DONE, STEP_ITER, STEP_STOP_ITER
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.device import xd_ctx
from x_decomp.kit import (
    OP_ADD, OP_ADDS, OP_AXPY, OP_DIV, OP_MUL, OP_SCALE, OP_SELECT, OP_SQ, OP_SQRT, mat_const, mat_from,
)
from x_decomp.kit_device import DKit, DMat
from x_decomp.nmf import NMF_F32_EPS, NMF_ZEROS, nmf_err_kind, nmf_gamma
from x_decomp.nmf_batch import nmf_batch_check, nmf_batch_cost_f32, nmf_batch_regs, nmf_batch_share
from x_decomp.nmf_batch_words import (
    NMF_BATCH_FIRST, NMF_BATCH_FIT, NMF_BATCH_SOLVE, NmfBatchArgs, NmfBatchTrack,
    nmf_batch_moved_f32, nmf_batch_track_f32,
)
from x_decomp.nmf_dev import (
    NMF_CD_LOOP_CHUNK, _gate, _sqdiff_total_dev, _view, nmf_divergence_words_dev, nmf_floor_small_dev,
    nmf_h_terms_dev, nmf_pow_dev, nmf_w_beta_dev, nmf_w_fro_dev, nmf_w_is_dev, nmf_w_kl_dev, nmf_w_kl_num_dev,
    nmf_w_update_dev,
)
from x_decomp.nmf_native_api import NMFRegularization, nmf_regularization
from x_decomp.select_ops import SEL_MIN


def nmf_solve_crit_kernel(words: I32Ptr, moved: F32Ptr, size: F32Ptr, tol: Float32, it: Int32):
    """One thread, while the solve of W runs: stop when W moved by at most tol of itself."""
    if Int(block_idx.x) != 0 or Int(thread_idx.x) != 0:
        return
    if words.unsafe_load(STEP_DONE) != Int32(0):
        return
    words.unsafe_store(STEP_ITER, it)
    if nmf_batch_moved_f32(moved.unsafe_load(0), size.unsafe_load(0), tol):
        words.unsafe_store(STEP_STOP_ITER, it)
        words.unsafe_store(STEP_DONE, Int32(1))


def nmf_batch_crit_kernel(
    words: I32Ptr, a: F32Ptr, b: F32Ptr, c: F32Ptr, penalty: F32Ptr, moved: F32Ptr, size: F32Ptr, state: F32Ptr,
    kind: Int32, mc: Float32, rows: Float32, share: Float32, tol: Float32, limit: Int32, it: Int32,
):
    """One thread, while the passes run, from the second step on: the mini-batch's mean cost and the stopping rule
    over the four words of `state` (NmfBatchTrack's)."""
    if Int(block_idx.x) != 0 or Int(thread_idx.x) != 0:
        return
    if words.unsafe_load(STEP_DONE) != Int32(0):
        return
    words.unsafe_store(STEP_ITER, it)
    var cost = nmf_batch_cost_f32(
        Int(kind), a.unsafe_load(0), b.unsafe_load(0), c.unsafe_load(0), penalty.unsafe_load(0), mc, rows
    )
    var t = NmfBatchTrack(
        state.unsafe_load(0), state.unsafe_load(1), state.unsafe_load(2), state.unsafe_load(3), Float32(0)
    )
    t = nmf_batch_track_f32(t, cost, moved.unsafe_load(0), size.unsafe_load(0), share, tol, limit)
    state.unsafe_store(0, t.mean_cost)
    state.unsafe_store(1, t.lowest)
    state.unsafe_store(2, t.stale)
    state.unsafe_store(3, t.seen)
    if t.stop != Float32(0):
        words.unsafe_store(STEP_STOP_ITER, it)
        words.unsafe_store(STEP_DONE, Int32(1))


struct _SolveStep(LoopStep, Movable):
    """`_solve_w` as a step of the bounded device loop. Made once per request and pointed at one set of rows after
    another (`begin`); W is its own matrix, H the caller's (a view, so a solve reads H as it is then)."""
    var k: DKit
    var M: DMat
    var H: DMat
    var W: DMat
    var fixed: DMat
    var gram: DMat
    var eps: DMat
    var beta: Float64
    var tol: Float64
    var l1w: Float64
    var l2w: Float64

    def __init__(out self, H: DMat, a: NmfBatchArgs) raises:
        var k = DKit()
        var eps = k.upload(mat_const(NMF_F32_EPS, 1, 1))
        # empty views until `begin`: no allocation
        self.M = DMat(rows_of=H, row0=0, rows=0)
        self.W = DMat(rows_of=H, row0=0, rows=0)
        self.fixed = DMat(rows_of=H, row0=0, rows=0)
        self.gram = DMat(rows_of=H, row0=0, rows=0)
        self.H = _view(H)
        self.eps = eps^
        self.k = k^
        self.beta = a.beta
        self.tol = a.tol
        self.l1w = 0.0
        self.l2w = 0.0

    def start(self, M: DMat) raises -> DMat:
        """`_solve_start` on the device: W's start word for M's rows."""
        var mean = self.k.ew1(OP_SCALE, self.k.total(M), 1.0 / (Float64(M.r * M.c) * Float64(self.H.r)))
        return self.k.ew1(OP_SQRT, mean, 0.0)

    def begin(mut self, M: DMat, start: DMat, regs: NMFRegularization) raises:
        """Point the solve at M's rows: W from its start word and the products that stay fixed."""
        self.M = _view(M)
        self.l1w = regs.l1w
        self.l2w = regs.l2w
        self.W = self.k.ew2(OP_ADD, self.k.zeros(M.r, self.H.r), start)
        if self.beta == 2.0:
            self.fixed = self.k.mm(M, self.H, False, True)
            self.gram = self.k.mm(self.H, self.H, False, True)
        elif self.beta == 1.0:
            self.fixed = self.k.vec_t(self.k.rowsum(self.H))

    def enqueue_step(
        mut self, ctx: DeviceContext, mut registers: LoopRegisters, it: Int, mut timers: LoopTimers,
    ) raises:
        var gate = _gate(registers)
        var Wn: DMat
        if self.beta == 2.0:
            Wn = nmf_w_fro_dev(self.k, self.W, self.fixed, self.gram, self.l1w, self.l2w)
        elif self.beta == 1.0:
            Wn = nmf_w_kl_dev(
                self.k, self.W, nmf_w_kl_num_dev(self.k, self.M, self.W, self.H), self.fixed, self.l1w, self.l2w,
                self.eps,
            )
        elif self.beta == 0.0:
            Wn = nmf_w_is_dev(self.k, self.M, self.W, self.H, self.l1w, self.l2w, self.eps)
        else:
            Wn = nmf_w_beta_dev(self.k, self.M, self.W, self.H, self.beta, self.l1w, self.l2w, self.eps)
        if self.tol > 0:
            var moved = _sqdiff_total_dev(self.k, Wn, self.W)
            var size = self.k.total(self.k.ew1(OP_SQ, Wn, 0.0))
            self.k.put_gated(gate, self.W, Wn)
            self.k.ctx.enqueue_function[nmf_solve_crit_kernel](
                gate, moved.p(), size.p(), Float32(self.tol), Int32(it), grid_dim=1, block_dim=1
            )
        else:
            self.k.put_gated(gate, self.W, Wn)
        loop_lap(ctx, timers, "solve_w")


def _solve_dev(
    mut step: _SolveStep, ctx: DeviceContext, mut registers: LoopRegisters, bound: Int, mut timers: LoopTimers
) raises:
    """Run a solve begun by `_SolveStep.begin`: at most `bound` updates; `step.W` the answer. tol 0 has no criterion:
    the whole bound is one chunk, one read."""
    var check = NMF_CD_LOOP_CHUNK if step.tol > 0 else max(bound, 1)
    _ = bounded_device_loop(ctx, step, registers, 1, bound, check, timers)


@fieldwise_init
struct _Fold(Movable):
    """H and its accumulators after one mini-batch."""
    var H: DMat
    var A: DMat
    var B: DMat


struct _BatchStep(LoopStep, Movable):
    """One mini-batch step of the passes: W's rows updated against H, then `advance`."""
    var k: DKit
    var X: DMat
    var W: DMat
    var H: DMat
    var A: DMat
    var B: DMat
    var a: NmfBatchArgs
    var regs: List[NMFRegularization]
    var kind: Int
    var eps: DMat
    var one: DMat
    var zero: DMat
    var state: DMat

    def __init__(out self, X: DMat, W: DMat, H: DMat, A: DMat, B: DMat, a: NmfBatchArgs) raises:
        var k = DKit()
        var eps = k.upload(mat_const(NMF_F32_EPS, 1, 1))
        var one = k.upload(mat_const(1.0, 1, 1))
        var zero = k.zeros(1, 1)
        var state = k.zeros(1, 4)
        self.X = _view(X)
        self.W = _view(W)
        self.H = _view(H)
        self.A = _view(A)
        self.B = _view(B)
        self.a = a.copy()
        self.regs = nmf_batch_regs(X.r, X.c, a)
        self.kind = nmf_err_kind(a.beta)
        self.eps = eps^
        self.one = one^
        self.zero = zero^
        self.state = state^
        self.k = k^

    def rows(self, b: Int) -> DMat:
        """Mini-batch b of X, a view."""
        var lo = b * self.a.batch
        return DMat(rows_of=self.X, row0=lo, rows=min(self.a.batch, self.X.r - lo))

    def fold(self, M: DMat, W: DMat, regs: NMFRegularization) raises -> _Fold:
        """`_fold_h`: H, A and B after the mini-batch M with its W, not yet written."""
        var t = nmf_h_terms_dev(self.k, M, W, self.H, self.a.beta, regs.l1h, regs.l2h, self.one)
        var den = self.k.ew3(OP_SELECT, t.den, t.den, self.eps, 0.0)  # no word below zero: `_fold_h`
        var gamma = nmf_gamma(self.a.beta)
        var num: DMat
        if gamma == 0.5:
            num = self.k.ew2(OP_MUL, t.num, self.k.ew1(OP_SQ, self.H, 0.0))
        elif gamma == 1.0:
            num = self.k.ew2(OP_MUL, t.num, self.H)
        else:
            num = self.k.ew2(OP_MUL, t.num, nmf_pow_dev(self.k, self.H, 1.0 / gamma))
        var An = self.k.ew2s(OP_AXPY, num, self.A, self.a.rho)
        var Bn = self.k.ew2s(OP_AXPY, den, self.B, self.a.rho)
        var Hn = self.k.ew2(OP_DIV, An, Bn)
        if gamma == 0.5:
            Hn = self.k.ew1(OP_SQRT, Hn, 0.0)
        elif gamma != 1.0:
            Hn = nmf_pow_dev(self.k, Hn, gamma)
        if self.a.beta <= 1.0:
            Hn = nmf_floor_small_dev(self.k, Hn, self.zero)
        return _Fold(Hn^, An^, Bn^)

    def penalty(self, W: DMat, regs: NMFRegularization) raises -> DMat:
        """`_penalty`; the zero word itself when no penalty is asked."""
        var p = _view(self.zero)
        if regs.l1w > 0:
            p = self.k.ew2s(OP_AXPY, p, self.k.total(W), regs.l1w)
        if regs.l1h > 0:
            p = self.k.ew2s(OP_AXPY, p, self.k.total(self.H), regs.l1h)
        if regs.l2w > 0:
            p = self.k.ew2s(OP_AXPY, p, self.k.total(self.k.ew1(OP_SQ, W, 0.0)), regs.l2w)
        if regs.l2h > 0:
            p = self.k.ew2s(OP_AXPY, p, self.k.total(self.k.ew1(OP_SQ, self.H, 0.0)), regs.l2h)
        return p^

    def advance(self, mut registers: LoopRegisters, it: Int, b: Int, M: DMat, W: DMat) raises:
        """The rest of step `it` once W's rows are known: the cost's words, H's fold, the stopping rule (from the
        second step on, as the host column)."""
        var gate = _gate(registers)
        var folded = self.fold(M, W, self.regs[b])
        if it > 1:
            var w = nmf_divergence_words_dev(self.k, M, W, self.H, self.a.beta)
            var pen = self.penalty(W, self.regs[b])
            var moved = _sqdiff_total_dev(self.k, folded.H, self.H)
            var size = self.k.total(self.k.ew1(OP_SQ, folded.H, 0.0))
            var pa = w[0].p()
            var pb = pa
            var pc = pa
            if len(w) > 1:
                pb = w[1].p()
            if len(w) > 2:
                pc = w[2].p()
            self._write(gate, folded)
            self.k.ctx.enqueue_function[nmf_batch_crit_kernel](
                gate, pa, pb, pc, pen.p(), moved.p(), size.p(), self.state.p(), Int32(self.kind),
                Float32(M.r * M.c), Float32(M.r), nmf_batch_share(M.r, self.X.r), Float32(self.a.tol),
                Int32(self.a.max_no_improvement), Int32(it), grid_dim=1, block_dim=1,
            )
            _ = w^
        else:
            self._write(gate, folded)

    def _write(self, gate: I32Ptr, folded: _Fold) raises:
        self.k.put_gated(gate, self.H, folded.H)
        self.k.put_gated(gate, self.A, folded.A)
        self.k.put_gated(gate, self.B, folded.B)

    def enqueue_step(
        mut self, ctx: DeviceContext, mut registers: LoopRegisters, it: Int, mut timers: LoopTimers,
    ) raises:
        var b = (it - 1) % len(self.regs)
        var M = self.rows(b)
        var Wb = DMat(rows_of=self.W, row0=b * self.a.batch, rows=M.r)
        var Wn = nmf_w_update_dev(
            self.k, M, Wb, self.H, self.a.beta, self.regs[b].l1w, self.regs[b].l2w, self.eps
        )
        if self.a.beta < 1.0:
            Wn = nmf_floor_small_dev(self.k, Wn, self.zero)
        self.k.put_gated(_gate(registers), Wb, Wn)
        self.advance(registers, it, b, M, Wn)
        loop_lap(ctx, timers, "mini_batch")


def _passes_dev(
    ctx: DeviceContext, mut step: _BatchStep, mut solve: _SolveStep, mut registers: LoopRegisters,
    mut inner: LoopRegisters, mut timers: LoopTimers,
) raises -> Int:
    """`_passes`: the steps made. `registers` gate the passes, `inner` each solve."""
    var last = step.a.max_iter * len(step.regs)
    if not step.a.fresh:
        var outcome = bounded_device_loop(ctx, step, registers, 1, last, NMF_CD_LOOP_CHUNK, timers)
        return outcome.stop_iteration if outcome.converged else last
    registers.reset(ctx)
    var count = len(step.regs)
    var starts = DMat(count, 1)  # each mini-batch's start word, made in the first pass and read by every later one
    for it in range(1, last + 1):  # driver-loop: over the mini-batch steps, bounded by max_iter passes
        var b = (it - 1) % count
        var M = step.rows(b)
        var start = DMat(rows_of=starts, row0=b, rows=1)
        if it <= count:
            step.k.put(start, solve.start(M))
        solve.begin(M, start, step.regs[b])
        _solve_dev(solve, ctx, inner, step.a.fresh_iter, timers)
        if step.a.beta < 1.0:
            step.advance(registers, it, b, M, nmf_floor_small_dev(step.k, solve.W, step.zero))
        else:
            step.advance(registers, it, b, M, solve.W)
        registers.read(ctx)
        if registers.word(STEP_DONE) != 0:
            return it
    return last


@always_inline
def _w_answer(k: DKit, W: DMat, pw: F32Ptr, w_id: Int) raises:
    """W where the caller asked for it (enqueued): the host words at `pw`, or its pool matrix `w_id`. Once a request."""
    if w_id >= 0:
        k.put(DMat(borrowed_pool=w_id, r=W.r, c=W.c), W)
    else:
        k.ctx.enqueue_copy(dst_ptr=pw, src_buf=k._sub(W))


def nmf_batch_dev_run(
    px: F32Ptr, x_id: Int, pw: F32Ptr, ph: F32Ptr, pa: F32Ptr, pb: F32Ptr, n: Int, d: Int, nc: Int, what: Int,
    a: NmfBatchArgs, w_id: Int,
) raises -> Int:
    """`nmf_batch_run` on the resident kit; X is the pool buffer `x_id` read in place (the caller's), or with -1 the
    host words at `px`; W's start and answer the caller's pool matrix `w_id` (lane w1042), or with -1 the words at
    `pw`."""
    nmf_batch_check(n, d, nc, a)
    var ctx = xd_ctx()
    var k = DKit()
    var X: DMat
    if x_id >= 0:
        X = DMat(borrowed_pool=x_id, r=n, c=d)
    else:
        X = k.upload(mat_from(px, n, d))
    var H = k.upload(mat_from(ph, nc, d))
    var solve = _SolveStep(H, a)
    var inner = LoopRegisters(ctx)
    var timers = LoopTimers("nmf.batch")
    var whole = nmf_regularization(n, d, a.alpha_w, a.alpha_h, a.l1_ratio)
    if what == NMF_BATCH_SOLVE:
        solve.begin(X, solve.start(X), whole)
        _solve_dev(solve, ctx, inner, a.solve_iter, timers)
        _w_answer(k, solve.W, pw, w_id)
        k.sync()
        solve.k.sync()  # the solve's held uploads, before it goes
        timers.report()
        _ = X^
        _ = H^
        return 0
    if what == NMF_BATCH_FIT and a.beta <= 0.0 and k.word(k.reduce(X, SEL_MIN)) == 0.0:
        raise Error(NMF_ZEROS)
    var A: DMat
    var B: DMat
    if what == NMF_BATCH_FIT or what == NMF_BATCH_FIRST:
        A = k.copy(H)
        B = k.ew1(OP_ADDS, k.zeros(nc, d), 1.0)
    else:
        A = k.upload(mat_from(pa, nc, d))
        B = k.upload(mat_from(pb, nc, d))
    var W: DMat
    if what == NMF_BATCH_FIT and not a.fresh and w_id >= 0:
        W = DMat(borrowed_pool=w_id, r=n, c=nc)  # updated where it is
    elif what == NMF_BATCH_FIT and not a.fresh:
        W = k.upload(mat_from(pw, n, nc))
    else:
        W = DMat(rows_of=H, row0=0, rows=0)  # each step solves its own W
    var step = _BatchStep(X, W, H, A, B, a)
    var registers = LoopRegisters(ctx)  # the passes' gate: held past the last wait below
    var steps = 1
    if what == NMF_BATCH_FIT:
        steps = _passes_dev(ctx, step, solve, registers, inner, timers)
        if a.fresh:
            solve.begin(X, solve.start(X), whole)
            _solve_dev(solve, ctx, inner, a.solve_iter, timers)
            _w_answer(k, solve.W, pw, w_id)
        elif w_id < 0:
            k.ctx.enqueue_copy(dst_ptr=pw, src_buf=k._sub(W))
    else:
        solve.begin(X, solve.start(X), whole)
        _solve_dev(solve, ctx, inner, a.fresh_iter, timers)
        registers.reset(ctx)  # an open gate: one step, no loop
        if a.beta < 1.0:
            step.advance(registers, 1, 0, X, nmf_floor_small_dev(step.k, solve.W, step.zero))
        else:
            step.advance(registers, 1, 0, X, solve.W)
    k.ctx.enqueue_copy(dst_ptr=ph, src_buf=k._sub(H))
    k.ctx.enqueue_copy(dst_ptr=pa, src_buf=k._sub(A))
    k.ctx.enqueue_copy(dst_ptr=pb, src_buf=k._sub(B))
    k.sync()
    step.k.sync()  # the held uploads of the two step kits, before they go
    solve.k.sync()
    timers.report()
    _ = registers^
    _ = X^
    _ = W^
    _ = H^
    _ = A^
    _ = B^
    return steps
