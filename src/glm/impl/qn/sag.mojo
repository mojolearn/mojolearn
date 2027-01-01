# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""STOCHASTIC AVERAGE GRADIENT ON THE DEVICE: LogisticRegression's solver='sag' and 'saga' (the mathematics and the one
body: sag_steps.mojo; the host column: glm/host/qn_oracle.mojo `host_min_sag`). The steps are one thread block's: they
are serial, and a fit has one problem.

BUILT ON THE QUASI-NEWTON OBJECTIVE (glm_base.mojo `GLMWithData`): its X, dense or sparse, its labels and weights where
they lie, and its evaluation for the objective a fit reports. Nothing but the fit's state words comes home between the
launches. A plan of several devices fits on the first.

COST: a launch and a wait a `STEP_BUDGET` steps of one pass of the block over the coefficients, fewer steps where there are
more of them (a launch then ends in time for a display's watchdog); with a history, a launch and an evaluation an epoch.
State: none.

(lane w1443) `SagFit` is a fit's buffers and its launches, each enqueued with NO wait and its host statements apart:
`min_sag` is them with a wait after each; the fits of several members (qn_members_sag.mojo) take one wait for them all."""
from std.atomic import Atomic
from std.math import ceildiv
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from core.device_zero import enqueue_fill
from core.fit_history import history_at
from core.lbfgs_words import OPT_MAX_ITERS_REACHED, OPT_SUCCESS
from glm.impl.linear_model.qn import QN_SOLVER_SAGA, qn_solver_method, qn_solver_seed
from glm.impl.qn.glm_base import GLMWithData
from glm.impl.qn.qn_linesearch import owlqn_queued, owlqn_value
from glm.impl.qn.sag_steps import IP, SAG_CONVERGED, sag_row_bound, sag_team, sag_words
from glm.impl.ridge_steps import STEP_BUDGET, STEP_DONE, STEP_EPOCHS, STEP_HEAD, ridge_step_size, row_square
from solver.impl.cd_selection import cd_seed_word
from x_decomp.ops import FP
from x_linear.team import LINEAR_TPB, TEAM_SLOTS, device_team


def sag_bound_kernel[SP: Bool](x: FP, ptr: IP, sw: FP, top: IP, n: Int32, d: Int32, intercept: Int32, weighted: Int32,
                               joint: Int32):
    """`top[0]` the word of the largest `sag_row_bound`: a row a thread, one integer maximum (the word order of numbers
    that are not negative is their order)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    var at = i * Int(d)
    var count = Int(d)
    comptime if SP:
        at = Int(ptr.unsafe_load(i))
        count = Int(ptr.unsafe_load(i + 1)) - at
    var weight = sw.unsafe_load(i) if weighted != 0 else Float32(1.0)
    _ = Atomic.max(top, bitcast[DType.int32](sag_row_bound(row_square(x, at, count), intercept != 0, weight, joint != 0)))


def sag_kernel[SP: Bool, JOINT: Bool](
    x: FP, ptr: IP, idx: IP, y: FP, sw: FP, words: FP, state: IP, slots: FP, n: Int32, d: Int32, classes: Int32,
    intercept: Int32, weighted: Int32, saga: Int32, step: Float32, lam: Float32, l1: Float32, tol: Float32,
    max_iter: Int32, seed: Int32, first: Int64, last: Int64,
):
    """One block: steps first .. last - 1."""
    var team = device_team(slots, 0, 0, 0)
    sag_team[SP, JOINT](
        team, x, ptr, idx, y, sw, words, state, Int(n), Int(d), Int(classes), intercept != 0, weighted != 0, saga != 0,
        step, lam, l1, tol, Int(max_iter), Int(seed), Int(first), Int(last),
    )


struct SagFit[SP: Bool](Movable):
    """A fit's buffers and where its steps stand (module note). Every launch reads them: the owner names this struct after
    the wait that ends them."""
    var words: DeviceBuffer[DType.float32]
    var state: DeviceBuffer[DType.int32]
    var slots: DeviceBuffer[DType.float32]
    var grad: DeviceBuffer[DType.float32]
    var pseudo: DeviceBuffer[DType.float32]
    var home: HostBuffer[DType.int32]
    var answer: DeviceBuffer[DType.float32]  # the coefficients, the first of `words`
    var before: DeviceBuffer[DType.float32]
    var head: DeviceBuffer[DType.int32]  # the state's first words, viewed once
    var top: DeviceBuffer[DType.int32]
    #: the operand: the rows, or the stored values with their offsets and columns (one unread word each for a dense X)
    var x: DeviceBuffer[DType.float32]
    var ptr: DeviceBuffer[DType.int32]
    var idx: DeviceBuffer[DType.int32]
    var word: Int  # QNParams.solver
    var tol: Float32
    var l1: Float32
    var step: Float32
    var max_iter: Int
    var budget: Int  # a launch's steps
    var first: Int  # the steps run
    var last_step: Int
    var ended: Int
    var epochs: Int

    def __init__(out self, ctx: DeviceContext, mut f: GLMWithData[Self.SP], word: Int, tol: Float32, max_iter: Int,
                 l1: Float32, mut w0: DeviceBuffer[DType.float32]) raises:
        """The buffers, the start (`w0`) and the largest row bound on its way home: enqueued, NO wait. Then `bounded`."""
        var dims = f.dims
        var n = f.n_rows
        var total = dims.n_param
        self.word = word
        self.tol = tol
        self.l1 = l1
        self.step = Float32(0)
        self.max_iter = max_iter
        # a launch's steps: STEP_BUDGET passes of the block over the words of W (where the loop is cut changes no word)
        self.budget = max(1, STEP_BUDGET // ceildiv(total, LINEAR_TPB))
        self.first = 0
        self.last_step = n * max_iter
        self.ended = 0
        self.epochs = 0
        self.words = ctx.enqueue_create_buffer[DType.float32](sag_words(n, dims.D, dims.C, dims.fit_intercept, Self.SP))
        self.state = ctx.enqueue_create_buffer[DType.int32](STEP_HEAD + n)
        self.slots = ctx.enqueue_create_buffer[DType.float32](TEAM_SLOTS)
        self.grad = ctx.enqueue_create_buffer[DType.float32](total)
        self.pseudo = ctx.enqueue_create_buffer[DType.float32](total)
        self.home = ctx.enqueue_create_host_buffer[DType.int32](STEP_HEAD)
        enqueue_fill(ctx, self.words, Float32(0))
        enqueue_fill(ctx, self.state, Int32(0))
        enqueue_fill(ctx, self.slots, Float32(0))
        self.answer = self.words.create_sub_buffer[DType.float32](0, total)
        self.before = self.words.create_sub_buffer[DType.float32](total, total)
        self.head = self.state.create_sub_buffer[DType.int32](0, STEP_HEAD)
        ctx.enqueue_copy(dst_buf=self.answer, src_buf=w0)
        ctx.enqueue_copy(dst_buf=self.before, src_buf=w0)
        self.x = f.x
        self.ptr = ctx.enqueue_create_buffer[DType.int32](1)
        self.idx = ctx.enqueue_create_buffer[DType.int32](1)
        comptime if Self.SP:
            self.x = f.sparse.value().val
            self.ptr = f.sparse.value().ptr
            self.idx = f.sparse.value().idx
        self.top = ctx.enqueue_create_buffer[DType.int32](1)
        enqueue_fill(ctx, self.top, Int32(0))
        ctx.enqueue_function[sag_bound_kernel[Self.SP]](
            self.x.unsafe_ptr(), self.ptr.unsafe_ptr(), f.sw.unsafe_ptr(), self.top.unsafe_ptr(), Int32(n),
            Int32(dims.D), Int32(1) if dims.fit_intercept else Int32(0), Int32(1) if f.weighted else Int32(0),
            Int32(1) if dims.C > 1 else Int32(0), grid_dim=ceildiv(n, 256), block_dim=256,
        )
        ctx.enqueue_copy(dst_ptr=self.home.unsafe_ptr(), src_buf=self.top)

    def bounded(mut self, f: GLMWithData[Self.SP]):
        """After the wait that ends the constructor's launches: the step."""
        self.step = ridge_step_size(bitcast[DType.float32](self.home.unsafe_ptr().unsafe_load(0)), f.l2, f.n_rows,
                                    self.saga())

    @always_inline
    def saga(self) -> Bool:
        return qn_solver_method(self.word) == QN_SOLVER_SAGA

    @always_inline
    def more(self) -> Bool:
        """Steps are owed."""
        return self.first < self.last_step and self.ended == 0

    def steps(mut self, ctx: DeviceContext, mut f: GLMWithData[Self.SP], last: Int) raises:
        """The steps up to `last` and the state's first words on their way home: enqueued, NO wait. Then `stepped`."""
        var dims = f.dims
        var bias = Int32(1) if dims.fit_intercept else Int32(0)
        var weighted = Int32(1) if f.weighted else Int32(0)
        var saga = Int32(1) if self.saga() else Int32(0)
        if dims.C > 1:
            ctx.enqueue_function[sag_kernel[Self.SP, True]](
                self.x.unsafe_ptr(), self.ptr.unsafe_ptr(), self.idx.unsafe_ptr(), f.y.unsafe_ptr(), f.sw.unsafe_ptr(),
                self.words.unsafe_ptr(), self.state.unsafe_ptr(), self.slots.unsafe_ptr(), Int32(f.n_rows), Int32(dims.D),
                Int32(dims.C), bias, weighted, saga, self.step, f.l2, self.l1, self.tol, Int32(self.max_iter),
                cd_seed_word(qn_solver_seed(self.word)), Int64(self.first), Int64(last), grid_dim=1, block_dim=LINEAR_TPB,
            )
        else:
            ctx.enqueue_function[sag_kernel[Self.SP, False]](
                self.x.unsafe_ptr(), self.ptr.unsafe_ptr(), self.idx.unsafe_ptr(), f.y.unsafe_ptr(), f.sw.unsafe_ptr(),
                self.words.unsafe_ptr(), self.state.unsafe_ptr(), self.slots.unsafe_ptr(), Int32(f.n_rows), Int32(dims.D),
                Int32(1), bias, weighted, saga, self.step, f.l2, self.l1, self.tol, Int32(self.max_iter),
                cd_seed_word(qn_solver_seed(self.word)), Int64(self.first), Int64(last), grid_dim=1, block_dim=LINEAR_TPB,
            )
        self.first = last
        ctx.enqueue_copy(dst_ptr=self.home.unsafe_ptr(), src_buf=self.head)

    @always_inline
    def stepped(mut self):
        """After the wait that ends `steps`' launch: two host words."""
        self.ended = Int(self.home.unsafe_ptr().unsafe_load(STEP_DONE))
        self.epochs = Int(self.home.unsafe_ptr().unsafe_load(STEP_EPOCHS))

    def value_queued(mut self, ctx: DeviceContext, mut f: GLMWithData[Self.SP], mut w0: DeviceBuffer[DType.float32]) raises:
        """The answer so far into `w0` and the objective there, the l1 part with it, on its way home: enqueued, NO wait.
        `grad` is the smooth part's gradient, `pseudo` (an l1 fit's) the whole's. Then `value`."""
        ctx.enqueue_copy(dst_buf=w0, src_buf=self.answer)
        if self.l1 == Float32(0.0):
            f.enqueue_objective(ctx, w0, self.grad, 0, True)
        else:
            owlqn_queued(ctx, f, w0, self.grad, self.l1, f.dims.n_weights, self.pseudo)
        f.objective_queued(ctx)

    def value(mut self, mut f: GLMWithData[Self.SP]) -> Float32:
        """After the wait that ends `value_queued`'s launches: the objective."""
        if self.l1 == Float32(0.0):
            return f.objective_collected(Int(self.grad.unsafe_ptr()), 0)
        var tmp = f.objective_collected(Int(self.pseudo.unsafe_ptr()), f.dims.n_weights)
        return owlqn_value(f, tmp, self.l1)

    @always_inline
    def code(self) -> Int:
        """The solvers' return code of the steps run."""
        return OPT_SUCCESS if self.ended == SAG_CONVERGED else OPT_MAX_ITERS_REACHED


def min_sag[SP: Bool, //](
    ctx: DeviceContext,
    mut f: GLMWithData[SP],
    word: Int,
    tol: Float32,
    max_iter: Int,
    l1: Float32,
    mut w0: DeviceBuffer[DType.float32],
    mut fx: Float32,
    mut k: Int,
    history: Int,
) raises -> Int:
    """`w0` holds the start and the answer, `fx` the objective there, `k` the epochs run; returns the solvers' return
    code. `word`: QNParams.solver. `history`: the state's core FitHistory (store_history), 0 for none: a row an epoch."""
    var n = f.n_rows
    var fit = SagFit[SP](ctx, f, word, tol, max_iter, l1, w0)
    ctx.synchronize()
    fit.bounded(f)
    while fit.more():  # driver-loop: over the launches of at most `budget` steps
        var last = min(fit.first + fit.budget, fit.last_step)
        if history != 0:
            last = min(last, (fit.first // n + 1) * n)
        fit.steps(ctx, f, last)
        ctx.synchronize()
        fit.stepped()
        if history != 0 and last % n == 0:
            fit.value_queued(ctx, f, w0)
            ctx.synchronize()
            fx = fit.value(f)
            # (home with fx)
            var size = f.grad_norm(ctx, fit.pseudo) if l1 != Float32(0.0) else f.grad_norm(ctx, fit.grad)
            history_at(history)[].add(Float64(fx), Float64(size), Float64(fit.step), 1.0)
    k = fit.epochs
    if history == 0:
        fit.value_queued(ctx, f, w0)
        ctx.synchronize()
        fx = fit.value(f)
    ctx.synchronize()  # past every launch and copy that reads the fit's buffers
    return fit.code()
