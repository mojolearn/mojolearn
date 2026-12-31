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
State: none."""
from std.atomic import Atomic
from std.math import ceildiv
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_zero import enqueue_fill
from core.fit_history import history_at
from core.lbfgs_words import OPT_MAX_ITERS_REACHED, OPT_SUCCESS
from glm.impl.linear_model.qn import QN_SOLVER_SAGA, qn_solver_method, qn_solver_seed
from glm.impl.qn.glm_base import GLMWithData
from glm.impl.qn.qn_linesearch import owlqn_objective
from glm.impl.qn.qn_util import update_pseudo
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
    var dims = f.dims
    var n = f.n_rows
    var d = dims.D
    var total = dims.n_param
    var joint = dims.C > 1
    var saga = qn_solver_method(word) == QN_SOLVER_SAGA
    var bias = Int32(1) if dims.fit_intercept else Int32(0)
    var weighted = Int32(1) if f.weighted else Int32(0)
    var words = ctx.enqueue_create_buffer[DType.float32](sag_words(n, d, dims.C, dims.fit_intercept, SP))
    var state = ctx.enqueue_create_buffer[DType.int32](STEP_HEAD + n)
    var slots = ctx.enqueue_create_buffer[DType.float32](TEAM_SLOTS)
    var grad = ctx.enqueue_create_buffer[DType.float32](total)
    var pseudo = ctx.enqueue_create_buffer[DType.float32](total)
    var home = ctx.enqueue_create_host_buffer[DType.int32](STEP_HEAD)
    enqueue_fill(ctx, words, Float32(0))
    enqueue_fill(ctx, state, Int32(0))
    enqueue_fill(ctx, slots, Float32(0))
    var answer = words.create_sub_buffer[DType.float32](0, total)
    var before = words.create_sub_buffer[DType.float32](total, total)
    ctx.enqueue_copy(dst_buf=answer, src_buf=w0)
    ctx.enqueue_copy(dst_buf=before, src_buf=w0)
    # the operand: the rows, or the stored values with their offsets and columns (one unread word each for a dense X)
    var x = f.x
    var ptr = ctx.enqueue_create_buffer[DType.int32](1)
    var idx = ctx.enqueue_create_buffer[DType.int32](1)
    comptime if SP:
        x = f.sparse.value().val
        ptr = f.sparse.value().ptr
        idx = f.sparse.value().idx
    var top = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, top, Int32(0))
    ctx.enqueue_function[sag_bound_kernel[SP]](
        x.unsafe_ptr(), ptr.unsafe_ptr(), f.sw.unsafe_ptr(), top.unsafe_ptr(), Int32(n), Int32(d), bias, weighted,
        Int32(1) if joint else Int32(0), grid_dim=ceildiv(n, 256), block_dim=256,
    )
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=top)
    ctx.synchronize()
    var step = ridge_step_size(bitcast[DType.float32](home.unsafe_ptr().unsafe_load(0)), f.l2, n, saga)
    # a launch's steps: STEP_BUDGET passes of the block over the words of W (where the loop is cut changes no word)
    var budget = max(1, STEP_BUDGET // ceildiv(total, LINEAR_TPB))
    var first = 0
    var last_step = n * max_iter
    var ended = 0
    k = 0
    while first < last_step and ended == 0:  # driver-loop: over the launches of at most `budget` steps
        var last = min(first + budget, last_step)
        if history != 0:
            last = min(last, (first // n + 1) * n)
        if joint:
            ctx.enqueue_function[sag_kernel[SP, True]](
                x.unsafe_ptr(), ptr.unsafe_ptr(), idx.unsafe_ptr(), f.y.unsafe_ptr(), f.sw.unsafe_ptr(),
                words.unsafe_ptr(), state.unsafe_ptr(), slots.unsafe_ptr(), Int32(n), Int32(d), Int32(dims.C), bias,
                weighted, Int32(1) if saga else Int32(0), step, f.l2, l1, tol, Int32(max_iter),
                cd_seed_word(qn_solver_seed(word)), Int64(first), Int64(last), grid_dim=1, block_dim=LINEAR_TPB,
            )
        else:
            ctx.enqueue_function[sag_kernel[SP, False]](
                x.unsafe_ptr(), ptr.unsafe_ptr(), idx.unsafe_ptr(), f.y.unsafe_ptr(), f.sw.unsafe_ptr(),
                words.unsafe_ptr(), state.unsafe_ptr(), slots.unsafe_ptr(), Int32(n), Int32(d), Int32(1), bias,
                weighted, Int32(1) if saga else Int32(0), step, f.l2, l1, tol, Int32(max_iter),
                cd_seed_word(qn_solver_seed(word)), Int64(first), Int64(last), grid_dim=1, block_dim=LINEAR_TPB,
            )
        first = last
        var head = state.create_sub_buffer[DType.int32](0, STEP_HEAD)
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=head)
        ctx.synchronize()
        _ = head^
        ended = Int(home.unsafe_ptr().unsafe_load(STEP_DONE))
        k = Int(home.unsafe_ptr().unsafe_load(STEP_EPOCHS))
        if history != 0 and first % n == 0:
            ctx.enqueue_copy(dst_buf=w0, src_buf=answer)
            fx = _sag_value(ctx, f, w0, grad, l1, slots)
            var size = Float32(0.0)
            if l1 != Float32(0.0):
                update_pseudo(ctx, w0, grad, l1, dims.n_weights, pseudo, total)
                size = f.grad_norm(ctx, pseudo)
            else:
                size = f.grad_norm(ctx, grad)
            history_at(history)[].add(Float64(fx), Float64(size), Float64(step), 1.0)
    if history == 0:
        ctx.enqueue_copy(dst_buf=w0, src_buf=answer)
        fx = _sag_value(ctx, f, w0, grad, l1, slots)
    ctx.synchronize()  # past every launch and copy that reads the buffers named below
    _ = answer^
    _ = before^
    _ = words^
    _ = state^
    _ = slots^
    _ = grad^
    _ = pseudo^
    _ = home^
    _ = top^
    _ = x^
    _ = ptr^
    _ = idx^
    return OPT_SUCCESS if ended == SAG_CONVERGED else OPT_MAX_ITERS_REACHED


def _sag_value[SP: Bool, //](
    ctx: DeviceContext, mut f: GLMWithData[SP], mut w: DeviceBuffer[DType.float32],
    mut grad: DeviceBuffer[DType.float32], l1: Float32, mut scalar: DeviceBuffer[DType.float32],
) raises -> Float32:
    """The objective at `w`, the l1 part with it; `grad` the smooth part's gradient."""
    if l1 == Float32(0.0):
        return f.evaluate(ctx, w, grad)
    return owlqn_objective(ctx, f, w, grad, l1, f.dims.n_weights, scalar)
