# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`ls_success` and `ls_backtrack`: the backtracking line search.

Reference: `cuml/cpp/src/glm/qn/qn_linesearch.cuh` (cuML `00094f7`). WHOLE
FILE since 2026-09-01: `LSProjectedStep` and `ls_backtrack_projected`,
OWL-QN's projected line search, are at the bottom (DEVIATION 552). Do not
improve.

THE ONE CONTRACTION CANDIDATE ON THE HOST. `ls_success`'s Armijo test
(`qn_linesearch.cuh:62`) is

    if (fx > fx_init + step * dg_test)

a multiply-add in HOST code, where a C++ host compiler may or may not
contract it (`-ffp-contract` is the host compiler's default, not nvcc's)
and Mojo's host codegen has been seen contracting across expressions
(`checks/numerics.mojo`). It decides whether a step is accepted. Under
IDENTICAL it is `identical_mul_add(step, dg_test, fx_init)` -- `fma`, one
rounding, the same on every host; under FAST the naive spelling. The other
scalars here (`ftol * dg_init`, `step *= width`, `wolfe * dg_init`) are
single operations.

`ls_backtrack`'s default path is ARMIJO (`LBFGSParam::linesearch`), so the
Wolfe `dot(grad, drt)` is implemented and not reached from the Python surface.
"""

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from glm.impl.qn.glm_base import GLMWithData, QN_FAST_LS_BATCH, QNF_LS_K
from core.lbfgs_words import (
    LBFGS_LS_BT_ARMIJO,
    LBFGS_LS_BT_WOLFE,
    LBFGSParam,
    LS_INVALID_DIR,
    LS_INVALID_STEP,
    LS_INVALID_STEP_MAX,
    LS_INVALID_STEP_MIN,
    LS_MAX_ITERS_REACHED,
    LS_SUCCESS,
)
from glm.impl.qn.owlqn_words import project_orth
from glm.impl.qn.qn_util import update_pseudo
from glm.impl.qn.simple_mat.dense import VEC_ELEM_TPB, axpy
from core.column_stats import STATS_TPB
from checks.numerics import ftz, identical_mul_add,GLOBAL_NUMERIC_MODE,NUMERIC_IDENTICAL


# `_dg_init_enqueue`, `_undo_candidate` and `ls_success` are in the leaf glm/impl/qn/qn_linesearch_parts.mojo
# (moved unchanged), which the fast-only glm/impl/qn/qn_linesearch_fast.mojo reads too.
from glm.impl.qn.qn_linesearch_parts import _dg_init_enqueue, _undo_candidate, ls_success


def ls_backtrack[SP: Bool, //](
    ctx: DeviceContext,
    param: LBFGSParam,
    mut f: GLMWithData[SP],
    mut fx: Float32,
    mut x: DeviceBuffer[DType.float32],
    mut grad: DeviceBuffer[DType.float32],
    mut step: Float32,
    mut drt: DeviceBuffer[DType.float32],
    mut xp: DeviceBuffer[DType.float32],
    n: Int,
    mut scalar: DeviceBuffer[DType.float32],
    mut ls_iters: Int,
    mut stage: HostBuffer[DType.float32],
    mut fresh: Bool,
    mut gradp: DeviceBuffer[DType.float32],
    dg_ready: Bool,
) raises -> Int:
    """`ls_backtrack`, `qn_linesearch.cuh:109-146`. `ls_iters` reports how
    many candidates were evaluated (for the card)."""
    if step <= Float32(0.0):
        return LS_INVALID_STEP
    # lane/apple-fast-linsvr: FAST on Apple under QN_FAST_LS_BATCH (default),
    # Armijo only (the Wolfe arms need a gradient dot per candidate)
    comptime if QN_FAST_LS_BATCH:
        from glm.impl.qn.qn_linesearch_fast import ls_backtrack_batched
        if param.linesearch == LBFGS_LS_BT_ARMIJO and f.ls_batch_applies():
            return ls_backtrack_batched(
                ctx, param, f, fx, x, grad, step, drt, xp, n, scalar, ls_iters,
                stage, fresh, gradp, dg_ready,
            )
    # TOMBSTONE: MOJOLEARN_IDN_QN_EXACT_TRIALS (opt-in arm, no A/B recorded; I12 loser) deleted 2026-11-15 by lane/expdel2-20-linear, with the MOJOLEARN_CLASSICAL_C17_LS_TRIALS reads here (non-owner, owner expdel2-06-base); code recoverable at fb9523bf09.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_QN_EXACT_TRIALS.patch (and MOJOLEARN_CLASSICAL_C17_LS_TRIALS.expdel2-20-linear.patch); record in docs/TOMBSTONES.md.
    return ls_backtrack_sequential(ctx,param,f,fx,x,grad,step,drt,xp,n,scalar,ls_iters,stage,fresh,gradp,dg_ready)


def ls_backtrack_sequential[SP: Bool, //](ctx: DeviceContext,param: LBFGSParam,mut f: GLMWithData[SP],
    mut fx: Float32,mut x: DeviceBuffer[DType.float32],mut grad: DeviceBuffer[DType.float32],
    mut step: Float32,mut drt: DeviceBuffer[DType.float32],mut xp: DeviceBuffer[DType.float32],
    n: Int,mut scalar: DeviceBuffer[DType.float32],mut ls_iters: Int,
    mut stage: HostBuffer[DType.float32],mut fresh: Bool,mut gradp: DeviceBuffer[DType.float32],
    dg_ready: Bool) raises -> Int:
    """The unchanged canonical control, callable by focused schedule fixtures."""
    if step<=Float32(0):
        return LS_INVALID_STEP
    var fx_init = fx
    # lane/linear-apple: dg_init's dot is enqueued and read home with the
    # first candidate's evaluate (one synchronize for both); see
    # `_dg_init_enqueue`. A positive dg_init undoes the speculative step.
    _dg_init_enqueue(ctx, grad, drt, n, scalar, stage, dg_ready)
    var dg_init = Float32(0.0)
    var dg_test = Float32(0.0)
    var first = True
    var width = Float32(0.0)
    ls_iters = 0
    for _ in range(param.max_linesearch):
        # x_{k+1} = x_k + step * d_k
        axpy(ctx, x, step, drt, xp, n)
        var fx_new = f.evaluate(ctx, x, grad)
        if first:
            first = False
            fresh = True
            dg_init = stage.unsafe_ptr().unsafe_load(0)
            if dg_init > Float32(0.0):
                _undo_candidate(ctx, f, x, xp, grad, gradp)
                return LS_INVALID_DIR
            dg_test = param.ftol * dg_init
        fx = fx_new
        ls_iters += 1
        if ls_success(
            ctx, param, fx_init, dg_init, fx, dg_test, step, grad, drt, n,
            width, scalar, stage,
        ):
            return LS_SUCCESS
        if step < param.min_step:
            return LS_INVALID_STEP_MIN
        if step > param.max_step:
            return LS_INVALID_STEP_MAX
        step *= width
    return LS_MAX_ITERS_REACHED


# `ls_backtrack_batched` (the batched search of a fast build, QN_FAST_LS_BATCH) is in the fast-only
# glm/impl/qn/qn_linesearch_fast.mojo: `ls_backtrack` imports it inside its QN_FAST_LS_BATCH branch.


# ===========================================================================
# OWL-QN'S PROJECTED LINE SEARCH (`qn_linesearch.cuh:17-39`, `:148-197`)
# ===========================================================================
#
# DEVIATION 552. Two things differ from `ls_backtrack` above and both are
# about staying inside one orthant:
#
#   1. THE STEP IS PROJECTED. `x = proj_orth(xp + step * drt, xi)` where
#      `xi = xp == 0 ? -pg : xp` -- the reference orthant is the current
#      point's, or, for a coordinate sitting exactly at zero, the one the
#      pseudo-gradient wants to move into. A coordinate that would cross
#      zero is CLAMPED TO ZERO instead. That clamp is where an l1 fit's
#      exact zeros come from; without it the iterate would step over the
#      kink in `|w|` and the sparsity would never appear.
#   2. THE ARMIJO TEST USES THE PSEUDO-GRADIENT. `dg_init` is
#      `dot(pseudo_grad, drt)`, not `dot(grad, drt)`, because `f_wrap`'s
#      value includes the l1 term while `grad` is the gradient of the LOSS
#      ALONE (`qn_solvers.cuh:322-323` says so in a comment). Comparing a
#      value that includes the penalty against a slope that does not is the
#      obvious way to get this wrong.
#
# `ls_success` is reused unchanged: the reference calls the SAME function and
# passes `pseudo_grad` in its `grad` parameter (`qn_linesearch.cuh:186-187`).


def owlqn_objective[SP: Bool, //](
    ctx: DeviceContext,
    mut f: GLMWithData[SP],
    mut x: DeviceBuffer[DType.float32],
    mut grad: DeviceBuffer[DType.float32],
    l1_penalty: Float32,
    pg_limit: Int,
    mut pseudo: DeviceBuffer[DType.float32],
) raises -> Float32:
    """`min_owlqn`'s `f_wrap` lambda, `qn_solvers.cuh:308-313`:

        T tmp = f(x, grad, dev_scalar, stream);
        SimpleVec<T> mask(x.data, pg_limit);
        return tmp + l1_penalty * nrm1(mask, dev_scalar, stream);

    **The value carries the l1 term and `grad` does not.** That asymmetry is
    deliberate in the reference and is commented there ("fx is loss+regularizer,
    grad is grad of loss only", `:322-323`); the pseudo-gradient is what
    stands in for the missing piece.

    `nrm1` is taken over the FIRST `pg_limit` entries, the weight block, so
    the intercept is not penalized. `nrm1` already takes a length, so the
    mask is that argument and no sub-buffer is made.

    It lives in this module and not in `qn_solvers.mojo` because Mojo has no
    closure to hand across files and `ls_backtrack_projected` below is its
    other caller. Two roundings on the host, both flushed (row 10).

    `pseudo` is left the pseudo-gradient at `x` (`update_pseudo`), and its
    norm comes home with the value: `f.grad_norm(ctx, pseudo)` after this is
    a host read. The solver waited a second time for it every iteration.
    """
    # lane/linear-apple: the l1 norm comes home with the loss (one
    # synchronize); the same kernel on the same `x`, after the same launches.
    owlqn_queued(ctx, f, x, grad, l1_penalty, pg_limit, pseudo)
    var tmp = f.objective_home(ctx, Int(pseudo.unsafe_ptr()), pg_limit)
    return owlqn_value(f, tmp, l1_penalty)


@always_inline
def owlqn_queued[SP: Bool, //](
    ctx: DeviceContext,
    mut f: GLMWithData[SP],
    mut x: DeviceBuffer[DType.float32],
    mut grad: DeviceBuffer[DType.float32],
    l1_penalty: Float32,
    pg_limit: Int,
    mut pseudo: DeviceBuffer[DType.float32],
) raises:
    """`owlqn_objective`'s launches, ENQUEUED (lane w1443: the fits of several
    members enqueue one a member and wait once, qn_members.mojo)."""
    f.enqueue_objective(ctx, x, grad, pg_limit, False)
    update_pseudo(ctx, x, grad, l1_penalty, pg_limit, pseudo, f.dims.n_param)
    f.enqueue_grad_size(ctx, pseudo)


@always_inline
def owlqn_value[SP: Bool, //](f: GLMWithData[SP], tmp: Float32, l1_penalty: Float32) -> Float32:
    """`owlqn_objective`'s host statement on the objective `tmp` and the l1
    norm that came home with it."""
    return ftz(tmp + ftz(l1_penalty * f.last_pen))


def projected_step_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    xp: MutPointer[Float32, MutAnyOrigin],
    drt: MutPointer[Float32, MutAnyOrigin],
    pgrad: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    step: Float32,
):
    """`LSProjectedStep::op_pstep` under `assign_ternary`
    (`qn_linesearch.cuh:20-39`):

        xi = xp == 0 ? -pg : xp
        x  = project_orth(xp + step * drt, xi)

    `xp + step * drt` is row 9's contraction exactly -- the same expression
    `axpy_kernel` pins -- so it goes through `identical_mul_add`. One thread
    per entry, no fold."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        var xpi = xp.unsafe_load(i)
        var xi = (
            ftz(-pgrad.unsafe_load(i)) if xpi == Float32(0.0) else xpi
        )
        var moved = ftz(identical_mul_add(step, drt.unsafe_load(i), xpi))
        x.unsafe_store(i, project_orth(moved, xi))


def projected_step(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    step: Float32,
    mut drt: DeviceBuffer[DType.float32],
    mut xp: DeviceBuffer[DType.float32],
    mut pgrad: DeviceBuffer[DType.float32],
    n: Int,
) raises:
    """`LSProjectedStep::operator()(step, x, drt, xp, pgrad, stream)`."""
    ctx.enqueue_function[projected_step_kernel](
        x.unsafe_ptr(), xp.unsafe_ptr(), drt.unsafe_ptr(),
        pgrad.unsafe_ptr(), Int32(n), step,
        grid_dim=((n + VEC_ELEM_TPB - 1) // VEC_ELEM_TPB, 1, 1),
        block_dim=(VEC_ELEM_TPB, 1, 1),
    )


def ls_backtrack_projected[SP: Bool, //](
    ctx: DeviceContext,
    param: LBFGSParam,
    mut f: GLMWithData[SP],
    mut fx: Float32,
    mut x: DeviceBuffer[DType.float32],
    mut grad: DeviceBuffer[DType.float32],
    mut pseudo_grad: DeviceBuffer[DType.float32],
    mut step: Float32,
    mut drt: DeviceBuffer[DType.float32],
    mut xp: DeviceBuffer[DType.float32],
    l1_penalty: Float32,
    pg_limit: Int,
    n: Int,
    mut scalar: DeviceBuffer[DType.float32],
    mut ls_iters: Int,
    mut stage: HostBuffer[DType.float32],
    mut fresh: Bool,
    mut gradp: DeviceBuffer[DType.float32],
    dg_ready: Bool,
    mut next_pseudo: DeviceBuffer[DType.float32],
) raises -> Int:
    """`ls_backtrack_projected`, `qn_linesearch.cuh:148-197`. `ls_iters`
    reports how many candidates were evaluated (for the card), as
    `ls_backtrack` does. `next_pseudo`: the last evaluated candidate's
    pseudo-gradient; where `ls_iters` is 0 the search took no candidate and
    `pseudo_grad` still is the point's."""
    if step <= Float32(0.0):
        return LS_INVALID_STEP
    var fx_init = fx
    # `dot(pseudo_grad, drt)`, NOT `dot(grad, drt)`. See the banner.
    # lane/linear-apple: read home with the first candidate (see ls_backtrack).
    _dg_init_enqueue(ctx, pseudo_grad, drt, n, scalar, stage, dg_ready)
    var dg_init = Float32(0.0)
    var dg_test = Float32(0.0)
    var first = True
    var width = Float32(0.0)
    ls_iters = 0
    for _ in range(param.max_linesearch):
        # x_{k+1} = proj_orth(x_k + step * d_k)
        projected_step(ctx, x, step, drt, xp, pseudo_grad, n)
        # evaluates fx WITH the l1 term, but only grad of the loss term
        var fx_new = owlqn_objective(ctx, f, x, grad, l1_penalty, pg_limit, next_pseudo)
        if first:
            first = False
            fresh = True
            dg_init = stage.unsafe_ptr().unsafe_load(0)
            if dg_init > Float32(0.0):
                _undo_candidate(ctx, f, x, xp, grad, gradp)
                return LS_INVALID_DIR
            dg_test = param.ftol * dg_init
        fx = fx_new
        ls_iters += 1
        if ls_success(
            ctx, param, fx_init, dg_init, fx, dg_test, step, pseudo_grad,
            drt, n, width, scalar, stage,
        ):
            return LS_SUCCESS
        if step < param.min_step:
            return LS_INVALID_STEP_MIN
        if step > param.max_step:
            return LS_INVALID_STEP_MAX
        step *= width
    return LS_MAX_ITERS_REACHED
