# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The batched backtracking line search of a `fast` build (`ls_backtrack_batched`, QN_FAST_LS_BATCH), moved
unchanged from glm/impl/qn/qn_linesearch.mojo. `ls_backtrack` there imports it inside its QN_FAST_LS_BATCH
branch; the helpers it shares with the other line searches are in glm/impl/qn/qn_linesearch_parts.mojo."""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from glm.impl.qn.glm_base import GLMWithData, QN_FAST_LS_BATCH, QNF_LS_K
from glm.impl.qn.qn_util import (
    LBFGSParam,
    LS_INVALID_DIR,
    LS_INVALID_STEP_MAX,
    LS_INVALID_STEP_MIN,
    LS_MAX_ITERS_REACHED,
    LS_SUCCESS,
)
from glm.impl.qn.simple_mat.dense import axpy
from checks.numerics import identical_mul_add
from glm.impl.qn.qn_linesearch_parts import _dg_init_enqueue, _undo_candidate, ls_success


def ls_backtrack_batched(
    ctx: DeviceContext,
    param: LBFGSParam,
    mut f: GLMWithData,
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
    """`ls_backtrack` with the first QNF_LS_K candidates priced by ONE fused
    pass (QN_FAST_LS_BATCH, `GLMWithData.evaluate_batch`): candidate 0 at
    `step` is evaluated in full (its loss, gradient and norm, as `evaluate`
    would), and the objectives at `step * ls_dec^c`, c = 1 .. K - 1, come
    home behind the same synchronize. The host then walks the candidates
    exactly as the loop in `ls_backtrack` does (Armijo on `fx_c`, the
    min_step / max_step tests, `ls_iters`, `step *= ls_dec`), without a
    launch or a synchronize per rejected step. Whichever candidate the walk
    stops on is then materialized: `x = xp + step_c drt` and one full
    `evaluate` for its gradient and its authoritative `fx` (candidate 0
    needs nothing more). If all K are rejected with budget left, the walk
    continues one candidate at a time as before. The decision for c >= 1 is
    made on the batch's `fx_c` (z_c formed as `x . xp + step_c (x . drt)`),
    which can differ from the full evaluation at that point in the last
    bits; FAST promises no bits."""
    comptime if not QN_FAST_LS_BATCH:
        raise Error("qn: ls_backtrack_batched is compiled under FAST + Apple (QN_FAST_LS_BATCH) only")
    else:
        var fx_init = fx
        _dg_init_enqueue(ctx, grad, drt, n, scalar, stage, dg_ready)
        # candidate 0 and the K - 1 next steps, one pass, one synchronize
        axpy(ctx, x, step, drt, xp, n)
        var fx0 = f.evaluate_batch(ctx, x, grad, xp, drt, step, param.ls_dec)
        fresh = True
        var dg_init = stage.unsafe_ptr().unsafe_load(0)
        if dg_init > Float32(0.0):
            _undo_candidate(ctx, f, x, xp, grad, gradp)
            return LS_INVALID_DIR
        var dg_test = param.ftol * dg_init
        ls_iters = 0
        var c = 0
        var last = 0
        var step_last = step
        var ret = LS_MAX_ITERS_REACHED
        var decided = False
        while c < QNF_LS_K and ls_iters < param.max_linesearch:
            fx = fx0 if c == 0 else f.batch_fx(c)
            ls_iters += 1
            last = c
            step_last = step
            if not (fx > identical_mul_add(step, dg_test, fx_init)):
                ret = LS_SUCCESS
                decided = True
                break
            if step < param.min_step:
                ret = LS_INVALID_STEP_MIN
                decided = True
                break
            if step > param.max_step:
                ret = LS_INVALID_STEP_MAX
                decided = True
                break
            step *= param.ls_dec
            c += 1
        if not decided and ls_iters < param.max_linesearch:
            # every batch candidate rejected, budget left: the plain walk on
            for _ in range(param.max_linesearch - ls_iters):
                axpy(ctx, x, step, drt, xp, n)
                fx = f.evaluate(ctx, x, grad)
                ls_iters += 1
                var width = Float32(0.0)
                if ls_success(
                    ctx, param, fx_init, dg_init, fx, dg_test, step, grad, drt, n,
                    width, scalar,
                ):
                    return LS_SUCCESS
                if step < param.min_step:
                    return LS_INVALID_STEP_MIN
                if step > param.max_step:
                    return LS_INVALID_STEP_MAX
                step *= width
            return LS_MAX_ITERS_REACHED
        if last != 0:
            # the walk stopped on a priced candidate: its point, gradient and
            # authoritative objective, one evaluation
            axpy(ctx, x, step_last, drt, xp, n)
            fx = f.evaluate(ctx, x, grad)
        return ret
