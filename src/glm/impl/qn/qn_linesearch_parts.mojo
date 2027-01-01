# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The three helpers every backtracking line search calls (`_dg_init_enqueue`, `_undo_candidate`,
`ls_success`), moved unchanged from glm/impl/qn/qn_linesearch.mojo. A leaf: qn_linesearch.mojo and the fast-only
glm/impl/qn/qn_linesearch_fast.mojo both import it, so the fast-only module does not import the module it was
cut from."""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from glm.impl.qn.glm_base import GLMWithData
from core.lbfgs_words import (
    lbfgs_armijo_ok,
    LBFGS_LS_BT_ARMIJO,
    LBFGS_LS_BT_WOLFE,
    LBFGSParam,
)
from glm.impl.qn.simple_mat.dense import copy_vec, dot, dot_kernel
from core.column_stats import STATS_TPB


def _dg_init_enqueue(
    ctx: DeviceContext,
    mut u: DeviceBuffer[DType.float32],
    mut drt: DeviceBuffer[DType.float32],
    n: Int,
    mut scalar: DeviceBuffer[DType.float32],
    mut stage: HostBuffer[DType.float32],
    dg_ready: Bool,
) raises:
    """`dot(u, drt)` (`dense.dot`'s launch and value) into `scalar` word 0
    and the copy of words 0..3 into `stage`, ENQUEUED (lane/linear-apple):
    the first candidate's evaluate synchronizes, so dg_init, and the search
    direction's verdict in words 2..3 (`qn_util.lbfgs_search_dir_enqueue`),
    come home with the candidate's loss behind ONE synchronize. The dot is
    enqueued before the step overwrites anything it reads."""
    if not dg_ready:  # else the direction's launch already wrote it
        ctx.enqueue_function[dot_kernel](  # small-launch(n: parameter count n_param, the coefficient vector): an L-BFGS vector phase over d-sized data, never rows
            scalar.unsafe_ptr(), u.unsafe_ptr(), drt.unsafe_ptr(), Int32(n),
            grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
        )
    # every solver's `scalar` is these four words, so the buffer itself is the copy's source (no view a line search)
    ctx.enqueue_copy(dst_ptr=stage.unsafe_ptr(), src_buf=scalar)


def _undo_candidate[SP: Bool, //](
    ctx: DeviceContext,
    mut f: GLMWithData[SP],
    mut x: DeviceBuffer[DType.float32],
    mut xp: DeviceBuffer[DType.float32],
    mut grad: DeviceBuffer[DType.float32],
    mut gradp: DeviceBuffer[DType.float32],
) raises:
    """A positive dg_init: the reference returned LS_INVALID_DIR BEFORE the
    first candidate, so the speculative one is undone. `x` and `grad` go
    back to `xp` / `gradp`, which the solver copied from them at the top of
    this iteration (so they are the words the reference left); `fx` was
    never assigned; the evaluation is uncounted and its gradient norm
    forgotten, so `grad_norm` reduces the restored `grad`."""
    copy_vec(ctx, x, xp)
    copy_vec(ctx, grad, gradp)
    f.n_evals -= 1
    f.gnorm_at = 0


def ls_success(
    ctx: DeviceContext,
    param: LBFGSParam,
    fx_init: Float32,
    dg_init: Float32,
    fx: Float32,
    dg_test: Float32,
    step: Float32,
    mut grad: DeviceBuffer[DType.float32],
    mut drt: DeviceBuffer[DType.float32],
    n: Int,
    mut width: Float32,
    mut scalar: DeviceBuffer[DType.float32],
    mut stage: HostBuffer[DType.float32],
) raises -> Bool:
    """`ls_success`, `qn_linesearch.cuh:49-86`. A Wolfe test's dot comes home in word 0 of `stage`, whose dg_init the
    caller has read; words 2 and 3 (the direction's verdict) stay for `lbfgs_search_dir_resolve`."""
    if not lbfgs_armijo_ok(fx, fx_init, step, dg_test):
        width = param.ls_dec
    else:
        # Armijo condition is met
        if param.linesearch == LBFGS_LS_BT_ARMIJO:
            return True
        var dg = dot(ctx, grad, drt, n, scalar, stage)
        if dg < param.wolfe * dg_init:
            width = param.ls_inc
        else:
            # Regular Wolfe condition is met
            if param.linesearch == LBFGS_LS_BT_WOLFE:
                return True
            if dg > -param.wolfe * dg_init:
                width = param.ls_dec
            else:
                # Strong Wolfe condition is met
                return True
    return False
