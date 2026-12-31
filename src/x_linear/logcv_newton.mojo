# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LogisticRegressionCV's solver='newton-cg', 'newton-cholesky', 'sag' and 'saga' on the device (the host column and what a
fit is: x_linear/logcv_newton_host.mojo): LogisticRegression's solver of that name (glm/impl/qn/qn.mojo `qn_fit_x`) over the
fit's one X on the device, the rows outside the fold's training rows weighing 0. The labels, the weights and the theta
stay on the device."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.identity_trace import IdentityTrace
from glm.impl.linear_model.qn import QN_LOSS_LOGISTIC, QN_LOSS_SOFTMAX, QNParams
from glm.impl.qn.qn import qn_fit_x
from x_decomp.ops import FP, ld, st
from x_linear.logcv import lcv_newton_weight

comptime _TPB = 256


def _grid(items: Int) -> Int:
    return max(1, (items + _TPB - 1) // _TPB)


def lcv_newton_weights_kernel(y: FP, w: FP, n: Int32, fold: Int32, sw: Int32):
    """One thread a row: its weight in the fold's fit."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        st(w, i, lcv_newton_weight(y, Int(n), i, Int(fold), sw != 0))


def lcv_newton_layout_kernel(th: FP, coef: FP, kp: Int32, d: Int32, dims: Int32, back: Int32):
    """The theta (class k's words at k (d + 1)) into the solver's class-fastest layout, or `back`. A thread a word."""
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var K = Int(kp)
    if q >= K * Int(dims):
        return
    var j = q // K
    var at = (q - j * K) * (Int(d) + 1) + j
    if back != 0:
        st(th, at, ld(coef, q))
    else:
        st(coef, q, ld(th, at))


def lcv_newton_device(
    ctx: DeviceContext, var x: DeviceBuffer[DType.float32], mut y: DeviceBuffer[DType.float32], n: Int, d: Int, kp: Int,
    fi: Bool, fold: Int, sw: Bool, c: Float32, ratio: Float32, th: FP, max_iter: Int, tol: Float32, solver: Int,
) raises -> Int:
    """One fit from the theta at `th`, which takes the answer; returns the steps, or the epochs, taken. `x`: the handle of
    the fit's X, which the solver only reads. `ratio`: the elastic-net ratio, above 0 with 'saga' alone."""
    if max_iter < 1:  # (refit=False asks for no final fit)
        return 0
    var dims = d + 1 if fi else d
    var words = kp * dims
    var weights = ctx.enqueue_create_buffer[DType.float32](n)
    var coef = ctx.enqueue_create_buffer[DType.float32](words)
    ctx.enqueue_function[lcv_newton_weights_kernel](
        y.unsafe_ptr(), weights.unsafe_ptr(), Int32(n), Int32(fold), Int32(1 if sw else 0),
        grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1),
    )
    ctx.enqueue_function[lcv_newton_layout_kernel](
        th, coef.unsafe_ptr(), Int32(kp), Int32(d), Int32(dims), Int32(0),
        grid_dim=(_grid(words), 1, 1), block_dim=(_TPB, 1, 1),
    )
    var labels = y.create_sub_buffer[DType.float32](0, n)
    var held = weights
    var pams = QNParams.default()
    pams.loss = QN_LOSS_LOGISTIC if kp == 1 else QN_LOSS_SOFTMAX
    pams.penalty_l1 = Float64(ratio) / Float64(c)
    pams.penalty_l2 = (1.0 - Float64(ratio)) / Float64(c)
    pams.grad_tol = Float64(tol)
    pams.change_tol = Float64(tol) * 0.01
    pams.max_iter = max_iter
    pams.fit_intercept = fi
    pams.solver = solver
    var trace = IdentityTrace()
    var fx = Float32(0.0)
    var steps = 0
    _ = qn_fit_x[False](
        ctx, pams, x^, labels^, n, d, max(kp, 2), coef, fx, steps, True, trace, Float32(0.0),
        Optional[DeviceBuffer[DType.float32]](held^),
    )
    ctx.enqueue_function[lcv_newton_layout_kernel](
        th, coef.unsafe_ptr(), Int32(kp), Int32(d), Int32(dims), Int32(1),
        grid_dim=(_grid(words), 1, 1), block_dim=(_TPB, 1, 1),
    )
    ctx.synchronize()  # the layout launch reads `coef`, which ends with this call
    _ = len(coef)
    _ = len(weights)
    return steps
