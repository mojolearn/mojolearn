# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LogisticRegressionCV's solver='newton-cg', 'newton-cholesky', 'sag' and 'saga' on the device (the host column and what a
fit is: x_linear/logcv_newton_host.mojo): LogisticRegression's solver of that name (glm/impl/qn/qn.mojo `qn_fit_x`) over the
fold's training rows, taken out of the fit's one X by one launch a fold. X, the labels, the weights and the theta stay on
the device."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.identity_trace import IdentityTrace
from glm.impl.linear_model.qn import QN_LOSS_LOGISTIC, QN_LOSS_SOFTMAX, QNParams
from glm.impl.qn.qn import qn_fit_x
from x_decomp.ops import FP, IP, ld, ldi, st

comptime _TPB = 256


def _grid(items: Int) -> Int:
    return max(1, (items + _TPB - 1) // _TPB)


def lcv_newton_rows_kernel(x: FP, y: FP, ix: IP, kept_x: FP, kept_y: FP, n: Int32, d: Int32, rows: Int32, sw: Int32):
    """The rows ix[0, rows) of X, side by side, and their labels, then (sw) their weights. A thread a word."""
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var m = Int(rows)
    var D = Int(d)
    if q < m * D:
        var a = q // D
        st(kept_x, q, ld(x, ldi(ix, a) * D + q - a * D))
        return
    var a = q - m * D
    if a < m:
        st(kept_y, a, ld(y, ldi(ix, a)))
    elif sw != 0 and a < 2 * m:
        st(kept_y, a, ld(y, 2 * Int(n) + ldi(ix, a - m)))


def lcv_newton_rows(
    ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], mut y: DeviceBuffer[DType.float32],
    mut ix: DeviceBuffer[DType.int32], mut kept_x: DeviceBuffer[DType.float32], mut kept_y: DeviceBuffer[DType.float32],
    n: Int, d: Int, rows: Int, sw: Bool,
) raises:
    """`lcv_newton_rows_kernel` over the fold's training rows, enqueued. Once a fold."""
    ctx.enqueue_function[lcv_newton_rows_kernel](
        x.unsafe_ptr(), y.unsafe_ptr(), ix.unsafe_ptr(), kept_x.unsafe_ptr(), kept_y.unsafe_ptr(), Int32(n), Int32(d), Int32(rows), Int32(1 if sw else 0),
        grid_dim=(_grid(rows * (d + (2 if sw else 1))), 1, 1), block_dim=(_TPB, 1, 1),
    )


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
    ctx: DeviceContext, var x: DeviceBuffer[DType.float32], mut y: DeviceBuffer[DType.float32], weights_at: Int, n: Int,
    d: Int, kp: Int, fi: Bool, sw: Bool, c: Float32, ratio: Float32, th: FP, max_iter: Int, tol: Float32, solver: Int,
) raises -> Int:
    """One fit of the n rows of `x` from the theta at `th`, which takes the answer; returns the steps, or the epochs,
    taken. `x`: a handle, whose words the solver only reads; `y`: the n labels, and (sw) the n weights from the word
    `weights_at`. `ratio`: the elastic-net ratio, above 0 with 'saga' alone."""
    if max_iter < 1 or n < 1:  # (refit=False asks for no final fit)
        return 0
    var dims = d + 1 if fi else d
    var words = kp * dims
    var coef = ctx.enqueue_create_buffer[DType.float32](words)
    ctx.enqueue_function[lcv_newton_layout_kernel](
        th, coef.unsafe_ptr(), Int32(kp), Int32(d), Int32(dims), Int32(0),
        grid_dim=(_grid(words), 1, 1), block_dim=(_TPB, 1, 1),
    )
    var labels = y.create_sub_buffer[DType.float32](0, n)
    var weights = Optional[DeviceBuffer[DType.float32]]()
    if sw:
        weights = Optional[DeviceBuffer[DType.float32]](y.create_sub_buffer[DType.float32](weights_at, n))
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
        ctx, pams, x^, labels^, n, d, max(kp, 2), coef, fx, steps, sw, trace, Float32(0.0), weights^,
    )
    ctx.enqueue_function[lcv_newton_layout_kernel](
        th, coef.unsafe_ptr(), Int32(kp), Int32(d), Int32(dims), Int32(1),
        grid_dim=(_grid(words), 1, 1), block_dim=(_TPB, 1, 1),
    )
    ctx.synchronize()  # the layout launch reads `coef`, which ends with this call
    _ = len(coef)
    return steps
