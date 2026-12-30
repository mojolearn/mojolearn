# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A kernel called as a function, on the device (lane w737): scikit-learn's `kernel(X, Y=None, eval_gradient=False)` and
`kernel.diag(X)`. The matrix is the estimators' own (`gp_kernel_matrix`), the gradient the likelihood's
(`gp_kernel_matrix_grad`: K and every dK / dtheta_p from one walk), the diagonal the variance's
(gaussian_process/gp_diag.mojo). The host column: gaussian_process/host/gp_kernel_eval_host.mojo.

The answers are left in the caller's float32 words by one copy each."""
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_zero import enqueue_fill
from core.identity_trace import IdentityTrace
from core.transfer import transfer_upload_list
from gaussian_process.checks.kernel_gradient import gp_kernel_matrix_grad
from gaussian_process.checks.kernels import (
    GPKernelSpec, gp_any, gp_kernel_diag, gp_kernel_diag_varies, gp_kernel_matrix, gp_kernel_stack_floats,
    gp_sqrt3, gp_sqrt5, gp_validate_kernel,
)
from gaussian_process.estimator import _family_ctx, _length_scale_table, _upload, gp_validate_data
from gaussian_process.gp_diag import gp_kernel_diag_rows
from gaussian_process.gp_grad_items import gp_free_count
from gaussian_process.gp_hessian_cells import GP_HESS_STACK, gp_hess_cell, gp_hess_plan

comptime _TPB = 256
comptime _P = MutPointer[Float32, MutAnyOrigin]
comptime _OutP = MutPointer[Float32, MutUntrackedOrigin]


def gp_gradient_last_kernel(dst: _P, grad: _P, cells: Int32, count: Int32):
    """dst[cell, p] = grad[p, cell]: the hyperparameters from the first axis to the last, one thread per word."""
    var t = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    var k = Int(count)
    if t < Int(cells) * k:
        dst.unsafe_store(t, grad.unsafe_load((t % k) * Int(cells) + t // k))


def gp_kernel_call_device(
    kernel: GPKernelSpec, x: List[Float32], m: Int, y: List[Float32], n: Int, d: Int, free: List[Int32],
    want_gradient: Bool, dst: _OutP, gradient: _OutP,
) raises:
    """k(x, y), m x n, into `dst`; an empty `y`: k(x, x) (is_self), and with `want_gradient` its gradient, m x m x F
    with the free hyperparameters last, into `gradient`."""
    gp_validate_data(x, m, d, String("X"))
    gp_validate_kernel(kernel, d)
    var own = len(y) == 0
    var ctx = _family_ctx()
    var dx = _upload(ctx, x)
    var dls = _upload(ctx, _length_scale_table(kernel))
    var cells = m * n
    var dk = ctx.enqueue_create_buffer[DType.float32](cells)
    var dstack = ctx.enqueue_create_buffer[DType.float32](gp_kernel_stack_floats(m, n))
    if not want_gradient:
        if not own:
            gp_validate_data(y, n, d, String("Y"))
        var dy = _upload(ctx, y) if not own else dx.create_sub_buffer[DType.float32](0, m * d)
        var trace = IdentityTrace()
        ctx.synchronize()
        gp_kernel_matrix(ctx, dk, dx, dy, dls, dstack, m, n, d, kernel, own, trace, "gp.kernel")
        ctx.enqueue_copy(dst_ptr=dst, src_buf=dk)
        ctx.synchronize()
        _ = dy^
    else:
        var count = gp_free_count(kernel.kinds, kernel.ls_len, free)
        var total = count * cells
        var dgrad = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
        ctx.synchronize()
        _ = gp_kernel_matrix_grad(ctx, dk, dx, dls, dstack, dgrad, m, d, kernel, free)
        ctx.enqueue_copy(dst_ptr=dst, src_buf=dk)
        var dlast = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
        if total > 0:
            ctx.enqueue_function[gp_gradient_last_kernel](
                gp_any(dlast), gp_any(dgrad), Int32(cells), Int32(count),
                grid_dim=(total + _TPB - 1) // _TPB, block_dim=_TPB,
            )
            ctx.enqueue_copy(dst_ptr=gradient, src_buf=dlast)
        ctx.synchronize()
        _ = dgrad^
        _ = dlast^
    _ = dx^
    _ = dls^
    _ = dk^
    _ = dstack^
    _ = ctx^


def gp_hess_kernel[NU: Bool, PAIR: Bool](
    dst: _P, work: _P, x: _P, plan: MutPointer[Int32, MutAnyOrigin], table: _P, n_in: Int32, d_in: Int32,
    nodes: Int32, par: Int32, free_in: Int32, sqrt3: Float32, sqrt5: Float32,
):
    """The second derivatives of one cell of k(X, X) a thread: gaussian_process/gp_hessian_cells.mojo `gp_hess_cell`,
    the body the host column runs. The cell's F x F answer at `dst[t F F]`, its working words at `work[t (F + 4)]`."""
    var n = Int(n_in)
    var t = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if t < n * n:
        var free = Int(free_in)
        var i = t // n
        gp_hess_cell[NU, PAIR](
            x, i, t - i * n, Int(d_in), plan, Int(nodes), table, Int(par), work, t * (free + GP_HESS_STACK), dst,
            t * free * free, free, sqrt3, sqrt5,
        )


def gp_kernel_hessian_device(
    kernel: GPKernelSpec, x: List[Float32], m: Int, d: Int, free: List[Int32], dst: _OutP,
) raises:
    """The second derivatives of k(x, x) with respect to theta, m x m x F x F with the two hyperparameter axes last,
    into `dst`: one launch, one thread a cell, made only when they are asked (the value and gradient walks are not
    part of it)."""
    gp_validate_data(x, m, d, String("X"))
    gp_validate_kernel(kernel, d)
    var plan = gp_hess_plan(kernel.kinds, kernel.params, kernel.ls_off, kernel.ls_len, kernel.length_scales, free)
    var count = plan.free
    var cells = m * m
    var ctx = _family_ctx()
    var dx = _upload(ctx, x)
    var dtable = _upload(ctx, plan.floats)
    var dplan = transfer_upload_list[DType.int32](ctx, plan.words, len(plan.words), len(plan.words))
    var dwork = ctx.enqueue_create_buffer[DType.float32](cells * (count + GP_HESS_STACK))
    var dh = ctx.enqueue_create_buffer[DType.float32](cells * count * count)
    var words = dplan.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var grid = (cells + _TPB - 1) // _TPB
    # the kernel's two compile-time words, chosen once per launch: a Matern of a general nu among the leaves, a
    # PairwiseKernel among them (audit w1116a); a kernel with neither holds neither's code
    if plan.general and plan.pairwise:
        ctx.enqueue_function[gp_hess_kernel[True, True]](
            gp_any(dh), gp_any(dwork), gp_any(dx), words, gp_any(dtable), Int32(m), Int32(d), Int32(plan.nodes),
            Int32(plan.par), Int32(count), gp_sqrt3(), gp_sqrt5(), grid_dim=grid, block_dim=_TPB,
        )
    elif plan.general:
        ctx.enqueue_function[gp_hess_kernel[True, False]](
            gp_any(dh), gp_any(dwork), gp_any(dx), words, gp_any(dtable), Int32(m), Int32(d), Int32(plan.nodes),
            Int32(plan.par), Int32(count), gp_sqrt3(), gp_sqrt5(), grid_dim=grid, block_dim=_TPB,
        )
    elif plan.pairwise:
        ctx.enqueue_function[gp_hess_kernel[False, True]](
            gp_any(dh), gp_any(dwork), gp_any(dx), words, gp_any(dtable), Int32(m), Int32(d), Int32(plan.nodes),
            Int32(plan.par), Int32(count), gp_sqrt3(), gp_sqrt5(), grid_dim=grid, block_dim=_TPB,
        )
    else:
        ctx.enqueue_function[gp_hess_kernel[False, False]](
            gp_any(dh), gp_any(dwork), gp_any(dx), words, gp_any(dtable), Int32(m), Int32(d), Int32(plan.nodes),
            Int32(plan.par), Int32(count), gp_sqrt3(), gp_sqrt5(), grid_dim=grid, block_dim=_TPB,
        )
    ctx.enqueue_copy(dst_ptr=dst, src_buf=dh)
    ctx.synchronize()
    _ = dx^
    _ = dtable^
    _ = dplan^
    _ = dwork^
    _ = dh^
    _ = ctx^


def gp_kernel_diag_device(kernel: GPKernelSpec, x: List[Float32], rows: Int, d: Int, dst: _OutP) raises:
    """k(x_i, x_i) of every row into `dst`."""
    gp_validate_data(x, rows, d, String("X"))
    gp_validate_kernel(kernel, d)
    var ctx = _family_ctx()
    if gp_kernel_diag_varies(kernel):
        var dx = _upload(ctx, x)
        var dls = _upload(ctx, _length_scale_table(kernel))
        var each = gp_kernel_diag_rows(ctx, dx, dls, rows, d, kernel)
        ctx.enqueue_copy(dst_ptr=dst, src_buf=each)
        ctx.synchronize()
        _ = dx^
        _ = dls^
        _ = each^
    else:
        var one = ctx.enqueue_create_buffer[DType.float32](rows)
        enqueue_fill(ctx, one, gp_kernel_diag(kernel))
        ctx.enqueue_copy(dst_ptr=dst, src_buf=one)
        ctx.synchronize()
        _ = one^
    _ = ctx^
