# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GaussianProcessClassifier.log_marginal_likelihood(theta, eval_gradient) on the device (lane w708): the Laplace
approximation of the kernel at theta by the fit's own Newton loop (gpc_newton.mojo `gpc_newton_host_loop`, from f = 0,
or with warm_start from the last search's mode, scikit-learn's `f_cached`), and its gradient (gpc_grad_items.mojo: the statements and why the regressor's fold is the one fold). The host column:
gaussian_process/host/gpc_grad_oracle.mojo.

One kernel matrix serves every binary problem of a call. Buffers, in float32 words: K, B and (gradient only) three
n x n matrices, one dK of n x n per free hyperparameter, and vectors of n. Serial over the binary problems (one
device stream, as the fit); every step inside one is a parallel launch."""
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from cholesky.checks.potrf import CHOL_NB_PINNED, chol_nb_for, chol_workspace_floats
from cholesky.checks.trsm import CHOL_SOLVE_TPB, cho_solve, trsm_lower
from core.device_zero import enqueue_fill
from core.identity_trace import IdentityTrace
from gaussian_process.checks.kernel_gradient import gp_kernel_matrix_grad
from gaussian_process.checks.kernels import (
    GPKernelSpec, gp_kernel_diag, gp_kernel_diag_varies, gp_kernel_stack_floats, gp_validate_kernel,
)
from cholesky.impl.matrix.detail.matrix import copy_vector_from_matrix_diagonal_kernel
from gaussian_process.gp_diag import gp_diag_add
from gaussian_process.classifier import GPC_STEP_TPB, gpc_residual_kernel
from gaussian_process.estimator import (
    GP_FOLD_TEST_ROWS, GP_GRAD_TPB, _download, _family_ctx, _gp, _length_scale_table, _upload, _x_device,
    gp_grad_fin_kernel, gp_grad_part_kernel, gp_validate_data,
)
from gaussian_process.gp_grad_items import gp_free_count, gp_grad_blocks
from core.hostptr import f32_ptr
from gaussian_process.gpc_common import gpc_newton_cap, gpc_newton_warm, gpc_validate_labels, gpc_validate_max_iter
from gaussian_process.gpc_device_var import GPC_VAR_TPB, gpc_latent_var_launch, gpc_scale_rows_kernel
from gaussian_process.gpc_grad_items import GPCLikelihood, gpc_middle_item, gpc_third_item
from gaussian_process.gpc_newton import GPCHostLoopScratch, gpc_newton_host_loop
from gaussian_process.gpc_resident_k import _gpc_kernel_self_dev
from gaussian_process.host.gp_theta import gp_grad_half
from gemm.checks.gemm_identical import identical_gemm_into, identical_gemm_workspace_max_floats
from gemm.contract import OP_TN

comptime _P = MutPointer[Float32, MutAnyOrigin]
comptime _TPB = 256


@always_inline
def _groups(count: Int) -> Int:
    return (count + _TPB - 1) // _TPB


def gpc_diag_kernel(dst: _P, d: _P, n: Int32):
    """dst[i, i] = d[i]; the rest of dst is already zero."""
    var i = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if i < Int(n):
        dst.unsafe_store(i * Int(n) + i, d.unsafe_load(i))


def gpc_third_kernel(variance: _P, w: _P, pi: _P, dst: _P, n: Int32):
    var j = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if j < Int(n):
        gpc_third_item(j, variance, w, pi, dst)


def gpc_middle_kernel(r_matrix: _P, v: _P, residual: _P, dst: _P, n: Int32):
    var e = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if e < Int(n) * Int(n):
        gpc_middle_item(e, Int(n), r_matrix, v, residual, dst)


def gpc_likelihood_device(
    x: List[Float32],
    x_word: Int,
    n: Int,
    d: Int,
    y: List[Float32],
    members: Int,
    kernel: GPKernelSpec,
    free: List[Int32],
    max_iter_predict: Int,
    want_gradient: Bool,
    modes: Int = 0,
    resume: Bool = False,
) raises -> GPCLikelihood:
    """The likelihood of `kernel` for each of `members` rows of n targets in `y`; the gradient (one member) in the log of
    each free value of the leaves `free` flags. `x_word`: THE FOLD X WORD (`_x_device`). `modes`, `resume` and a
    negative `max_iter_predict` (warm_start): gp_native_api.mojo `GPCLikelihoodRequest`; without `modes` nothing is
    uploaded or read back for them. Once per call."""
    if members < 1 or (want_gradient and members != 1):
        raise Error("gpc_likelihood: a gradient is taken of one binary problem, got " + String(members))
    if x_word >= 0:
        gp_validate_data(x, n, d, String("X"))
    gp_validate_kernel(kernel, d)
    gpc_validate_max_iter(max_iter_predict)
    if resume and modes == 0:
        raise Error("gpc_likelihood: a search that resumes needs the modes of the last one")
    var cap = gpc_newton_cap(max_iter_predict)
    var n_free = gp_free_count(kernel.kinds, kernel.ls_len, free) if want_gradient else 0
    var cells = n * n
    var ctx = _family_ctx()
    var dgrad = ctx.enqueue_create_buffer[DType.float32](max(n_free * cells, 1))
    var dk: DeviceBuffer[DType.float32]
    if n_free > 0:
        # K and every dK / dtheta_p in one walk of the kernel; K is the fit's K bit for bit (gp_kernel_matrix_grad)
        var dx = _x_device(ctx, x, x_word, n, d, String("X"), GP_FOLD_TEST_ROWS, String("GaussianProcessClassifier"))
        var dls = _upload(ctx, _length_scale_table(kernel))
        var dstack = ctx.enqueue_create_buffer[DType.float32](gp_kernel_stack_floats(n, n))
        dk = ctx.enqueue_create_buffer[DType.float32](cells)
        ctx.synchronize()
        _ = gp_kernel_matrix_grad(ctx, dk, dx, dls, dstack, dgrad, n, d, kernel, free)
        ctx.synchronize()
        _ = dx^
        _ = dls^
        _ = dstack^
    else:
        dk = _gpc_kernel_self_dev(ctx, x, n, d, kernel, x_word)
    var db = ctx.enqueue_create_buffer[DType.float32](cells)
    var dpi = ctx.enqueue_create_buffer[DType.float32](n)
    var dwsr = ctx.enqueue_create_buffer[DType.float32](n)
    var dgw = ctx.enqueue_create_buffer[DType.float32](identical_gemm_workspace_max_floats(n, 1, n))
    var ws = ctx.enqueue_create_buffer[DType.float32](chol_workspace_floats(n, chol_nb_for(n, CHOL_NB_PINNED)))
    var dwork = ctx.enqueue_create_buffer[DType.float32](n + 1)
    var scratch = GPCHostLoopScratch(ctx, n)
    var lml = List[Float32](capacity=members)
    var grad = List[Float32](length=n_free, fill=Float32(0.0))
    for m in range(members):  # driver-loop: over the binary problems (model structure)
        var target = List[Float32](capacity=n)
        for i in range(n):  # small-loop(one row of targets, copied for its upload)
            target.append(y[m * n + i])
        gpc_validate_labels(target, n)
        var dy = _upload(ctx, target)
        if resume:
            ctx.enqueue_copy(dst_buf=scratch.df, src_ptr=f32_ptr(modes).unsafe_offset(m * n))
        var run = gpc_newton_host_loop(ctx, scratch, dk, dy, db, ws, dwork, dgw, dpi, dwsr, n, cap, resume)
        if gpc_newton_warm(max_iter_predict):
            _ = gpc_newton_host_loop(ctx, scratch, dk, dy, db, ws, dwork, dgw, dpi, dwsr, n, cap, True)
        if modes != 0:
            ctx.enqueue_copy(dst_ptr=f32_ptr(modes).unsafe_offset(m * n), src_buf=scratch.df)
        lml.append(run.lml)
        if n_free > 0:
            var work = GPCGradientScratch(ctx, n, n_free)
            gpc_gradient_launch(ctx, scratch, work, dk, dy, db, dgw, dpi, dwsr, dgrad, n, n_free, gp_kernel_diag(kernel),
                                gp_kernel_diag_varies(kernel))
            grad = _download(ctx, work.dout, n_free)
            _ = work^
        ctx.synchronize()
        _ = dy^
    _ = dgrad^
    _ = dk^
    _ = db^
    _ = dpi^
    _ = dwsr^
    _ = dgw^
    _ = ws^
    _ = dwork^
    _ = scratch^
    # DEVIATION 1946: the context dies LAST.
    _ = ctx^
    return GPCLikelihood(lml^, grad^)


struct GPCGradientScratch(Movable):
    """The buffers of `gpc_gradient_launch` at `n` rows and `n_free` hyperparameters, made once per call or per
    optimization: two n x n matrices, eight vectors and the fold's partials; `dout` receives the gradient. Each is
    written before it is read in every launch sequence, so reuse changes no word."""
    var dc: DeviceBuffer[DType.float32]
    var dvar: DeviceBuffer[DType.float32]
    var ddiag: DeviceBuffer[DType.float32]
    var ds2: DeviceBuffer[DType.float32]
    var dinv: DeviceBuffer[DType.float32]
    var dks: DeviceBuffer[DType.float32]
    var drks: DeviceBuffer[DType.float32]
    var dv: DeviceBuffer[DType.float32]
    var dr: DeviceBuffer[DType.float32]
    var dpart: DeviceBuffer[DType.float32]
    var dout: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, n: Int, n_free: Int) raises:
        self.dc = ctx.enqueue_create_buffer[DType.float32](n * n)
        self.dvar = ctx.enqueue_create_buffer[DType.float32](n)
        self.ddiag = ctx.enqueue_create_buffer[DType.float32](n)
        self.ds2 = ctx.enqueue_create_buffer[DType.float32](n)
        self.dinv = ctx.enqueue_create_buffer[DType.float32](n * n)
        self.dks = ctx.enqueue_create_buffer[DType.float32](n)
        self.drks = ctx.enqueue_create_buffer[DType.float32](n)
        self.dv = ctx.enqueue_create_buffer[DType.float32](n)
        self.dr = ctx.enqueue_create_buffer[DType.float32](n)
        self.dpart = ctx.enqueue_create_buffer[DType.float32](n_free * gp_grad_blocks(n))
        self.dout = ctx.enqueue_create_buffer[DType.float32](n_free)


def gpc_gradient_launch(
    ctx: DeviceContext,
    mut scratch: GPCHostLoopScratch,
    mut work: GPCGradientScratch,
    mut dk: DeviceBuffer[DType.float32],
    mut dy: DeviceBuffer[DType.float32],
    mut dl: DeviceBuffer[DType.float32],
    mut dgw: DeviceBuffer[DType.float32],
    mut dpi: DeviceBuffer[DType.float32],
    mut dwsr: DeviceBuffer[DType.float32],
    mut dgrad: DeviceBuffer[DType.float32],
    n: Int,
    n_free: Int,
    kss: Float32,
    varies: Bool,
) raises:
    """gpc_grad_items.mojo's d_p for every free hyperparameter into `work.dout`, from what the Newton loop left on the
    device: L (`dl`), pi, W_sr, and in `scratch` a (`da`) and W (`dw`). Two solves with n right-hand sides and two
    matrix-vector products, whatever n_free is. ASYNCHRONOUS. With `varies` the diagonal is read off K itself, the same
    word `kss` holds for a kernel of one diagonal value, and `kss` is 0 (gp_diag.mojo THE VARIANCES)."""
    var cells = n * n
    var trace = IdentityTrace()
    # handle copies: the caller's memory, no allocation (as `gpc_newton_host_loop`)
    var dc = work.dc.copy()
    var dvar = work.dvar.copy()
    var ddiag = work.ddiag.copy()
    var ds2 = work.ds2.copy()
    var dinv = work.dinv.copy()
    var dks = work.dks.copy()
    var drks = work.drks.copy()
    var dv = work.dv.copy()
    var dr = work.dr.copy()
    # s_2 from C = solve(L, W_sr[:, None] K)
    ctx.enqueue_function[gpc_scale_rows_kernel](
        dc.unsafe_ptr(), dk.unsafe_ptr(), dwsr.unsafe_ptr(), Int32(n), Int32(n),
        grid_dim=((cells + GPC_VAR_TPB - 1) // GPC_VAR_TPB, 1, 1), block_dim=(GPC_VAR_TPB, 1, 1),
    )
    trsm_lower(ctx, dl, dc, n, n, trace, "gpc.grad.c", CHOL_SOLVE_TPB)
    gpc_latent_var_launch(ctx, dvar, dc, n, n, kss)
    # lane w737: a diagonal that varies with the row is the training matrix's own (kernel.diag(X) is K's diagonal)
    if varies:
        ctx.enqueue_function[copy_vector_from_matrix_diagonal_kernel](
            _gp(ddiag), _gp(dk), Int32(n), Int32(n), grid_dim=(_groups(n), 1, 1), block_dim=(_TPB, 1, 1),
        )
        gp_diag_add(ctx, dvar, ddiag, n)
    ctx.enqueue_function[gpc_third_kernel](
        _gp(dvar), _gp(scratch.dw), _gp(dpi), _gp(ds2), Int32(n), grid_dim=_groups(n), block_dim=_TPB
    )
    # R = W_sr[:, None] cho_solve(L, diag(W_sr)); C's storage is done with and holds R
    enqueue_fill(ctx, dinv, Float32(0.0))
    ctx.enqueue_function[gpc_diag_kernel](_gp(dinv), _gp(dwsr), Int32(n), grid_dim=_groups(n), block_dim=_TPB)
    cho_solve(ctx, dl, dinv, n, n, trace, CHOL_SOLVE_TPB)
    ctx.enqueue_function[gpc_scale_rows_kernel](
        dc.unsafe_ptr(), dinv.unsafe_ptr(), dwsr.unsafe_ptr(), Int32(n), Int32(n),
        grid_dim=((cells + GPC_VAR_TPB - 1) // GPC_VAR_TPB, 1, 1), block_dim=(GPC_VAR_TPB, 1, 1),
    )
    # v = s_2 - R^T (K s_2), r = y - pi
    identical_gemm_into(ctx, dks, dk, ds2, dgw, n, 1, n, OP_TN)
    identical_gemm_into(ctx, drks, dc, dks, dgw, n, 1, n, OP_TN)
    ctx.enqueue_function[gpc_residual_kernel](
        _gp(ds2), _gp(drks), _gp(dv), Int32(n), grid_dim=(n + GPC_STEP_TPB - 1) // GPC_STEP_TPB, block_dim=GPC_STEP_TPB
    )
    ctx.enqueue_function[gpc_residual_kernel](
        _gp(dy), _gp(dpi), _gp(dr), Int32(n), grid_dim=(n + GPC_STEP_TPB - 1) // GPC_STEP_TPB, block_dim=GPC_STEP_TPB
    )
    # M over the solve's storage, then the regressor's fold
    ctx.enqueue_function[gpc_middle_kernel](
        _gp(dc), _gp(dv), _gp(dr), _gp(dinv), Int32(n), grid_dim=_groups(cells), block_dim=_TPB
    )
    var nb = gp_grad_blocks(n)
    ctx.enqueue_function[gp_grad_part_kernel](
        _gp(scratch.da), _gp(dinv), _gp(dgrad), Int32(n), Int32(nb), Int32(n_free * nb), _gp(work.dpart),
        grid_dim=(n_free * nb + GP_GRAD_TPB - 1) // GP_GRAD_TPB, block_dim=GP_GRAD_TPB,
    )
    ctx.enqueue_function[gp_grad_fin_kernel](
        _gp(work.dpart), Int32(nb), Int32(n_free), gp_grad_half(), _gp(work.dout),
        grid_dim=(n_free + GP_GRAD_TPB - 1) // GP_GRAD_TPB, block_dim=GP_GRAD_TPB,
    )
    # the handles' last use; the memory is `work`'s, which the caller keeps past its wait
    _ = dc^
    _ = ddiag^
    _ = dvar^
    _ = ds2^
    _ = dinv^
    _ = dks^
    _ = drks^
    _ = dv^
    _ = dr^
