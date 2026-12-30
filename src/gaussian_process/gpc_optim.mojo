# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GaussianProcessClassifier(optimizer='fmin_l_bfgs_b') on the device (lane w737): every binary problem's Laplace log
marginal likelihood maximized over the kernel's free hyperparameters (scikit-learn 1.9.1 _gpc.py
`_BinaryGaussianProcessClassifierLaplace.fit`), by the regressor's optimizer, state machine and kernels
(gp_optim_items.mojo, gp_optim.mojo). One evaluation is the parts the classifier has already: the kernel and its
gradients at the device's parameter table (`gp_kernel_matrix_grad_dev`), the fit's Newton search
(`gpc_newton_host_loop`) and the likelihood's gradient (`gpc_gradient_launch`). The host column:
gaussian_process/host/gpc_optim_host.mojo.

THE PROBLEMS of a one-vs-rest classifier are separate, as scikit-learn's cloned estimators are: each starts from the
kernel as given, and each draws the same restart points (one seed). Serial over them, the restarts and the evaluations
(one device stream; a run's next point needs the last one's answer); every step inside an evaluation is a parallel
launch. The restart points are log-uniform within the bounds, as the regressor's: scikit-learn's classifier takes the
exponential of such a point for theta, which leaves the bounds.

A TRIAL KERNEL float32 cannot factor counts as a likelihood of -inf, as the regressor's does: the line search steps
back. warm_start=True (gpc_common.mojo THE ITERATION WORD): each search starts from the mode the last one found, the
first, and one after such a trial, from zero.

Buffers, in float32 words: four n x n matrices, one more per free hyperparameter, the kernel's operand stack, and
vectors of n; all made once per call."""
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from cholesky.checks.potrf import CHOL_NB_PINNED, chol_nb_for, chol_workspace_floats
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_fill_i32
from core.transfer import transfer_upload_list
from gaussian_process.checks.kernels import GPKernelSpec, gp_kernel_stack_floats, gp_validate_kernel
from gaussian_process.estimator import (
    GP_FOLD_TEST_ROWS, _family_ctx, _gp, _length_scale_table, _upload, _x_device, gp_validate_data,
)
from gaussian_process.gp_grad_items import gp_free_count
from gaussian_process.gp_optim import (
    _gi, gp_fp_keep, gp_fp_kept_leaves, gp_kernel_matrix_grad_dev, gp_opt_final_kernel, gp_opt_init_kernel,
    gp_opt_run_end_kernel,
)
from gaussian_process.gp_optim_items import (
    GP_OPT_MAX_ITER, GP_OPT_MAX_LS, GP_OPT_SI_LEN, GP_OPT_SI_STOP, GP_OPT_TPB, gp_opt_st_len, gp_opt_step_item,
    gp_opt_theta_map,
)
from gaussian_process.gpc_common import gpc_newton_cap, gpc_newton_warm, gpc_validate_codes, gpc_validate_max_iter
from gaussian_process.gpc_grad_items import gpc_optimize_admit
from gaussian_process.gpc_likelihood import GPCGradientScratch, gpc_gradient_launch
from gaussian_process.gpc_newton import GPCHostLoopScratch, gpc_newton_host_loop
from gemm.checks.gemm_identical import identical_gemm_workspace_max_floats

comptime _P = MutPointer[Float32, MutAnyOrigin]
comptime _I = MutPointer[Int32, MutAnyOrigin]
comptime _TPB = 256


def gpc_target_kernel(codes: _I, y_out: _P, n: Int32, column: Int32):
    """One row's binary target: 1 in the class `column`, else 0 (gaussian_process/unnorm.mojo `gpc_ovr_targets`, the
    host column's)."""
    var i = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if i < Int(n):
        y_out.unsafe_store(i, Float32(1.0) if codes.unsafe_load(i) == column else Float32(0.0))


def gpc_opt_step_kernel(
    st: _P, si: _I, tmap: _I, dpar: _P, dls: _P, lml_at: _P, graw: _P, t: Int32, lml: Float32, info: Int32
):
    """`gp_opt_step_item` after an evaluation. The Newton search's stop test read the likelihood home: thread 0 puts it
    back where the step reads it, and is that word's only reader."""
    if Int(thread_idx.x) == 0:
        lml_at.unsafe_store(0, lml)
    gp_opt_step_item(Int(thread_idx.x), GP_OPT_TPB, Int(t), st, si, tmap, dpar, dls, lml_at, graw, Int(info))


def gpc_optimize_device(
    x: List[Float32],
    x_word: Int,
    n: Int,
    d: Int,
    codes: List[Int32],
    columns: List[Int],
    kernel: GPKernelSpec,
    free: List[Int32],
    bounds: List[Float32],
    max_iter_predict: Int,
    n_restarts: Int,
    seed_lo: UInt32,
    seed_hi: UInt32,
    codes_word: Int = 0,
) raises -> List[Float32]:
    """The free hyperparameters each binary problem's likelihood is greatest at, len(columns) x F float32 in theta's
    order (the values, not their logs). Problem c separates the rows of class code columns[c] from the rest. `x_word`:
    THE FOLD X WORD (`_x_device`). `bounds` holds (low, high) per free hyperparameter. Once per fit."""
    if x_word >= 0:
        gp_validate_data(x, n, d, String("X"))
    gp_validate_kernel(kernel, d)
    gpc_validate_max_iter(max_iter_predict)
    if codes_word >= 0:
        gpc_validate_codes(codes, n, columns)
    # (lane w1132c) below 0: the codes' hand-off slot, `codes` empty. The device's encoder made them of the labels
    # (core/member_handed_y.mojo `handed_labels`): every class has a row and there are two or more, which is all that the
    # test above asks of them
    var nt = gp_free_count(kernel.kinds, kernel.ls_len, free)
    gpc_optimize_admit(nt, len(bounds), n_restarts)
    var cap = gpc_newton_cap(max_iter_predict)
    var warm = gpc_newton_warm(max_iter_predict)
    var tmap = gp_opt_theta_map(kernel.kinds, kernel.ls_off, kernel.ls_len, free)
    var cells = n * n
    var values = List[Float32](length=len(columns) * nt, fill=Float32(0.0))

    var ctx = _family_ctx()
    var dx = _x_device(ctx, x, x_word, n, d, String("X"), GP_FOLD_TEST_ROWS, String("GaussianProcessClassifier"))
    var dbnd = _upload(ctx, bounds)
    var dtmap = ctx.enqueue_create_buffer[DType.int32](nt)
    var htmap = ctx.enqueue_create_host_buffer[DType.int32](nt)
    for i in range(nt):  # small-loop(one word a free hyperparameter)
        htmap.unsafe_ptr().unsafe_store(i, tmap[i])
    ctx.enqueue_copy(dst_buf=dtmap, src_ptr=htmap.unsafe_ptr())
    var dk = ctx.enqueue_create_buffer[DType.float32](cells)
    var dstack = ctx.enqueue_create_buffer[DType.float32](gp_kernel_stack_floats(n, n))
    var dgrad = ctx.enqueue_create_buffer[DType.float32](nt * cells)
    var dxs = ctx.enqueue_create_buffer[DType.float32](max(n * d, 1))
    var fp_leaves = gp_fp_kept_leaves(kernel, n)
    var dfps = gp_fp_keep(ctx, dx, kernel, n, d, fp_leaves)
    var db = ctx.enqueue_create_buffer[DType.float32](cells)
    var dpi = ctx.enqueue_create_buffer[DType.float32](n)
    var dwsr = ctx.enqueue_create_buffer[DType.float32](n)
    var dgw = ctx.enqueue_create_buffer[DType.float32](identical_gemm_workspace_max_floats(n, 1, n))
    var ws = ctx.enqueue_create_buffer[DType.float32](chol_workspace_floats(n, chol_nb_for(n, CHOL_NB_PINNED)))
    var dwork = ctx.enqueue_create_buffer[DType.float32](n + 1)
    var scratch = GPCHostLoopScratch(ctx, n)
    var work = GPCGradientScratch(ctx, n, nt)
    var dlml = ctx.enqueue_create_buffer[DType.float32](1)
    var dst = ctx.enqueue_create_buffer[DType.float32](gp_opt_st_len(nt))
    var dsi = ctx.enqueue_create_buffer[DType.int32](GP_OPT_SI_LEN)
    var drec = ctx.enqueue_create_buffer[DType.float32]((1 + n_restarts) * 4)
    var dout = ctx.enqueue_create_buffer[DType.float32](2 * nt)
    var hstop = ctx.enqueue_create_host_buffer[DType.int32](1)
    var stop_word = dsi.create_sub_buffer[DType.int32](GP_OPT_SI_STOP, 1)
    var out_values = dout.create_sub_buffer[DType.float32](nt, nt)
    var eval_cap = GP_OPT_MAX_ITER * (GP_OPT_MAX_LS + 1) + 2
    # the kernel's two tables, one pair of buffers for every problem (audit w761: a pair, a list and two waits a problem)
    var scales = _length_scale_table(kernel)
    var dpar = _upload(ctx, kernel.params)
    var dls = _upload(ctx, scales)
    # the class codes once; each problem's targets are made of them here (audit w761: n compares and an upload a problem)
    var dcodes: DeviceBuffer[DType.int32]
    if codes_word < 0:
        dcodes = ctx.enqueue_create_buffer[DType.int32](n)
        fold_x_fill_i32(ctx, dcodes, codes_word, n)
    else:
        dcodes = transfer_upload_list[DType.int32](ctx, codes, n, n)
    var dy = ctx.enqueue_create_buffer[DType.float32](n)
    for c in range(len(columns)):  # driver-loop: over the binary problems (model structure)
        ctx.enqueue_function[gpc_target_kernel](
            _gi(dcodes), _gp(dy), Int32(n), Int32(columns[c]), grid_dim=(n + _TPB - 1) // _TPB, block_dim=_TPB,
        )
        if c > 0:
            # the kernel as given: the last problem's optimizer wrote its own values into the tables
            ctx.enqueue_copy(dst_buf=dpar, src_ptr=kernel.params.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=dls, src_ptr=scales.unsafe_ptr())
        enqueue_fill(ctx, dst, Float32(0.0))
        var found = False  # a mode the next search may start from
        for run in range(1 + n_restarts):  # driver-loop: over optimizer restarts (model structure)
            ctx.enqueue_function[gp_opt_init_kernel](  # small-launch(nt: hyperparameters): one block sets a start, never the rows
                _gp(dst), _gi(dsi), _gi(dtmap), _gp(dbnd), _gp(dpar), _gp(dls), Int32(nt), Int32(run), seed_lo, seed_hi,
                grid_dim=1, block_dim=GP_OPT_TPB,
            )
            var evals = 0
            while True:  # driver-loop: over optimizer evaluations, one stop-word read each, bounded by eval_cap
                evals += 1
                if evals > eval_cap:
                    raise Error("gpc_optimize: the optimizer passed its evaluation cap without a stop word")
                gp_kernel_matrix_grad_dev(ctx, dk, dx, dpar, dls, dstack, dgrad, n, d, kernel, free, dxs, dfps,
                                          fp_leaves > 0)
                var search = gpc_newton_host_loop(ctx, scratch, dk, dy, db, ws, dwork, dgw, dpi, dwsr, n, cap,
                                                  warm and found, True)
                found = search.lml - search.lml == Float32(0.0)
                if found:
                    # K's own diagonal: the hyperparameters live on the device, so no host word holds k(x, x)
                    gpc_gradient_launch(ctx, scratch, work, dk, dy, db, dgw, dpi, dwsr, dgrad, n, nt, Float32(0.0), True)
                ctx.enqueue_function[gpc_opt_step_kernel](  # small-launch(nt: hyperparameters): one block strides the theta-sized stages
                    _gp(dst), _gi(dsi), _gi(dtmap), _gp(dpar), _gp(dls), _gp(dlml), _gp(work.dout), Int32(nt),
                    search.lml, Int32(0) if found else Int32(1), grid_dim=1, block_dim=GP_OPT_TPB,
                )
                ctx.enqueue_copy(dst_ptr=hstop.unsafe_ptr(), src_buf=stop_word)
                ctx.synchronize()
                if Int(hstop.unsafe_ptr().unsafe_load(0)) != 0:
                    break
            ctx.enqueue_function[gp_opt_run_end_kernel](  # small-launch(nt: hyperparameters): one block records one restart
                _gp(dst), _gi(dsi), _gp(drec), Int32(nt), Int32(run), grid_dim=1, block_dim=GP_OPT_TPB,
            )
        ctx.enqueue_function[gp_opt_final_kernel](  # small-launch(nt: hyperparameters): one block writes the winner, a few entries
            _gp(dst), _gi(dtmap), _gp(dpar), _gp(dls), _gp(dout), Int32(nt), grid_dim=1, block_dim=GP_OPT_TPB,
        )
        ctx.enqueue_copy(dst_ptr=values.unsafe_ptr().unsafe_offset(c * nt), src_buf=out_values)
        ctx.synchronize()
    _ = dcodes^
    _ = dy^
    _ = dpar^
    _ = dls^
    _ = len(scales)  # read by the queued copies: named past the last problem's wait
    _ = htmap^
    _ = hstop^
    _ = stop_word^
    _ = out_values^
    _ = dx^
    _ = dbnd^
    _ = dtmap^
    _ = dk^
    _ = dstack^
    _ = dgrad^
    _ = dxs^
    _ = dfps^
    _ = db^
    _ = dpi^
    _ = dwsr^
    _ = dgw^
    _ = ws^
    _ = dwork^
    _ = scratch^
    _ = work^
    _ = dlml^
    _ = dst^
    _ = dsi^
    _ = drec^
    _ = dout^
    # DEVIATION 1946: the context dies LAST.
    _ = ctx^
    return values^
