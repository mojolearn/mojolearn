# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MixedLM on the device column (GPU-gap round, lane cov-nf-b, 2026-12-01): mixedmodels/lmm.mojo's fit, every
arithmetic step a launch of a kernel over mixedmodels/lmm_words.mojo's body (the body the host column runs).

ONCE PER FIT: the rows uploaded in input order, gathered into group order (one thread per position), the
sufficient statistics (one thread per element of a block of rows, then one per element of a group for its blocks:
mixedmodels/blocks_words.mojo). ONE OBJECTIVE EVALUATION: theta (the optimizer's trial point, its
q (q + 1) / 2 words) uploaded, the factor L (one thread), the leaves (one thread per leaf of MMW_LEAF_GROUPS groups),
the tree levels (one launch each), the finish (one thread: the p x p Cholesky, beta, RSS, the objective); the driver
reads the three result words. The Nelder-Mead decisions (mixedmodels/nm.mojo) are the driver loop of both columns:
they read one objective word per evaluation and write the next trial point, on the host. AFTER THE OPTIMIZER: the
best point once more, the covariances (one thread; the fixed effects' from the observed information: its leaves, the
tree, one thread), the BLUPs (one thread per group), the fitted values (one thread
per row), one download. The group layout is admission (mixedmodels/gee_device.mojo's note).
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.d64_words import D64_ZERO, D64_ONE, dw
from mixedmodels.common import F64P, I32P, MmLayout, mm_theta_count, mm_theta_identity, mm_inf, mm_leaf_count
from mixedmodels.wptr import mm_wptr, mm_sptr
from mixedmodels.gee_words import WP, SP
from mixedmodels.device_common import (
    MMW_TPB, MMW_CTX_SLOT, mmw_gid, mmw_grid, mmw_up, mmw_zeros, mmw_tree_device, _dp,
)
from mixedmodels.blocks import BlockPlan, MMW_LAUNCH_STEPS
from mixedmodels.lmm_words import (
    I32W, lmm_stat_width, lmm_eval_width, lmm_work_width, mmw_theta_lower, mm_gather_part_w, lmm_suff_unit_w,
    lmm_suff_fold_w, lmm_leaf_w,
    lmm_finish_w, lmm_cov_w, lmm_blup_w, mm_fitted_row_w, LMM_EV_F, LMM_EV_RSS, LMM_EV_LEN,
    lmm_hess_width, lmm_hess_work_width, lmm_hess_finish_width, lmm_hess_leaf_w, lmm_hess_cov_w,
)
from mixedmodels.lmm import LmmFit, lmm_packed, lmm_singular_text, lmm_info_singular_text
from mixedmodels.nm import MmNelderMead


# ---------------------------------------------------------------- kernels (each calls one body; none calls another)


def lmm_rows_kernel(y: WP, x: WP, z: WP, p: Int32, q: Int32, order: SP, rows: WP, n: Int32):
    """Row [z, x, y] of each sorted position."""
    var k = mmw_gid()
    if k >= Int(n):
        return
    var to = k * (Int(q) + Int(p) + 1)
    mm_gather_part_w(k, z, Int(q), order, rows, to)
    mm_gather_part_w(k, x, Int(p), order, rows, to + Int(q))
    mm_gather_part_w(k, y, 1, order, rows, to + Int(q) + Int(p))


def lmm_suff_kernel(rows: WP, p: Int32, q: Int32, starts: SP, cut: SP, groups: Int32, st: WP, first: Int64, count: Int32):
    """The elements first .. first + count - 1 of the blocks' statistics, one a thread."""
    var i = mmw_gid()
    if i >= Int(count):
        return
    lmm_suff_unit_w(Int(first) + i, rows, Int(p), Int(q), starts, cut, Int(groups), st)


def lmm_suff_fold_kernel(p: Int32, q: Int32, cut: SP, groups: Int32, st: WP, first: Int64, count: Int32):
    """The elements first .. first + count - 1 of the groups' statistics, one a thread."""
    var i = mmw_gid()
    if i >= Int(count):
        return
    lmm_suff_fold_w(Int(first) + i, Int(p), Int(q), cut, Int(groups), st)


def lmm_lower_kernel(theta: WP, q: Int32, lw: WP):
    if mmw_gid() != 0:
        return
    mmw_theta_lower(theta, Int(q), lw)


def lmm_leaf_kernel(g_count: Int32, st: WP, p: Int32, q: Int32, lw: WP, ws: WP, parts: WP, leaves: Int32):
    var leaf = mmw_gid()
    if leaf >= Int(leaves):
        return
    lmm_leaf_w(leaf, Int(g_count), st, Int(p), Int(q), lw, ws, parts)


def lmm_finish_kernel(parts: WP, p: Int32, n: Int32, reml: Int32, work: WP, beta: WP, ev: WP):
    if mmw_gid() != 0:
        return
    lmm_finish_w(parts, Int(p), Int(n), reml != 0, work, beta, ev)


def lmm_cov_kernel(parts: WP, p: Int32, q: Int32, lw: WP, ev: WP, n: Int32, reml: Int32, work: WP, xinv: WP,
                   cov_re: WP, scale: WP, flag: WP):
    if mmw_gid() != 0:
        return
    var ok = lmm_cov_w(parts, Int(p), Int(q), lw, ev[unsafe_offset=LMM_EV_RSS], Int(n), reml != 0, work, xinv, cov_re, scale)
    flag[unsafe_offset=0] = D64_ZERO if ok else D64_ONE


def lmm_hess_leaf_kernel(g_count: Int32, st: WP, p: Int32, q: Int32, lw: WP, beta: WP, xinv: WP, reml: Int32,
                         ws: WP, parts: WP, leaves: Int32):
    var leaf = mmw_gid()
    if leaf >= Int(leaves):
        return
    lmm_hess_leaf_w(leaf, Int(g_count), st, Int(p), Int(q), lw, beta, xinv, reml != 0, ws, parts)


def lmm_hess_cov_kernel(hp: WP, xvx: WP, xinv: WP, ev: WP, n: Int32, p: Int32, q: Int32, reml: Int32, work: WP,
                        cov: WP, flag: WP):
    if mmw_gid() != 0:
        return
    if not lmm_hess_cov_w(hp, xvx, xinv, ev[unsafe_offset=LMM_EV_RSS], Int(n), Int(p), Int(q), reml != 0, work, cov):
        flag[unsafe_offset=0] = D64_ONE


def lmm_blup_kernel(st: WP, p: Int32, q: Int32, lw: WP, beta: WP, ws: WP, dst: WP, groups: Int32):
    var g = mmw_gid()
    if g >= Int(groups):
        return
    lmm_blup_w(g, st, Int(p), Int(q), lw, beta, ws, g * lmm_work_width(Int(p), Int(q)), dst)


def mm_fitted_kernel(n: Int32, x: WP, z: WP, codes: I32W, p: Int32, q: Int32, beta: WP, blups: WP, y: WP,
                     fitted: WP, resid: WP):
    var i = mmw_gid()
    if i >= Int(n):
        return
    mm_fitted_row_w(i, x, z, codes, Int(p), Int(q), beta, blups, y, fitted, resid)


# ---------------------------------------------------------------- the driver


def lmm_suff_device(ctx: DeviceContext, y: DeviceBuffer[DType.uint64], x: DeviceBuffer[DType.uint64],
                    z: DeviceBuffer[DType.uint64], n: Int, p: Int, q: Int, order: DeviceBuffer[DType.int64],
                    rows: DeviceBuffer[DType.uint64], starts: DeviceBuffer[DType.int64], plan: BlockPlan,
                    cut: DeviceBuffer[DType.int64], st: DeviceBuffer[DType.uint64]) raises:
    """The groups' sufficient statistics into `st` (the words of every block), from the input rows: a thread a row for
    `rows` (n (q + p + 1) words), a thread an element of a block of rows, then a thread an element of a group for its
    blocks. `cut` is plan.cut. The caller holds the buffers past its wait."""
    ctx.enqueue_function[lmm_rows_kernel](_dp(y), _dp(x), _dp(z), Int32(p), Int32(q), _dp(order), _dp(rows), Int32(n),
                                          grid_dim=mmw_grid(n), block_dim=MMW_TPB)
    var width = lmm_stat_width(p, q)
    var units = plan.blocks() * width
    var most = MMW_LAUNCH_STEPS // (4 * plan.rows)
    for first in range(0, units, most):  # driver-loop: over the slices of a step (a launch's length)
        var count = min(most, units - first)
        ctx.enqueue_function[lmm_suff_kernel](_dp(rows), Int32(p), Int32(q), _dp(starts), _dp(cut), Int32(plan.groups),
                                              _dp(st), Int64(first), Int32(count), grid_dim=mmw_grid(count),
                                              block_dim=MMW_TPB)
    if plan.most < 2:
        return
    units = plan.groups * width
    most = max(MMW_LAUNCH_STEPS // plan.most, 1)
    for first in range(0, units, most):  # driver-loop: over the slices of a step (a launch's length)
        var count = min(most, units - first)
        ctx.enqueue_function[lmm_suff_fold_kernel](Int32(p), Int32(q), _dp(cut), Int32(plan.groups), _dp(st),
                                                   Int64(first), Int32(count), grid_dim=mmw_grid(count), block_dim=MMW_TPB)


struct LmmDevice(Movable):
    """The device buffers of one fit (named past the last drain by the owner)."""
    var st: DeviceBuffer[DType.uint64]
    var theta: DeviceBuffer[DType.uint64]
    var lw: DeviceBuffer[DType.uint64]
    var parts: DeviceBuffer[DType.uint64]
    var ws: DeviceBuffer[DType.uint64]
    var work: DeviceBuffer[DType.uint64]
    var beta: DeviceBuffer[DType.uint64]
    var ev: DeviceBuffer[DType.uint64]

    def __init__(out self, ctx: DeviceContext, g_count: Int, blocks: Int, p: Int, q: Int) raises:
        var leaves = mm_leaf_count(g_count)
        self.st = ctx.enqueue_create_buffer[DType.uint64](blocks * lmm_stat_width(p, q))  # written before it is read
        self.theta = mmw_zeros(ctx, mm_theta_count(q))
        self.lw = mmw_zeros(ctx, q * q)
        self.parts = mmw_zeros(ctx, leaves * lmm_eval_width(p))
        self.ws = mmw_zeros(ctx, (leaves if leaves > g_count else g_count) * lmm_work_width(p, q))
        self.work = mmw_zeros(ctx, 2 * p * p + p)
        self.beta = mmw_zeros(ctx, p)
        self.ev = mmw_zeros(ctx, LMM_EV_LEN)


def lmm_eval_device(ctx: DeviceContext, b: LmmDevice, theta: List[Float64], g_count: Int, n: Int, p: Int, q: Int,
                    reml: Bool, mut ev: List[Float64]) raises:
    """One objective evaluation on the device; its three result words land in `ev` (one download)."""
    var leaves = mm_leaf_count(g_count)
    ctx.enqueue_copy(dst_buf=b.theta, src_ptr=mm_wptr(theta))
    ctx.enqueue_function[lmm_lower_kernel](b.theta.unsafe_ptr(), Int32(q), b.lw.unsafe_ptr(), grid_dim=1,
                                           block_dim=1)
    ctx.enqueue_function[lmm_leaf_kernel](Int32(g_count), b.st.unsafe_ptr(), Int32(p), Int32(q), b.lw.unsafe_ptr(),
                                          b.ws.unsafe_ptr(), b.parts.unsafe_ptr(), Int32(leaves),
                                          grid_dim=mmw_grid(leaves), block_dim=MMW_TPB)
    mmw_tree_device(ctx, b.parts, lmm_eval_width(p), leaves)
    ctx.enqueue_function[lmm_finish_kernel](b.parts.unsafe_ptr(), Int32(p), Int32(n), Int32(1 if reml else 0),
                                            b.work.unsafe_ptr(), b.beta.unsafe_ptr(), b.ev.unsafe_ptr(), grid_dim=1,
                                            block_dim=1)
    ctx.enqueue_copy(dst_ptr=mm_wptr(ev), src_buf=b.ev)
    ctx.synchronize()
    _ = len(theta)


def lmm_fit_device(y: F64P, x: F64P, z: F64P, codes: I32P, n: Int, p: Int, q: Int, layout: MmLayout, reml: Bool,
                   maxiter: Int, xatol: Float64, fatol: Float64) raises -> LmmFit:
    """mixedmodels/lmm.mojo `lmm_fit` on the device: the same bodies and the same optimizer decisions."""
    var ctx = process_ctx[MMW_CTX_SLOT]()
    var g_count = layout.groups
    var d_starts = ctx.enqueue_create_buffer[DType.int64](g_count + 1)
    ctx.enqueue_copy(dst_buf=d_starts, src_ptr=mm_sptr(layout.starts))
    var d_order = ctx.enqueue_create_buffer[DType.int64](n)
    ctx.enqueue_copy(dst_buf=d_order, src_ptr=mm_sptr(layout.order))
    var d_yin = mmw_up(ctx, Int(y), n)
    var d_xin = mmw_up(ctx, Int(x), n * p)
    var d_zin = mmw_up(ctx, Int(z), n * q)
    var d_codes = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_copy(dst_buf=d_codes, src_ptr=MutPointer[Int32, MutUntrackedOrigin](
        unsafe_from_address=Int(codes)).unsafe_origin_cast[MutAnyOrigin]())
    var plan = BlockPlan(layout.starts, lmm_stat_width(p, q), 1 << 60)  # no batches: the statistics stay for the fit
    var b = LmmDevice(ctx, g_count, plan.blocks(), p, q)
    var d_cut = ctx.enqueue_create_buffer[DType.int64](g_count + 1)
    ctx.enqueue_copy(dst_buf=d_cut, src_ptr=mm_sptr(plan.cut))
    var d_rows = ctx.enqueue_create_buffer[DType.uint64](n * (q + p + 1))
    lmm_suff_device(ctx, d_yin, d_xin, d_zin, n, p, q, d_order, d_rows, d_starts, plan, d_cut, b.st)
    var ev = List[Float64](length=LMM_EV_LEN, fill=0.0)
    var start = mm_theta_identity(q)
    lmm_eval_device(ctx, b, start, g_count, n, p, q, reml, ev)
    if not (ev[LMM_EV_F] < mm_inf()):
        raise Error(lmm_singular_text())
    var nm = MmNelderMead(start, maxiter, xatol, fatol)
    nm.tell(ev[LMM_EV_F])
    while not nm.done():  # driver-loop: over the optimizer's evaluations (serial by nature; each one on the device)
        var trial = nm.trial.copy()
        lmm_eval_device(ctx, b, trial, g_count, n, p, q, reml, ev)
        nm.tell(ev[LMM_EV_F])
    var theta = nm.best()
    lmm_eval_device(ctx, b, theta, g_count, n, p, q, reml, ev)
    var fit = LmmFit()
    var packed = lmm_packed(p, q)
    var d_cov = mmw_zeros(ctx, packed * packed)
    # statsmodels' bse_fe (lane oracle-2): (X'V^-1X)^-1 from the covariance step, then the observed information's
    # leaves (one thread each), the fixed tree and its finishing thread (mixedmodels/lmm_words.mojo, the note above
    # lmm_re_count)
    var leaves = mm_leaf_count(g_count)
    var d_xinv = mmw_zeros(ctx, p * p)
    var d_hparts = mmw_zeros(ctx, leaves * lmm_hess_width(p, q, reml))
    var d_hws = mmw_zeros(ctx, leaves * lmm_hess_work_width(p, q))
    var d_hwork = mmw_zeros(ctx, lmm_hess_finish_width(p, q, reml))
    var d_cov_re = mmw_zeros(ctx, q * q)
    var d_scale = mmw_zeros(ctx, 1)
    var d_flag = mmw_zeros(ctx, 1)
    var d_blups = mmw_zeros(ctx, g_count * q)
    var d_fitted = mmw_zeros(ctx, n)
    var d_resid = mmw_zeros(ctx, n)
    ctx.enqueue_function[lmm_cov_kernel](b.parts.unsafe_ptr(), Int32(p), Int32(q), b.lw.unsafe_ptr(),
                                         b.ev.unsafe_ptr(), Int32(n), Int32(1 if reml else 0), b.work.unsafe_ptr(),
                                         d_xinv.unsafe_ptr(), d_cov_re.unsafe_ptr(), d_scale.unsafe_ptr(),
                                         d_flag.unsafe_ptr(), grid_dim=1, block_dim=1)
    ctx.enqueue_function[lmm_hess_leaf_kernel](Int32(g_count), b.st.unsafe_ptr(), Int32(p), Int32(q),
                                               b.lw.unsafe_ptr(), b.beta.unsafe_ptr(), d_xinv.unsafe_ptr(),
                                               Int32(1 if reml else 0), d_hws.unsafe_ptr(), d_hparts.unsafe_ptr(),
                                               Int32(leaves), grid_dim=mmw_grid(leaves), block_dim=MMW_TPB)
    mmw_tree_device(ctx, d_hparts, lmm_hess_width(p, q, reml), leaves)
    ctx.enqueue_function[lmm_hess_cov_kernel](d_hparts.unsafe_ptr(), b.parts.unsafe_ptr(), d_xinv.unsafe_ptr(),
                                              b.ev.unsafe_ptr(), Int32(n), Int32(p), Int32(q),
                                              Int32(1 if reml else 0), d_hwork.unsafe_ptr(), d_cov.unsafe_ptr(),
                                              d_flag.unsafe_ptr(), grid_dim=1, block_dim=1)
    ctx.enqueue_function[lmm_blup_kernel](b.st.unsafe_ptr(), Int32(p), Int32(q), b.lw.unsafe_ptr(),
                                          b.beta.unsafe_ptr(), b.ws.unsafe_ptr(), d_blups.unsafe_ptr(),
                                          Int32(g_count), grid_dim=mmw_grid(g_count), block_dim=MMW_TPB)
    ctx.enqueue_function[mm_fitted_kernel](Int32(n), d_xin.unsafe_ptr(), d_zin.unsafe_ptr(), d_codes.unsafe_ptr(),
                                           Int32(p), Int32(q), b.beta.unsafe_ptr(), d_blups.unsafe_ptr(),
                                           d_yin.unsafe_ptr(), d_fitted.unsafe_ptr(), d_resid.unsafe_ptr(),
                                           grid_dim=mmw_grid(n), block_dim=MMW_TPB)
    fit.fe_params = List[Float64](length=p, fill=0.0)
    fit.cov = List[Float64](length=packed * packed, fill=0.0)
    fit.cov_re = List[Float64](length=q * q if q > 0 else 1, fill=0.0)
    fit.random_effects = List[Float64](length=g_count * q if g_count * q > 0 else 1, fill=0.0)
    fit.fitted = List[Float64](length=n if n > 0 else 1, fill=0.0)
    fit.resid = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var scale = List[Float64](length=1, fill=0.0)
    var flag = List[Float64](length=1, fill=0.0)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.fe_params), src_buf=b.beta)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.cov), src_buf=d_cov)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.cov_re), src_buf=d_cov_re)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.random_effects), src_buf=d_blups)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.fitted), src_buf=d_fitted)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.resid), src_buf=d_resid)
    ctx.enqueue_copy(dst_ptr=mm_wptr(scale), src_buf=d_scale)
    ctx.enqueue_copy(dst_ptr=mm_wptr(flag), src_buf=d_flag)
    ctx.synchronize()
    if mm_wptr(flag)[unsafe_offset=0] != D64_ZERO:
        raise Error(lmm_info_singular_text())
    fit.theta = theta^
    fit.scale = scale[0]
    fit.objective = ev[LMM_EV_F]
    fit.n_iter = nm.iters
    fit.n_eval = nm.evals + 1
    fit.converged = nm.converged
    # every buffer and host list is read by the queued launches and copies above: named past the last drain
    _ = d_starts^
    _ = d_order^
    _ = d_yin^
    _ = d_xin^
    _ = d_zin^
    _ = d_codes^
    _ = d_rows^
    _ = d_cut^
    _ = len(plan.cut)
    _ = b^
    _ = d_cov^
    _ = d_xinv^
    _ = d_hparts^
    _ = d_hws^
    _ = d_hwork^
    _ = d_cov_re^
    _ = d_scale^
    _ = d_flag^
    _ = d_blups^
    _ = d_fitted^
    _ = d_resid^
    _ = len(layout.starts)
    _ = len(layout.order)
    _ = len(start)
    return fit^
