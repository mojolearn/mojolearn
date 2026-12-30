# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MixedLM by a gradient method, or with variance components, a start, fixed parameters or penalties, on the device column:
mixedmodels/lmm_general.mojo's fit, every step a launch of a kernel over the body its host column runs.

Once per fit the rows go up in input order, are gathered into group order and folded into the groups' statistics. An
evaluation: theta up, the factor L (one thread), the leaves, the tree, the finish (one thread), three words down.
A gradient: X'V^-1X's inverse (one thread), its leaves, the tree, its finish (one thread), theta's words down. After
the optimizer the covariances, the information's leaves and tree, its finishing thread, a thread a group for the group
effects, a thread a row for the fitted values, and one download.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.d64_words import D64_ZERO, D64_ONE
from mixedmodels.common import mm_leaf_count
from mixedmodels.wptr import mm_wptr, mm_sptr, mm_addr_w
from mixedmodels.gee_words import WP
from mixedmodels.device_common import (
    MMW_TPB, MMW_CTX_SLOT, mmw_gid, mmw_grid, mmw_up, mmw_zeros, mmw_tree_device, _dp,
)
from mixedmodels.blocks import BlockPlan
from mixedmodels.lmm_device import (
    lmm_suff_device, lmm_leaf_kernel, lmm_blup_kernel, mm_fitted_kernel,
)
from mixedmodels.lmm_words import (
    LMM_EV_F, LMM_EV_RSS, LMM_EV_LEN, lmm_stat_width, lmm_eval_width, lmm_work_width, lmm_hess_width_k,
    lmm_hess_work_width, lmm_hess_finish_width_k, lmm_hess_cov_k_w,
)
from mixedmodels.lmm_general_words import (
    lmg_theta_count, lmg_lower_w, lmg_finish_w, lmg_cov_w, lmg_hess_leaf_w, lmg_grad_width, lmg_grad_ready_w,
    lmg_grad_leaf_w, lmg_grad_finish_w,
)
from mixedmodels.lmm_general import (
    LmmGeneral, LmmColumn, lmm_general_fit, lmm_general_slope, LG_Y, LG_X, LG_Z, LG_COMP, LG_FREE, LG_START, LG_FE_PEN, LG_FE,
    LG_COV, LG_COV_RE, LG_VCOMP, LG_RE, LG_FITTED, LG_RESID, LG_SCALARS, LD_COV_PEN,
)


# ---------------------------------------------------------------- kernels (each calls one body; none calls another)


def lmg_lower_kernel(theta: WP, q0: Int32, q: Int32, comp: WP, lw: WP):
    if mmw_gid() != 0:
        return
    lmg_lower_w(theta, Int(q0), Int(q), comp, lw)


def lmg_finish_kernel(parts: WP, p: Int32, n: Int32, dof: Int32, reml: Int32, free: WP, start: WP, fe_pen: WP,
                      cov_pen: WP, lw: WP, q0: Int32, q: Int32, work: WP, beta: WP, ev: WP):
    if mmw_gid() != 0:
        return
    lmg_finish_w(parts, Int(p), Int(n), Int(dof), reml != 0, free, start, fe_pen, cov_pen[unsafe_offset=0], lw, Int(q0),
                 Int(q), work, beta, ev)


def lmg_cov_kernel(parts: WP, p: Int32, q0: Int32, q: Int32, comps: Int32, theta: WP, lw: WP, ev: WP, dof: Int32,
                   free: WP, work: WP, xinv: WP, cov_re: WP, vcomp: WP, scale: WP, flag: WP):
    if mmw_gid() != 0:
        return
    var ok = lmg_cov_w(parts, Int(p), Int(q0), Int(q), Int(comps), theta, lw, ev[unsafe_offset=LMM_EV_RSS], Int(dof),
                       free, work, xinv, cov_re, vcomp, scale)
    flag[unsafe_offset=0] = D64_ZERO if ok else D64_ONE


def lmg_hess_leaf_kernel(g_count: Int32, st: WP, p: Int32, q0: Int32, q: Int32, comps: Int32, comp: WP, lw: WP,
                         beta: WP, xinv: WP, reml: Int32, ws: WP, parts: WP, leaves: Int32):
    var leaf = mmw_gid()
    if leaf >= Int(leaves):
        return
    lmg_hess_leaf_w(leaf, Int(g_count), st, Int(p), Int(q0), Int(q), Int(comps), comp, lw, beta, xinv, reml != 0, ws,
                    parts)


def lmg_grad_ready_kernel(parts: WP, p: Int32, free: WP, fe_pen: WP, beta: WP, work: WP, xinv: WP):
    if mmw_gid() != 0:
        return
    lmg_grad_ready_w(parts, Int(p), free, fe_pen, beta, work, xinv)


def lmg_grad_leaf_kernel(g_count: Int32, st: WP, p: Int32, q: Int32, lw: WP, beta: WP, xinv: WP, reml: Int32, ws: WP,
                         parts: WP, leaves: Int32):
    var leaf = mmw_gid()
    if leaf >= Int(leaves):
        return
    lmg_grad_leaf_w(leaf, Int(g_count), st, Int(p), Int(q), lw, beta, xinv, reml != 0, ws, parts)


def lmg_grad_finish_kernel(hp: WP, ev: WP, dof: Int32, cov_pen: WP, lw: WP, q0: Int32, q: Int32, comps: Int32, comp: WP,
                           dst: WP):
    if mmw_gid() != 0:
        return
    lmg_grad_finish_w(hp, ev[unsafe_offset=LMM_EV_RSS], Int(dof), cov_pen[unsafe_offset=0], lw, Int(q0), Int(q),
                      Int(comps), comp, dst)


def lmg_hess_cov_kernel(hp: WP, xvx: WP, xinv: WP, ev: WP, dof: Int32, p: Int32, k: Int32, reml: Int32, free: WP,
                        work: WP, cov: WP, flag: WP):
    if mmw_gid() != 0:
        return
    if not lmm_hess_cov_k_w(hp, xvx, xinv, ev[unsafe_offset=LMM_EV_RSS], Int(dof), Int(p), Int(k), reml != 0, free, True,
                            work, cov):
        flag[unsafe_offset=0] = D64_ONE


# ---------------------------------------------------------------- the column


struct DeviceLmm(LmmColumn, Movable):
    """The fit's device buffers, created once."""
    var ctx: DeviceContext
    var g: LmmGeneral
    var leaves: Int
    var y_in: DeviceBuffer[DType.uint64]
    var x_in: DeviceBuffer[DType.uint64]
    var z_in: DeviceBuffer[DType.uint64]
    var codes: DeviceBuffer[DType.int32]
    var comp: DeviceBuffer[DType.uint64]
    var free: DeviceBuffer[DType.uint64]
    var start: DeviceBuffer[DType.uint64]
    var fe_pen: DeviceBuffer[DType.uint64]
    var cov_pen: DeviceBuffer[DType.uint64]
    var st: DeviceBuffer[DType.uint64]
    var theta: DeviceBuffer[DType.uint64]
    var lw: DeviceBuffer[DType.uint64]
    var parts: DeviceBuffer[DType.uint64]
    var ws: DeviceBuffer[DType.uint64]
    var work: DeviceBuffer[DType.uint64]
    var beta: DeviceBuffer[DType.uint64]
    var ev: DeviceBuffer[DType.uint64]
    var slope_parts: List[DeviceBuffer[DType.uint64]]  # the gradient's leaves, work, Xi with 4 w beta, and its words

    def __init__(out self, ctx: DeviceContext, var g: LmmGeneral) raises:
        self.slope_parts = List[DeviceBuffer[DType.uint64]]()
        var layout = g.layout()
        var words = g.p + g.thetas()
        self.ctx = ctx
        self.leaves = mm_leaf_count(g.groups)
        self.y_in = mmw_up(ctx, g.a[LG_Y], g.n)
        self.x_in = mmw_up(ctx, g.a[LG_X], g.n * g.p)
        self.z_in = mmw_up(ctx, g.a[LG_Z], g.n * g.q)
        self.codes = ctx.enqueue_create_buffer[DType.int32](g.n)
        ctx.enqueue_copy(dst_buf=self.codes, src_ptr=g.codes())
        self.comp = mmw_up(ctx, g.a[LG_COMP], g.q)
        self.free = mmw_up(ctx, g.a[LG_FREE], words)
        self.start = mmw_up(ctx, g.a[LG_START], words)
        self.fe_pen = mmw_up(ctx, g.a[LG_FE_PEN], g.p)
        var pen: List[Float64] = [g.f[LD_COV_PEN]]
        self.cov_pen = ctx.enqueue_create_buffer[DType.uint64](1)
        ctx.enqueue_copy(dst_buf=self.cov_pen, src_ptr=mm_wptr(pen))
        self.theta = mmw_zeros(ctx, max(g.thetas(), 1))
        self.lw = mmw_zeros(ctx, g.q * g.q)
        self.parts = mmw_zeros(ctx, self.leaves * lmm_eval_width(g.p))
        self.ws = mmw_zeros(ctx, max(self.leaves, g.groups) * lmm_work_width(g.p, g.q))
        self.work = mmw_zeros(ctx, g.p * g.p + g.p)
        self.beta = mmw_zeros(ctx, g.p)
        self.ev = mmw_zeros(ctx, LMM_EV_LEN)
        # the rows in group order, then each group's sufficient statistics
        var starts = ctx.enqueue_create_buffer[DType.int64](g.groups + 1)
        ctx.enqueue_copy(dst_buf=starts, src_ptr=mm_sptr(layout.starts))
        var order = ctx.enqueue_create_buffer[DType.int64](g.n)
        ctx.enqueue_copy(dst_buf=order, src_ptr=mm_sptr(layout.order))
        var plan = BlockPlan(layout.starts, lmm_stat_width(g.p, g.q), 1 << 60)  # no batches, as mixedmodels/lmm_device.mojo
        self.st = ctx.enqueue_create_buffer[DType.uint64](plan.blocks() * lmm_stat_width(g.p, g.q))
        var cut = ctx.enqueue_create_buffer[DType.int64](g.groups + 1)
        ctx.enqueue_copy(dst_buf=cut, src_ptr=mm_sptr(plan.cut))
        var rows = ctx.enqueue_create_buffer[DType.uint64](g.n * (g.q + g.p + 1))
        lmm_suff_device(ctx, self.y_in, self.x_in, self.z_in, g.n, g.p, g.q, order, rows, starts, plan, cut, self.st)
        ctx.synchronize()  # the launches above read the gathered rows, the layout's and the plan's lists
        _ = cut^
        _ = rows^
        _ = len(plan.cut)
        _ = starts^
        _ = order^
        _ = len(pen)
        _ = len(layout.starts)
        _ = len(layout.order)
        self.g = g^

    def evaluate(mut self, theta: List[Float64]) raises -> Float64:
        var ctx = self.ctx
        var p = self.g.p
        var q = self.g.q
        ctx.enqueue_copy(dst_buf=self.theta, src_ptr=mm_wptr(theta))
        ctx.enqueue_function[lmg_lower_kernel](_dp(self.theta), Int32(self.g.q0), Int32(q), _dp(self.comp), _dp(self.lw),
                                               grid_dim=1, block_dim=1)
        ctx.enqueue_function[lmm_leaf_kernel](Int32(self.g.groups), _dp(self.st), Int32(p), Int32(q), _dp(self.lw),
                                              _dp(self.ws), _dp(self.parts), Int32(self.leaves),
                                              grid_dim=mmw_grid(self.leaves), block_dim=MMW_TPB)
        mmw_tree_device(ctx, self.parts, lmm_eval_width(p), self.leaves)
        ctx.enqueue_function[lmg_finish_kernel](
            _dp(self.parts), Int32(p), Int32(self.g.n), Int32(self.g.dof), Int32(1 if self.g.reml else 0), _dp(self.free),
            _dp(self.start), _dp(self.fe_pen), _dp(self.cov_pen), _dp(self.lw), Int32(self.g.q0), Int32(q),
            _dp(self.work), _dp(self.beta), _dp(self.ev), grid_dim=1, block_dim=1)
        var ev = List[Float64](length=LMM_EV_LEN, fill=0.0)
        ctx.enqueue_copy(dst_ptr=mm_wptr(ev), src_buf=self.ev)
        ctx.synchronize()
        _ = len(theta)
        return ev[LMM_EV_F]

    def gradient(mut self, mut dst: List[Float64]) raises:
        var ctx = self.ctx
        var p = self.g.p
        var q = self.g.q
        var width = lmg_grad_width(q)
        if len(self.slope_parts) == 0:  # the first gradient of a fit: Nelder-Mead creates none of these
            self.slope_parts.append(mmw_zeros(ctx, self.leaves * width))
            self.slope_parts.append(mmw_zeros(ctx, self.leaves * lmm_hess_work_width(p, q)))
            self.slope_parts.append(mmw_zeros(ctx, p * p + p))
            self.slope_parts.append(mmw_zeros(ctx, len(dst)))
        ref made = self.slope_parts
        ctx.enqueue_function[lmg_grad_ready_kernel](
            _dp(self.parts), Int32(p), _dp(self.free), _dp(self.fe_pen), _dp(self.beta), _dp(self.work), _dp(made[2]),
            grid_dim=1, block_dim=1)
        ctx.enqueue_function[lmg_grad_leaf_kernel](
            Int32(self.g.groups), _dp(self.st), Int32(p), Int32(q), _dp(self.lw), _dp(self.beta), _dp(made[2]),
            Int32(1 if self.g.reml else 0), _dp(made[1]), _dp(made[0]), Int32(self.leaves),
            grid_dim=mmw_grid(self.leaves), block_dim=MMW_TPB)
        mmw_tree_device(ctx, made[0], width, self.leaves)
        ctx.enqueue_function[lmg_grad_finish_kernel](
            _dp(made[0]), _dp(self.ev), Int32(self.g.dof), _dp(self.cov_pen), _dp(self.lw), Int32(self.g.q0), Int32(q),
            Int32(self.g.comps), _dp(self.comp), _dp(made[3]), grid_dim=1, block_dim=1)
        ctx.enqueue_copy(dst_ptr=mm_wptr(dst), src_buf=made[3])
        ctx.synchronize()

    def finish(mut self, theta: List[Float64]) raises -> Bool:
        var ctx = self.ctx
        var n = self.g.n
        var p = self.g.p
        var q0 = self.g.q0
        var q = self.g.q
        var comps = self.g.comps
        var groups = self.g.groups
        var leaves = self.leaves
        var reml = Int32(1 if self.g.reml else 0)
        var k = lmg_theta_count(q0, comps)
        var width = lmm_hess_width_k(p, k, self.g.reml)
        var xinv = mmw_zeros(ctx, p * p)
        var cov_re = mmw_zeros(ctx, q0 * q0)
        var vcomp = mmw_zeros(ctx, comps)
        var scale = mmw_zeros(ctx, 1)
        var flag = mmw_zeros(ctx, 1)
        var parts = mmw_zeros(ctx, leaves * width)
        var ws = mmw_zeros(ctx, leaves * lmm_hess_work_width(p, q))
        var work = mmw_zeros(ctx, lmm_hess_finish_width_k(p, k, self.g.reml))
        var cov = mmw_zeros(ctx, (p + k) * (p + k))
        var effects = mmw_zeros(ctx, groups * q)
        var fitted = mmw_zeros(ctx, n)
        var resid = mmw_zeros(ctx, n)
        ctx.enqueue_function[lmg_cov_kernel](
            _dp(self.parts), Int32(p), Int32(q0), Int32(q), Int32(comps), _dp(self.theta), _dp(self.lw), _dp(self.ev),
            Int32(self.g.dof), _dp(self.free), _dp(self.work), _dp(xinv), _dp(cov_re), _dp(vcomp), _dp(scale), _dp(flag),
            grid_dim=1, block_dim=1)
        ctx.enqueue_function[lmg_hess_leaf_kernel](
            Int32(groups), _dp(self.st), Int32(p), Int32(q0), Int32(q), Int32(comps), _dp(self.comp), _dp(self.lw),
            _dp(self.beta), _dp(xinv), reml, _dp(ws), _dp(parts), Int32(leaves), grid_dim=mmw_grid(leaves),
            block_dim=MMW_TPB)
        mmw_tree_device(ctx, parts, width, leaves)
        ctx.enqueue_function[lmg_hess_cov_kernel](
            _dp(parts), _dp(self.parts), _dp(xinv), _dp(self.ev), Int32(self.g.dof), Int32(p), Int32(k), reml,
            _dp(self.free), _dp(work), _dp(cov), _dp(flag), grid_dim=1, block_dim=1)
        ctx.enqueue_function[lmm_blup_kernel](
            _dp(self.st), Int32(p), Int32(q), _dp(self.lw), _dp(self.beta), _dp(self.ws), _dp(effects), Int32(groups),
            grid_dim=mmw_grid(groups), block_dim=MMW_TPB)
        ctx.enqueue_function[mm_fitted_kernel](
            Int32(n), _dp(self.x_in), _dp(self.z_in), _dp(self.codes), Int32(p), Int32(q), _dp(self.beta), _dp(effects),
            _dp(self.y_in), _dp(fitted), _dp(resid), grid_dim=mmw_grid(n), block_dim=MMW_TPB)
        var singular = List[Float64](length=1, fill=0.0)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[LG_FE]), src_buf=self.beta)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[LG_COV]), src_buf=cov)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[LG_COV_RE]), src_buf=cov_re)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[LG_VCOMP]), src_buf=vcomp)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[LG_RE]), src_buf=effects)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[LG_FITTED]), src_buf=fitted)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[LG_RESID]), src_buf=resid)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[LG_SCALARS]), src_buf=scale)
        ctx.enqueue_copy(dst_ptr=mm_wptr(singular), src_buf=flag)
        ctx.synchronize()
        _ = xinv^
        _ = cov_re^
        _ = vcomp^
        _ = scale^
        _ = flag^
        _ = parts^
        _ = ws^
        _ = work^
        _ = cov^
        _ = effects^
        _ = fitted^
        _ = resid^
        _ = len(theta)
        return singular[0] == 0.0


def lmm_general_device(a: List[Int], i: List[Int], f: List[Float64]) raises:
    """MM_NATIVE_OP_LMM_GENERAL on the device column."""
    var ctx = process_ctx[MMW_CTX_SLOT]()
    var g = LmmGeneral(a, i, f)
    var column = DeviceLmm(ctx, g.copy())
    lmm_general_fit(column, g)
    _ = column^


def lmm_general_slope_device(a: List[Int], i: List[Int], f: List[Float64]) raises:
    """MM_NATIVE_OP_LMM_SLOPE on the device column (mixedmodels/lmm_general.mojo `lmm_general_slope`; lane w1116)."""
    var ctx = process_ctx[MMW_CTX_SLOT]()
    var g = LmmGeneral(a, i, f)
    var column = DeviceLmm(ctx, g.copy())
    lmm_general_slope(column, g)
    _ = column^
