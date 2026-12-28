# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MixedLM with variance components, a start, fixed parameters or penalties on the device column (lane w988):
mixedmodels/lmm_general.mojo's fit, every step a launch of a kernel over the body its host column runs.

Once per fit the rows go up in input order, are gathered into group order and folded into the groups' statistics. An
evaluation: theta up, the factor L (one thread), the leaves, the tree, the finish (one thread), three words down. After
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
    MMW_TPB, MMW_CTX_SLOT, mmw_gid, mmw_grid, mmw_up, mmw_zeros, mmw_tree_device, mmw_gather_device,
)
from mixedmodels.lmm_device import lmm_suff_kernel, lmm_leaf_kernel, lmm_blup_kernel, mm_fitted_kernel
from mixedmodels.lmm_words import (
    LMM_EV_F, LMM_EV_RSS, LMM_EV_LEN, lmm_stat_width, lmm_eval_width, lmm_work_width, lmm_hess_width_k,
    lmm_hess_work_width, lmm_hess_finish_width_k, lmm_hess_cov_k_w,
)
from mixedmodels.lmm_general_words import lmg_theta_count, lmg_lower_w, lmg_finish_w, lmg_cov_w, lmg_hess_leaf_w
from mixedmodels.lmm_general import (
    LmmGeneral, LmmColumn, lmm_general_fit, LG_Y, LG_X, LG_Z, LG_CODES, LG_COMP, LG_FREE, LG_START, LG_FE_PEN, LG_FE,
    LG_COV_FE, LG_COV_RE, LG_VCOMP, LG_RE, LG_FITTED, LG_RESID, LG_SCALARS, LD_COV_PEN,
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


def lmg_hess_cov_kernel(hp: WP, xvx: WP, xinv: WP, ev: WP, dof: Int32, p: Int32, k: Int32, reml: Int32, free: WP,
                        work: WP, cov_fe: WP, flag: WP):
    if mmw_gid() != 0:
        return
    if not lmm_hess_cov_k_w(hp, xvx, xinv, ev[unsafe_offset=LMM_EV_RSS], Int(dof), Int(p), Int(k), reml != 0, free, True,
                            work, cov_fe):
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

    def __init__(out self, ctx: DeviceContext, var g: LmmGeneral) raises:
        var layout = g.layout()
        var words = g.p + g.thetas()
        self.ctx = ctx
        self.leaves = mm_leaf_count(g.groups)
        self.y_in = mmw_up(ctx, g.a[LG_Y], g.n)
        self.x_in = mmw_up(ctx, g.a[LG_X], g.n * g.p)
        self.z_in = mmw_up(ctx, g.a[LG_Z], g.n * g.q)
        self.codes = ctx.enqueue_create_buffer[DType.int32](g.n)
        ctx.enqueue_copy(dst_buf=self.codes, src_ptr=MutPointer[Int32, MutUntrackedOrigin](
            unsafe_from_address=g.a[LG_CODES]).unsafe_origin_cast[MutAnyOrigin]())
        self.comp = mmw_up(ctx, g.a[LG_COMP], g.q)
        self.free = mmw_up(ctx, g.a[LG_FREE], words)
        self.start = mmw_up(ctx, g.a[LG_START], words)
        self.fe_pen = mmw_up(ctx, g.a[LG_FE_PEN], g.p)
        var pen: List[Float64] = [g.f[LD_COV_PEN]]
        self.cov_pen = mmw_up(ctx, Int(pen.unsafe_ptr()), 1)
        self.st = mmw_zeros(ctx, g.groups * lmm_stat_width(g.p, g.q))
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
        var y = mmw_gather_device(ctx, self.y_in, 1, order, g.n)
        var x = mmw_gather_device(ctx, self.x_in, g.p, order, g.n)
        var z = mmw_gather_device(ctx, self.z_in, g.q, order, g.n)
        ctx.enqueue_function[lmm_suff_kernel](y.unsafe_ptr(), x.unsafe_ptr(), z.unsafe_ptr(), Int32(g.p), Int32(g.q),
                                              starts.unsafe_ptr(), self.st.unsafe_ptr(), Int32(g.groups),
                                              grid_dim=mmw_grid(g.groups), block_dim=MMW_TPB)
        ctx.synchronize()  # the launches above read the gathered rows and the layout's lists
        _ = y^
        _ = x^
        _ = z^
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
        ctx.enqueue_function[lmg_lower_kernel](self.theta.unsafe_ptr(), Int32(self.g.q0), Int32(q),
                                               self.comp.unsafe_ptr(), self.lw.unsafe_ptr(), grid_dim=1, block_dim=1)
        ctx.enqueue_function[lmm_leaf_kernel](Int32(self.g.groups), self.st.unsafe_ptr(), Int32(p), Int32(q),
                                              self.lw.unsafe_ptr(), self.ws.unsafe_ptr(), self.parts.unsafe_ptr(),
                                              Int32(self.leaves), grid_dim=mmw_grid(self.leaves), block_dim=MMW_TPB)
        mmw_tree_device(ctx, self.parts, lmm_eval_width(p), self.leaves)
        ctx.enqueue_function[lmg_finish_kernel](
            self.parts.unsafe_ptr(), Int32(p), Int32(self.g.n), Int32(self.g.dof), Int32(1 if self.g.reml else 0),
            self.free.unsafe_ptr(), self.start.unsafe_ptr(), self.fe_pen.unsafe_ptr(), self.cov_pen.unsafe_ptr(),
            self.lw.unsafe_ptr(), Int32(self.g.q0), Int32(q), self.work.unsafe_ptr(), self.beta.unsafe_ptr(),
            self.ev.unsafe_ptr(), grid_dim=1, block_dim=1)
        var ev = List[Float64](length=LMM_EV_LEN, fill=0.0)
        ctx.enqueue_copy(dst_ptr=mm_wptr(ev), src_buf=self.ev)
        ctx.synchronize()
        _ = len(theta)
        return ev[LMM_EV_F]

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
        var cov_fe = mmw_zeros(ctx, p * p)
        var effects = mmw_zeros(ctx, groups * q)
        var fitted = mmw_zeros(ctx, n)
        var resid = mmw_zeros(ctx, n)
        ctx.enqueue_function[lmg_cov_kernel](
            self.parts.unsafe_ptr(), Int32(p), Int32(q0), Int32(q), Int32(comps), self.theta.unsafe_ptr(),
            self.lw.unsafe_ptr(), self.ev.unsafe_ptr(), Int32(self.g.dof), self.free.unsafe_ptr(),
            self.work.unsafe_ptr(), xinv.unsafe_ptr(), cov_re.unsafe_ptr(), vcomp.unsafe_ptr(), scale.unsafe_ptr(),
            flag.unsafe_ptr(), grid_dim=1, block_dim=1)
        ctx.enqueue_function[lmg_hess_leaf_kernel](
            Int32(groups), self.st.unsafe_ptr(), Int32(p), Int32(q0), Int32(q), Int32(comps), self.comp.unsafe_ptr(),
            self.lw.unsafe_ptr(), self.beta.unsafe_ptr(), xinv.unsafe_ptr(), reml, ws.unsafe_ptr(), parts.unsafe_ptr(),
            Int32(leaves), grid_dim=mmw_grid(leaves), block_dim=MMW_TPB)
        mmw_tree_device(ctx, parts, width, leaves)
        ctx.enqueue_function[lmg_hess_cov_kernel](
            parts.unsafe_ptr(), self.parts.unsafe_ptr(), xinv.unsafe_ptr(), self.ev.unsafe_ptr(), Int32(self.g.dof),
            Int32(p), Int32(k), reml, self.free.unsafe_ptr(), work.unsafe_ptr(), cov_fe.unsafe_ptr(), flag.unsafe_ptr(),
            grid_dim=1, block_dim=1)
        ctx.enqueue_function[lmm_blup_kernel](
            self.st.unsafe_ptr(), Int32(p), Int32(q), self.lw.unsafe_ptr(), self.beta.unsafe_ptr(),
            self.ws.unsafe_ptr(), effects.unsafe_ptr(), Int32(groups), grid_dim=mmw_grid(groups), block_dim=MMW_TPB)
        ctx.enqueue_function[mm_fitted_kernel](
            Int32(n), self.x_in.unsafe_ptr(), self.z_in.unsafe_ptr(), self.codes.unsafe_ptr(), Int32(p), Int32(q),
            self.beta.unsafe_ptr(), effects.unsafe_ptr(), self.y_in.unsafe_ptr(), fitted.unsafe_ptr(),
            resid.unsafe_ptr(), grid_dim=mmw_grid(n), block_dim=MMW_TPB)
        var singular = List[Float64](length=1, fill=0.0)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[LG_FE]), src_buf=self.beta)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[LG_COV_FE]), src_buf=cov_fe)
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
        _ = cov_fe^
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
