# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MixedGLM on the device column (GPU-gap round, lane cov-nf-b, 2026-12-01): mixedmodels/glmm.mojo's fit, every
arithmetic step a launch of a kernel over mixedmodels/glmm_words.mojo's body (the body the host column runs).

THE GLM START is GEE with the independence working correlation on the device column (mixedmodels/gee_device.mojo).
ONE OBJECTIVE EVALUATION: the point (beta, theta) uploaded, the factor L (one thread), the leaves (one thread per
leaf of MMW_LEAF_GROUPS groups; each group's inner Newton search for its mode runs in that thread over its own rows,
writing its own rows' scratch X beta and Z L and its own mode), the tree levels, the total; the driver reads one
word. The Nelder-Mead decisions (mixedmodels/nm.mojo) are the driver loop of both columns. AFTER THE OPTIMIZER: the
best point once more, the information leaves and tree, the covariances (one thread), the conditional modes (one
thread per group), the fitted means (one thread per row), the Poisson log-factorial constant (one thread per row
leaf, then the tree), one download. The group layout is admission (mixedmodels/gee_device.mojo's note).
LONG GROUPS (mixedmodels/blocks.mojo THE RULE): the GLM start, the search and the information run by blocks of rows, the
groups side by side, through mixedmodels/glmm_blocks.mojo's schedule (lane w1005a).
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.d64_words import D64_ZERO, D64_ONE
from mixedmodels.common import F64P, I32P, MmLayout, mm_ptr, mm_inf, mm_leaf_count, MM_FAMILY_POISSON
from mixedmodels.gee import MM_COV_INDEPENDENCE
from mixedmodels.wptr import mm_wptr, mm_sptr
from mixedmodels.gee_words import WP, SP
from mixedmodels.device_common import (
    MMW_TPB, MMW_CTX_SLOT, mmw_gid, mmw_grid, mmw_up, mmw_zeros, mmw_tree_device, mmw_gather_device, _dp,
)
from mixedmodels.blocks import BlockPlan, MMW_LAUNCH_STEPS
from mixedmodels.gee_device import gee_fit_device
from mixedmodels.gee_general import gee_rows_long
from mixedmodels.gee_general_device import gee_general_device
from mixedmodels.gee_general_words import GG_LAUNCH_WORDS
from mixedmodels.gee_nested import GeeStep
from mixedmodels.glmm_blocks import (
    GlmmColumn, GlmmShape, GLMM_TRYING, GLMM_STEPPING, glmm_rows_long, glmm_sums_words, glmm_search, glmm_information,
)
from mixedmodels.glmm_blocks_words import glb_unit, glb_slope_row, glb_state_width, glb_info_width, GL_SLOPE
from mixedmodels.lmm_words import I32W
from mixedmodels.glmm_words import (
    glmm_lower_w, glmm_leaf_w, glmm_total_w, glmm_info_leaf_w, glmm_cov_w, glmm_mode_w, glmm_mean_row_w,
    glmm_logfact_leaf_w, MMW_ROW_CHUNK,
)
from mixedmodels.glmm import (
    GlmmFit, GlmStart, glmm_start_text, glmm_nonfinite_text, glmm_info_singular_text, glmm_start_point,
)
from mixedmodels.nm import MmNelderMead


# ---------------------------------------------------------------- kernels (each calls one body; none calls another)


def glmm_lower_kernel(point: WP, p: Int32, q: Int32, lw: WP):
    if mmw_gid() != 0:
        return
    glmm_lower_w(point, Int(p), Int(q), lw)


def glmm_leaf_kernel(g_count: Int32, family: Int32, y: WP, x: WP, z: WP, p: Int32, q: Int32, starts: SP, point: WP,
                     lw: WP, xb: WP, zl: WP, ws: WP, modes: WP, parts: WP, leaves: Int32):
    var leaf = mmw_gid()
    if leaf >= Int(leaves):
        return
    glmm_leaf_w(leaf, Int(g_count), Int(family), y, x, z, Int(p), Int(q), starts, point, lw, xb, zl, ws, modes, parts)


def glmm_total_kernel(parts: WP, ev: WP):
    if mmw_gid() != 0:
        return
    glmm_total_w(parts, ev)


def glmm_info_kernel(g_count: Int32, family: Int32, x: WP, p: Int32, q: Int32, starts: SP, xb: WP, zl: WP,
                     modes: WP, ws: WP, parts: WP, leaves: Int32):
    var leaf = mmw_gid()
    if leaf >= Int(leaves):
        return
    glmm_info_leaf_w(leaf, Int(g_count), Int(family), x, Int(p), Int(q), starts, xb, zl, modes, ws, parts)


def glmm_cov_kernel(info: WP, p: Int32, q: Int32, lw: WP, work: WP, cov_fe: WP, cov_re: WP, flag: WP):
    if mmw_gid() != 0:
        return
    var ok = glmm_cov_w(info, Int(p), Int(q), lw, work, cov_fe, cov_re)
    flag[unsafe_offset=0] = D64_ZERO if ok else D64_ONE


def glmm_mode_kernel(q: Int32, lw: WP, modes: WP, dst: WP, groups: Int32):
    var g = mmw_gid()
    if g >= Int(groups):
        return
    glmm_mode_w(g, Int(q), lw, modes, dst)


def glmm_mean_kernel(n: Int32, family: Int32, x: WP, z: WP, codes: I32W, p: Int32, q: Int32, point: WP,
                     blups: WP, y: WP, mu: WP, resid: WP):
    var i = mmw_gid()
    if i >= Int(n):
        return
    glmm_mean_row_w(i, Int(family), x, z, codes, Int(p), Int(q), point, blups, y, mu, resid)


def glmm_logfact_kernel(n: Int32, y: WP, parts: WP, leaves: Int32):
    var leaf = mmw_gid()
    if leaf >= Int(leaves):
        return
    glmm_logfact_leaf_w(leaf, Int(n), y, parts)


def glmm_blocks_kernel[STEP: Int](base: Int32, slots: Int32, width: Int32, every: Int32, family: Int32, groups: Int32,
                                  p: Int32, q: Int32, y: WP, x: WP, z: WP, starts: SP, cut: SP, point: WP, lw: WP, xb: WP,
                                  zl: WP, modes: WP, slopes: WP, state: WP, sums: WP, flags: SP, parts: WP, first: Int64,
                                  count: Int32):
    """The units first .. first + count - 1 of a step of a fit with long groups, one a thread."""
    var i = mmw_gid()
    if i >= Int(count):
        return
    glb_unit[STEP](Int(first) + i, Int(base), Int(slots), Int(width), every != 0, Int(family), Int(groups), Int(p), Int(q), y,
                   x, z, starts, cut, point, lw, xb, zl, modes, slopes, state, sums, flags, parts)


def glmm_slope_kernel(every: Int32, family: Int32, q: Int32, y: WP, order: SP, codes: I32W, xb: WP, zl: WP, state: WP,
                      slopes: WP, first: Int64, count: Int32):
    """GL_SLOPE of the rows first .. first + count - 1 in group order, one a thread; a row's group is its input row's code."""
    var i = mmw_gid()
    if i >= Int(count):
        return
    var j = Int(first) + i
    glb_slope_row(j, Int(codes[unsafe_offset=Int(order[unsafe_offset=j])]), every != 0, Int(family), Int(q), y, xb, zl, state,
                  slopes)


# ---------------------------------------------------------------- the driver


struct GlmmDevice(GlmmColumn, Movable):
    """The device buffers of one fit's evaluations. A fit with long groups (`long`) has the words of
    mixedmodels/glmm_blocks_words.mojo beside them, and is the device column of its schedule."""
    var ctx: DeviceContext
    var long: Bool
    var plan: BlockPlan
    var n: Int
    var p: Int
    var q: Int
    var groups: Int
    var family: Int
    var cut: DeviceBuffer[DType.int64]
    var slopes: DeviceBuffer[DType.uint64]
    var state: DeviceBuffer[DType.uint64]
    var sums: DeviceBuffer[DType.uint64]
    var flags: DeviceBuffer[DType.int64]
    var y: DeviceBuffer[DType.uint64]
    var x: DeviceBuffer[DType.uint64]
    var z: DeviceBuffer[DType.uint64]
    var starts: DeviceBuffer[DType.int64]
    var order: DeviceBuffer[DType.int64]  # the rows in group order, and each input row's group
    var codes: DeviceBuffer[DType.int32]
    var point: DeviceBuffer[DType.uint64]
    var lw: DeviceBuffer[DType.uint64]
    var xb: DeviceBuffer[DType.uint64]
    var zl: DeviceBuffer[DType.uint64]
    var modes: DeviceBuffer[DType.uint64]
    var ws: DeviceBuffer[DType.uint64]
    var parts: DeviceBuffer[DType.uint64]
    var ev: DeviceBuffer[DType.uint64]

    def __init__(out self, var y: DeviceBuffer[DType.uint64], var x: DeviceBuffer[DType.uint64],
                 var z: DeviceBuffer[DType.uint64], var starts: DeviceBuffer[DType.int64],
                 var order: DeviceBuffer[DType.int64], var codes: DeviceBuffer[DType.int32], ctx: DeviceContext,
                 n: Int, p: Int, q: Int, layout: MmLayout, family: Int) raises:
        """The caller holds this value past its own wait (the table of the blocks goes up from `plan`)."""
        var g_count = layout.groups
        var leaves = mm_leaf_count(g_count)
        self.ctx = ctx
        self.long = glmm_rows_long(layout.starts, layout.max_size, q)
        self.plan = BlockPlan(layout.starts, glb_info_width(p, q), GG_LAUNCH_WORDS) if self.long else BlockPlan()
        self.n = n
        self.p = p
        self.q = q
        self.groups = g_count
        self.family = family
        self.cut = ctx.enqueue_create_buffer[DType.int64](g_count + 1 if self.long else 1)
        if self.long:
            ctx.enqueue_copy(dst_buf=self.cut, src_ptr=mm_sptr(self.plan.cut))
        self.slopes = ctx.enqueue_create_buffer[DType.uint64](2 * n if self.long else 1)
        self.state = ctx.enqueue_create_buffer[DType.uint64](g_count * glb_state_width(q) if self.long else 1)
        self.sums = ctx.enqueue_create_buffer[DType.uint64](glmm_sums_words(self.plan, q) if self.long else 1)
        self.flags = ctx.enqueue_create_buffer[DType.int64](2)
        self.y = y^
        self.x = x^
        self.z = z^
        self.starts = starts^
        self.order = order^
        self.codes = codes^
        self.point = mmw_zeros(ctx, p + (q * (q + 1)) // 2)
        self.lw = mmw_zeros(ctx, q * q)
        self.xb = mmw_zeros(ctx, n)
        self.zl = mmw_zeros(ctx, n * q)
        self.modes = mmw_zeros(ctx, g_count * q)
        var wsize = max(4 * q + q * q, q * q + q * p)
        self.ws = mmw_zeros(ctx, leaves * wsize)
        self.parts = mmw_zeros(ctx, leaves * max(1, p * p))
        self.ev = mmw_zeros(ctx, 1)

    def run[STEP: Int](mut self, step: GeeStep) raises:
        var most = max(MMW_LAUNCH_STEPS // max(step.cost, 1), 1)
        for first in range(0, step.units, most):  # driver-loop: over the slices of a step (a launch's length)
            var count = min(most, step.units - first)
            comptime if STEP == GL_SLOPE:
                self.ctx.enqueue_function[glmm_slope_kernel](
                    Int32(1 if step.meat else 0), Int32(self.family), Int32(self.q), _dp(self.y), _dp(self.order),
                    _dp(self.codes), _dp(self.xb), _dp(self.zl), _dp(self.state), _dp(self.slopes), Int64(first), Int32(count),
                    grid_dim=mmw_grid(count), block_dim=MMW_TPB)
            else:
                self.ctx.enqueue_function[glmm_blocks_kernel[STEP]](
                    Int32(step.base), Int32(step.slots), Int32(step.width), Int32(1 if step.meat else 0), Int32(self.family),
                    Int32(self.groups), Int32(self.p), Int32(self.q), _dp(self.y), _dp(self.x), _dp(self.z), _dp(self.starts),
                    _dp(self.cut), _dp(self.point), _dp(self.lw), _dp(self.xb), _dp(self.zl), _dp(self.modes),
                    _dp(self.slopes), _dp(self.state), _dp(self.sums), _dp(self.flags), _dp(self.parts), Int64(first),
                    Int32(count), grid_dim=mmw_grid(count), block_dim=MMW_TPB)

    def going(mut self) raises -> Int:
        var words: List[Int] = [0, 0]
        self.ctx.enqueue_copy(dst_ptr=mm_sptr(words), src_buf=self.flags)
        self.ctx.synchronize()
        return (GLMM_TRYING if words[0] != 0 else 0) + (GLMM_STEPPING if words[1] != 0 else 0)


def glmm_eval_device(ctx: DeviceContext, mut b: GlmmDevice, point: List[Float64], family: Int, g_count: Int, p: Int,
                     q: Int, mut ev: List[Float64]) raises:
    """One objective evaluation on the device; its word lands in ev[0] (one download)."""
    var leaves = mm_leaf_count(g_count)
    ctx.enqueue_copy(dst_buf=b.point, src_ptr=mm_wptr(point))
    ctx.enqueue_function[glmm_lower_kernel](b.point.unsafe_ptr(), Int32(p), Int32(q), b.lw.unsafe_ptr(), grid_dim=1,
                                            block_dim=1)
    if b.long:
        var shape = GlmmShape(b.plan, b.n, p, q)
        glmm_search(b, shape)
    else:
        ctx.enqueue_function[glmm_leaf_kernel](
            Int32(g_count), Int32(family), _dp(b.y), _dp(b.x), _dp(b.z), Int32(p), Int32(q), _dp(b.starts), _dp(b.point),
            _dp(b.lw), _dp(b.xb), _dp(b.zl), _dp(b.ws), _dp(b.modes), _dp(b.parts), Int32(leaves),
            grid_dim=mmw_grid(leaves), block_dim=MMW_TPB)
    mmw_tree_device(ctx, b.parts, 1, leaves)
    ctx.enqueue_function[glmm_total_kernel](b.parts.unsafe_ptr(), b.ev.unsafe_ptr(), grid_dim=1, block_dim=1)
    ctx.enqueue_copy(dst_ptr=mm_wptr(ev), src_buf=b.ev)
    ctx.synchronize()
    _ = len(point)


def glmm_fit_device(y: F64P, x: F64P, z: F64P, codes: I32P, n: Int, p: Int, q: Int, layout: MmLayout, family: Int,
                    maxiter: Int, xatol: Float64, fatol: Float64) raises -> GlmmFit:
    """mixedmodels/glmm.mojo `glmm_fit` on the device: the same bodies and the same optimizer decisions."""
    var zero_off = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var beta0 = List[Float64](length=p, fill=0.0)
    var glm_params = List[Float64]()
    try:
        if gee_rows_long(layout.starts, layout.max_size, p):
            var glm_start = GlmStart(n, p)
            var r = glm_start.request(y, x, codes, n, p, layout.groups, family)
            gee_general_device(r.a, r.i, r.f, layout)
            _ = len(r.basis)
            _ = len(r.rest)
            glm_params = glm_start.params.copy()
            _ = glm_start^
        else:
            var glm = gee_fit_device(y, x, mm_ptr(zero_off), False, mm_ptr(zero_off), False, n, p, layout, family,
                                     MM_COV_INDEPENDENCE, False, 25, 1.0e-8, beta0, p, 1.0, True, 1, 0)
            glm_params = glm.params.copy()
    except:
        raise Error(glmm_start_text())
    var nt = (q * (q + 1)) // 2
    var start = glmm_start_point(glm_params, p, q)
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
    var b = GlmmDevice(mmw_gather_device(ctx, d_yin, 1, d_order, n), mmw_gather_device(ctx, d_xin, p, d_order, n),
                       mmw_gather_device(ctx, d_zin, q, d_order, n), d_starts^, d_order.copy(), d_codes.copy(), ctx, n, p, q,
                       layout, family)
    var ev = List[Float64](length=1, fill=0.0)
    glmm_eval_device(ctx, b, start, family, g_count, p, q, ev)
    if not (ev[0] < mm_inf()):
        raise Error(glmm_nonfinite_text())
    var nm = MmNelderMead(start, maxiter, xatol, fatol)
    nm.tell(ev[0])
    while not nm.done():  # driver-loop: over the optimizer's evaluations (serial by nature; each one on the device)
        var trial = nm.trial.copy()
        glmm_eval_device(ctx, b, trial, family, g_count, p, q, ev)
        nm.tell(ev[0])
    var best = nm.best()
    glmm_eval_device(ctx, b, best, family, g_count, p, q, ev)  # the modes and scratch of the best point
    var objective = ev[0]
    var leaves = mm_leaf_count(g_count)
    if b.long:
        var shape = GlmmShape(b.plan, n, p, q)
        var batches = b.plan.batches.copy()  # the schedule reads the plan while the column runs
        var cut = b.plan.cut.copy()
        glmm_information(b, shape, batches, cut)
    else:
        ctx.enqueue_function[glmm_info_kernel](
            Int32(g_count), Int32(family), _dp(b.x), Int32(p), Int32(q), _dp(b.starts), _dp(b.xb), _dp(b.zl), _dp(b.modes),
            _dp(b.ws), _dp(b.parts), Int32(leaves), grid_dim=mmw_grid(leaves), block_dim=MMW_TPB)
    mmw_tree_device(ctx, b.parts, p * p, leaves)
    var d_work = mmw_zeros(ctx, 2 * p * p + p)
    var d_cov_fe = mmw_zeros(ctx, p * p)
    var d_cov_re = mmw_zeros(ctx, q * q)
    var d_flag = mmw_zeros(ctx, 1)
    var d_blups = mmw_zeros(ctx, g_count * q)
    var d_mu = mmw_zeros(ctx, n)
    var d_resid = mmw_zeros(ctx, n)
    var row_leaves = (n + MMW_ROW_CHUNK - 1) // MMW_ROW_CHUNK
    var d_lparts = mmw_zeros(ctx, row_leaves)
    ctx.enqueue_function[glmm_cov_kernel](b.parts.unsafe_ptr(), Int32(p), Int32(q), b.lw.unsafe_ptr(),
                                          d_work.unsafe_ptr(), d_cov_fe.unsafe_ptr(), d_cov_re.unsafe_ptr(),
                                          d_flag.unsafe_ptr(), grid_dim=1, block_dim=1)
    ctx.enqueue_function[glmm_mode_kernel](Int32(q), b.lw.unsafe_ptr(), b.modes.unsafe_ptr(), d_blups.unsafe_ptr(),
                                           Int32(g_count), grid_dim=mmw_grid(g_count), block_dim=MMW_TPB)
    ctx.enqueue_function[glmm_mean_kernel](Int32(n), Int32(family), d_xin.unsafe_ptr(), d_zin.unsafe_ptr(),
                                           d_codes.unsafe_ptr(), Int32(p), Int32(q), b.point.unsafe_ptr(),
                                           d_blups.unsafe_ptr(), d_yin.unsafe_ptr(), d_mu.unsafe_ptr(),
                                           d_resid.unsafe_ptr(), grid_dim=mmw_grid(n), block_dim=MMW_TPB)
    var poisson = family == MM_FAMILY_POISSON and n > 0
    if poisson:
        ctx.enqueue_function[glmm_logfact_kernel](Int32(n), d_yin.unsafe_ptr(), d_lparts.unsafe_ptr(),
                                                  Int32(row_leaves), grid_dim=mmw_grid(row_leaves), block_dim=MMW_TPB)
        mmw_tree_device(ctx, d_lparts, 1, row_leaves)
    var fit = GlmmFit()
    fit.cov_fe = List[Float64](length=p * p, fill=0.0)
    fit.cov_re = List[Float64](length=q * q if q > 0 else 1, fill=0.0)
    fit.random_effects = List[Float64](length=g_count * q if g_count * q > 0 else 1, fill=0.0)
    fit.mu = List[Float64](length=n if n > 0 else 1, fill=0.0)
    fit.resid = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var flag = List[Float64](length=1, fill=0.0)
    var lfact = List[Float64](length=max(1, row_leaves), fill=0.0)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.cov_fe), src_buf=d_cov_fe)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.cov_re), src_buf=d_cov_re)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.random_effects), src_buf=d_blups)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.mu), src_buf=d_mu)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.resid), src_buf=d_resid)
    ctx.enqueue_copy(dst_ptr=mm_wptr(flag), src_buf=d_flag)
    ctx.enqueue_copy(dst_ptr=mm_wptr(lfact), src_buf=d_lparts)
    ctx.synchronize()
    if mm_wptr(flag)[unsafe_offset=0] != D64_ZERO:
        raise Error(glmm_info_singular_text())
    if poisson:
        fit.log_factorials = lfact[0]
    var beta = List[Float64](length=p, fill=0.0)
    for k in range(p):  # small-loop
        beta[k] = best[k]
    var theta = List[Float64](length=nt, fill=0.0)
    for k in range(nt):  # small-loop
        theta[k] = best[p + k]
    fit.fe_params = beta^
    fit.theta = theta^
    fit.objective = objective
    fit.n_iter = nm.iters
    fit.n_eval = nm.evals + 1
    fit.converged = nm.converged
    # every buffer and host list is read by the queued launches and copies above: named past the last drain
    _ = d_order^
    _ = d_yin^
    _ = d_xin^
    _ = d_zin^
    _ = d_codes^
    _ = b^
    _ = d_work^
    _ = d_cov_fe^
    _ = d_cov_re^
    _ = d_flag^
    _ = d_blups^
    _ = d_mu^
    _ = d_resid^
    _ = d_lparts^
    _ = len(zero_off)
    _ = len(layout.starts)
    _ = len(layout.order)
    _ = len(best)
    _ = len(start)
    return fit^
