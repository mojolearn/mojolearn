# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GEE with weights, a constraint, a nested working correlation or a stated scale on the device column (lane w988):
mixedmodels/gee_general.mojo's schedule, every step a launch of a kernel over mixedmodels/gee_general_words.mojo's body.

An iteration: the residual leaves, the tree, the dependence parameters (one thread); the B and u leaves, the tree; the
step (one thread); the four state words down, the driver's convergence test. The rows go up once in input order and are
gathered into group order on the device; the covariances, the means and the residuals come down once at the end. The
group layout and the constraint's basis are p-sized or integer admission on the host, as mixedmodels/gee_device.mojo's.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from mixedmodels.common import F64P, mm_leaf_count
from mixedmodels.gee import gee_exposure_text, MM_COV_INDEPENDENCE
from mixedmodels.wptr import mm_wptr, mm_sptr, mm_addr_w
from mixedmodels.device_common import (
    MMW_TPB, MMW_CTX_SLOT, mmw_gid, mmw_grid, mmw_up, mmw_zeros, mmw_tree_device, mmw_gather_device,
)
from mixedmodels.reads_device import mm_offset_device
from mixedmodels.gee_device import gee_row_kernel
from mixedmodels.gee_words import WP, SP, GEE_ST_ALPHA, GEE_ST_LEN
from mixedmodels.gee_general_words import (
    ggw_resid_width, ggw_dep_width, ggw_step_work, ggw_resid_leaf, ggw_full_leaf, ggw_dep, ggw_step, ggw_final,
    GG_LAUNCH_WORDS,
)
from mixedmodels.gee_general import (
    GeeGeneral, GeeColumn, gee_general_fit, GG_Y, GG_X, GG_OFF, GG_EXPOSURE, GG_BETA0, GG_WEIGHTS, GG_NEST, GG_BASIS,
    GG_PARAMS, GG_ROBUST, GG_NAIVE, GG_MU, GG_RESID, GG_SCALARS, GG_DEP, GG_LAST, GI_N, GI_P, GI_GROUPS, GI_FAMILY,
    GI_COV, GI_UPDATE_DEP, GI_DDOF, GI_HAS_OFFSET, GI_HAS_EXPOSURE, GI_HAS_WEIGHTS, GI_LEVELS, GI_FREE, GI_SCALE_MODE,
    GD_LEN,
)


# ---------------------------------------------------------------- kernels (each calls one body; none calls another)


def gee_general_resid_kernel(g_count: Int32, family: Int32, cov: Int32, y: WP, x: WP, off: WP, p: Int32, starts: SP,
                             beta: WP, w: WP, weighted: Int32, nest: WP, levels: Int32, ws: WP, wsize: Int32, parts: WP,
                             first: Int32, count: Int32):
    """The leaves first .. first + count - 1, one a thread, each in its thread's workspace."""
    var slot = mmw_gid()
    if slot >= Int(count):
        return
    ggw_resid_leaf(Int(first) + slot, slot, Int(g_count), Int(family), Int(cov), y, x, off, Int(p), starts, beta, w,
                   weighted != 0, nest, Int(levels), ws, Int(wsize), parts)


def gee_general_full_kernel(g_count: Int32, family: Int32, cov: Int32, state: WP, y: WP, x: WP, off: WP, p: Int32,
                            starts: SP, beta: WP, w: WP, weighted: Int32, nest: WP, levels: Int32, dep: WP, meat: Int32,
                            ws: WP, wsize: Int32, max_size: Int32, parts: WP, width: Int32, first: Int32, count: Int32):
    """`gee_general_resid_kernel`'s leaves and workspaces."""
    var slot = mmw_gid()
    if slot >= Int(count):
        return
    ggw_full_leaf(Int(first) + slot, slot, Int(g_count), Int(family), Int(cov), state[unsafe_offset=GEE_ST_ALPHA], y, x,
                  off, Int(p), starts, beta, w, weighted != 0, nest, Int(levels), dep, meat != 0, ws, Int(wsize), Int(max_size),
                  parts, Int(width))


def gee_general_dep_kernel(sums: WP, n: Int32, ddof: Int32, free: Int32, cov: Int32, max_size: Int32, levels: Int32,
                           state: WP, dep: WP):
    if mmw_gid() != 0:
        return
    ggw_dep(sums, Int(n), Int(ddof), Int(free), Int(cov), Int(max_size), Int(levels), state, dep)


def gee_general_step_kernel(tot: WP, p: Int32, basis: WP, free: Int32, beta: WP, work: WP, floats: WP, state: WP):
    if mmw_gid() != 0:
        return
    ggw_step(tot, Int(p), basis, Int(free), beta, work, floats[unsafe_offset=0], state)


def gee_general_final_kernel(last: WP, sums: WP, p: Int32, basis: WP, free: Int32, n: Int32, ddof: Int32, family: Int32,
                             scale_mode: Int32, floats: WP, work: WP, robust: WP, naive: WP, scale: WP, state: WP):
    if mmw_gid() != 0:
        return
    ggw_final(last, sums, Int(p), basis, Int(free), Int(n), Int(ddof), Int(family), Int(scale_mode),
              floats[unsafe_offset=2], floats[unsafe_offset=1], work, robust, naive, scale, state)


# ---------------------------------------------------------------- the column


struct DeviceGee(GeeColumn, Movable):
    """The fit's device buffers, created once."""
    var ctx: DeviceContext
    var g: GeeGeneral
    var leaves: Int
    var block: Int  # the leaves of one launch (mixedmodels/gee_general_words.mojo THE WORKSPACE'S BOUND)
    var y_in: DeviceBuffer[DType.uint64]
    var x_in: DeviceBuffer[DType.uint64]
    var off_in: DeviceBuffer[DType.uint64]
    var starts: DeviceBuffer[DType.int64]
    var y: DeviceBuffer[DType.uint64]
    var x: DeviceBuffer[DType.uint64]
    var off: DeviceBuffer[DType.uint64]
    var w: DeviceBuffer[DType.uint64]
    var nest: DeviceBuffer[DType.uint64]
    var basis: DeviceBuffer[DType.uint64]
    var floats: DeviceBuffer[DType.uint64]
    var beta: DeviceBuffer[DType.uint64]
    var state: DeviceBuffer[DType.uint64]
    var dep: DeviceBuffer[DType.uint64]
    var resid: DeviceBuffer[DType.uint64]
    var parts: DeviceBuffer[DType.uint64]
    var ws: DeviceBuffer[DType.uint64]
    var work: DeviceBuffer[DType.uint64]

    def __init__(out self, ctx: DeviceContext, var g: GeeGeneral) raises:
        var n = g.i[GI_N]
        var p = g.i[GI_P]
        var levels = g.i[GI_LEVELS]
        self.ctx = ctx
        self.leaves = mm_leaf_count(g.i[GI_GROUPS])
        self.starts = ctx.enqueue_create_buffer[DType.int64](g.i[GI_GROUPS] + 1)
        ctx.enqueue_copy(dst_buf=self.starts, src_ptr=mm_sptr(g.starts))
        var order = ctx.enqueue_create_buffer[DType.int64](n)
        ctx.enqueue_copy(dst_buf=order, src_ptr=mm_sptr(g.order))
        self.x_in = mmw_up(ctx, g.a[GG_X], n * p)
        self.y_in = mmw_up(ctx, g.a[GG_Y], n)
        self.off_in = mmw_zeros(ctx, n)
        if mm_offset_device(ctx, self.off_in, F64P(unsafe_from_address=g.a[GG_OFF]), g.i[GI_HAS_OFFSET] != 0,
                            F64P(unsafe_from_address=g.a[GG_EXPOSURE]), g.i[GI_HAS_EXPOSURE] != 0, n):
            raise Error(gee_exposure_text())
        self.y = mmw_gather_device(ctx, self.y_in, 1, order, n)
        self.x = mmw_gather_device(ctx, self.x_in, p, order, n)
        self.off = mmw_gather_device(ctx, self.off_in, 1, order, n)
        var weighted = g.i[GI_HAS_WEIGHTS] != 0
        var w_in = mmw_up(ctx, g.a[GG_WEIGHTS], n if weighted else 0)
        self.w = mmw_gather_device(ctx, w_in, 1, order, n if weighted else 0)
        var nested = g.nested()
        var nest_in = mmw_up(ctx, g.a[GG_NEST], n * levels if nested else 0)
        self.nest = mmw_gather_device(ctx, nest_in, levels, order, n if nested else 0)
        self.basis = mmw_up(ctx, g.a[GG_BASIS], p * g.i[GI_FREE])
        self.floats = mmw_up(ctx, Int(g.f.unsafe_ptr()), GD_LEN)
        self.beta = mmw_up(ctx, g.a[GG_BETA0], p)
        self.state = mmw_zeros(ctx, GEE_ST_LEN)
        self.dep = mmw_zeros(ctx, ggw_dep_width(levels))
        self.resid = mmw_zeros(ctx, self.leaves * ggw_resid_width(levels))
        self.parts = mmw_zeros(ctx, self.leaves * (2 * p * p + p))
        self.block = min(self.leaves, max(GG_LAUNCH_WORDS // g.work(), 1))  # `GeeGeneral` refused a larger workspace
        self.ws = mmw_zeros(ctx, self.block * g.work())
        self.work = mmw_zeros(ctx, ggw_step_work(p))
        ctx.synchronize()  # the uploads and the gathers above read `order`, `w_in`, `nest_in` and the call's lists
        _ = order^
        _ = w_in^
        _ = nest_in^
        self.g = g^

    def dependence(mut self) raises:
        var ctx = self.ctx
        var levels = self.g.i[GI_LEVELS]
        var cov = self.g.i[GI_COV]
        var wsize = Int32(self.g.work())
        for first in range(0, self.leaves, self.block):  # driver-loop: over blocks of leaves (the workspaces' budget)
            var count = min(self.block, self.leaves - first)
            ctx.enqueue_function[gee_general_resid_kernel](
                Int32(self.g.i[GI_GROUPS]), Int32(self.g.i[GI_FAMILY]), Int32(cov), self.y.unsafe_ptr(),
                self.x.unsafe_ptr(), self.off.unsafe_ptr(), Int32(self.g.i[GI_P]), self.starts.unsafe_ptr(),
                self.beta.unsafe_ptr(), self.w.unsafe_ptr(), Int32(self.g.i[GI_HAS_WEIGHTS]), self.nest.unsafe_ptr(),
                Int32(levels), self.ws.unsafe_ptr(), wsize, self.resid.unsafe_ptr(), Int32(first), Int32(count),
                grid_dim=mmw_grid(count), block_dim=MMW_TPB)
        mmw_tree_device(ctx, self.resid, ggw_resid_width(levels), self.leaves)
        if cov != MM_COV_INDEPENDENCE and self.g.i[GI_UPDATE_DEP] != 0:
            ctx.enqueue_function[gee_general_dep_kernel](
                self.resid.unsafe_ptr(), Int32(self.g.i[GI_N]), Int32(self.g.i[GI_DDOF]), Int32(self.g.i[GI_FREE]),
                Int32(cov), Int32(self.g.max_size), Int32(levels), self.state.unsafe_ptr(), self.dep.unsafe_ptr(),
                grid_dim=1, block_dim=1)

    def moments(mut self, meat: Bool) raises:
        var ctx = self.ctx
        var p = self.g.i[GI_P]
        var width = p * p + p + (p * p if meat else 0)
        var wsize = Int32(self.g.work())
        for first in range(0, self.leaves, self.block):  # driver-loop: over blocks of leaves (the workspaces' budget)
            var count = min(self.block, self.leaves - first)
            ctx.enqueue_function[gee_general_full_kernel](
                Int32(self.g.i[GI_GROUPS]), Int32(self.g.i[GI_FAMILY]), Int32(self.g.i[GI_COV]),
                self.state.unsafe_ptr(), self.y.unsafe_ptr(), self.x.unsafe_ptr(), self.off.unsafe_ptr(), Int32(p),
                self.starts.unsafe_ptr(), self.beta.unsafe_ptr(), self.w.unsafe_ptr(),
                Int32(self.g.i[GI_HAS_WEIGHTS]), self.nest.unsafe_ptr(), Int32(self.g.i[GI_LEVELS]),
                self.dep.unsafe_ptr(), Int32(1 if meat else 0), self.ws.unsafe_ptr(), wsize, Int32(self.g.max_size),
                self.parts.unsafe_ptr(), Int32(width), Int32(first), Int32(count),
                grid_dim=mmw_grid(count), block_dim=MMW_TPB)
        mmw_tree_device(ctx, self.parts, width, self.leaves)

    def _state(mut self) raises -> List[Float64]:
        var words = List[Float64](length=GEE_ST_LEN, fill=0.0)
        self.ctx.enqueue_copy(dst_ptr=mm_wptr(words), src_buf=self.state)
        self.ctx.synchronize()
        return words^

    def step(mut self) raises -> List[Float64]:
        self.ctx.enqueue_function[gee_general_step_kernel](
            self.parts.unsafe_ptr(), Int32(self.g.i[GI_P]), self.basis.unsafe_ptr(), Int32(self.g.i[GI_FREE]),
            self.beta.unsafe_ptr(), self.work.unsafe_ptr(), self.floats.unsafe_ptr(), self.state.unsafe_ptr(),
            grid_dim=1, block_dim=1)
        return self._state()

    def finish(mut self) raises -> List[Float64]:
        var ctx = self.ctx
        var n = self.g.i[GI_N]
        var p = self.g.i[GI_P]
        var robust = mmw_zeros(ctx, p * p)
        var naive = mmw_zeros(ctx, p * p)
        var scale = mmw_zeros(ctx, 1)
        var mu = mmw_zeros(ctx, n)
        var resid = mmw_zeros(ctx, n)
        ctx.enqueue_function[gee_general_final_kernel](
            self.parts.unsafe_ptr(), self.resid.unsafe_ptr(), Int32(p), self.basis.unsafe_ptr(),
            Int32(self.g.i[GI_FREE]), Int32(n), Int32(self.g.i[GI_DDOF]), Int32(self.g.i[GI_FAMILY]),
            Int32(self.g.i[GI_SCALE_MODE]), self.floats.unsafe_ptr(), self.work.unsafe_ptr(), robust.unsafe_ptr(),
            naive.unsafe_ptr(), scale.unsafe_ptr(), self.state.unsafe_ptr(), grid_dim=1, block_dim=1)
        ctx.enqueue_function[gee_row_kernel](
            Int32(n), Int32(self.g.i[GI_FAMILY]), self.x_in.unsafe_ptr(), self.off_in.unsafe_ptr(),
            self.y_in.unsafe_ptr(), Int32(p), self.beta.unsafe_ptr(), mu.unsafe_ptr(), resid.unsafe_ptr(),
            grid_dim=mmw_grid(n), block_dim=MMW_TPB)
        var last = self.parts.create_sub_buffer[DType.uint64](0, 2 * p * p + p)  # leaf 0's sums
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[GG_PARAMS]), src_buf=self.beta)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[GG_ROBUST]), src_buf=robust)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[GG_NAIVE]), src_buf=naive)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[GG_SCALARS]), src_buf=scale)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[GG_MU]), src_buf=mu)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[GG_RESID]), src_buf=resid)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[GG_DEP]), src_buf=self.dep)
        ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[GG_LAST]), src_buf=last)
        var state = self._state()
        _ = robust^
        _ = naive^
        _ = scale^
        _ = mu^
        _ = resid^
        _ = last^
        return state^


def gee_general_device(a: List[Int], i: List[Int], f: List[Float64]) raises:
    """MM_NATIVE_OP_GEE_GENERAL on the device column."""
    var ctx = process_ctx[MMW_CTX_SLOT]()
    var g = GeeGeneral(a, i, f)
    var column = DeviceGee(ctx, g.copy())
    gee_general_fit(column, g)
    _ = column^
