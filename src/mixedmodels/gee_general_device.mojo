# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GEE with weights, a constraint, a nested working correlation or a stated scale on the device column (lane w988):
mixedmodels/gee_general.mojo's schedule, every step a launch of a kernel over mixedmodels/gee_general_words.mojo's body.

An iteration: the residual leaves, the tree, the dependence parameters (one thread); the B and u leaves, the tree; the
step (one thread); the four state words down, the driver's convergence test. The rows go up once in input order and are
gathered into group order on the device; the covariances, the means and the residuals come down once at the end. The
group layout and the constraint's basis are p-sized or integer admission on the host, as mixedmodels/gee_device.mojo's.

A NESTED fit (lane w1005) has mixedmodels/gee_nested.mojo's schedule for its sums, B and u: a thread a row, an element or
a group, the groups of a batch side by side, one word down a try at their factors.

HOW LONG A LAUNCH IS. macOS ends a launch that holds the GPU for seconds. A nested step states the cost of a unit, and
its launches take NS_LAUNCH_STEPS float64 operations at most (one unit where a unit costs more: the longest is a row's
or a column's length, some thousands). On Apple an operation is a software double, some hundred integer instructions, so
2^25 of them are a few 10^9 instructions over all the threads: far below a second on the smallest supported GPU. Elsewhere
the launch is work for a hundred times its own overhead. The slices move no bit: a unit writes its own words.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from mixedmodels.common import mm_leaf_count
from mixedmodels.gee import gee_exposure_text
from mixedmodels.wptr import mm_wptr, mm_sptr, mm_addr_w
from mixedmodels.device_common import (
    MMW_TPB, MMW_CTX_SLOT, mmw_gid, mmw_grid, mmw_up, mmw_zeros, mmw_tree_device, mmw_gather_device, _dp,
)
from mixedmodels.reads_device import mm_offset_device
from mixedmodels.gee_device import gee_row_kernel
from mixedmodels.gee_words import WP, SP, GEE_ST_ALPHA, GEE_ST_LEN
from mixedmodels.gee_general_words import (
    ggw_resid_width, ggw_dep_width, ggw_step_work, ggw_resid_leaf, ggw_full_leaf, ggw_dep, ggw_step, ggw_final,
    GG_LAUNCH_WORDS,
)
from mixedmodels.gee_general import (
    GeeGeneral, gee_general_fit, _f64, GG_Y, GG_X, GG_OFF, GG_EXPOSURE, GG_BETA0, GG_WEIGHTS, GG_NEST, GG_BASIS,
    GG_PARAMS, GG_ROBUST, GG_NAIVE, GG_MU, GG_RESID, GG_SCALARS, GG_DEP, GG_LAST, GI_N, GI_P, GI_GROUPS, GI_FAMILY,
    GI_COV, GI_DDOF, GI_HAS_OFFSET, GI_HAS_EXPOSURE, GI_HAS_WEIGHTS, GI_LEVELS, GI_FREE, GI_SCALE_MODE, GD_LEN,
)
from mixedmodels.gee_nested import GeeColumn, NestedStep
from mixedmodels.gee_nested_words import ns_rows_unit, ns_groups_unit, NS_PAIRS

#: the float64 operations of one launch of a nested step (module note, HOW LONG A LAUNCH IS)
comptime NS_LAUNCH_STEPS = 1 << 25


# ---------------------------------------------------------------- kernels (each calls one body; none calls another)


def gee_general_resid_kernel(g_count: Int32, family: Int32, y: WP, x: WP, off: WP, p: Int32, starts: SP, beta: WP, w: WP,
                             weighted: Int32, levels: Int32, parts: WP, leaves: Int32):
    var leaf = mmw_gid()
    if leaf >= Int(leaves):
        return
    ggw_resid_leaf(leaf, Int(g_count), Int(family), y, x, off, Int(p), starts, beta, w, weighted != 0, Int(levels), parts)


def gee_general_full_kernel(g_count: Int32, family: Int32, cov: Int32, state: WP, y: WP, x: WP, off: WP, p: Int32,
                            starts: SP, beta: WP, w: WP, weighted: Int32, meat: Int32, ws: WP, wsize: Int32,
                            max_size: Int32, parts: WP, width: Int32, first: Int32, count: Int32):
    """The leaves first .. first + count - 1, one a thread, each in its thread's workspace."""
    var slot = mmw_gid()
    if slot >= Int(count):
        return
    ggw_full_leaf(Int(first) + slot, slot, Int(g_count), Int(family), Int(cov), state[unsafe_offset=GEE_ST_ALPHA], y, x,
                  off, Int(p), starts, beta, w, weighted != 0, meat != 0, ws, Int(wsize), Int(max_size), parts, Int(width))


def gee_nested_rows_kernel[STEP: Int](g_count: Int32, family: Int32, y: WP, x: WP, off: WP, p: Int32, starts: SP,
                                      beta: WP, w: WP, weighted: Int32, nest: WP, levels: Int32, scaled: WP, resid: WP,
                                      first: Int64, count: Int32):
    """The rows first .. first + count - 1 of a step of the rows, one a thread."""
    var i = mmw_gid()
    if i >= Int(count):
        return
    ns_rows_unit[STEP](Int(first) + i, Int(g_count), Int(family), y, x, off, Int(p), starts, beta, w, weighted != 0, nest,
                       Int(levels), scaled, resid)


def gee_nested_groups_kernel[STEP: Int](base: Int32, slots: Int32, k0: Int32, halved: Int32, meat: Int32, groups: Int32,
                                        leaves: Int32, p: Int32, levels: Int32, weighted: Int32, w: WP, nest: WP,
                                        starts: SP, dep: WP, tab: SP, scaled: WP, ws: WP, status: SP, flag: SP,
                                        parts: WP, first: Int64, count: Int32):
    """The units first .. first + count - 1 of a step of the groups, one a thread."""
    var i = mmw_gid()
    if i >= Int(count):
        return
    ns_groups_unit[STEP](Int(first) + i, Int(base), Int(slots), Int(k0), Int(halved), meat != 0, Int(groups), Int(leaves),
                         Int(p), Int(levels), weighted != 0, w, nest, starts, dep, tab, scaled, ws, status, flag, parts)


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
    var tab: DeviceBuffer[DType.int64]  # Nested: the table, the groups' states, the word of a try, the scaled rows
    var status: DeviceBuffer[DType.int64]
    var flag: DeviceBuffer[DType.int64]
    var scaled: DeviceBuffer[DType.uint64]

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
        if mm_offset_device(ctx, self.off_in, _f64(g.a[GG_OFF]), g.i[GI_HAS_OFFSET] != 0, _f64(g.a[GG_EXPOSURE]),
                            g.i[GI_HAS_EXPOSURE] != 0, n):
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
        self.floats = ctx.enqueue_create_buffer[DType.uint64](GD_LEN)
        ctx.enqueue_copy(dst_buf=self.floats, src_ptr=mm_wptr(g.f))
        self.beta = mmw_up(ctx, g.a[GG_BETA0], p)
        self.state = mmw_zeros(ctx, GEE_ST_LEN)
        self.dep = mmw_zeros(ctx, ggw_dep_width(levels))
        self.parts = mmw_zeros(ctx, self.leaves * (2 * p * p + p))
        # a partial of the residual sums a leaf, or a row; every word is written before it is read
        self.resid = ctx.enqueue_create_buffer[DType.uint64]((n if nested else self.leaves) * ggw_resid_width(levels))
        self.block = min(self.leaves, max(GG_LAUNCH_WORDS // g.work(), 1))  # `GeeGeneral` refused a larger workspace
        self.ws = ctx.enqueue_create_buffer[DType.uint64](g.plan.words if nested else self.block * g.work())
        self.work = mmw_zeros(ctx, ggw_step_work(p))
        self.tab = ctx.enqueue_create_buffer[DType.int64](len(g.plan.tab) if nested else 1)
        if nested:
            ctx.enqueue_copy(dst_buf=self.tab, src_ptr=mm_sptr(g.plan.tab))
        self.status = ctx.enqueue_create_buffer[DType.int64](g.i[GI_GROUPS] if nested else 1)
        self.flag = ctx.enqueue_create_buffer[DType.int64](1)
        self.scaled = ctx.enqueue_create_buffer[DType.uint64](n * (p + 1) if nested else 1)
        ctx.synchronize()  # the uploads and the gathers above read `order`, `w_in`, `nest_in` and the call's lists
        _ = order^
        _ = w_in^
        _ = nest_in^
        self.g = g^

    def residuals(mut self) raises:
        var levels = self.g.i[GI_LEVELS]
        self.ctx.enqueue_function[gee_general_resid_kernel](
            Int32(self.g.i[GI_GROUPS]), Int32(self.g.i[GI_FAMILY]), _dp(self.y), _dp(self.x), _dp(self.off),
            Int32(self.g.i[GI_P]), _dp(self.starts), _dp(self.beta), _dp(self.w), Int32(self.g.i[GI_HAS_WEIGHTS]),
            Int32(levels), _dp(self.resid), Int32(self.leaves), grid_dim=mmw_grid(self.leaves), block_dim=MMW_TPB)
        mmw_tree_device(self.ctx, self.resid, ggw_resid_width(levels), self.leaves)

    def moments(mut self, meat: Bool) raises:
        var p = self.g.i[GI_P]
        var width = p * p + p + (p * p if meat else 0)
        for first in range(0, self.leaves, self.block):  # driver-loop: over blocks of leaves (the workspaces' budget)
            var count = min(self.block, self.leaves - first)
            self.ctx.enqueue_function[gee_general_full_kernel](
                Int32(self.g.i[GI_GROUPS]), Int32(self.g.i[GI_FAMILY]), Int32(self.g.i[GI_COV]), _dp(self.state),
                _dp(self.y), _dp(self.x), _dp(self.off), Int32(p), _dp(self.starts), _dp(self.beta), _dp(self.w),
                Int32(self.g.i[GI_HAS_WEIGHTS]), Int32(1 if meat else 0), _dp(self.ws), Int32(self.g.work()),
                Int32(self.g.max_size), _dp(self.parts), Int32(width), Int32(first), Int32(count),
                grid_dim=mmw_grid(count), block_dim=MMW_TPB)
        self.fold_leaves(width)

    def nested[STEP: Int](mut self, step: NestedStep) raises:
        var most = max(NS_LAUNCH_STEPS // max(step.cost, 1), 1)
        var groups = Int32(self.g.i[GI_GROUPS])
        var p = Int32(self.g.i[GI_P])
        var levels = Int32(self.g.i[GI_LEVELS])
        var weighted = Int32(self.g.i[GI_HAS_WEIGHTS])
        for first in range(step.first, step.units, most):  # driver-loop: over the slices of a step (a launch's length)
            var count = min(most, step.units - first)
            comptime if STEP <= NS_PAIRS:
                self.ctx.enqueue_function[gee_nested_rows_kernel[STEP]](
                    groups, Int32(self.g.i[GI_FAMILY]), _dp(self.y), _dp(self.x), _dp(self.off), p, _dp(self.starts),
                    _dp(self.beta), _dp(self.w), weighted, _dp(self.nest), levels, _dp(self.scaled), _dp(self.resid),
                    Int64(first), Int32(count), grid_dim=mmw_grid(count), block_dim=MMW_TPB)
            else:
                self.ctx.enqueue_function[gee_nested_groups_kernel[STEP]](
                    Int32(step.base), Int32(step.slots), Int32(step.k0), Int32(step.halved),
                    Int32(1 if step.meat else 0), groups, Int32(self.leaves), p, levels, weighted, _dp(self.w),
                    _dp(self.nest), _dp(self.starts), _dp(self.dep), _dp(self.tab), _dp(self.scaled), _dp(self.ws),
                    _dp(self.status), _dp(self.flag), _dp(self.parts), Int64(first), Int32(count),
                    grid_dim=mmw_grid(count), block_dim=MMW_TPB)

    def unfactored(mut self) raises -> Bool:
        var word: List[Int] = [0]
        self.ctx.enqueue_copy(dst_ptr=mm_sptr(word), src_buf=self.flag)
        self.ctx.synchronize()
        return word[0] != 0

    def fold_rows(mut self) raises:
        mmw_tree_device(self.ctx, self.resid, ggw_resid_width(self.g.i[GI_LEVELS]), self.g.i[GI_N])

    def fold_leaves(mut self, width: Int) raises:
        mmw_tree_device(self.ctx, self.parts, width, self.leaves)

    def parameters(mut self) raises:
        self.ctx.enqueue_function[gee_general_dep_kernel](
            _dp(self.resid), Int32(self.g.i[GI_N]), Int32(self.g.i[GI_DDOF]), Int32(self.g.i[GI_FREE]),
            Int32(self.g.i[GI_COV]), Int32(self.g.max_size), Int32(self.g.i[GI_LEVELS]), _dp(self.state), _dp(self.dep),
            grid_dim=1, block_dim=1)

    def _state(mut self) raises -> List[Float64]:
        var words = List[Float64](length=GEE_ST_LEN, fill=0.0)
        self.ctx.enqueue_copy(dst_ptr=mm_wptr(words), src_buf=self.state)
        self.ctx.synchronize()
        return words^

    def step(mut self) raises -> List[Float64]:
        self.ctx.enqueue_function[gee_general_step_kernel](
            _dp(self.parts), Int32(self.g.i[GI_P]), _dp(self.basis), Int32(self.g.i[GI_FREE]), _dp(self.beta),
            _dp(self.work), _dp(self.floats), _dp(self.state), grid_dim=1, block_dim=1)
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
            _dp(self.parts), _dp(self.resid), Int32(p), _dp(self.basis), Int32(self.g.i[GI_FREE]), Int32(n),
            Int32(self.g.i[GI_DDOF]), Int32(self.g.i[GI_FAMILY]), Int32(self.g.i[GI_SCALE_MODE]), _dp(self.floats),
            _dp(self.work), _dp(robust), _dp(naive), _dp(scale), _dp(self.state), grid_dim=1, block_dim=1)
        ctx.enqueue_function[gee_row_kernel](
            Int32(n), Int32(self.g.i[GI_FAMILY]), _dp(self.x_in), _dp(self.off_in), _dp(self.y_in), Int32(p),
            _dp(self.beta), _dp(mu), _dp(resid), grid_dim=mmw_grid(n), block_dim=MMW_TPB)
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
    var g = GeeGeneral(a, i, f, GG_LAUNCH_WORDS)
    var column = DeviceGee(ctx, g.copy())
    gee_general_fit(column, g)
    _ = column^
