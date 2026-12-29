# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GEE with weights, a constraint, a nested working correlation or a stated scale on the device column (lane w988):
mixedmodels/gee_general.mojo's schedule, every step a launch of a kernel over mixedmodels/gee_general_words.mojo's body.

An iteration: the scaled rows; the residual sums (a thread a block of rows, a thread an element of a group for its blocks, a
thread a leaf), the tree, the dependence parameters (one thread); B and u (a thread an element of a block, and as before),
the tree; the step (one thread); the four state words down, the driver's convergence test. The rows go up once in input
order and are gathered into group order on the device; the covariances, the means and the residuals come down once at the
end. The group layout and the constraint's basis are p-sized or integer admission on the host, as
mixedmodels/gee_device.mojo's.

A NESTED fit (lane w1005) has mixedmodels/gee_nested.mojo's schedule for its sums, B and u: a thread a row, an element or
a group, the groups of a batch side by side, one word down a try at their factors.

HOW LONG A LAUNCH IS. Every step states the cost of a unit, and its launches take MMW_LAUNCH_STEPS operations at most
(mixedmodels/blocks.mojo, which says why), one unit where a unit costs more. The slices move no bit: a unit writes its own
words.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from mixedmodels.common import MmLayout, mm_leaf_count
from mixedmodels.gee import gee_exposure_text
from mixedmodels.wptr import mm_wptr, mm_sptr, mm_addr_w
from mixedmodels.device_common import (
    MMW_TPB, MMW_CTX_SLOT, mmw_gid, mmw_grid, mmw_up, mmw_zeros, mmw_tree_device, mmw_gather_device, _dp,
)
from mixedmodels.reads_device import mm_offset_device
from mixedmodels.gee_device import gee_row_kernel
from mixedmodels.gee_words import WP, SP, GEE_ST_ALPHA, GEE_ST_LEN
from mixedmodels.blocks import MMW_LAUNCH_STEPS
from mixedmodels.gee_general_words import (
    gee_bias_final_w, gee_bias_held, ggw_resid_width, ggw_dep_width, ggw_step_work, ggw_block_unit, ggw_dep, ggw_step, ggw_final, GG_LAUNCH_WORDS,
    GB_RESID_LEAF,
)
from mixedmodels.gee_general import (
    GeeGeneral, gee_general_fit, _f64, GG_Y, GG_X, GG_OFF, GG_EXPOSURE, GG_BETA0, GG_WEIGHTS, GG_NEST, GG_BASIS,
    GG_BIAS, GG_PARAMS, GG_ROBUST, GG_NAIVE, GG_MU, GG_RESID, GG_SCALARS, GG_DEP, GG_LAST, GI_N, GI_P, GI_GROUPS, GI_FAMILY,
    GI_COV, GI_DDOF, GI_HAS_OFFSET, GI_HAS_EXPOSURE, GI_HAS_WEIGHTS, GI_LEVELS, GI_FREE, GI_SCALE_MODE, GD_LEN,
)
from mixedmodels.gee_nested import GeeColumn, GeeStep
from mixedmodels.gee_nested_words import ns_rows_unit, ns_groups_unit, NS_PAIRS
from mixedmodels.gee_project_words import np_unit


# ---------------------------------------------------------------- kernels (each calls one body; none calls another)


def gee_blocks_kernel[STEP: Int](base: Int32, slots: Int32, width: Int32, cov: Int32, state: WP, p: Int32, levels: Int32,
                                 weighted: Int32, meat: Int32, starts: SP, cut: SP, w: WP, scaled: WP, ws: WP, parts: WP,
                                 first: Int64, count: Int32):
    """The units first .. first + count - 1 of a step over the blocks of rows, one a thread."""
    var i = mmw_gid()
    if i >= Int(count):
        return
    ggw_block_unit[STEP](Int(first) + i, Int(base), Int(slots), Int(width), Int(cov), state[unsafe_offset=GEE_ST_ALPHA],
                         Int(p), Int(levels), weighted != 0, meat != 0, starts, cut, w, scaled, ws, parts)


def gee_nested_rows_kernel[STEP: Int](g_count: Int32, family: Int32, y: WP, x: WP, off: WP, p: Int32, starts: SP,
                                      beta: WP, w: WP, weighted: Int32, nest: WP, levels: Int32, scaled: WP, resid: WP,
                                      first: Int64, count: Int32):
    """The rows first .. first + count - 1 of a step of the rows, one a thread."""
    var i = mmw_gid()
    if i >= Int(count):
        return
    ns_rows_unit[STEP](Int(first) + i, Int(g_count), Int(family), y, x, off, Int(p), starts, beta, w, weighted != 0, nest,
                       Int(levels), scaled, resid)


def gee_nested_groups_kernel[STEP: Int](base: Int32, slots: Int32, k0: Int32, meat: Int32, groups: Int32,
                                        leaves: Int32, p: Int32, levels: Int32, weighted: Int32, w: WP, nest: WP,
                                        starts: SP, dep: WP, tab: SP, scaled: WP, ws: WP, status: SP, flag: SP,
                                        parts: WP, first: Int64, count: Int32):
    """The units first .. first + count - 1 of a step of the groups, one a thread."""
    var i = mmw_gid()
    if i >= Int(count):
        return
    ns_groups_unit[STEP](Int(first) + i, Int(base), Int(slots), Int(k0), meat != 0, Int(groups), Int(leaves),
                         Int(p), Int(levels), weighted != 0, w, nest, starts, dep, tab, scaled, ws, status, flag, parts)


def gee_project_kernel[STEP: Int](base: Int32, slots: Int32, k0: Int32, tries: Int32, nearest: Int32, groups: Int32,
                                  levels: Int32, nest: WP, starts: SP, dep: WP, tab: SP, hold: Int64, projected: WP,
                                  ws: WP, status: SP, flag: SP, first: Int64, count: Int32):
    """The units first .. first + count - 1 of a step of the projections, one a thread."""
    var i = mmw_gid()
    if i >= Int(count):
        return
    np_unit[STEP](Int(first) + i, Int(base), Int(slots), Int(k0), Int(tries), nearest != 0, Int(groups), Int(levels), nest,
                  starts, dep, tab, Int(hold), projected, ws, status, flag)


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


def gee_bias_final_kernel(last: WP, p: Int32, floats: WP, dst: WP):
    if mmw_gid() != 0:
        return
    gee_bias_final_w(last, Int(p), floats[unsafe_offset=1], dst)


# ---------------------------------------------------------------- the column


struct DeviceGee(GeeColumn, Movable):
    """The fit's device buffers, created once."""
    var ctx: DeviceContext
    var g: GeeGeneral
    var leaves: Int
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
    var tab: DeviceBuffer[DType.int64]  # Nested's table, else the blocks before each group
    var status: DeviceBuffer[DType.int64]  # Nested: the groups' states and the word of a try
    var flag: DeviceBuffer[DType.int64]
    var scaled: DeviceBuffer[DType.uint64]
    var projected: List[DeviceBuffer[DType.uint64]]  # Nested: the projections' workspace, none until one is made

    def __init__(out self, ctx: DeviceContext, var g: GeeGeneral) raises:
        self.projected = List[DeviceBuffer[DType.uint64]]()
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
        self.ws = ctx.enqueue_create_buffer[DType.uint64](g.words())
        self.work = mmw_zeros(ctx, ggw_step_work(p))
        self.tab = ctx.enqueue_create_buffer[DType.int64](len(g.plan.tab) if nested else len(g.rows.cut))
        ctx.enqueue_copy(dst_buf=self.tab, src_ptr=mm_sptr(g.plan.tab) if nested else mm_sptr(g.rows.cut))
        self.status = ctx.enqueue_create_buffer[DType.int64](g.i[GI_GROUPS] if nested else 1)
        self.flag = ctx.enqueue_create_buffer[DType.int64](1)
        self.scaled = ctx.enqueue_create_buffer[DType.uint64](n * (p + 1))
        ctx.synchronize()  # the uploads and the gathers above read `order`, `w_in`, `nest_in` and the call's lists
        _ = order^
        _ = w_in^
        _ = nest_in^
        self.g = g^

    def blocks[STEP: Int](mut self, step: GeeStep) raises:
        var most = max(MMW_LAUNCH_STEPS // max(step.cost, 1), 1)
        for first in range(0, step.units, most):  # driver-loop: over the slices of a step (a launch's length)
            var count = min(most, step.units - first)
            self.ctx.enqueue_function[gee_blocks_kernel[STEP]](
                Int32(step.base), Int32(step.slots), Int32(step.width), Int32(self.g.i[GI_COV]), _dp(self.state),
                Int32(self.g.i[GI_P]), Int32(self.g.i[GI_LEVELS]), Int32(self.g.i[GI_HAS_WEIGHTS]),
                Int32(1 if step.meat else 0), _dp(self.starts), _dp(self.tab), _dp(self.w), _dp(self.scaled), _dp(self.ws),
                _dp(self.resid) if STEP == GB_RESID_LEAF else _dp(self.parts), Int64(first), Int32(count),
                grid_dim=mmw_grid(count), block_dim=MMW_TPB)

    def nested[STEP: Int](mut self, step: GeeStep) raises:
        var most = max(MMW_LAUNCH_STEPS // max(step.cost, 1), 1)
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
                    Int32(step.base), Int32(step.slots), Int32(step.k0), Int32(1 if step.meat else 0), groups,
                    Int32(self.leaves), p, levels, weighted, _dp(self.w), _dp(self.nest), _dp(self.starts),
                    _dp(self.dep), _dp(self.tab), _dp(self.scaled), _dp(self.ws), _dp(self.status), _dp(self.flag),
                    _dp(self.parts), Int64(first), Int32(count), grid_dim=mmw_grid(count), block_dim=MMW_TPB)

    def project[STEP: Int](mut self, step: GeeStep) raises:
        var hold = self.g.plan.words
        if len(self.projected) == 0:  # the first projection of a fit; every word is written before it is read
            self.projected.append(self.ctx.enqueue_create_buffer[DType.uint64](4 * hold))
        var most = max(MMW_LAUNCH_STEPS // max(step.cost, 1), 1)
        for first in range(0, step.units, most):  # driver-loop: over the slices of a step (a launch's length)
            var count = min(most, step.units - first)
            self.ctx.enqueue_function[gee_project_kernel[STEP]](
                Int32(step.base), Int32(step.slots), Int32(step.k0), Int32(step.tries), Int32(1 if step.meat else 0),
                Int32(self.g.i[GI_GROUPS]), Int32(self.g.i[GI_LEVELS]), _dp(self.nest), _dp(self.starts), _dp(self.dep),
                _dp(self.tab), Int64(hold), _dp(self.projected[0]), _dp(self.ws), _dp(self.status), _dp(self.flag),
                Int64(first), Int32(count), grid_dim=mmw_grid(count), block_dim=MMW_TPB)

    def unfactored(mut self) raises -> Bool:
        var word: List[Int] = [0]
        self.ctx.enqueue_copy(dst_ptr=mm_sptr(word), src_buf=self.flag)
        self.ctx.synchronize()
        return word[0] != 0

    def fold_residuals(mut self) raises:
        mmw_tree_device(self.ctx, self.resid, ggw_resid_width(self.g.i[GI_LEVELS]),
                        self.g.i[GI_N] if self.g.nested() else self.leaves)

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

    def hold_total(mut self) raises:
        # (after `finish`'s wait: no queued launch reads the buffer this one replaces)
        var p = self.g.i[GI_P]
        var r = self.g.i[GI_FREE]
        var total = self.ctx.enqueue_create_buffer[DType.uint64](gee_bias_held(p, r, self.leaves))
        var b = self.parts.create_sub_buffer[DType.uint64](0, p * p)
        var held = total.create_sub_buffer[DType.uint64](0, p * p)
        self.ctx.enqueue_copy(dst_buf=held, src_buf=b)
        if r < p:
            var basis = total.create_sub_buffer[DType.uint64](p * p, p * r)
            self.ctx.enqueue_copy(dst_buf=basis, src_buf=self.basis)
            self.ctx.synchronize()
            _ = basis^
        self.ctx.synchronize()
        _ = b^
        _ = held^
        self.w = total^

    def finish_bias(mut self) raises:
        var p = self.g.i[GI_P]
        var cov = mmw_zeros(self.ctx, p * p)
        self.ctx.enqueue_function[gee_bias_final_kernel](_dp(self.parts), Int32(p), _dp(self.floats), _dp(cov),
                                                         grid_dim=1, block_dim=1)
        self.ctx.enqueue_copy(dst_ptr=mm_addr_w(self.g.a[GG_BIAS]), src_buf=cov)
        self.ctx.synchronize()
        _ = cov^


def gee_general_device(a: List[Int], i: List[Int], f: List[Float64], known: MmLayout) raises:
    """MM_NATIVE_OP_GEE_GENERAL on the device column (`known`: `GeeGeneral`'s)."""
    var ctx = process_ctx[MMW_CTX_SLOT]()
    var g = GeeGeneral(a, i, f, GG_LAUNCH_WORDS, known)
    var column = DeviceGee(ctx, g.copy())
    gee_general_fit(column, g)
    _ = column^
