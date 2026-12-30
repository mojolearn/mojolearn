# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The gradient and the Hessian of MixedGLM's Laplace objective in (beta, theta) at a fit's answer, on the device
column (lane w1116; analytic since lane w1116c), with the rows uploaded and gathered as the fit does. The host column
is mixedmodels/glmm_curvature.mojo, whose module note says the two forms: the ANALYTIC derivatives (one evaluation by
the fit's kernels, then `glmm_deriv_kernel`, one thread a GROUP, then `glmm_deriv_column_kernel`, one thread a
(group, direction), over mixedmodels/glmm_deriv_words.mojo's body, and the fixed tree over the groups), and the
central differences of mixedmodels/curvature.mojo's schedule over the fit's own evaluation (the cross-check's step
alone). Reached only by MM_NATIVE_OP_GLMM_CURVATURE; no fit comes here."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from mixedmodels.common import F64P, I32P, MmLayout, mm_inf
from mixedmodels.wptr import mm_sptr, mm_wptr
from mixedmodels.gee_words import WP, SP
from mixedmodels.device_common import (
    MMW_TPB, MMW_CTX_SLOT, mmw_gid, mmw_grid, mmw_up, mmw_zeros, mmw_tree_device, mmw_gather_device, _dp,
)
from mixedmodels.glmm_device import GlmmDevice, glmm_eval_device
from mixedmodels.glmm_curvature import glmm_curvature_text, glmm_deriv_publish
from mixedmodels.glmm_deriv_words import (
    glmm_deriv_gradient_unit_w, glmm_deriv_column_unit_w, glmm_deriv_width, glmm_deriv_group_words,
    glmm_deriv_col_words, glmm_deriv_row_words, glmm_deriv_drow_words,
)
from mixedmodels.curvature import MmCurvature


def glmm_deriv_kernel(g_count: Int32, family: Int32, y: WP, x: WP, z: WP, p: Int32, q: Int32, starts: SP, xb: WP,
                      zl: WP, modes: WP, rows: WP, ws: WP, parts: WP):
    """STAGE A, one GROUP a thread (lane w1121; it was a leaf of 32 groups): mixedmodels/glmm_deriv_words.mojo
    `glmm_deriv_gradient_unit_w`, the host column's body."""
    glmm_deriv_gradient_unit_w(mmw_gid(), Int(g_count), Int(family), y, x, z, Int(p), Int(q), starts, xb, zl, modes,
                               rows, ws, parts)


def glmm_deriv_column_kernel(g_count: Int32, n: Int32, x: WP, z: WP, p: Int32, q: Int32, starts: SP, zl: WP,
                             modes: WP, rows: WP, drows: WP, gws: WP, ws: WP, parts: WP):
    """STAGE B, one (GROUP, DIRECTION) a thread (lane w1121): mixedmodels/glmm_deriv_words.mojo
    `glmm_deriv_column_unit_w`, the host column's body. Launched after the stage A launch, which leaves this one's
    factor, w and row words."""
    glmm_deriv_column_unit_w(mmw_gid(), Int(g_count), Int(n), x, z, Int(p), Int(q), starts, zl, modes, rows, drows,
                             gws, ws, parts)


def glmm_curvature_device(y: F64P, x: F64P, z: F64P, codes: I32P, n: Int, p: Int, q: Int, layout: MmLayout,
                          family: Int, point: List[Float64], step: Float64, dst: Int) raises:
    """mixedmodels/glmm_curvature.mojo `glmm_curvature_host` on the device: the same schedule, each value by the fit's
    kernels."""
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
    if step > 0.0:
        # the cross-check form (mixedmodels/glmm_curvature.mojo, the module note): no product call passes a step. A
        # model with long groups is answered by the analytic body below (that file's LONG GROUPS: its evaluation
        # leaves the same xb, Z L and modes on the device)
        var differences = MmCurvature(point, step, True)
        while not differences.done():  # driver-loop: over the schedule's evaluations (serial by nature; each on the device)
            var trial = differences.trial.copy()
            glmm_eval_device(ctx, b, trial, family, g_count, p, q, ev)
            differences.tell(ev[0])
        # every buffer and host list is read by the queued launches and copies above: named past the last drain
        _ = d_order^
        _ = d_yin^
        _ = d_xin^
        _ = d_zin^
        _ = d_codes^
        _ = b^
        _ = len(layout.starts)
        _ = len(layout.order)
        if not differences.finite:
            raise Error(glmm_curvature_text())
        differences.publish(dst)
        return
    # THE ANALYTIC DERIVATIVES: the objective at the point (its kernels leave xb, Z L and the modes on the device),
    # then one thread a GROUP and one thread a (group, direction) (mixedmodels/glmm_deriv_words.mojo, the body the
    # host column runs) and the fixed tree over the groups
    glmm_eval_device(ctx, b, point, family, g_count, p, q, ev)
    var k = len(point)
    var groups = max(g_count, 1)
    var columns = groups * k
    var width = glmm_deriv_width(p, q)
    var d_rows = mmw_zeros(ctx, max(n, 1) * glmm_deriv_row_words(q))
    var d_drows = mmw_zeros(ctx, max(n * k, 1) * glmm_deriv_drow_words(q))
    var d_work = mmw_zeros(ctx, groups * glmm_deriv_group_words(q))
    var d_cwork = mmw_zeros(ctx, max(columns, 1) * glmm_deriv_col_words(q))
    var d_parts = mmw_zeros(ctx, groups * width)
    ctx.enqueue_function[glmm_deriv_kernel](
        Int32(g_count), Int32(family), _dp(b.y), _dp(b.x), _dp(b.z), Int32(p), Int32(q), _dp(b.starts), _dp(b.xb),
        _dp(b.zl), _dp(b.modes), _dp(d_rows), _dp(d_work), _dp(d_parts),
        grid_dim=mmw_grid(groups), block_dim=MMW_TPB)
    ctx.enqueue_function[glmm_deriv_column_kernel](
        Int32(g_count), Int32(n), _dp(b.x), _dp(b.z), Int32(p), Int32(q), _dp(b.starts), _dp(b.zl), _dp(b.modes),
        _dp(d_rows), _dp(d_drows), _dp(d_work), _dp(d_cwork), _dp(d_parts),
        grid_dim=mmw_grid(columns), block_dim=MMW_TPB)
    mmw_tree_device(ctx, d_parts, width, groups)
    var parts = List[Float64](length=groups * width, fill=0.0)
    ctx.enqueue_copy(dst_ptr=mm_wptr(parts), src_buf=d_parts)
    ctx.synchronize()
    # every buffer and host list is read by the queued launches and copies above: named past the last drain
    _ = d_order^
    _ = d_yin^
    _ = d_xin^
    _ = d_zin^
    _ = d_codes^
    _ = d_rows^
    _ = d_drows^
    _ = d_work^
    _ = d_cwork^
    _ = d_parts^
    _ = b^
    _ = len(layout.starts)
    _ = len(layout.order)
    if not (ev[0] < mm_inf()):
        raise Error(glmm_curvature_text())
    glmm_deriv_publish(parts, k, dst)
