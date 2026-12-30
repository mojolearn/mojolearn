# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The gradient and the Hessian of MixedGLM's Laplace objective in (beta, theta) at a fit's answer, on the device
column (lane w1116): mixedmodels/curvature.mojo's schedule over mixedmodels/glmm_device.mojo's own evaluation
(`glmm_eval_device`: the fit's kernels, one objective word downloaded a value), with the rows uploaded and gathered
as the fit does. The host column is mixedmodels/glmm_curvature.mojo: the same schedule over the same words. Reached
only by MM_NATIVE_OP_GLMM_CURVATURE; no fit comes here and no kernel is added."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from mixedmodels.common import F64P, I32P, MmLayout
from mixedmodels.wptr import mm_sptr
from mixedmodels.device_common import MMW_CTX_SLOT, mmw_up, mmw_gather_device
from mixedmodels.glmm_device import GlmmDevice, glmm_eval_device
from mixedmodels.glmm_curvature import glmm_curvature_text
from mixedmodels.curvature import MmCurvature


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
