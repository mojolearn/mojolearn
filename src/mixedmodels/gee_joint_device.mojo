# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Jacobian of a GEE fit's estimating equations at its answer, on the device column (lane w1116): the bodies of
mixedmodels/gee_joint_words.mojo as kernels (one thread per leaf of groups, the fixed tree's levels, one thread for
the closing body), in the host column's order (mixedmodels/gee_joint.mojo), so the device words equal the host
words. The rows are uploaded and gathered into group order as the fit does (mixedmodels/gee_device.mojo); one
download, the answer's words. Reached only by MM_NATIVE_OP_GEE_JOINT; no fit comes here."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from mixedmodels.common import F64P, MmLayout
from mixedmodels.gee import gee_exposure_text
from mixedmodels.wptr import mm_sptr, mm_addr_w
from mixedmodels.device_common import (
    MMW_TPB, MMW_CTX_SLOT, mmw_gid, mmw_grid, mmw_up, mmw_zeros, mmw_tree_device, mmw_gather_device, _dp,
)
from mixedmodels.reads_device import mm_offset_device
from mixedmodels.gee_words import WP, SP, mmw_leaf_count
from mixedmodels.gee_joint_words import (
    gee_joint_width, gee_joint_work, gee_joint_out, gee_joint_leaf_w, gee_joint_close_w,
)

# ---------------------------------------------------------------- kernels (each calls one body; none calls another)


def gee_joint_kernel(g_count: Int32, family: Int32, cov: Int32, fw: WP, y: WP, x: WP, off: WP, p: Int32, starts: SP,
                     beta: WP, ws: WP, parts: WP, width: Int32, leaves: Int32):
    var leaf = mmw_gid()
    if leaf >= Int(leaves):
        return
    gee_joint_leaf_w(leaf, Int(g_count), Int(family), Int(cov), fw[unsafe_offset=0], y, x, off, Int(p), starts, beta,
                     ws, parts, Int(width))


def gee_joint_close_kernel(tot: WP, p: Int32, n: Int32, ddof: Int32, cov: Int32, max_size: Int32, estimated: Int32,
                           fw: WP, dst: WP):
    if mmw_gid() != 0:
        return
    gee_joint_close_w(tot, Int(p), Int(n), Int(ddof), Int(cov), Int(max_size), estimated != 0, fw[unsafe_offset=0],
                      dst)


# ---------------------------------------------------------------- the driver


def gee_joint_device(y: F64P, x: F64P, offset: F64P, has_offset: Bool, exposure: F64P, has_exposure: Bool, n: Int,
                     p: Int, layout: MmLayout, family: Int, cov: Int, estimated: Bool, ddof: Int,
                     beta: List[Float64], alpha: Float64, dst: Int) raises:
    """mixedmodels/gee_joint.mojo `gee_joint_host` on the device: the same bodies in the same order."""
    var ctx = process_ctx[MMW_CTX_SLOT]()
    var g_count = layout.groups
    var leaves = mmw_leaf_count(g_count)
    var width = gee_joint_width(p)
    var wsize = gee_joint_work(p)
    var fwords: List[Float64] = [alpha]
    var d_starts = ctx.enqueue_create_buffer[DType.int64](g_count + 1)
    ctx.enqueue_copy(dst_buf=d_starts, src_ptr=mm_sptr(layout.starts))
    var d_order = ctx.enqueue_create_buffer[DType.int64](n)
    ctx.enqueue_copy(dst_buf=d_order, src_ptr=mm_sptr(layout.order))
    var d_xin = mmw_up(ctx, Int(x), n * p)
    var d_offin = mmw_zeros(ctx, n)
    if mm_offset_device(ctx, d_offin, offset, has_offset, exposure, has_exposure, n):
        raise Error(gee_exposure_text())
    var d_yin = mmw_up(ctx, Int(y), n)
    var d_y = mmw_gather_device(ctx, d_yin, 1, d_order, n)
    var d_x = mmw_gather_device(ctx, d_xin, p, d_order, n)
    var d_off = mmw_gather_device(ctx, d_offin, 1, d_order, n)
    var d_beta = mmw_up(ctx, Int(beta.unsafe_ptr()), p)
    var d_fw = mmw_up(ctx, Int(fwords.unsafe_ptr()), 1)
    var d_parts = mmw_zeros(ctx, leaves * width)
    var d_ws = mmw_zeros(ctx, leaves * wsize)
    var d_dst = mmw_zeros(ctx, gee_joint_out(p))
    ctx.enqueue_function[gee_joint_kernel](
        Int32(g_count), Int32(family), Int32(cov), _dp(d_fw), _dp(d_y), _dp(d_x), _dp(d_off), Int32(p),
        _dp(d_starts), _dp(d_beta), _dp(d_ws), _dp(d_parts), Int32(width), Int32(leaves),
        grid_dim=mmw_grid(leaves), block_dim=MMW_TPB)
    mmw_tree_device(ctx, d_parts, width, leaves)
    ctx.enqueue_function[gee_joint_close_kernel](
        _dp(d_parts), Int32(p), Int32(n), Int32(ddof), Int32(cov), Int32(layout.max_size),
        Int32(1 if estimated else 0), _dp(d_fw), _dp(d_dst), grid_dim=1, block_dim=1)
    ctx.enqueue_copy(dst_ptr=mm_addr_w(dst), src_buf=d_dst)
    ctx.synchronize()
    # every buffer and host list is read by the queued launches and copies above: named past the last drain
    _ = d_y^
    _ = d_x^
    _ = d_off^
    _ = d_starts^
    _ = d_order^
    _ = d_xin^
    _ = d_offin^
    _ = d_yin^
    _ = d_beta^
    _ = d_fw^
    _ = d_parts^
    _ = d_ws^
    _ = d_dst^
    _ = len(fwords)
    _ = len(layout.starts)
    _ = len(layout.order)
    _ = len(beta)
