# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GEE on the device column (GPU-gap round, lane cov-nf-b, 2026-12-01): the pinned schedule of mixedmodels/gee.mojo,
every step a launch of a kernel that calls mixedmodels/gee_words.mojo's body (the same body the host column runs),
so the device words equal the host words.

THE LAUNCHES OF ONE ITERATION. (1) with a dependence parameter: the residual leaves (one thread per leaf of
MM_LEAF_GROUPS groups), the tree levels (one launch per level, one thread per pair), the parameter (one thread);
(2) the B and u leaves, the tree levels; (3) the scoring step (one thread: the p x p Cholesky solve and the update
of beta, both on the device). The driver then reads the four state words (score norm, converged, singular, alpha):
the one download of an iteration, the convergence test of the driver loop. Nothing else crosses: beta, alpha and
every partial stay on the device. After the loop: the residual and B, u, u u' passes once more, the covariances
(one thread), the means and residuals of the input rows (one thread per row), one download of the outputs.

The rows are uploaded once in input order and gathered into group order on the device (`mm_gather_kernel`, one
thread per sorted position). The group layout itself, an integer stable placement of the admitted group codes
(mixedmodels/common.mojo `mm_layout`, serial by nature), is part of admitting the call (UNPACK): it is computed
once per fit on the host, before any arithmetic, and uploaded as two integer arrays (the order and the starts). The device context is this family's one process-lifetime context (core/neural_context.mojo).
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.neural_context import process_ctx
from core.d64_words import D64_ZERO, dw, dv
from mixedmodels.common import F64P, MmLayout
from mixedmodels.gee import GeeFit, MM_COV_INDEPENDENCE, gee_singular_text, gee_exposure_text
from mixedmodels.wptr import mm_wptr, mm_sptr
from mixedmodels.lmm_words import mm_gather_row_w
from mixedmodels.reads_device import mm_offset_device
from mixedmodels.gee_words import (
    WP, SP, gee_resid_leaf_w, gee_full_leaf_w, mmw_tree_pair, mmw_leaf_count, gee_alpha_w, gee_step_w, gee_final_w,
    gee_row_w, GEE_ST_SCORE, GEE_ST_CONVERGED, GEE_ST_SINGULAR, GEE_ST_ALPHA, GEE_ST_LEN,
)

#: Threads per block: a leaf's thread carries a group's scalars and its row loop; a small block keeps occupancy
#: from collapsing on the soft float64 arithmetic (astro's and pkpd's reasoning, every vendor).
comptime MMW_TPB = 64

#: The family's ONE process-lifetime DeviceContext (a context per call exhausts Metal command queues).
comptime MMW_CTX_SLOT = ("MojolearnMixedModelsContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                         else "MojolearnMixedModelsContextFastV1")


@always_inline
def mmw_gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def mmw_grid(units: Int) -> Int:
    return (units + MMW_TPB - 1) // MMW_TPB if units > 0 else 1


# ---------------------------------------------------------------- kernels (each calls one body; none calls another)


def gee_resid_kernel(g_count: Int32, family: Int32, cov: Int32, y: WP, x: WP, off: WP, p: Int32, starts: SP,
                     beta: WP, parts: WP, leaves: Int32):
    var leaf = mmw_gid()
    if leaf >= Int(leaves):
        return
    gee_resid_leaf_w(leaf, Int(g_count), Int(family), Int(cov), y, x, off, Int(p), starts, beta, parts)


def gee_full_kernel(g_count: Int32, family: Int32, cov: Int32, state: WP, y: WP, x: WP, off: WP, p: Int32,
                    starts: SP, beta: WP, meat: Int32, ws: WP, parts: WP, width: Int32, leaves: Int32):
    var leaf = mmw_gid()
    if leaf >= Int(leaves):
        return
    gee_full_leaf_w(leaf, Int(g_count), Int(family), Int(cov), state[GEE_ST_ALPHA], y, x, off, Int(p), starts, beta,
                    meat != 0, ws, parts, Int(width))


def mmw_tree_kernel(parts: WP, width: Int32, leaves: Int32, stride: Int32):
    """One level of the fixed tree: thread t adds leaf 2 s t + s into leaf 2 s t (when it exists)."""
    var i = mmw_gid() * 2 * Int(stride)
    if i + Int(stride) >= Int(leaves):
        return
    mmw_tree_pair(parts, Int(width), i, i + Int(stride))


def gee_alpha_kernel(sums: WP, n: Int32, ddof: Int32, cov: Int32, max_size: Int32, state: WP):
    if mmw_gid() != 0:
        return
    gee_alpha_w(sums, Int(n), Int(ddof), Int(cov), Int(max_size), state)


def gee_step_kernel(tot: WP, p: Int32, beta: WP, work: WP, fw: WP, state: WP):
    if mmw_gid() != 0:
        return
    gee_step_w(tot, Int(p), beta, work, fw[0], state)


def gee_final_kernel(last: WP, sums: WP, p: Int32, n: Int32, ddof: Int32, family: Int32, fw: WP, work: WP,
                     robust: WP, naive: WP, scale: WP, state: WP):
    if mmw_gid() != 0:
        return
    gee_final_w(last, sums, Int(p), Int(n), Int(ddof), Int(family), fw[1], work, robust, naive, scale, state)


def gee_row_kernel(n: Int32, family: Int32, x: WP, off: WP, y: WP, p: Int32, beta: WP, mu: WP, resid: WP):
    var i = mmw_gid()
    if i >= Int(n):
        return
    gee_row_w(i, Int(family), x, off, y, Int(p), beta, mu, resid)


def mm_gather_kernel(src: WP, cols: Int32, order: SP, dst: WP, n: Int32):
    """dst's sorted position k = src's input row order[k] (one thread per position; no arithmetic)."""
    var k = mmw_gid()
    if k >= Int(n):
        return
    mm_gather_row_w(k, src, Int(cols), order, dst)


# ---------------------------------------------------------------- the driver


def mmw_gather_device(ctx: DeviceContext, src: DeviceBuffer[DType.uint64], cols: Int, order: DeviceBuffer[DType.int64],
                      n: Int) raises -> DeviceBuffer[DType.uint64]:
    """The rows of `src` (n x cols, input order) in the layout's order, on the device."""
    var dst = ctx.enqueue_create_buffer[DType.uint64](n * cols if n * cols > 0 else 1)
    ctx.enqueue_function[mm_gather_kernel](src.unsafe_ptr(), Int32(cols), order.unsafe_ptr(), dst.unsafe_ptr(),
                                           Int32(n), grid_dim=mmw_grid(n), block_dim=MMW_TPB)
    return dst^


@always_inline
def mmw_wsrc(address: Int) -> WP:
    return MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


def mmw_up(ctx: DeviceContext, address: Int, count: Int) raises -> DeviceBuffer[DType.uint64]:
    """`count` float64 words from the host address (one word when count is 0)."""
    var buf = ctx.enqueue_create_buffer[DType.uint64](count if count > 0 else 1)
    if count > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=mmw_wsrc(address))
    return buf^


def mmw_zeros(ctx: DeviceContext, count: Int) raises -> DeviceBuffer[DType.uint64]:
    """`count` zero words (+0.0), uploaded from a host list."""
    var host = List[Float64](length=count if count > 0 else 1, fill=0.0)
    var buf = mmw_up(ctx, Int(host.unsafe_ptr()), len(host))
    ctx.synchronize()
    _ = len(host)
    return buf^


def mmw_tree_device(ctx: DeviceContext, parts: DeviceBuffer[DType.uint64], width: Int, leaves: Int) raises:
    """The fixed tree's levels, one launch each (the host's mmw_tree_fold_host, the same pairs)."""
    var stride = 1
    while stride < leaves:  # driver-loop: over the levels of the fixed tree
        var pairs = (leaves + 2 * stride - 1) // (2 * stride)
        ctx.enqueue_function[mmw_tree_kernel](parts.unsafe_ptr(), Int32(width), Int32(leaves), Int32(stride),
                                              grid_dim=mmw_grid(pairs), block_dim=MMW_TPB)
        stride *= 2


def gee_fit_device(y: F64P, x: F64P, offset: F64P, has_offset: Bool, exposure: F64P, has_exposure: Bool, n: Int,
                   p: Int, layout: MmLayout, family: Int, cov: Int, update_dep: Bool, maxiter: Int, ctol: Float64,
                   beta0: List[Float64], ddof: Int, scaling: Float64) raises -> GeeFit:
    """mixedmodels/gee.mojo `gee_fit` on the device: the same bodies in the same order (module note)."""
    var ctx = process_ctx[MMW_CTX_SLOT]()
    var g_count = layout.groups
    var leaves = mmw_leaf_count(g_count)
    var full_width = p * p + p
    var meat_width = 2 * p * p + p
    var wsize = p * p + 4 * p
    var has_dep = cov != MM_COV_INDEPENDENCE
    var fwords: List[Float64] = [ctol, scaling]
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
    var d_beta = mmw_up(ctx, Int(beta0.unsafe_ptr()), p)
    var d_fw = mmw_up(ctx, Int(fwords.unsafe_ptr()), 2)
    var d_state = mmw_zeros(ctx, GEE_ST_LEN)
    var d_rparts = mmw_zeros(ctx, leaves * 3)
    var d_fparts = mmw_zeros(ctx, leaves * meat_width)
    var d_ws = mmw_zeros(ctx, leaves * wsize)
    var d_work = mmw_zeros(ctx, 3 * p * p + p)
    var d_robust = mmw_zeros(ctx, p * p)
    var d_naive = mmw_zeros(ctx, p * p)
    var d_scale = mmw_zeros(ctx, 1)
    var d_mu = mmw_zeros(ctx, n)
    var d_resid = mmw_zeros(ctx, n)
    var state = List[Float64](length=GEE_ST_LEN, fill=0.0)
    var stw = mm_wptr(state)
    var fit = GeeFit()

    for it in range(maxiter):  # driver-loop: over the pinned iterations (each reads the last; serial by nature)
        if has_dep and update_dep:
            ctx.enqueue_function[gee_resid_kernel](
                Int32(g_count), Int32(family), Int32(cov), d_y.unsafe_ptr(), d_x.unsafe_ptr(), d_off.unsafe_ptr(),
                Int32(p), d_starts.unsafe_ptr(), d_beta.unsafe_ptr(), d_rparts.unsafe_ptr(), Int32(leaves),
                grid_dim=mmw_grid(leaves), block_dim=MMW_TPB)
            mmw_tree_device(ctx, d_rparts, 3, leaves)
            ctx.enqueue_function[gee_alpha_kernel](d_rparts.unsafe_ptr(), Int32(n), Int32(ddof), Int32(cov),
                                                   Int32(layout.max_size), d_state.unsafe_ptr(), grid_dim=1,
                                                   block_dim=1)
        ctx.enqueue_function[gee_full_kernel](
            Int32(g_count), Int32(family), Int32(cov), d_state.unsafe_ptr(), d_y.unsafe_ptr(), d_x.unsafe_ptr(),
            d_off.unsafe_ptr(), Int32(p), d_starts.unsafe_ptr(), d_beta.unsafe_ptr(), Int32(0), d_ws.unsafe_ptr(),
            d_fparts.unsafe_ptr(), Int32(full_width), Int32(leaves), grid_dim=mmw_grid(leaves), block_dim=MMW_TPB)
        mmw_tree_device(ctx, d_fparts, full_width, leaves)
        ctx.enqueue_function[gee_step_kernel](d_fparts.unsafe_ptr(), Int32(p), d_beta.unsafe_ptr(),
                                              d_work.unsafe_ptr(), d_fw.unsafe_ptr(), d_state.unsafe_ptr(),
                                              grid_dim=1, block_dim=1)
        ctx.enqueue_copy(dst_ptr=stw, src_buf=d_state)
        ctx.synchronize()
        if stw[GEE_ST_SINGULAR] != D64_ZERO:
            raise Error(gee_singular_text())
        fit.n_iter = it + 1
        fit.score_norm = dv(stw[GEE_ST_SCORE])
        if stw[GEE_ST_CONVERGED] != D64_ZERO:
            fit.converged = True
            break
    ctx.enqueue_function[gee_resid_kernel](
        Int32(g_count), Int32(family), Int32(cov), d_y.unsafe_ptr(), d_x.unsafe_ptr(), d_off.unsafe_ptr(), Int32(p),
        d_starts.unsafe_ptr(), d_beta.unsafe_ptr(), d_rparts.unsafe_ptr(), Int32(leaves), grid_dim=mmw_grid(leaves),
        block_dim=MMW_TPB)
    mmw_tree_device(ctx, d_rparts, 3, leaves)
    if has_dep and update_dep:
        ctx.enqueue_function[gee_alpha_kernel](d_rparts.unsafe_ptr(), Int32(n), Int32(ddof), Int32(cov),
                                               Int32(layout.max_size), d_state.unsafe_ptr(), grid_dim=1, block_dim=1)
    ctx.enqueue_function[gee_full_kernel](
        Int32(g_count), Int32(family), Int32(cov), d_state.unsafe_ptr(), d_y.unsafe_ptr(), d_x.unsafe_ptr(),
        d_off.unsafe_ptr(), Int32(p), d_starts.unsafe_ptr(), d_beta.unsafe_ptr(), Int32(1), d_ws.unsafe_ptr(),
        d_fparts.unsafe_ptr(), Int32(meat_width), Int32(leaves), grid_dim=mmw_grid(leaves), block_dim=MMW_TPB)
    mmw_tree_device(ctx, d_fparts, meat_width, leaves)
    ctx.enqueue_function[gee_final_kernel](
        d_fparts.unsafe_ptr(), d_rparts.unsafe_ptr(), Int32(p), Int32(n), Int32(ddof), Int32(family),
        d_fw.unsafe_ptr(), d_work.unsafe_ptr(), d_robust.unsafe_ptr(), d_naive.unsafe_ptr(), d_scale.unsafe_ptr(),
        d_state.unsafe_ptr(), grid_dim=1, block_dim=1)
    ctx.enqueue_function[gee_row_kernel](
        Int32(n), Int32(family), d_xin.unsafe_ptr(), d_offin.unsafe_ptr(), d_yin.unsafe_ptr(), Int32(p),
        d_beta.unsafe_ptr(), d_mu.unsafe_ptr(), d_resid.unsafe_ptr(), grid_dim=mmw_grid(n), block_dim=MMW_TPB)
    fit.params = List[Float64](length=p if p > 0 else 1, fill=0.0)
    fit.cov_robust = List[Float64](length=p * p if p > 0 else 1, fill=0.0)
    fit.cov_naive = List[Float64](length=p * p if p > 0 else 1, fill=0.0)
    fit.mu = List[Float64](length=n if n > 0 else 1, fill=0.0)
    fit.resid = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var scale = List[Float64](length=1, fill=0.0)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.params), src_buf=d_beta)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.cov_robust), src_buf=d_robust)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.cov_naive), src_buf=d_naive)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.mu), src_buf=d_mu)
    ctx.enqueue_copy(dst_ptr=mm_wptr(fit.resid), src_buf=d_resid)
    ctx.enqueue_copy(dst_ptr=mm_wptr(scale), src_buf=d_scale)
    ctx.enqueue_copy(dst_ptr=stw, src_buf=d_state)
    ctx.synchronize()
    if stw[GEE_ST_SINGULAR] != D64_ZERO:
        raise Error(gee_singular_text())
    fit.scale = scale[0]
    fit.alpha = dv(stw[GEE_ST_ALPHA])
    # every buffer and host list is read by the queued launches and copies above: named past the last drain
    _ = d_y^
    _ = d_x^
    _ = d_off^
    _ = d_starts^
    _ = d_xin^
    _ = d_offin^
    _ = d_yin^
    _ = d_beta^
    _ = d_fw^
    _ = d_state^
    _ = d_rparts^
    _ = d_fparts^
    _ = d_ws^
    _ = d_work^
    _ = d_robust^
    _ = d_naive^
    _ = d_scale^
    _ = d_mu^
    _ = d_resid^
    _ = len(fwords)
    _ = len(state)
    _ = d_order^
    _ = len(layout.starts)
    _ = len(layout.order)
    _ = len(beta0)
    return fit^
