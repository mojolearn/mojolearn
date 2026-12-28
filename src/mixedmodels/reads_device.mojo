# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of the rows' fixed linear-predictor part and of the result reads (GPU-gap round, lane cov-nf-b,
2026-12-01): mixedmodels/reads_words.mojo's bodies as kernels (one thread per row, one per row leaf of the flag
count, the fixed tree's levels, one thread per coefficient). One upload of the inputs, one download of the outputs and
of the flag count. No module state beyond the family's one device context."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fold_x_wide import fold_x_wide_fill
from core.neural_context import process_ctx
from core.d64_words import D64_ZERO, dw
from mixedmodels.common import F64P
from mixedmodels.wptr import mm_wptr
from mixedmodels.gee_words import WP
from mixedmodels.device_common import MMW_TPB, MMW_CTX_SLOT, mmw_gid, mmw_grid, mmw_up, mmw_zeros, mmw_tree_device
from mixedmodels.reads_words import (
    mm_offset_row_w, mm_count_leaf_w, mm_count_leaves, mm_predict_row_w, mm_conf_int_w,
)


def mm_offset_kernel(offset: WP, has_offset: Int32, exposure: WP, has_exposure: Int32, dst: WP, flags: WP,
                     n: Int32):
    var i = mmw_gid()
    if i >= Int(n):
        return
    mm_offset_row_w(i, offset, has_offset != 0, exposure, has_exposure != 0, dst, flags)


def mm_count_kernel(n: Int32, flags: WP, parts: WP, leaves: Int32):
    var leaf = mmw_gid()
    if leaf >= Int(leaves):
        return
    mm_count_leaf_w(leaf, Int(n), flags, parts)


def mm_predict_kernel(n: Int32, family: Int32, x: WP, off: WP, p: Int32, beta: WP, mu: WP):
    var i = mmw_gid()
    if i >= Int(n):
        return
    mm_predict_row_w(i, Int(family), x, off, Int(p), beta, mu)


def mm_conf_int_kernel(p: Int32, z: WP, params: WP, bse: WP, dst: WP):
    var k = mmw_gid()
    if k >= Int(p):
        return
    mm_conf_int_w(k, z[unsafe_offset=0], params, bse, dst)


def mm_offset_device(ctx: DeviceContext, dst: DeviceBuffer[DType.uint64], offset: F64P, has_offset: Bool,
                     exposure: F64P, has_exposure: Bool, n: Int) raises -> Bool:
    """dst = offset + log(exposure) of every row, on the device; True when a row's word is not finite (the caller
    refuses a non-positive exposure). One download: the count."""
    var d_offset = mmw_up(ctx, Int(offset), n if has_offset else 0)
    var d_exposure = mmw_up(ctx, Int(exposure), n if has_exposure else 0)
    var d_flags = mmw_zeros(ctx, n)
    var leaves = mm_count_leaves(n)
    var d_parts = mmw_zeros(ctx, leaves)
    ctx.enqueue_function[mm_offset_kernel](d_offset.unsafe_ptr(), Int32(1 if has_offset else 0),
                                           d_exposure.unsafe_ptr(), Int32(1 if has_exposure else 0), dst.unsafe_ptr(),
                                           d_flags.unsafe_ptr(), Int32(n), grid_dim=mmw_grid(n), block_dim=MMW_TPB)
    ctx.enqueue_function[mm_count_kernel](Int32(n), d_flags.unsafe_ptr(), d_parts.unsafe_ptr(), Int32(leaves),
                                          grid_dim=mmw_grid(leaves), block_dim=MMW_TPB)
    mmw_tree_device(ctx, d_parts, 1, leaves)
    var count = List[Float64](length=1, fill=0.0)
    ctx.enqueue_copy(dst_ptr=mm_wptr(count), src_buf=d_parts)
    ctx.synchronize()
    var bad = has_exposure and mm_wptr(count)[unsafe_offset=0] != D64_ZERO
    _ = d_offset^
    _ = d_exposure^
    _ = d_flags^
    _ = d_parts^
    _ = len(count)
    return bad


def mm_predict_device(x: F64P, offset: F64P, has_offset: Bool, exposure: F64P, has_exposure: Bool, n: Int, p: Int,
                      beta: List[Float64], family: Int, mut mu: List[Float64]) raises -> Bool:
    """The predict read on the device: the offsets, the refusal count, the means; False and `mu` written, or True
    (a non-positive exposure: nothing written)."""
    var ctx = process_ctx[MMW_CTX_SLOT]()
    var d_off = mmw_zeros(ctx, n)
    if mm_offset_device(ctx, d_off, offset, has_offset, exposure, has_exposure, n):
        _ = d_off^
        return True
    # host float64 rows, or a slot's float32 rows widened there (lane w833: a negative address, core/fold_x_wide.mojo)
    var slot = Int(x) < 0
    var d_x = mmw_up(ctx, 0 if slot else Int(x), 0 if slot else n * p)
    var narrow = List[DeviceBuffer[DType.float32]]()
    if slot:
        d_x = ctx.enqueue_create_buffer[DType.uint64](max(n * p, 1))
        narrow.append(fold_x_wide_fill(ctx, d_x, Int(x), n * p))
    var d_beta = mmw_up(ctx, Int(beta.unsafe_ptr()), p)
    var d_mu = mmw_zeros(ctx, n)
    ctx.enqueue_function[mm_predict_kernel](Int32(n), Int32(family), d_x.unsafe_ptr(), d_off.unsafe_ptr(), Int32(p),
                                            d_beta.unsafe_ptr(), d_mu.unsafe_ptr(), grid_dim=mmw_grid(n),
                                            block_dim=MMW_TPB)
    mu = List[Float64](length=n if n > 0 else 1, fill=0.0)
    ctx.enqueue_copy(dst_ptr=mm_wptr(mu), src_buf=d_mu)
    ctx.synchronize()
    _ = d_off^
    _ = d_x^
    _ = narrow^
    _ = d_beta^
    _ = d_mu^
    _ = len(beta)
    return False


def mm_conf_int_device(params: F64P, bse: F64P, p: Int, z: Float64) raises -> List[Float64]:
    """The (p, 2) intervals on the device (one thread per coefficient)."""
    var ctx = process_ctx[MMW_CTX_SLOT]()
    var zl: List[Float64] = [z]
    var d_params = mmw_up(ctx, Int(params), p)
    var d_bse = mmw_up(ctx, Int(bse), p)
    var d_z = mmw_up(ctx, Int(zl.unsafe_ptr()), 1)
    var d_out = mmw_zeros(ctx, 2 * p)
    ctx.enqueue_function[mm_conf_int_kernel](Int32(p), d_z.unsafe_ptr(), d_params.unsafe_ptr(), d_bse.unsafe_ptr(),
                                             d_out.unsafe_ptr(), grid_dim=mmw_grid(p), block_dim=MMW_TPB)
    var out = List[Float64](length=2 * p if p > 0 else 1, fill=0.0)
    ctx.enqueue_copy(dst_ptr=mm_wptr(out), src_buf=d_out)
    ctx.synchronize()
    _ = d_params^
    _ = d_bse^
    _ = d_z^
    _ = d_out^
    _ = len(zl)
    return out^
