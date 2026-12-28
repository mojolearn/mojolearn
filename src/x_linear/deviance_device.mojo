# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""XL_OP_DEVIANCE on the device: the bodies of x_linear/deviance.mojo as kernels, the same leaves and the same tree fold as
the host column (x_linear/deviance_host.mojo), so the same eight words. Nothing per row comes home."""
from core.fold_x_device import fold_x_fill
from core.d64_words import dw
from max.gpu.host import DeviceContext, DeviceBuffer
from x_decomp.ops import FP
from x_linear.deviance import (
    deviance_family, deviance_floor, deviance_leaf, deviance_mean_leaf, DEV_SQUARE, DEV_POISSON, DEV_GAMMA, DEV_POWER,
)
from x_linear.device import (
    linear_ctx, decision_kernel, hits_weight_fold_kernel, PS_TPB, _ps_gid, _ps_blocks, _decision_wb, _decision_status,
    _decision_status_home,
)
from x_linear.dispatch import LINK_IDENTITY
from x_metrics.wsum import wsum_blocks, wsum_fold_units


def deviance_mean_kernel(y: FP, w: FP, weighted: Int32, floor: Int32, n: Int32, nb: Int32, slots: FP):
    """Thread b: leaf b of the null model's mean (`deviance_mean_leaf`)."""
    var b = _ps_gid()
    if b < Int(nb):
        deviance_mean_leaf(b, y, w, Int(weighted) != 0, Int(floor), Int(n), slots)


def deviance_leaf_kernel[family: Int, log_link: Bool](eta: FP, y: FP, w: FP, weighted: Int32, n: Int32, nb: Int32,
                                                      power_low: UInt32, power_high: UInt32, means: FP, slots: FP):
    """Thread b: leaf b of the two deviances (`deviance_leaf`; the power's float64 word in two halves)."""
    var b = _ps_gid()
    if b < Int(nb):
        var power = (UInt64(power_high) << UInt64(32)) | UInt64(power_low)
        deviance_leaf[family, log_link](b, eta, y, w, Int(weighted) != 0, Int(n), power, means, slots)


def _fold(ctx: DeviceContext, mut slots: DeviceBuffer[DType.float32], nb: Int) raises:
    """The leaves' tree fold into slot 0, one launch a level."""
    var at = slots.unsafe_ptr()
    var stride = 1
    while stride < nb:  # driver-loop: over the levels of the leaves' tree fold (one launch each, no wait)
        ctx.enqueue_function[hits_weight_fold_kernel](
            at, Int32(stride), Int32(nb), grid_dim=_ps_blocks(wsum_fold_units(nb, stride)), block_dim=PS_TPB,
        )
        stride *= 2


def _leaves[family: Int](ctx: DeviceContext, log_link: Bool, mut eta: DeviceBuffer[DType.float32],
                         mut y: DeviceBuffer[DType.float32], mut w: DeviceBuffer[DType.float32], weighted: Bool, n: Int,
                         nb: Int, power: Float64, mut means: DeviceBuffer[DType.float32],
                         mut slots: DeviceBuffer[DType.float32]) raises:
    """One launch of the family's leaves under its link."""
    var word = dw(power)
    var low = UInt32(word & UInt64(0xFFFFFFFF))
    var high = UInt32(word >> UInt64(32))
    var given = Int32(1) if weighted else Int32(0)
    if log_link:
        ctx.enqueue_function[deviance_leaf_kernel[family, True]](
            eta.unsafe_ptr(), y.unsafe_ptr(), w.unsafe_ptr(), given, Int32(n), Int32(nb), low, high, means.unsafe_ptr(),
            slots.unsafe_ptr(), grid_dim=_ps_blocks(nb), block_dim=PS_TPB,
        )
    else:
        ctx.enqueue_function[deviance_leaf_kernel[family, False]](
            eta.unsafe_ptr(), y.unsafe_ptr(), w.unsafe_ptr(), given, Int32(n), Int32(nb), low, high, means.unsafe_ptr(),
            slots.unsafe_ptr(), grid_dim=_ps_blocks(nb), block_dim=PS_TPB,
        )


def deviance_device(x: FP, wb: FP, y: Int, weights: Int, n: Int, d: Int, log_link: Bool, status: Int, power: Float64,
                    sums: FP) raises:
    """X, y and the row weights (host words or fold X words; `weights` 0: none) up, the linear predictor
    (`decision_kernel`, identity link), the null model's mean, then the two deviances, each stage's leaves and their
    fold on the device; the four float64 sums (eight words) home, and X's deferred finite word when `status` names one.
    n >= 1."""
    var ctx = linear_ctx()
    var nb = wsum_blocks(n)
    var weighted = weights != 0
    var dx = ctx.enqueue_create_buffer[DType.float32](max(n * d, 1))
    var dy = ctx.enqueue_create_buffer[DType.float32](n)
    var dweights = ctx.enqueue_create_buffer[DType.float32](n if weighted else 1)
    var deta = ctx.enqueue_create_buffer[DType.float32](n)
    var dmeans = ctx.enqueue_create_buffer[DType.float32](4 * nb)
    var dslots = ctx.enqueue_create_buffer[DType.float32](4 * nb)
    if n * d > 0:
        fold_x_fill(ctx, dx, Int(x), n * d)
    fold_x_fill(ctx, dy, y, n)
    if weighted:
        fold_x_fill(ctx, dweights, weights, n)
    var dwb = _decision_wb(ctx, wb, d + 1)
    var dstat = _decision_status(ctx, dx, n * d, status)
    ctx.enqueue_function[decision_kernel](
        dx.unsafe_ptr(), dwb.unsafe_ptr(), Int32(n), Int32(d), Int32(1), Int32(LINK_IDENTITY), deta.unsafe_ptr(),
        grid_dim=(n + 127) // 128, block_dim=128,
    )
    ctx.enqueue_function[deviance_mean_kernel](
        dy.unsafe_ptr(), dweights.unsafe_ptr(), Int32(1) if weighted else Int32(0), Int32(deviance_floor(power)),
        Int32(n), Int32(nb), dmeans.unsafe_ptr(), grid_dim=_ps_blocks(nb), block_dim=PS_TPB,
    )
    _fold(ctx, dmeans, nb)
    var family = deviance_family(power)
    if family == DEV_SQUARE:
        _leaves[DEV_SQUARE](ctx, log_link, deta, dy, dweights, weighted, n, nb, power, dmeans, dslots)
    elif family == DEV_POISSON:
        _leaves[DEV_POISSON](ctx, log_link, deta, dy, dweights, weighted, n, nb, power, dmeans, dslots)
    elif family == DEV_GAMMA:
        _leaves[DEV_GAMMA](ctx, log_link, deta, dy, dweights, weighted, n, nb, power, dmeans, dslots)
    else:
        _leaves[DEV_POWER](ctx, log_link, deta, dy, dweights, weighted, n, nb, power, dmeans, dslots)
    _fold(ctx, dslots, nb)
    ctx.enqueue_copy(dst_ptr=sums, src_buf=dmeans.create_sub_buffer[DType.float32](0, 4))
    ctx.enqueue_copy(dst_ptr=sums.unsafe_offset(4), src_buf=dslots.create_sub_buffer[DType.float32](0, 4))
    _decision_status_home(ctx, dstat, status)
    ctx.synchronize()
    _ = dstat^
    _ = dx^
    _ = dy^
    _ = dweights^
    _ = deta^
    _ = dmeans^
    _ = dslots^
    _ = dwb^
    _ = ctx^
