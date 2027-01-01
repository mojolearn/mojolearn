# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""XL_OP_DEVIANCE on the device: the bodies of x_linear/deviance.mojo as kernels, the same leaves and the same tree fold as
the host column (x_linear/deviance_host.mojo), so the same eight words. Nothing per row comes home."""
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.d64_words import dw
from core.device_room import device_room
from max.gpu.host import DeviceContext, DeviceBuffer
from x_decomp.ops import FP
from x_linear.deviance import (
    deviance_family, deviance_floor, deviance_leaf, deviance_mean_leaf, DEV_SQUARE, DEV_POISSON, DEV_GAMMA, DEV_POWER,
)
from x_linear.device import (
    linear_ctx, decision_kernel, hits_weight_fold_kernel, PS_TPB, _ps_gid, _ps_blocks, _decision_wb, _decision_status,
    _decision_status_home, xl_words_there,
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


def _predictor(ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], mut dwb: DeviceBuffer[DType.float32], n: Int, d: Int,
               mut deta: DeviceBuffer[DType.float32]) raises:
    """One launch: the linear predictor X coef + intercept of a model's block [coef | intercept] (identity link)."""
    ctx.enqueue_function[decision_kernel](
        dx.unsafe_ptr(), dwb.unsafe_ptr(), Int32(n), Int32(d), Int32(1), Int32(LINK_IDENTITY), deta.unsafe_ptr(),
        grid_dim=(n + 127) // 128, block_dim=128,
    )


def _null_mean(ctx: DeviceContext, mut dy: DeviceBuffer[DType.float32], mut dweights: DeviceBuffer[DType.float32],
               weighted: Bool, floor: Int, n: Int, nb: Int, mut dmeans: DeviceBuffer[DType.float32]) raises:
    """The null model's mean: its leaves and their fold into slot 0 of `dmeans`."""
    ctx.enqueue_function[deviance_mean_kernel](
        dy.unsafe_ptr(), dweights.unsafe_ptr(), Int32(1) if weighted else Int32(0), Int32(floor),
        Int32(n), Int32(nb), dmeans.unsafe_ptr(), grid_dim=_ps_blocks(nb), block_dim=PS_TPB,
    )
    _fold(ctx, dmeans, nb)


def _two_deviances(ctx: DeviceContext, power: Float64, log_link: Bool, mut deta: DeviceBuffer[DType.float32],
                   mut dy: DeviceBuffer[DType.float32], mut dweights: DeviceBuffer[DType.float32], weighted: Bool, n: Int,
                   nb: Int, mut dmeans: DeviceBuffer[DType.float32], mut dslots: DeviceBuffer[DType.float32]) raises:
    """The two deviances: the family's leaves and their fold into slot 0 of `dslots`."""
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


#: XL_OP_DEVIANCE_MEMBERS is served: not on Apple, where no witness guards these launches and a longer queue could lose one
#: to a cut command buffer and say nothing (x_linear/witness.mojo)
comptime DEVIANCE_MEMBERS_SERVED = not TARGET_HAS_APPLE_GPU


def deviance_members_device(x: FP, y: Int, weights: Int, n: Int, d: Int, status: Int, blocks: List[Int],
                            log_links: List[Bool], powers: List[Float64], sums: FP) raises:
    """XL_OP_DEVIANCE_MEMBERS (lane w1445): `deviance_device` of several models over ONE X, y and weights, each model's eight
    words at 8 m of `sums`. X, y, the weights and X's finite word are there once; the null model's mean is made once a range
    of targets (`deviance_floor`, the one thing of a model it reads); a model has its own predictor and its own leaves, by the
    launches of `deviance_device` over the same words, so its eight words are that function's. One wait for the models the
    device's room holds at once (core/device_room.mojo; each model's buffers are its own, so the count changes no word)."""
    var ctx = linear_ctx()
    var nb = wsum_blocks(n)
    var weighted = weights != 0
    var dx = xl_words_there(ctx, Int(x), n * d)
    var dy = xl_words_there(ctx, y, n)
    var dweights = xl_words_there(ctx, weights, n if weighted else 0)
    var dstat = _decision_status(ctx, dx, n * d, status)
    var means = List[DeviceBuffer[DType.float32]]()
    var mean_of = List[Int](length=3, fill=-1)  # per `deviance_floor`: its mean's place in `means`
    var count = len(blocks)
    var per = max(device_room(ctx, count, 4 * (n + 4 * nb + d + 1)), 1)
    var first = 0
    while first < count:  # driver-loop: over the runs of models the device's room holds
        var last = min(first + per, count)
        var held = List[DeviceBuffer[DType.float32]](capacity=3 * (last - first))  # the run's buffers, past its wait
        # the run's words side by side on the device, then home in one copy (one into pageable memory waits for the queue)
        var words = ctx.enqueue_create_buffer[DType.float32](8 * (last - first))
        try:
            for m in range(first, last):  # driver-loop: over the run's models (each its own launches, no wait)
                # (every buffer of the model before its first launch: a device without room for one refuses with nothing
                # queued over those this block releases)
                var deta = ctx.enqueue_create_buffer[DType.float32](n)
                var dslots = ctx.enqueue_create_buffer[DType.float32](4 * nb)
                var dwb = _decision_wb(ctx, FP(unsafe_from_address=blocks[m]), d + 1)
                var floor = deviance_floor(powers[m])
                if mean_of[floor] < 0:
                    means.append(ctx.enqueue_create_buffer[DType.float32](4 * nb))
                    mean_of[floor] = len(means) - 1
                    _null_mean(ctx, dy, dweights, weighted, floor, n, nb, means[mean_of[floor]])
                _predictor(ctx, dx, dwb, n, d, deta)
                _two_deviances(ctx, powers[m], log_links[m], deta, dy, dweights, weighted, n, nb, means[mean_of[floor]],
                               dslots)
                held.append(dwb^)
                held.append(deta^)
                held.append(dslots^)
            for m in range(first, last):  # driver-loop: over the run's models (their eight words, on the device)
                var mean = means[mean_of[deviance_floor(powers[m])]].create_sub_buffer[DType.float32](0, 4)
                var mean_at = words.create_sub_buffer[DType.float32](8 * (m - first), 4)
                ctx.enqueue_copy(dst_buf=mean_at, src_buf=mean)
                var pair = held[3 * (m - first) + 2].create_sub_buffer[DType.float32](0, 4)
                var pair_at = words.create_sub_buffer[DType.float32](8 * (m - first) + 4, 4)
                ctx.enqueue_copy(dst_buf=pair_at, src_buf=pair)
            ctx.enqueue_copy(dst_ptr=sums.unsafe_offset(8 * first), src_buf=words)
            if first == 0:
                _decision_status_home(ctx, dstat, status)
            ctx.synchronize()
        except error:
            # what is queued ends before the buffers it reads are released
            try:
                ctx.synchronize()
            except:
                pass  # (the step's own refusal stands)
            _ = len(words)
            _ = len(held)
            _ = len(means)
            _ = len(dstat)
            _ = len(dx)
            _ = len(dy)
            _ = len(dweights)
            raise error^
        _ = words^
        _ = len(held)  # the launches and copies above read it
        first = last
    _ = dstat^
    _ = len(means)
    _ = dx^
    _ = dy^
    _ = dweights^
    _ = ctx^


def deviance_device(x: FP, wb: FP, y: Int, weights: Int, n: Int, d: Int, log_link: Bool, status: Int, power: Float64,
                    sums: FP) raises:
    """X, y and the row weights (host words or fold X words; `weights` 0: none) up, the linear predictor
    (`decision_kernel`, identity link), the null model's mean, then the two deviances, each stage's leaves and their
    fold on the device; the four float64 sums (eight words) home, and X's deferred finite word when `status` names one.
    n >= 1."""
    var ctx = linear_ctx()
    var nb = wsum_blocks(n)
    var weighted = weights != 0
    var dx = xl_words_there(ctx, Int(x), n * d)  # a slot's words are read where they lie, at every candidate of a search
    var dy = xl_words_there(ctx, y, n)
    var dweights = xl_words_there(ctx, weights, n if weighted else 0)
    var deta = ctx.enqueue_create_buffer[DType.float32](n)
    var dmeans = ctx.enqueue_create_buffer[DType.float32](4 * nb)
    var dslots = ctx.enqueue_create_buffer[DType.float32](4 * nb)
    var dwb = _decision_wb(ctx, wb, d + 1)
    var dstat = _decision_status(ctx, dx, n * d, status)
    _predictor(ctx, dx, dwb, n, d, deta)
    _null_mean(ctx, dy, dweights, weighted, deviance_floor(power), n, nb, dmeans)
    _two_deviances(ctx, power, log_link, deta, dy, dweights, weighted, n, nb, dmeans, dslots)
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
