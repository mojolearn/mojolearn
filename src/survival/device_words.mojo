# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survival family's device buffers of one array of a call (survival/survival_device.mojo's own, moved here so that
survival/km_device.mojo, survival/cox_tv_device.mojo and survx/survx_device.mojo read them): the upload of a host
array, the download of the first words, an uninitialized buffer. A leaf, no state."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.array_copy_device import array_down, array_up
from core.fold_x_device import fold_x_fill_i32
from core.fold_x_wide import fold_x_wide_fill, fold_x_wide_store


def surv_up_w(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.uint64]:
    """`n` host words at `addr` (a float64 buffer the door owns for the call) in a new device buffer; waits. Below 0
    `addr` is THE FOLD X WORD of a slot (lane w1132c): its float32 words widened on the device (core/fold_x_wide.mojo),
    exactly, as the host's cast of the same rows."""
    if addr < 0 and n > 0:
        var wide = ctx.enqueue_create_buffer[DType.uint64](n)
        var narrow = fold_x_wide_fill(ctx, wide, addr, n)
        ctx.synchronize()
        _ = narrow^  # read by the launch the wait ended
        return wide^
    return array_up[DType.uint64](ctx, addr, n)


def surv_up_i(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.int32]:
    """`surv_up_w` of int32 words: a slot's as they are."""
    if addr < 0 and n > 0:
        var there = ctx.enqueue_create_buffer[DType.int32](n)
        fold_x_fill_i32(ctx, there, addr, n)
        ctx.synchronize()
        return there^
    return array_up[DType.int32](ctx, addr, n)


def surv_down_w(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], n: Int, addr: Int) raises:
    """The first `n` words of `buf` into the host buffer at `addr`; waits. Below 0 (lane w1132c), into the slot of float64
    words `addr` names, where they lie."""
    if addr < 0:
        fold_x_wide_store(ctx, buf, addr, n)  # (waits)
        return
    array_down(ctx, buf, 0, n, addr)


def surv_new_w(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.uint64]:
    return ctx.enqueue_create_buffer[DType.uint64](max(n, 1))


def surv_new_i(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.int32]:
    return ctx.enqueue_create_buffer[DType.int32](max(n, 1))
