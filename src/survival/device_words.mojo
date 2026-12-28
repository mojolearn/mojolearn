# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survival family's device buffers of one array of a call (survival/survival_device.mojo's own, moved here so that
survival/km_device.mojo, survival/cox_tv_device.mojo and survx/survx_device.mojo read them): the upload of a host
array, the download of the first words, an uninitialized buffer. A leaf, no state."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.transfer import transfer_upload_ptr


def surv_up_w(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.uint64]:
    """`n` host words at `addr` (a float64 buffer the door owns for the call) in a new device buffer; waits."""
    return transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr), n, max(n, 1),
    )


def surv_up_i(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.int32]:
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr), n, max(n, 1),
    )


def surv_down_w(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], n: Int, addr: Int) raises:
    """The first `n` words of `buf` into the host buffer at `addr`; waits."""
    if n <= 0:
        return
    var view = buf.create_sub_buffer[DType.uint64](0, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


def surv_new_w(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.uint64]:
    return ctx.enqueue_create_buffer[DType.uint64](max(n, 1))


def surv_new_i(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.int32]:
    return ctx.enqueue_create_buffer[DType.int32](max(n, 1))
