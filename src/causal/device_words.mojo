# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The causal family's downloads of one array of a call (causal/device.mojo's own, moved here so that
causal/device_match.mojo and causal/device_dr.mojo read them). A leaf, no state."""
from max.gpu.host import DeviceBuffer, DeviceContext


def down64(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], offset: Int, n: Int, addr: Int) raises:
    """Words [offset, offset + n) of `buf` into the host buffer at `addr`; waits."""
    if n <= 0:
        return
    var view = buf.create_sub_buffer[DType.uint64](offset, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


def downi(ctx: DeviceContext, buf: DeviceBuffer[DType.int64], offset: Int, n: Int, addr: Int) raises:
    """Whole numbers [offset, offset + n) of `buf` into the host buffer at `addr`; waits."""
    if n <= 0:
        return
    var view = buf.create_sub_buffer[DType.int64](offset, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^
