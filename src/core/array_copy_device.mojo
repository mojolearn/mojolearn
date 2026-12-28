# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One array of a call between the caller's host words and a device buffer, one body for every element type (lane w1078,
2026-12-28: survival, causal, bayes, conformal and seqmc each held these per type). Once an array of a call, never in a
loop. A leaf, no state; core/transfer.mojo's pooled forms stay the path of a transfer that repeats."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.transfer import transfer_upload_ptr


@always_inline
def array_up[dt: DType](ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[dt]:
    """`n` host words at `addr` (a buffer the caller owns for the call) in a new device buffer of at least one word; waits."""
    return transfer_upload_ptr[dt](ctx, MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=addr), n, max(n, 1))


@always_inline
def array_down[dt: DType, //](ctx: DeviceContext, buf: DeviceBuffer[dt], offset: Int, n: Int, addr: Int) raises:
    """Words [offset, offset + n) of `buf` into the host buffer at `addr`; waits. Nothing when n is 0."""
    if n <= 0:
        return
    var view = buf.create_sub_buffer[dt](offset, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^
