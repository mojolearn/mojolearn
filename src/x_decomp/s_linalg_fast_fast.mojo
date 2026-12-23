# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The fast-only bodies cut from x_decomp/s_linalg_fast.mojo (which holds the resident LU entries an identical
build also compiles, so it stays shared): `Kit.orth` with pooled work buffers. Named only inside
`comptime if DECOMP_FAST_ORTH_WS` (= XD_FAST_APPLE, x_decomp/device.mojo:
`GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU`, False in every identical build). The switch, its
measurement and its TOMBSTONE lines stay in x_decomp/s_linalg_fast.mojo."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_pool import pool_give, pool_take
from x_decomp.householder_qr import qr_factor, qr_slice_count
from x_decomp.device import TPB, _blocks, orth_diag_work_floats, orth_guard_kernel, trsm_kernel, xd_ctx
from x_decomp.resident import pool_buffer


def orth_ws_on_device(
    ctx: DeviceContext, a: DeviceBuffer[DType.float32], dst: DeviceBuffer[DType.float32], m: Int, l: Int,
    work: DeviceBuffer[DType.float32],
) raises:
    """dst = the orthonormalized columns of a (both m x l, a unchanged):
    `orth_on_device`'s two passes with pooled work buffers, enqueued. `work`: the caller's
    `orth_diag_work_floats(m, l)` floats (the first pass's Q, then R), read by the last queued launch, so the
    caller holds it past its own wait."""
    comptime NAME = "MojolearnXDecompOrthWSV3"
    var cells = m * l
    var ns = qr_slice_count(m, l)
    var dw = pool_take[NAME](ctx, cells)
    var scratch = pool_take[NAME](ctx, ns * l * l if ns > 1 else 1)
    var dq = work.create_sub_buffer[DType.float32](0, cells)
    var r_buf = work.create_sub_buffer[DType.float32](cells, l * l)
    for ps in range(2):
        var src = a if ps == 0 else dq
        var out = dq if ps == 0 else dst
        ctx.enqueue_copy(dst_buf=dw, src_buf=src)
        _ = qr_factor(ctx, dw, scratch, r_buf, m, l)
        ctx.enqueue_function[orth_guard_kernel](  # small-launch(l: R columns): the l x l R factor, l = the matrix's column count
            r_buf.unsafe_ptr(), Int32(l), grid_dim=1, block_dim=1
        )
        ctx.enqueue_function[trsm_kernel](
            src.unsafe_ptr(), r_buf.unsafe_ptr(), out.unsafe_ptr(), Int32(m), Int32(l), grid_dim=_blocks(m), block_dim=TPB
        )
        _ = src^
        _ = out^
    # No wait before the buffers go back (lane consol-n0-readmission: this
    # synchronize() read nothing). `dw` and `scratch` are read by `qr_factor` alone, which waited, so the pool may
    # evict them; what the last guard and trsm still read (`dq`, `r_buf`) is the caller's.
    pool_give[NAME](dw^)
    pool_give[NAME](scratch^)
    _ = dq^
    _ = r_buf^


def dev_orth_ws_run(ia: Int, io: Int, m: Int, l: Int, iwork: Int) raises -> Int:
    """`dev_orth_ws_py`'s typed body: pool matrix io = the orthonormalized
    columns of pool matrix ia (`orth_ws_on_device`); iwork: the pool matrix
    of its `work`, live past the caller's wait."""
    var cells = m * l
    var source = pool_buffer(ia, cells)
    var target = pool_buffer(io, cells)
    if ia == io:
        raise Error("x_decomp: dev_orth_ws needs distinct input and output matrices")
    if cells > 0:
        var src = source.create_sub_buffer[DType.float32](0, cells)
        var out = target.create_sub_buffer[DType.float32](0, cells)
        var ctx = xd_ctx()
        var work = pool_buffer(iwork, orth_diag_work_floats(m, l))
        orth_ws_on_device(ctx, src, out, m, l, work)
        _ = work^
    _ = source^
    _ = target^
    return cells
