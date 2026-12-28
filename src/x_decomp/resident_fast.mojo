# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The fast-only bodies cut unchanged from x_decomp/resident.mojo: the fused fit of the random projections
(`grp_fit_fused_run`) and the two kernels only it launches (`grp_rand_scale_kernel`, `srp_strat_kernel`). Named only
inside `comptime if GRP_FAST_FUSED` (x_decomp/decomp_owner_dev.mojo `grp_fit_fused`). GRP_FAST_FUSED is
`GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU and GRP_CLS2_DEVSCAN` (x_decomp/resident.mojo), False
in every identical build; GRP_FAST_SRP_STRAT is the same constant. The switches, their measurements and TOMBSTONE
lines, the stage struct `_GrpStage` and its slot `GRP_STAGE` stay in x_decomp/resident.mojo, which does not import
this module."""
from max.gpu import block_dim, block_idx, thread_idx

from core.device_pool import pool_give, pool_take
from core.device_scan import NONFINITE_NONE, SCAN_TPB, _scan_blocks, nonfinite_partial_kernel, min_partials_kernel
from core.philox import philox4x32_10
from core.shared_slot import shared_slot_unlock, shared_slot_wait_lock
from x_decomp.cells import F32Ptr, OP_SCALE, OP_SELECT, ew_cell, rand_cell
from x_decomp.device import TPB, _blocks, xd_ctx
from x_decomp.resident import GRP_FAST_SRP_STRAT, GRP_STAGE, _pool_buf_view, _ptr


# ---- GRP_FAST_FUSED (lane apple-fast-gap-kapprox2)
def grp_rand_scale_kernel(dst: F32Ptr, count: Int32, seed: UInt32, mode: Int32, s: Float32, thr: Float32):
    """The projection matrix in one pass. mode 0 (Gaussian): `rand_kernel`
    (stream 1, kind 1) then `ew_kernel(OP_SCALE)` with unit operands. mode 1
    (sparse, density < 1): the sign (stream 3, kind 2) scaled by s, kept
    where the uniform (stream 2, kind 0) is not above thr, else 0: main's
    `ew select(u, 0, scale(sign))`. mode 2: the scaled sign alone (density
    1). The same `rand_cell` / `ew_cell` words as main's three launches."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        var v: Float32
        if mode == 0:
            v = ew_cell(OP_SCALE, rand_cell(i, seed, UInt32(1), 1), Float32(1), Float32(1), s)
        else:
            var sg = ew_cell(OP_SCALE, rand_cell(i, seed, UInt32(3), 2), Float32(1), Float32(1), s)
            if mode == 1:
                v = ew_cell(OP_SELECT, rand_cell(i, seed, UInt32(2), 0), Float32(0), sg, thr)
            else:
                v = sg
        dst.unsafe_store(i, v)


def srp_strat_kernel(dst: F32Ptr, count: Int32, d: Int32, seed: UInt32, dgrid: UInt32, s: Float32):
    """GRP_FAST_SRP_STRAT: the sparse matrix (row-major, k x d, entry i =
    c d + j) with the column-stratified pattern (module comment above):
    nonzero iff the systematic-sampling boundary falls in [c D, (c+1) D)
    after column j's offset; the value is main's scaled sign
    (`ew_cell(OP_SCALE, rand_cell(i, seed, 3, 2))`), else 0. Integer
    arithmetic only (Metal has no float64); one Philox call per entry for
    the offset (recomputed per row: no scratch, no second launch)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        var dd = Int(d)
        var c = i // dd
        var j = i - c * dd
        var r = philox4x32_10(
            SIMD[DType.uint32, 4](UInt32(j & 0xFFFFFFFF), UInt32(4), UInt32(j >> 32), 0),
            SIMD[DType.uint32, 2](seed, UInt32(0x5EED)),
        )
        var off = UInt64(r[0] >> 8)
        var g = UInt64(dgrid)
        var lo = (UInt64(c) * g + off) >> 24
        var hi = (UInt64(c + 1) * g + off) >> 24
        var v = Float32(0)
        if hi != lo:
            v = ew_cell(OP_SCALE, rand_cell(i, seed, UInt32(3), 2), Float32(1), Float32(1), s)
        dst.unsafe_store(i, v)


def grp_fit_fused_run(
    src: F32Ptr, cnt: Int, dst: Int, host_out: F32Ptr, count: Int, seed_in: Int, mode: Int, sd: Int, sgrid: Int,
    sc_in: Float64, thr_in: Float64,
) raises -> Int:
    """p = [count, seed, mode], s = [scale, threshold]: the first flat
    index of a NaN or infinity among the n floats at xaddr (or -1), the
    count-entry matrix (`grp_rand_scale_kernel` mode) into the device
    matrix dst, and its words copied
    to the host floats at out; one synchronize. Registered only under
    GRP_FAST_FUSED. sd and sgrid are p[3] and p[4] in the stratified sparse
    mode (mode 3 under GRP_FAST_SRP_STRAT), else 1 and 0."""
    var seed = UInt32(seed_in & 0xFFFFFFFF)
    comptime if GRP_FAST_SRP_STRAT:
        if mode == 3:
            if sd <= 0 or count % sd != 0 or sgrid <= 0 or sgrid > 16777216:
                raise Error("x_decomp_grp_fit_fused: stratified sparse mode needs n_features > 0 dividing count and 0 < D <= 2^24")
    var sc = Float32(sc_in)
    var thr = Float32(thr_in)
    var pd = _ptr(dst, max(count, 1))
    var best = NONFINITE_NONE
    var ctx = xd_ctx()
    var buf = pool_take["MojolearnXDecompCls2ScanV3"](ctx, max(cnt, 1))
    var st = GRP_STAGE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](st[].lock.unsafe_ptr())
    shared_slot_wait_lock(lock)  # lane concurrency: held across the scan's wait, so a waiter yields instead of spinning
    try:
        if not st[].part:
            # 512 partials plus the slot their device-folded minimum lands in
            st[].part = ctx.enqueue_create_buffer[DType.int32](513)
            st[].host = ctx.enqueue_create_host_buffer[DType.int32](1)
        var blocks = _scan_blocks(cnt) if cnt > 0 else 0
        if cnt > 0:
            ctx.enqueue_copy(dst_buf=buf.create_sub_buffer[DType.float32](0, cnt), src_ptr=src)
            ctx.enqueue_function[nonfinite_partial_kernel](
                st[].part.value().unsafe_ptr(), buf.unsafe_ptr(), Int32(cnt),
                grid_dim=(blocks, 1, 1), block_dim=(SCAN_TPB, 1, 1),
            )
            # the partials fold on the device; one word home (lane cpu3-core)
            ctx.enqueue_function[min_partials_kernel](
                st[].part.value().unsafe_ptr().unsafe_offset(512), st[].part.value().unsafe_ptr(),
                Int32(blocks), grid_dim=(1, 1, 1), block_dim=(SCAN_TPB, 1, 1),
            )
            ctx.enqueue_copy(dst_ptr=st[].host.value().unsafe_ptr(),
                             src_buf=st[].part.value().create_sub_buffer[DType.int32](512, 1))
        if count > 0:
            var strat = False
            comptime if GRP_FAST_SRP_STRAT:
                # p = [count, seed, 3, n_features, D]: the stratified sparse
                # pattern (srp_strat_kernel); modes 0-2 are main's kernel
                strat = mode == 3
                if strat:
                    ctx.enqueue_function[srp_strat_kernel](
                        pd, Int32(count), Int32(sd), seed, UInt32(sgrid), sc,
                        grid_dim=_blocks(count), block_dim=TPB,
                    )
            if not strat:
                ctx.enqueue_function[grp_rand_scale_kernel](
                    pd, Int32(count), seed, Int32(mode), sc, thr, grid_dim=_blocks(count), block_dim=TPB
                )
            ctx.enqueue_copy(dst_ptr=host_out, src_buf=_pool_buf_view(dst, count))
        ctx.synchronize()
        if cnt > 0:
            best = st[].host.value().unsafe_ptr()[unsafe_offset=0]
    finally:
        shared_slot_unlock(lock)
    pool_give["MojolearnXDecompCls2ScanV3"](buf^)
    return -1 if best == NONFINITE_NONE else Int(best)
