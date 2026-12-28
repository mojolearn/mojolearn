# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The batched GEMM of the FAST MinCovDet search on every GPU column (lane fast-3-classical, 2026-12-02).

`x_decomp/mcd_fast.mojo` runs every candidate's C-steps on the device and forms its three per-candidate
products (covariance, weighted Gram, Mahalanobis product) as ONE launch over the phase's candidates. On Apple
that launch is `x_decomp/mcd_bmma.mojo`'s simdgroup-MMA tile kernel (unchanged here: Apple keeps it, the same
bits). The NVIDIA and AMD columns of the `fast` set (core/classical_fast_nvamd.mojo CF_MCD_BATCH; Andrew
2026-12-02: no A/B, what is known faster is THE fast path) have no simdgroup matrix, so they take
`mcd_bgemm_kernel` below: a portable 16 x 16 shared-memory tile per block, one output cell per thread, FP32
fused multiply-adds over 16-wide K windows, candidate from `block_idx.z`, the same gate (an inactive candidate
launches no work, so its output is never written, as on Apple) and the same split-K by f32 atomics into a zeroed
output when one candidate's tiles cannot fill the GPU.

Why this is faster than what NVIDIA/AMD fast ran: before, `MCD_BATCH_MMA` was False off Apple, so the fast set
ran main's host-driven search (per candidate, per C-step kit launches and host syncs; Apple M3 taxi 70,878 ms
against 3,587 ms for the batched device search). The products are 11 x 11 (taxi) to 220 x 220 (istella); the
batched launch, not the matrix unit, is what removed the cost.

FP32 accumulation; the order of the K sum differs from the MMA kernel's (fast bits move on NVIDIA/AMD, Apple's
do not). Fast-only: `launch_gemm_mma_batched` is reached only from `mcd_fast.mojo`, whose route is compiled in
only when `MCD_BATCH_MMA` holds (never in an identical build).
"""

from std.atomic import Atomic
from max.gpu import block_idx, thread_idx
from std.memory import stack_allocation
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.device import DFG_BLOCK_TARGET, DFG_MIN_SPLIT_STEPS
from x_decomp.mcd_bmma import launch_gemm_mma_batched as _apple_gemm_mma_batched, mcd_bmma_zero_kernel

#: Output tile edge (a block is MBG_T x MBG_T threads, one cell each) and the K window per shared stage.
comptime MBG_T = 16
comptime MBG_NT = MBG_T * MBG_T
#: Row pitch of the shared tiles (one pad column: no bank conflict on the column reads).
comptime MBG_P = MBG_T + 1
comptime MBG_ZERO_TPB = 256


def mcd_bgemm_kernel[SPLIT: Bool](
    c_in: F32Ptr,
    a_in: F32Ptr,
    b_in: F32Ptr,
    gate: I32Ptr,
    gate_all: Int32,
    m_in: Int32,
    n_in: Int32,
    k_in: Int32,
    a_si_in: Int32,
    a_sp_in: Int32,
    b_sp_in: Int32,
    b_sj_in: Int32,
    k_split_in: Int32,
    a_bs_in: Int32,
    b_bs_in: Int32,
    c_bs_in: Int32,
):
    """C_z (+)= op(A_z) . op(B_z) for candidate z = `block_idx.z`, element (i, p) of op(A) at
    `a[i * a_si + p * a_sp]`, element (p, j) of op(B) at `b[p * b_sp + j * b_sj]`, C row-major m x n.
    `block_idx.x` is the output tile, `block_idx.y` the K slice `[y * k_split, min(k, (y + 1) * k_split))`.
    Skipped (whole block, before any barrier) when gate[z] == 0 and not gate_all."""
    var z = Int(block_idx.z)
    if gate_all == 0 and gate.unsafe_load(z) == 0:
        return
    var a = a_in.unsafe_offset(z * Int(a_bs_in))
    var b = b_in.unsafe_offset(z * Int(b_bs_in))
    var c = c_in.unsafe_offset(z * Int(c_bs_in))
    var m = Int(m_in)
    var n = Int(n_in)
    var k = Int(k_in)
    var a_si = Int(a_si_in)
    var a_sp = Int(a_sp_in)
    var b_sp = Int(b_sp_in)
    var b_sj = Int(b_sj_in)
    var tid = Int(thread_idx.x)
    var tx = tid % MBG_T
    var ty = tid // MBG_T
    var nbn = (n + MBG_T - 1) // MBG_T
    var bid = Int(block_idx.x)
    var i0 = (bid // nbn) * MBG_T
    var j0 = (bid % nbn) * MBG_T
    var kb = Int(block_idx.y) * Int(k_split_in)
    var ke = min(k, kb + Int(k_split_in))
    # sa[r * MBG_P + q] = op(A)[i0 + r, p0 + q]; sb[q * MBG_P + s] = op(B)[p0 + q, j0 + s]
    var sa = stack_allocation[MBG_T * MBG_P, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var sb = stack_allocation[MBG_T * MBG_P, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    # Coalesced loads: neighbouring threads (tx) walk the operand's unit-stride axis.
    var a_rows_unit = a_si == 1
    var b_rows_unit = b_sp == 1
    var acc = Float32(0.0)
    var p0 = kb
    while p0 < ke:
        # A tile
        var ar = ty
        var aq = tx
        if a_rows_unit:
            ar = tx
            aq = ty
        var ia = i0 + ar
        var pa = p0 + aq
        var va = Float32(0.0)
        if ia < m and pa < ke:
            va = a.unsafe_load(ia * a_si + pa * a_sp)
        sa.unsafe_store(ar * MBG_P + aq, va)
        # B tile
        var bq = ty
        var bs = tx
        if b_rows_unit:
            bq = tx
            bs = ty
        var pb = p0 + bq
        var jb = j0 + bs
        var vb = Float32(0.0)
        if pb < ke and jb < n:
            vb = b.unsafe_load(pb * b_sp + jb * b_sj)
        sb.unsafe_store(bq * MBG_P + bs, vb)
        barrier()
        comptime for q in range(MBG_T):
            acc += sa.unsafe_load(ty * MBG_P + q) * sb.unsafe_load(q * MBG_P + tx)
        barrier()
        p0 += MBG_T
    var gi = i0 + ty
    var gj = j0 + tx
    if gi < m and gj < n:
        comptime if SPLIT:
            _ = Atomic.fetch_add(c.unsafe_offset(gi * n + gj), acc)
        else:
            c.unsafe_store(gi * n + gj, acc)


def _launch_bgemm_portable(
    ctx: DeviceContext, a: F32Ptr, b: F32Ptr, c: F32Ptr, m: Int, k: Int, n: Int, ta: Bool, tb: Bool,
    nc: Int, a_bs: Int, b_bs: Int, c_bs: Int, gate: I32Ptr, gate_all: Bool,
) raises:
    """The NVIDIA/AMD form of `launch_gemm_mma_batched` (same arguments, same strides, same gate)."""
    var a_si = 1 if ta else k
    var a_sp = m if ta else 1
    var b_sp = 1 if tb else n
    var b_sj = k if tb else 1
    var tiles = ((m + MBG_T - 1) // MBG_T) * ((n + MBG_T - 1) // MBG_T)
    # Split K only when the whole launch (every candidate's tiles) cannot fill the GPU: a resource rule on the
    # block count, the Apple launcher's DFG_BLOCK_TARGET / DFG_MIN_SPLIT_STEPS, counted over the batch.
    var blocks = tiles * nc
    var splits = 1
    if blocks < DFG_BLOCK_TARGET and k >= 2 * DFG_MIN_SPLIT_STEPS:
        splits = max(1, min(DFG_BLOCK_TARGET // blocks, k // DFG_MIN_SPLIT_STEPS))
    var ga = Int32(1) if gate_all else Int32(0)
    if splits > 1:
        var per = (k + splits - 1) // splits
        per = ((per + MBG_T - 1) // MBG_T) * MBG_T
        splits = (k + per - 1) // per
        ctx.enqueue_function[mcd_bmma_zero_kernel](
            c, gate, ga, Int32(nc), Int32(m * n), Int32(c_bs),
            grid_dim=max((nc * m * n + MBG_ZERO_TPB - 1) // MBG_ZERO_TPB, 1), block_dim=MBG_ZERO_TPB,
        )
        ctx.enqueue_function[mcd_bgemm_kernel[True]](
            c, a, b, gate, ga, Int32(m), Int32(n), Int32(k),
            Int32(a_si), Int32(a_sp), Int32(b_sp), Int32(b_sj), Int32(per),
            Int32(a_bs), Int32(b_bs), Int32(c_bs),
            grid_dim=(tiles, splits, nc), block_dim=(MBG_NT, 1, 1),
        )
    else:
        ctx.enqueue_function[mcd_bgemm_kernel[False]](
            c, a, b, gate, ga, Int32(m), Int32(n), Int32(k),
            Int32(a_si), Int32(a_sp), Int32(b_sp), Int32(b_sj), Int32(k),
            Int32(a_bs), Int32(b_bs), Int32(c_bs),
            grid_dim=(tiles, 1, nc), block_dim=(MBG_NT, 1, 1),
        )


def launch_gemm_mma_batched(
    ctx: DeviceContext, a: F32Ptr, b: F32Ptr, c: F32Ptr, m: Int, k: Int, n: Int, ta: Bool, tb: Bool,
    nc: Int, a_bs: Int, b_bs: Int, c_bs: Int, gate: I32Ptr, gate_all: Bool,
) raises:
    """`C_z = op(A_z) op(B_z)` for every gated candidate z < nc as one launch (plus one zero launch when split):
    Apple's simdgroup-MMA kernel on Apple (`mcd_bmma.mojo`, unchanged), the portable tile kernel elsewhere."""
    if nc <= 0 or m <= 0 or n <= 0 or k <= 0:
        return
    comptime if TARGET_HAS_APPLE_GPU:
        _apple_gemm_mma_batched(ctx, a, b, c, m, k, n, ta, tb, nc, a_bs, b_bs, c_bs, gate, gate_all)
    else:
        _launch_bgemm_portable(ctx, a, b, c, m, k, n, ta, tb, nc, a_bs, b_bs, c_bs, gate, gate_all)
