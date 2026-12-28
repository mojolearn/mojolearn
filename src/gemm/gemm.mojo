# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The matrix product."""

from layout import TileTensor
from layout.tile_layout import row_major
from linalg.matmul import matmul
# TOMBSTONE: MOJOLEARN_SCOPED_GEMM_AUDIT (never measured, deleted) deleted 2026-11-09 by 0a1dfdf971; code recoverable at
# f59d913b0b. Same commit: the whole scoped G1/G2 adapter family (MOJOLEARN_SCOPED_GEMM_G1_TALL, _G1_DENSE, _G1_GRAM,
# _G2_NARROW, _SPLIT, _PCA, MOJOLEARN_LEGACY_NARROW_SCOPED_GEMM; gemm/scoped_dispatch.mojo) and the
# try_scoped_gemm arms here. Restore: git apply experiments/removed/MOJOLEARN_SCOPED_GEMM_AUDIT.patch
from gemm.afn_apple_entries import afn_gemm_fp32_ragged_k_ptr_into
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from gemm.gram_splitk import (
    GRAM_MAX_CELLS_PER_THREAD,
    GRAM_MAX_COLS,
    GRAM_TPB,
    gemm_tn_splitk_into,
    gram_splitk_applies,
)
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_FAST,
    NUMERIC_IDENTICAL,
    ftz,
    identical_mul_add,
)
from checks.rtf_seam import rtf_mul_add
from core.pinned_nt_cell import pinned_nt_cell
from gemm.checks.gemm_identical import (
    APPLE_MMA,
    GEMM_ADMIT_EXP_SUM,
    _AMMA_M64,
    _admit_warp_min,
    _amma_gload,
    _amma_load_t,
    _amma_mma,
    _amma_stage,
)
from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.device_plan import DevicePlan
from core.driver_device_ctx import driver_device_ctx
from core.host_parallel import host_parallelize
from core.multi_gpu import peer_clone
from gemm.gram_multi_gpu import gram_plan_current, pinned_gemm_nt_gram_kernel, parallel_gram_outputs
from core.strided_walk import NV_AMD_IDENTICAL_STEPS

from gemm.checks.gemm_identical import (
    identical_gemm,
    identical_gemm_into,
    identical_gemm_workspace_max_floats,
)
from gemm.contract import OP_NT, OP_TN
# lane max-kernels-ab (2026-12-08): MAX's matmul for every fp32 product of a `fast` build on NVIDIA / AMD
from gemm.fast_matrix_units import GEMM_FAST_MAX_MATMUL
# (`vendor_matmul_nn_nt_into` is in the fast-only gemm/fast_matrix_units_fast.mojo: imported inside each
# `comptime if GEMM_FAST_MAX_MATMUL` branch below, never here)




def pinned_gemm_nt_kernel(
    z: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    n_in: Int32,
    k_in: Int32,
):
    """`z[m x n] = x[m x k] .

    ML-Sys Note (2026-09-18): 
    Attempts to vectorize this kernel using `SIMD[DType.float32, 4]` loads and
    FMAs resulted in a 15+ minute compiler hang on the NVPTX backend (NVIDIA A100/A6000). 
    Because GPUs lack native 128-bit SIMD ALUs akin to CPU AVX, the LLVM backend 
    attempts pathological register unrolling to emulate the vectors, breaking the build.
    Bitwise determinism must be achieved via strictly scalar exact-order accumulation.
    """
    var m = Int(m_in)
    var n = Int(n_in)
    var k = Int(k_in)
    var cell = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if cell >= m * n:
        return
    var i = cell // n
    var j = cell % n
    # The one cell body (core/pinned_nt_cell.mojo); the host column calls it too.
    z.unsafe_store(cell, pinned_nt_cell(x, i * k, y, j * k, k))





#: EVERY GPU since lane/gap-classical-nv (2026-10-02), the name kept:
#: NVIDIA and AMD ran `pinned_gemm_nt_kernel`, one thread per cell with
#: untiled global loads (Ridge's U = A V at 1M x 220 x 220, PCA's
#: transform). The tiled kernel is plain shared memory and barriers; the
#: simdgroup-matrix arm (`APPLE_GEMM_NT_MMA`) stays Apple-only via APPLE_MMA.
# TOMBSTONE: MOJOLEARN_APPLE_GEMM_NT_TILED_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 337c096a5b.
# Restore: git apply experiments/removed/MOJOLEARN_APPLE_GEMM_NT_TILED_OFF.patch; record in docs/TOMBSTONES.md.
comptime APPLE_GEMM_NT_TILED = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
"""IDENTICAL on Apple: `gemm_nt` stages x and y tiles in threadgroup memory
and gives each thread RM x RN cells. Every cell is still ONE chain,
`acc = rtf_mul_add(ftz(x[i, p]), ftz(y[j, p]), acc)` for p = 0 .. k-1 in
order, closed by `ftz(0 + ftz(acc))`: the pinned kernel's bits exactly.
Only which thread owns a chain and where its operands are read from move."""

#: lane/apple-fast-tier (2026-10-02). FAST on Apple sent `gemm_nt`,
#: `gemm_nt_gram` and the past-split-K `gemm_tn` to the vendor matmul.
#:   MOJOLEARN_APPLE_FAST_GEMM_TN_V1       gemm_tn past split-K: IDENTICAL's
#:       `gemm_tn_identical_v1` arm (the pinned OP_TN plan, no transpose).
#:       NOW THE FAST + Apple DEFAULT (comptime, no env read): see
#:       APPLE_FAST_GEMM_TN_V1 below. The old env/-D name is harmless.
#:   The env switch MOJOLEARN_APPLE_FAST_GEMM_NT_TILED (tiled fma kernel for
#:   gemm_nt / gemm_nt_gram) was DROPPED-slower; its code is on
#:   lane/apple-fast-tier @ 95a09d1fd (docs/apple-fast/EXPERIMENTS.md).
#: Default since the M3 A/B tier-ols-tnv1b (lane/apple-fast-tier 0a2048a44,
#: ols istella, n=1): 2,219 -> 935 ms (-58%), r2 0.3211 -> 0.3319 (square
#: gemm_tn past split-K takes IDENTICAL's kernel). FAST + Apple only.
#: IDENTICAL never reads it (its branch returns before this point).
# TOMBSTONE: MOJOLEARN_APPLE_FAST_GEMM_TN_V1_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at 1005624c27.
# Restore: git apply experiments/removed/MOJOLEARN_APPLE_FAST_GEMM_TN_V1_OFF.patch; record in docs/TOMBSTONES.md.
comptime APPLE_FAST_GEMM_TN_V1 = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU


comptime GNT_KT = 16


def apple_gemm_nt_tiled_kernel[TM: Int, TN: Int, RM: Int, RN: Int](
    z: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    n_in: Int32,
    k_in: Int32,
):
    comptime TX = TN // RN
    comptime THREADS = (TM // RM) * TX
    var m = Int(m_in)
    var n = Int(n_in)
    var k = Int(k_in)
    var tid = Int(thread_idx.x)
    var ty_ = tid // TX
    var tx_ = tid - ty_ * TX
    var i0 = Int(block_idx.x) * TM
    var j0 = Int(block_idx.y) * TN
    var xs = stack_allocation[
        TM * GNT_KT, Scalar[DType.float32], address_space=AddressSpace.SHARED
    ]()
    var ys = stack_allocation[
        TN * GNT_KT, Scalar[DType.float32], address_space=AddressSpace.SHARED
    ]()
    var acc = Array[Float32, RM * RN](fill=Float32(0.0))
    var p0 = 0
    while p0 < k:
        var kt = min(GNT_KT, k - p0)
        var t = tid
        while t < TM * GNT_KT:
            var r = t // GNT_KT
            var c = t - r * GNT_KT
            var gi = i0 + r
            xs[unsafe_offset=t] = ftz(x[unsafe_offset=gi * k + p0 + c]) if (gi < m and c < kt) else Float32(0.0)
            t += THREADS
        t = tid
        while t < TN * GNT_KT:
            var r = t // GNT_KT
            var c = t - r * GNT_KT
            var gj = j0 + r
            ys[unsafe_offset=t] = ftz(y[unsafe_offset=gj * k + p0 + c]) if (gj < n and c < kt) else Float32(0.0)
            t += THREADS
        barrier()
        for pp in range(kt):
            var a = Array[Float32, RM](fill=Float32(0.0))
            var b = Array[Float32, RN](fill=Float32(0.0))
            comptime for rr in range(RM):
                a[rr] = xs[unsafe_offset=(ty_ * RM + rr) * GNT_KT + pp]
            comptime for cc in range(RN):
                b[cc] = ys[unsafe_offset=(tx_ * RN + cc) * GNT_KT + pp]
            comptime for rr in range(RM):
                comptime for cc in range(RN):
                    acc[rr * RN + cc] = rtf_mul_add(a[rr], b[cc], acc[rr * RN + cc])
        barrier()
        p0 += GNT_KT
    comptime for rr in range(RM):
        comptime for cc in range(RN):
            var i = i0 + ty_ * RM + rr
            var j = j0 + tx_ * RN + cc
            if i < m and j < n:
                z[unsafe_offset=i * n + j] = ftz(Float32(0.0) + ftz(acc[rr * RN + cc]))


# TOMBSTONE: MOJOLEARN_APPLE_GEMM_NT_MMA_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at ea1e949b3d.
# Restore: git apply experiments/removed/MOJOLEARN_APPLE_GEMM_NT_MMA_OFF.patch; record in docs/TOMBSTONES.md.
comptime APPLE_GEMM_NT_MMA = APPLE_GEMM_NT_TILED and APPLE_MMA
"""IDENTICAL on Apple (lane/apple-identical-neural, 2026-09-26): `gemm_nt`
for m, n >= 64 on the simdgroup matrix unit. Every cell is still the one
chain `acc = rtf_mul_add(ftz(x[i, p]), ftz(y[j, p]), acc)`, p ascending,
closed by `ftz(0 + ftz(acc))`. A 16-step window runs as matrix steps when
the GEMM's window admission holds (flushed operand exponent fields
`Ea + Eb >= 174` over the window's staged words, and every earlier window
of the chain admitted, so every entering accumulator is a multiple of
2^-126): then no step result can be subnormal and the bare FMA, which the
M4's matrix chain reproduces bit for bit, IS `rtf_mul_add`. Any other
window, every later one, and a ragged tail run `rtf_mul_add` cell by cell."""


def apple_gemm_nt_mma_kernel(
    z: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    n_in: Int32,
    k_in: Int32,
):
    comptime SGM = 2
    comptime SGN = 2
    comptime FM = 4
    comptime FN = 4
    comptime KB = 16
    comptime NSG = SGM * SGN
    comptime NT = NSG * 32
    comptime BM = 8 * FM * SGM
    comptime BN = 8 * FN * SGN
    comptime AST = BM + 4
    comptime BST = KB + 4
    comptime NF = FM * FN
    var m = Int(m_in)
    var n = Int(n_in)
    var k = Int(k_in)
    var tid = Int(thread_idx.x)
    var sg = tid // 32
    var lane = tid % 32
    var sgm = sg // SGN
    var sgn = sg % SGN
    var m0 = Int(block_idx.x) * BM
    var n0 = Int(block_idx.y) * BN
    var qd = lane // 4
    var frow = (qd & 4) + ((lane // 2) % 4)
    var fcol = (qd & 2) * 2 + (lane % 2) * 2
    var at = stack_allocation[KB * AST, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var bt = stack_allocation[BN * BST, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var wmin = stack_allocation[2 * NSG, Scalar[DType.uint32], address_space = AddressSpace.SHARED]()
    var acc = Array[_AMMA_M64, NF](fill=_AMMA_M64(0))
    var exact_ok = True
    var windows = (k + KB - 1) // KB
    var ra = _amma_gload[BM, KB, NT](x, k, 1, m0, m, 0, min(KB, k), tid, False)
    var rb = _amma_gload[BN, KB, NT](y, k, 1, n0, n, 0, min(KB, k), tid, False)
    for w in range(windows):
        var k0 = w * KB
        var chunk = min(KB, k - k0)
        var ea = _amma_stage[BM, KB, NT, True, AST](at, ra, tid, False)
        var eb = _amma_stage[BN, KB, NT, False, BST](bt, rb, tid, False)
        ea = _admit_warp_min(ea)
        eb = _admit_warp_min(eb)
        if lane == 0:
            wmin[unsafe_offset=sg] = ea
            wmin[unsafe_offset=NSG + sg] = eb
        barrier()
        if w + 1 < windows:
            var k1 = k0 + KB
            ra = _amma_gload[BM, KB, NT](x, k, 1, m0, m, k1, min(KB, k - k1), tid, False)
            rb = _amma_gload[BN, KB, NT](y, k, 1, n0, n, k1, min(KB, k - k1), tid, False)
        var bea = UInt32(0xFF)
        var beb = UInt32(0xFF)
        comptime for q in range(NSG):
            bea = min(bea, wmin[unsafe_offset=q])
            beb = min(beb, wmin[unsafe_offset=NSG + q])
        var admitted = exact_ok and chunk == KB and (bea + beb) >= UInt32(GEMM_ADMIT_EXP_SUM)
        if not admitted:
            exact_ok = False
        if admitted:
            comptime for p8 in range(KB // 8):
                var af = Array[_AMMA_M64, FM](fill=_AMMA_M64(0))
                var bf = Array[_AMMA_M64, FN](fill=_AMMA_M64(0))
                comptime for fm in range(FM):
                    af[fm] = _amma_load_t(at.unsafe_offset((8 * p8) * AST).unsafe_offset((sgm * FM + fm) * 8), AST)
                comptime for fq in range(FN):
                    bf[fq] = _amma_load_t(bt.unsafe_offset(((sgn * FN + fq) * 8) * BST).unsafe_offset(8 * p8), BST)
                comptime for fm in range(FM):
                    comptime for fq in range(FN):
                        acc[fm * FN + fq] = _amma_mma(af[fm], bf[fq], acc[fm * FN + fq])
        else:
            for p in range(chunk):
                comptime for fm in range(FM):
                    var av = at[unsafe_offset=p * AST + (sgm * FM + fm) * 8 + frow]
                    comptime for fq in range(FN):
                        comptime for e in range(2):
                            var bv = bt[unsafe_offset=((sgn * FN + fq) * 8 + fcol + e) * BST + p]
                            acc[fm * FN + fq][e] = rtf_mul_add(av, bv, acc[fm * FN + fq][e])
        barrier()
    comptime for fm in range(FM):
        comptime for fq in range(FN):
            comptime for e in range(2):
                var i = m0 + (sgm * FM + fm) * 8 + frow
                var j = n0 + (sgn * FN + fq) * 8 + fcol + e
                if i < m and j < n:
                    comptime if is_defined["MOJOLEARN_APPLE_GEMM_NT_MMA_SABOTAGE"]():
                        z[unsafe_offset=i * n + j] = ftz(Float32(0.0) + ftz(acc[fm * FN + fq][e])) * Float32(1.0000001)
                    else:
                        z[unsafe_offset=i * n + j] = ftz(Float32(0.0) + ftz(acc[fm * FN + fq][e]))


def pinned_gemv_n_kernel(
    z: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    k_in: Int32,
):
    """`z[m] = x[m x k] ."""
    var m = Int(m_in)
    var k = Int(k_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= m:
        return
    var acc = Float32(0.0)
    for p in range(k):
        acc = rtf_mul_add(
            ftz(x.unsafe_load(i * k + p)), ftz(y.unsafe_load(p)), acc
        )
    z.unsafe_store(i, ftz(Float32(0.0) + ftz(acc)))


#: `pinned_gemv_n_tiled_kernel`: rows per block (one thread each) and the
#: column window staged per pass; the shared page is padded one float per
#: row so the per-thread row walk is bank-conflict free.
comptime GEMV_TILE_ROWS = 256
comptime GEMV_TILE_K = 32
comptime GEMV_TILE_STRIDE = GEMV_TILE_K + 1


def pinned_gemv_n_tiled_kernel(
    z: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    k_in: Int32,
):
    """`pinned_gemv_n_kernel`'s value, its loads coalesced (lane/gap-linear-nv,
    NVIDIA and AMD IDENTICAL). Thread `t` of block `b` still owns row
    `i = b * GEMV_TILE_ROWS + t` and runs the one chain
    `acc = rtf_mul_add(ftz(x[i, p]), ftz(y[p]), acc)`, p ascending, closed by
    `ftz(0 + ftz(acc))`. What moves: the block first copies the window
    `x[rows, p0 : p0 + GEMV_TILE_K]` into shared memory with consecutive
    threads on consecutive words, so a warp reads whole lines of X once,
    where the plain kernel's warp touched 32 rows' lines per column and
    re-read them from L2 (X does not fit in L1). Same chain, same bits.
    Launch `grid = ceil(m / GEMV_TILE_ROWS)`, `block = GEMV_TILE_ROWS`."""
    var m = Int(m_in)
    var k = Int(k_in)
    var tid = Int(thread_idx.x)
    var i0 = Int(block_idx.x) * GEMV_TILE_ROWS
    var i = i0 + tid
    var rows = min(GEMV_TILE_ROWS, m - i0)
    var xs = stack_allocation[
        GEMV_TILE_ROWS * GEMV_TILE_STRIDE,
        Scalar[DType.float32],
        address_space=AddressSpace.SHARED,
    ]()
    var ys = stack_allocation[
        GEMV_TILE_K, Scalar[DType.float32], address_space=AddressSpace.SHARED
    ]()
    var acc = Float32(0.0)
    var p0 = 0
    while p0 < k:
        var kt = min(GEMV_TILE_K, k - p0)
        var t = tid
        var total = rows * kt
        while t < total:
            var r = t // kt
            var c = t - r * kt
            xs[unsafe_offset=r * GEMV_TILE_STRIDE + c] = ftz(x.unsafe_load((i0 + r) * k + p0 + c))
            t += GEMV_TILE_ROWS
        if tid < kt:
            ys[unsafe_offset=tid] = ftz(y.unsafe_load(p0 + tid))
        barrier()
        if tid < rows:
            for pp in range(kt):
                acc = rtf_mul_add(xs[unsafe_offset=tid * GEMV_TILE_STRIDE + pp], ys[unsafe_offset=pp], acc)
        barrier()
        p0 += GEMV_TILE_K
    if i < m:
        z.unsafe_store(i, ftz(Float32(0.0) + ftz(acc)))


# TOMBSTONE: MOJOLEARN_537_GEMM_IDENT_SWAP (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 33a25f5e7e.
# Restore: git apply experiments/removed/MOJOLEARN_537_GEMM_IDENT_SWAP.patch; record in docs/TOMBSTONES.md.
# The name stays (bench/speed/gemm_speed_main.mojo imports it) as the folded constant.
comptime GEMM_IDENT_SWAP_537 = False


comptime PINNED_GEMM_TPB = 256


comptime GEMM_VECLEN = 4
comptime GEMM_KBLK = 32
comptime GEMM_ACC_ROWS_PER_TH = 4
comptime GEMM_ACC_COLS_PER_TH = 4
comptime GEMM_ACC_TH_ROWS = 16
comptime GEMM_ACC_TH_COLS = 16

comptime GEMM_THREADS = GEMM_ACC_TH_ROWS * GEMM_ACC_TH_COLS
comptime GEMM_MBLK = GEMM_ACC_ROWS_PER_TH * GEMM_ACC_TH_ROWS
comptime GEMM_NBLK = GEMM_ACC_COLS_PER_TH * GEMM_ACC_TH_COLS
comptime GEMM_SMEM_STRIDE = GEMM_KBLK + GEMM_VECLEN
comptime GEMM_SMEM_PAGE_X = GEMM_SMEM_STRIDE * GEMM_MBLK
comptime GEMM_SMEM_PAGE_Y = GEMM_SMEM_STRIDE * GEMM_NBLK


def gemm_nt(
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
) raises:
    """`z[m x n] = x[m x k] ."""
    # lane max-kernels-ab (Andrew, 2026-12-08): in a `fast` build on NVIDIA and AMD the product (its n == 1
    # matrix-vector form too) is MAX's, through the one body gemm/fast_matrix_units.mojo `vendor_matmul_nn_nt_into`
    # (decision, screening and owed rows beside GEMM_FAST_MAX_MATMUL there). Not compiled in an identical build, on
    # Apple or on the host; -D MOJOLEARN_GEMM_FAST_MAX_MATMUL_OFF restores the lines below.
    comptime if GEMM_FAST_MAX_MATMUL:
        from gemm.fast_matrix_units_fast import vendor_matmul_nn_nt_into
        if m > 0 and n > 0 and k > 0:
            if vendor_matmul_nn_nt_into(ctx, z, x, y, m, n, k, OP_NT):
                return
    if n == 1:
        gemv_n(ctx, z, x, y, m, k)
        return
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        comptime if GEMM_IDENT_SWAP_537:
            identical_gemm(ctx, z, x, y, m, n, k, OP_NT)
            return
        comptime if APPLE_GEMM_NT_TILED:
            if n <= 4:
                pass
            elif n <= 16:
                ctx.enqueue_function[apple_gemm_nt_tiled_kernel[256, 16, 4, 4]](
                    z.unsafe_ptr(), x.unsafe_ptr(), y.unsafe_ptr(),
                    Int32(m), Int32(n), Int32(k),
                    grid_dim=((m + 255) // 256, (n + 15) // 16, 1),
                    block_dim=(256, 1, 1),
                )
            else:
                var mma = False
                comptime if APPLE_GEMM_NT_MMA:
                    if m >= 64 and n >= 64:
                        mma = True
                        ctx.enqueue_function[apple_gemm_nt_mma_kernel](
                            z.unsafe_ptr(), x.unsafe_ptr(), y.unsafe_ptr(),
                            Int32(m), Int32(n), Int32(k),
                            grid_dim=((m + 63) // 64, (n + 63) // 64, 1),
                            block_dim=(128, 1, 1),
                        )
                if not mma:
                    ctx.enqueue_function[apple_gemm_nt_tiled_kernel[64, 64, 4, 4]](
                        z.unsafe_ptr(), x.unsafe_ptr(), y.unsafe_ptr(),
                        Int32(m), Int32(n), Int32(k),
                        grid_dim=((m + 63) // 64, (n + 63) // 64, 1),
                        block_dim=(256, 1, 1),
                    )
            if n > 4:
                return
        ctx.enqueue_function[pinned_gemm_nt_kernel](
            z.unsafe_ptr(),
            x.unsafe_ptr(),
            y.unsafe_ptr(),
            Int32(m),
            Int32(n),
            Int32(k),
            grid_dim=((m * n + PINNED_GEMM_TPB - 1) // PINNED_GEMM_TPB, 1, 1),
            block_dim=(PINNED_GEMM_TPB, 1, 1),
        )
        return
    # lane/identical-gemm-ktail (2026-10-15), MOJOLEARN_GEMM_FAST_RAGGED_K
    # (default OFF, A/B owed; see the define in gemm/afn_apple_fast.mojo):
    # FAST Apple, a `k` that is not whole simdgroup-kernel windows takes that
    # kernel instead of MAX's matmul, which leaves its fast kernel there.
    if afn_gemm_fp32_ragged_k_ptr_into(
        ctx, z.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        m, n, k, OP_NT,
    ):
        return
    var tz = TileTensor(z, row_major(m, n))
    var tx = TileTensor(x, row_major(m, k))
    var ty = TileTensor(y, row_major(n, k))
    matmul[transpose_b=True, target="gpu"](tz, tx, ty, ctx)


#: late-fix (2026-12-07): the float offset a row-block view of a Gram's `xt` starts on (256 bytes: the base
#: alignment CUDA and HIP give every allocation, above every vector-load requirement of the fast gemm routes).
comptime _GRAM_VIEW_ALIGN_FLOATS = 64


def _gcd(a: Int, b: Int) -> Int:
    """Greatest common divisor of two positive integers (the row quantum of `fast_gram_output_rows`)."""
    var x = a
    var y = b
    while y != 0:  # small-loop(Euclid's steps, a few per Gram call)
        var r = x % y
        x = y
        y = r
    return x


@fieldwise_init
struct _FastGramRowShard(Movable):
    """One owner of `fast_gram_output_rows`: a full copy of `xt` on its device,
    its block of `xt`'s rows (a view into that copy, released first) and its
    block of output rows."""
    var ctx: DeviceContext
    var xt: DeviceBuffer[DType.float32]
    var rows: DeviceBuffer[DType.float32]
    var output: DeviceBuffer[DType.float32]
    var first: Int
    var width: Int

    def __deinit__(deinit self):
        _ = self.output^
        _ = self.rows^
        _ = self.xt^
        try:
            self.ctx.synchronize()
        except:
            pass
        _ = self.ctx^


def fast_gram_output_rows(
    plan: DevicePlan,
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    xt: DeviceBuffer[DType.float32],
    m: Int,
    k: Int,
) raises -> Bool:
    """FAST self-Gram `z[m x m] = xt . xt^T` over the plan's devices.

    fast-refusals2 (2026-12-07): a `fast` library ran the Gram past the
    split-K capacity (`gemm_tn_via_transpose`, more than 128 features) on ONE
    device whatever the bound plan said, and said nothing. Here the output
    rows are split into whole row blocks, one per owner (rank r: rows
    `[m r / a, m (r + 1) / a)`, `a = min(count, m)`, each bound rounded down
    to the view quantum below); each owner holds a full
    copy of `xt` and runs the one-device fast `gemm_nt` (the same kernel the
    one-device call takes) for its rows against all of `xt`, and its block
    comes back to the root. False (nothing done) on a one-device plan. The
    decision is one `plan.single()` per call, outside every kernel loop.
    IDENTICAL never reaches this (`parallel_gram_outputs` shards there).
    """
    if plan.single():
        return False
    var count = Int(plan.setting)
    if count < 1 or count > 64:
        raise Error("parallel Gram requires 1..64 devices")
    if m < 2 or k < 1:
        return False
    count = min(count, m)
    var source = xt  # mutable view; the buffer stays caller-owned
    ctx.synchronize()
    # late-fix (2026-12-07): each owner's row block is a VIEW of its xt clone (was a `width * k` buffer and a
    # device-side copy of the block into it, per owner per Gram). The block's first row is rounded down to a
    # multiple of `quantum` rows, so the view starts `first * k` floats in, a multiple of _GRAM_VIEW_ALIGN_FLOATS
    # (256 bytes, the CUDA / HIP allocation alignment): gemm_nt's fast routes (MAX `matmul` through a row-major
    # TileTensor, the Apple ragged-k kernel on raw pointers) see the same row stride `k` and the same base
    # alignment as the copied buffer had, so no alignment, stride or tile-start requirement of the tuned kernel
    # can tell the view from the copy. The tuned kernel is untouched. Rounding moves at most quantum - 1 rows
    # between neighbouring owners (a reason from alignment, not from any shape). An owner left with no rows (m
    # small against count * quantum) gets no shard.
    var quantum = _GRAM_VIEW_ALIGN_FLOATS // _gcd(k, _GRAM_VIEW_ALIGN_FLOATS)
    var shards = List[_FastGramRowShard]()
    for rank in range(count):  # driver-loop: over the plan's device shards
        var first = (m * rank // count) // quantum * quantum
        var last = m if rank == count - 1 else (m * (rank + 1) // count) // quantum * quantum
        var width = last - first
        if width < 1:
            continue
        var device = driver_device_ctx(plan, rank)
        var local_xt = peer_clone(ctx, device, source)
        var rows = local_xt.create_sub_buffer[DType.float32](first * k, width * k)
        var output = device.enqueue_create_buffer[DType.float32](width * m)
        device.synchronize()
        shards.append(_FastGramRowShard(device^, local_xt^, rows^, output^, first, width))
    var owners = len(shards)
    var failed = List[Int](length=owners, fill=0)
    var sp = rebind[MutPointer[_FastGramRowShard, MutUntrackedOrigin]](shards.unsafe_ptr())
    var fp = rebind[MutPointer[Int, MutUntrackedOrigin]](failed.unsafe_ptr())
    def task(rank: Int) {imm sp, imm fp, imm m, imm k}:
        try:
            ref s = sp[unsafe_offset=rank]
            gemm_nt(s.ctx, s.output, s.rows, s.xt, s.width, m, k)
            s.ctx.synchronize()
        except:
            fp[unsafe_offset=rank] = 1
    host_parallelize(task, owners)
    for rank in range(owners):  # driver-loop: over the plan's device shards
        if failed[rank] != 0:
            raise Error("Gram output shard failed: " + String(rank))
    for rank in range(owners):  # driver-loop: over the plan's device shards
        ref s = shards[rank]
        var target = z.create_sub_buffer[DType.float32](s.first * m, s.width * m)
        s.output.enqueue_copy_to(target)
        s.ctx.synchronize()
    ctx.synchronize()
    _ = shards^  # the copies above run on the root's queue: past its wait
    _ = failed^
    _ = source^
    return True


def gemm_nt_gram(
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    xt: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
) raises:
    """Plan-less entry: reads the Gram plan once and forwards."""
    gemm_nt_gram(gram_plan_current(), ctx, z, xt, m, n, k)


def gemm_nt_gram(
    plan: DevicePlan,
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    xt: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
) raises:
    """`z[m x n] = xt[m x k] ."""
    if n == 1:
        raise Error(
            "gemm_nt_gram: n == 1 is not a Gram shape this entry serves."
            " gemm_nt's gemv route takes two mut buffers and cannot be"
            " handed one buffer twice; a 1 x 1 Gram is a dot product and"
            " belongs somewhere else."
        )
    # lane max-kernels-ab (Andrew, 2026-12-08): a `fast` build on NVIDIA and AMD runs the Gram on MAX's matmul
    # (gemm/fast_matrix_units.mojo `vendor_matmul_nn_nt_into`, one buffer as both operands) on a single-device
    # plan; a multi-device plan keeps its row sharding below. Not compiled in an identical build, on Apple or on
    # the host; -D MOJOLEARN_GEMM_FAST_MAX_MATMUL_OFF restores the lines below.
    comptime if GEMM_FAST_MAX_MATMUL:
        from gemm.fast_matrix_units_fast import vendor_matmul_nn_nt_into
        if plan.single() and m > 0 and k > 0:
            if vendor_matmul_nn_nt_into(ctx, z, xt, xt, m, n, k, OP_NT):
                return
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        var xtm = xt
        if m == n and parallel_gram_outputs[False](plan,ctx,z,xtm,m,k):
            return
        ctx.enqueue_function[pinned_gemm_nt_gram_kernel](
            z.unsafe_ptr(),
            xtm.unsafe_ptr(),
            Int32(m),
            Int32(n),
            Int32(k),
            Int32(0),
            Int32(0),  # full original extent; do not narrow m*n to Int32
            grid_dim=((m * n + PINNED_GEMM_TPB - 1) // PINNED_GEMM_TPB, 1, 1),
            block_dim=(PINNED_GEMM_TPB, 1, 1),
        )
        return
    # fast-refusals2 (2026-12-07): a multi-device plan shards the output rows
    # (one `plan.single()` test per call; before, the plan was ignored here).
    if m == n and fast_gram_output_rows(plan, ctx, z, xt, m, k):
        return
    # True alias Gram retains its original lifetime and plain NT epilogue.
    var scoped_xt = xt  # mutable view; shared buffer remains caller-owned
    var xp = scoped_xt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    # MOJOLEARN_GEMM_FAST_RAGGED_K (FAST default, _OFF to disable; see gemm_nt above): the
    # self-Gram reads `xt` as both operands; the kernel only reads them.
    if afn_gemm_fp32_ragged_k_ptr_into(
        ctx, z.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), xp, xp, m, n, k, OP_NT
    ):
        return
    var tz = TileTensor(z, row_major(m, n))
    var tx = TileTensor(xt, row_major(m, k))
    var ty = TileTensor(xt, row_major(n, k))
    matmul[transpose_b=True, target="gpu"](tz, tx, ty, ctx)


def gemm_tn(
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut xt: DeviceBuffer[DType.float32],
    mut xt2: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
) raises:
    """Plan-less entry: reads the Gram plan once and forwards."""
    gemm_tn(gram_plan_current(), ctx, z, x, xt, xt2, m, n, k)


def gemm_tn(
    plan: DevicePlan,
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut xt: DeviceBuffer[DType.float32],
    mut xt2: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
) raises:
    """`z[m x n] = x[k x m]^T .

    IDENTICAL: the split-K Gram kernel where it applies (`m == n <= 128`,
    the shipped OLS/PCA shapes, bits unchanged), and past its capacity the
    v1 profile's OP_TN arm (`identical_gemm_into`, one operand handed in
    twice) instead of the refusal that stood here until 2026-09-09. Both
    arms are pinned; they are different profiles, so a shape that crosses
    128 features changes profile, not vendor-dependence.
    """
    # lane max-kernels-ab (Andrew, 2026-12-08): a `fast` build on NVIDIA and AMD takes the transpose + Gram route
    # (the legacy fast set's own route below), whose Gram is MAX's matmul (`gemm_nt_gram`), in place of the
    # split-K Gram and the pinned OP_TN. `xt` must hold the m k transpose: callers that size it for the split-K
    # Gram only (one word where `gram_splitk_applies`) keep the lines below, so nothing is written past it.
    # Not compiled in an identical build, on Apple or on the host; -D MOJOLEARN_GEMM_FAST_MAX_MATMUL_OFF restores
    # the lines below.
    comptime if GEMM_FAST_MAX_MATMUL:
        if m == n and m > 0 and k > 0 and len(xt) >= m * k:
            gemm_tn_via_transpose(plan, ctx, z, x, xt, xt2, m, n, k)
            return
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        if not gram_splitk_applies(m, n, k):
            if m != n:
                raise Error(
                    "gemm_tn: NUMERIC_IDENTICAL refuses "
                    + String(m)
                    + " x "
                    + String(n)
                    + " x "
                    + String(k)
                    + ": this entry is the Gram case x^T . x with one"
                    + " operand and one width, so m must equal n."
                    + " Use the general product for other shapes."
                )
            gemm_tn_identical_v1(plan, ctx, z, x, xt2, m, k)
            return
    if gram_splitk_applies(m, n, k):
        gemm_tn_splitk_into(plan, ctx, z, x, xt, m, k)
        return
    comptime if APPLE_FAST_GEMM_TN_V1:
        if m == n:
            gemm_tn_identical_v1(plan, ctx, z, x, xt2, m, k)
            return
    gemm_tn_via_transpose(plan, ctx, z, x, xt, xt2, m, n, k)


def gemm_tn_identical_v1(
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut scratch: DeviceBuffer[DType.float32],
    m: Int,
    k: Int,
) raises:
    """Plan-less entry: reads the Gram plan once and forwards."""
    gemm_tn_identical_v1(gram_plan_current(), ctx, z, x, scratch, m, k)


def gemm_tn_identical_v1(
    plan: DevicePlan,
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut scratch: DeviceBuffer[DType.float32],
    m: Int,
    k: Int,
) raises:
    """`z[m x m] = x[k x m]^T . x[k x m]` on profile
    mojolearn.identical.gemm.fp32.v1 (OP_TN). `scratch` is `gemm_tn`'s
    `xt2` alias buffer (at least `k * m` floats) and serves as v1's
    workspace when it covers the plan; every plan v1 picks past the
    split-K capacity is a fused tile plan needing no workspace at all, so
    the allocate-and-wait branch below is the guard, not the path.
    """
    if parallel_gram_outputs[True](plan,ctx,z,x,m,k):
        return
    var x2 = x
    var need = identical_gemm_workspace_max_floats(m, m, k)
    if need <= k * m:
        identical_gemm_into(ctx, z, x, x2, scratch, m, m, k, OP_TN)
        return
    var ws = ctx.enqueue_create_buffer[DType.float32](need)
    ctx.synchronize()
    identical_gemm_into(ctx, z, x, x2, ws, m, m, k, OP_TN)
    ctx.synchronize()
    _ = ws^


def gemm_tn_via_transpose(
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut xt: DeviceBuffer[DType.float32],
    mut xt2: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
) raises:
    """Plan-less entry: reads the Gram plan once and forwards."""
    gemm_tn_via_transpose(gram_plan_current(), ctx, z, x, xt, xt2, m, n, k)


def gemm_tn_via_transpose(
    plan: DevicePlan,
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut xt: DeviceBuffer[DType.float32],
    mut xt2: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
) raises:
    """`z[m x n] = x[k x m]^T ."""
    from core.column_stats import (
        CUDA_MAX_GRID_YZ,
        TRANSPOSE_TILE,
        transpose_kernel,
    )

    if m != n:
        raise Error(
            "gemm_tn_via_transpose: m="
            + String(m)
            + " n="
            + String(n)
            + ". This entry is the GRAM case: one operand, one width. Its"
            " transpose is built at width m, and reading that block at width"
            " n runs off it. A genuine two-operand TN needs a second"
            " transpose at width n, which this does not do."
        )

    ctx.enqueue_function[transpose_kernel](
        xt.unsafe_ptr(),
        x.unsafe_ptr(),
        Int32(k),
        Int32(m),
        grid_dim=(
            (m + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE,
            min((k + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE, CUDA_MAX_GRID_YZ),
            1,
        ),
        block_dim=(TRANSPOSE_TILE, TRANSPOSE_TILE, 1),
    )
    gemm_nt_gram(plan, ctx, z, xt, m, n, k)
    _ = xt2



from linalg.gemv import gemv_gpu


comptime GEMV_FAST_PINNED_MAX_K = 64 if is_defined[
    "MOJOLEARN_LEGACY_NARROW_GEMV_PINNED"
]() else 32
"""FAST Apple: widest k the one-thread-per-row gemv takes. Was 64 (it split
taxi's 11 features from istella's 220 with nothing measured between);
removed as benchmark-tuned on 2026-10-04, replacement UNMEASURED. The rule
is now the SIMD width (32 on Apple): a SIMD-group-per-row gemv puts at most
one element on a lane below it, idling lanes, so a thread per row wins
there; from the SIMD width up every lane of the vendor kernel has work.
`-D MOJOLEARN_LEGACY_NARROW_GEMV_PINNED` restores 64."""


#: OLS predict's gemv (lane restore-classical-measured-routes, 2026-11-13).
#: The tiled kernel became the IDENTICAL NVIDIA/AMD `gemv_n` (812de59288,
#: 2026-10-02, NV_AMD_IDENTICAL_STEPS) for the QN objective's loads and was
#: never measured for predict. The board on record, same clock span (upload
#: + validation + call): ols taxi infer 0.8.25 (plain `pinned_gemv_n_kernel`)
#: NVIDIA 2.68 ms / AMD 1.51 ms vs 0.8.55 5.45 / 3.54 and candidate
#: 4c2340386abc 5.52 / 3.02 (2x); istella infer did not regress. One cell
#: each, with other 0.8.25 -> 0.8.37 harness/Python changes in between. So
#: OLS predict (`gemv_n_ols_predict`) launches the measured plain kernel in
#: IDENTICAL. The tiled kernel as its B arm (`-D MOJOLEARN_IDN_OLS_PREDICT_TILED`)
#: was timed on 2026-11-24 (nvc-ab-20261124T095727Z-92fd9f, NVIDIA L40S, job
#: nvc1-0002): 4 cells, median 0.98, ols infer istella 20.51 -> 19.77 ms and taxi
#: 1.53 -> 1.42 ms (noise), ols istella fit 509 -> 733 ms (1.44): not a winner,
#: deleted. Fit and every other `gemv_n` caller keep NV_AMD_IDENTICAL_STEPS. Both
#: kernels run the same chain per row: no bit moves.
# TOMBSTONE: MOJOLEARN_IDN_OLS_PREDICT_TILED (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 1900f1d297.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_OLS_PREDICT_TILED.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_IDN_OLS_PREDICT_TILED (NOISE/LOSER: 4 cells median 0.98, 0.93..1.44, ols istella fit 509 -> 733 ms; A/B nvc-ab-20261124T095727Z-92fd9f NVIDIA L40S) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at ba83d4655f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_OLS_PREDICT_TILED.ab-outcome-2.patch; record in docs/TOMBSTONES.md.


def gemv_n_ols_predict(
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[DType.float32],
    m: Int,
    k: Int,
) raises:
    """`z[m] = x[m x k] . y[k]` for OLS predict: IDENTICAL launches the
    plain one-thread-per-row `pinned_gemv_n_kernel` (the measured 0.8.25
    route); every other case is `gemv_n`."""
    # lane max-kernels-ab (Andrew, 2026-12-08): `fast` on NVIDIA and AMD is `gemv_n`, which is MAX's gemv there.
    comptime if GEMM_FAST_MAX_MATMUL:
        gemv_n(ctx, z, x, y, m, k)
        return
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        ctx.enqueue_function[pinned_gemv_n_kernel](
            z.unsafe_ptr(),
            x.unsafe_ptr(),
            y.unsafe_ptr(),
            Int32(m),
            Int32(k),
            grid_dim=((m + PINNED_GEMM_TPB - 1) // PINNED_GEMM_TPB, 1, 1),
            block_dim=(PINNED_GEMM_TPB, 1, 1),
        )
        return
    gemv_n(ctx, z, x, y, m, k)


def gemv_n(
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[DType.float32],
    m: Int,
    k: Int,
) raises:
    """`z[m] = x[m x k] ."""
    # lane max-kernels-ab (Andrew, 2026-12-08): a `fast` build on NVIDIA and AMD runs the matrix-vector product on
    # MAX's gemv through the one body gemm/fast_matrix_units.mojo `vendor_matmul_nn_nt_into` (OP_NT, n = 1). Not
    # compiled in an identical build, on Apple or on the host; -D MOJOLEARN_GEMM_FAST_MAX_MATMUL_OFF restores the
    # lines below.
    comptime if GEMM_FAST_MAX_MATMUL:
        from gemm.fast_matrix_units_fast import vendor_matmul_nn_nt_into
        if m > 0 and k > 0:
            if vendor_matmul_nn_nt_into(ctx, z, x, y, m, 1, k, OP_NT):
                return
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        # NVIDIA / AMD: the same chain per row, X staged through shared
        # memory (NV_AMD_IDENTICAL_STEPS).
        comptime if NV_AMD_IDENTICAL_STEPS:
            ctx.enqueue_function[pinned_gemv_n_tiled_kernel](
                z.unsafe_ptr(),
                x.unsafe_ptr(),
                y.unsafe_ptr(),
                Int32(m),
                Int32(k),
                grid_dim=((m + GEMV_TILE_ROWS - 1) // GEMV_TILE_ROWS, 1, 1),
                block_dim=(GEMV_TILE_ROWS, 1, 1),
            )
            return
        ctx.enqueue_function[pinned_gemv_n_kernel](
            z.unsafe_ptr(),
            x.unsafe_ptr(),
            y.unsafe_ptr(),
            Int32(m),
            Int32(k),
            grid_dim=((m + PINNED_GEMM_TPB - 1) // PINNED_GEMM_TPB, 1, 1),
            block_dim=(PINNED_GEMM_TPB, 1, 1),
        )
        return
    # FAST on Apple, k <= GEMV_FAST_PINNED_MAX_K: the one-thread-per-row
    # kernel beats the vendor gemv on narrow matrices.
    # TOMBSTONE: MOJOLEARN_GEMV_FAST_VENDOR (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 8fc20d312b.
    # Restore: git apply experiments/removed/MOJOLEARN_GEMV_FAST_VENDOR.patch; record in docs/TOMBSTONES.md.
    comptime if TARGET_HAS_APPLE_GPU:
        if k <= GEMV_FAST_PINNED_MAX_K:
            ctx.enqueue_function[pinned_gemv_n_kernel](
                z.unsafe_ptr(),
                x.unsafe_ptr(),
                y.unsafe_ptr(),
                Int32(m),
                Int32(k),
                grid_dim=((m + PINNED_GEMM_TPB - 1) // PINNED_GEMM_TPB, 1, 1),
                block_dim=(PINNED_GEMM_TPB, 1, 1),
            )
            return
    var tz = TileTensor(z, row_major(m, Int(1)))
    var tx = TileTensor(x, row_major(m, k))
    var ty = TileTensor(y, row_major(k, Int(1)))
    gemv_gpu[transpose_b=False](tz, tx, ty, ctx)
