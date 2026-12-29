# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The MoE expert products on Apple's simdgroup matrix unit (FAST + Apple,
lane apple-fast-gap-misc, 2026-10-03). Opt-in candidates, default OFF.

WHERE THE TIME GOES after REGTILE + DEVGROUP (M3 board, synthetic T 8,192,
D 1,024, F 2,816, E 8, top-2: 72.7 ms vs torch-eager-bf16 37.7 ms). The
products are 16,384 pairs x (2F x D + D x F) = 283 GFLOP (fma = 2); the
register-tiled kernels (sequence/moe_reg_fast.mojo) read 12 (8) threadgroup words
per 32 (16) scalar fmas, about 5 TFLOP/s. The matrix unit takes an 8 x 8 x 8
fragment product per instruction, its operands loaded per simdgroup.

MOJOLEARN_MOE_FAST_MMA: the hidden and out products as 8 x 8 fragment
products. A block is 64 pairs (of one expert, DEVGROUP's grouping) x BN
outputs, four simdgroups 2 x 2, each 32 pairs x BN / 2 outputs; the slab of
KB reduction words staged k-major for the pairs and row-major for the
weights. Each cell is still one fma chain over the reduction index
ascending (the matrix unit's per-cell order), with no per-step flush; FAST
only, quality on the board's rel_fro / max_rel_diff column.
  (_KB32, 32-word slabs, was deleted 2026-10-09: see the TOMBSTONE below.)
  (_WIDE, the 64 x 64 hidden block, was deleted 2026-10-10: see the TOMBSTONE below.)
  (_PF, the next slab's register prefetch, was deleted 2026-10-10: see the TOMBSTONE below.)"""
from max.gpu import block_idx, thread_idx
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from core.accelerator_target import TARGET_HAS_APPLE_GPU

from core.apple_air import simdgroup_load_t as _mm_load_t, simdgroup_mma as _mm_mma
from checks.numerics import ftz
from sequence.moe_act import moe_act
from sequence.ops import FP, ld, mul, st
from sequence.moe_reg import MOE_DEVGROUP

#: MOE_FAST_MMA is the FAST + Apple default since M3 A/B rab10-moemma (2026-10-05, afc_ab_def, full board
#: size, 1 run per arm): moe synthetic 71.39 -> 53.48 ms (-25.1%), output digest identical.
#: The bundle KB32 + WIDE + PF (rab10-moemmaall,
#: same A/B setup) was slower, moe 71.3 -> 146.8 ms; its three variants are deleted (TOMBSTONEs below).
# See docs/apple-fast/EXPERIMENTS.md (MOE_FAST_MMA); neural lane owns validation.
# TOMBSTONE: MOJOLEARN_MOE_FAST_MMA_KB32 (DROPPED-slower as the bundle KB32 + WIDE + PF: M3 rab10-moemmaall moe synthetic
# 71.3 -> 146.8 ms; never A/B-ed alone) deleted 2026-10-09 on lane/owed-deletions-D2: the 32-word slab; MM_KB is 16;
# code recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_MOE_FAST_MMA_KB32.patch
# TOMBSTONE: MOJOLEARN_MOE_FAST_MMA_WIDE (DROPPED-slower, bundle) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
# Tried: the hidden product as 64 pairs x 64 features (gate and up 32 fragments a simdgroup, MM_FNH 4) instead of 64 x 32; DROPPED with the bundle KB32 + WIDE + PF (M3 rab10-moemmaall moe synthetic 71.3 -> 146.8 ms, 2x slower; never A/B-ed alone). MM_FNH is 2.
# Restore: git apply experiments/removed/MOJOLEARN_MOE_FAST_MMA_WIDE.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_MOE_FAST_MMA_PF (DROPPED-slower, bundle) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
# Tried: the next slab's global words read into registers before the current slab's fragment products; DROPPED with the bundle KB32 + WIDE + PF (M3 rab10-moemmaall moe synthetic 71.3 -> 146.8 ms, 2x slower; never A/B-ed alone). The loads follow the slab's products.
# Restore: git apply experiments/removed/MOJOLEARN_MOE_FAST_MMA_PF.patch; record in docs/TOMBSTONES.md.
# Apple simdgroup intrinsics only: an NVIDIA/AMD target cannot link them
# (gfx942 lld: undefined air.simdgroup_matrix_*; box-run-2 compile fix).
# TOMBSTONE: MOJOLEARN_MOE_FAST_MMA_OFF (old path; EXP:1956 record, MOE_FAST_MMA is the M3 FAST default) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at 1e5b507b04.
# Restore: git apply experiments/removed/MOJOLEARN_MOE_FAST_MMA_OFF.patch
comptime MOE_MMA = TARGET_HAS_APPLE_GPU and MOE_DEVGROUP

comptime MM_KB = 16
comptime MM_SGM = 2
comptime MM_SGN = 2
comptime MM_FM = 4
comptime MM_NT = 32 * MM_SGM * MM_SGN
comptime MM_BM = 8 * MM_FM * MM_SGM
#: fragments per simdgroup along the outputs: hidden (gate and up each), out
comptime MM_FNH = 2
comptime MM_FNO = 4
comptime MM_BNH = 8 * MM_FNH * MM_SGN
comptime MM_BNO = 8 * MM_FNO * MM_SGN
#: padded strides: pairs k-major (BM + 4), weights row-major (KB + 4)
comptime MM_AST = MM_BM + 4
comptime MM_BST = MM_KB + 4

comptime _M64 = SIMD[DType.float32, 64]


def moe_mma_blocks(n_pairs: Int, n_experts: Int, n_out: Int, bn: Int) -> Int:
    """Grid upper bound: sum over e of ceil(c_e / BM) x tiles."""
    return (n_pairs // MM_BM + n_experts) * ((n_out + bn - 1) // bn)


@always_inline
def _mm_block_map(poff: FP, En: Int, nq: Int, b: Int) -> Tuple[Int, Int]:
    var base = 0
    for e in range(En):
        var c = Int(poff.unsafe_load(e + 1)) - Int(poff.unsafe_load(e))
        var nb = ((c + MM_BM - 1) // MM_BM) * nq
        if b < base + nb:
            return (e, b - base)
        base += nb
    return (-1, 0)


@always_inline
def _mm_gload[N: Int](src: FP, rows: Array[Int, N], k0: Int, K: Int, tid: Int) -> Array[Float32, N]:
    """Thread tid's words of a slab: item j is row (tid + NT j) // KB, column
    k0 + (tid + NT j) % KB of `src` (row offsets in `rows`, -1 = a zero row)."""
    var out = Array[Float32, N](fill=Float32(0.0))
    comptime for j in range(N):
        var q = tid + MM_NT * j
        var r = q // MM_KB
        var c = k0 + q - r * MM_KB
        if rows[j] >= 0 and c < K:
            out[j] = ld(src, rows[j] + c)
    return out^


def moe_hidden_mma_kernel(
    x: FP, gu: FP, order: FP, poff: FP, h: FP, d_model: Int32, n_ff: Int32, top_k: Int32, n_experts: Int32,
):
    """'silu': the fused product, no activation word among its arguments."""
    _hidden_mma[False](x, gu, order, poff, h, d_model, n_ff, top_k, n_experts, 0)


def moe_hidden_mma_act_kernel(
    x: FP, gu: FP, order: FP, poff: FP, h: FP,
    d_model: Int32, n_ff: Int32, top_k: Int32, n_experts: Int32, act: Int32,
):
    """The same product under the activation of code `act`."""
    _hidden_mma[True](x, gu, order, poff, h, d_model, n_ff, top_k, n_experts, Int(act))


@always_inline
def _hidden_mma[ANY: Bool](
    x: FP, gu: FP, order: FP, poff: FP, h: FP,
    d_model: Int32, n_ff: Int32, top_k: Int32, n_experts: Int32, act: Int,
):
    """h[pair, f] = silu(g) * u (ANY: the activation of code `act`) over a block 64 pairs x MM_BNH features of
    one expert, g and u fragment products over d."""
    comptime FN = MM_FNH
    comptime BN = MM_BNH
    comptime NX = MM_BM * MM_KB // MM_NT
    comptime NW = BN * MM_KB // MM_NT
    var D = Int(d_model)
    var F = Int(n_ff)
    var k = Int(top_k)
    var En = Int(n_experts)
    var nq = (F + BN - 1) // BN
    var m = _mm_block_map(poff, En, nq, Int(block_idx.x))
    var e = m[0]
    if e < 0:
        return
    var ti = m[1] // nq
    var qi = m[1] - ti * nq
    var p0 = Int(poff.unsafe_load(e)) + ti * MM_BM
    var p1 = Int(poff.unsafe_load(e + 1))
    var q0 = qi * BN
    var tid = Int(thread_idx.x)
    var sg = tid // 32
    var lane = tid % 32
    var sgm = sg // MM_SGN
    var sgn = sg % MM_SGN
    var qd = lane // 4
    var frow = (qd & 4) + ((lane // 2) % 4)
    var fcol = (qd & 2) * 2 + (lane % 2) * 2
    var at = stack_allocation[MM_KB * MM_AST, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var gt = stack_allocation[BN * MM_BST, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var ut = stack_allocation[BN * MM_BST, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var xrow = Array[Int, NX](fill=-1)
    comptime for j in range(NX):
        var rp = p0 + (tid + MM_NT * j) // MM_KB
        if rp < p1:
            xrow[j] = (Int(order.unsafe_load(rp)) // k) * D
    var grow = Array[Int, NW](fill=-1)
    var urow = Array[Int, NW](fill=-1)
    comptime for j in range(NW):
        var f = q0 + (tid + MM_NT * j) // MM_KB
        if f < F:
            grow[j] = (e * 2 * F + f) * D
            urow[j] = (e * 2 * F + F + f) * D
    var accg = Array[_M64, MM_FM * FN](fill=_M64(0))
    var accu = Array[_M64, MM_FM * FN](fill=_M64(0))
    var xv = _mm_gload[NX](x, xrow, 0, D, tid)
    var gv = _mm_gload[NW](gu, grow, 0, D, tid)
    var uv = _mm_gload[NW](gu, urow, 0, D, tid)
    var d0 = 0
    while d0 < D:
        comptime for j in range(NX):
            var q = tid + MM_NT * j
            var r = q // MM_KB
            at[unsafe_offset=(q - r * MM_KB) * MM_AST + r] = xv[j]
        comptime for j in range(NW):
            var q = tid + MM_NT * j
            var r = q // MM_KB
            gt[unsafe_offset=r * MM_BST + q - r * MM_KB] = gv[j]
            ut[unsafe_offset=r * MM_BST + q - r * MM_KB] = uv[j]
        barrier()
        var d1 = d0 + MM_KB
        # TOMBSTONE: MOJOLEARN_MOE_FAST_MMA_PF (DROPPED-slower, bundle) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
        # Tried: MOE_FAST_MMA_PF's early slab load (hidden kernel).
        # Restore: git apply experiments/removed/MOJOLEARN_MOE_FAST_MMA_PF.patch; record in docs/TOMBSTONES.md.
        comptime for p8 in range(MM_KB // 8):
            var af = Array[_M64, MM_FM](fill=_M64(0))
            comptime for fm in range(MM_FM):
                af[fm] = _mm_load_t(at.unsafe_offset((8 * p8) * MM_AST).unsafe_offset((sgm * MM_FM + fm) * 8), MM_AST)
            comptime for fq in range(FN):
                var gf = _mm_load_t(gt.unsafe_offset(((sgn * FN + fq) * 8) * MM_BST).unsafe_offset(8 * p8), MM_BST)
                var uf = _mm_load_t(ut.unsafe_offset(((sgn * FN + fq) * 8) * MM_BST).unsafe_offset(8 * p8), MM_BST)
                comptime for fm in range(MM_FM):
                    accg[fm * FN + fq] = _mm_mma(af[fm], gf, accg[fm * FN + fq])
                    accu[fm * FN + fq] = _mm_mma(af[fm], uf, accu[fm * FN + fq])
        barrier()
        if d1 < D:
            xv = _mm_gload[NX](x, xrow, d1, D, tid)
            gv = _mm_gload[NW](gu, grow, d1, D, tid)
            uv = _mm_gload[NW](gu, urow, d1, D, tid)
        d0 = d1
    comptime if ANY:
        # the activation's formulas stand at ONE site, in a loop over the thread's cells (sequence/moe_act.mojo)
        comptime CELLS = MM_FM * FN * 2
        var lpair = Array[Int, MM_FM](fill=-1)
        var gates = Array[Float32, CELLS](fill=Float32(0.0))
        var ups = Array[Float32, CELLS](fill=Float32(0.0))
        comptime for fm in range(MM_FM):
            var rp = p0 + (sgm * MM_FM + fm) * 8 + frow
            if rp < p1:
                lpair[fm] = Int(order.unsafe_load(rp))
            comptime for fq in range(FN):
                comptime for c2 in range(2):
                    gates[(fm * FN + fq) * 2 + c2] = ftz(accg[fm * FN + fq][c2])
                    ups[(fm * FN + fq) * 2 + c2] = ftz(accu[fm * FN + fq][c2])
        for cell in range(CELLS):
            var pair = lpair[cell // (2 * FN)]
            var f = q0 + (sgn * FN + (cell // 2) % FN) * 8 + fcol + cell % 2
            if pair >= 0 and f < F:
                st(h, pair * F + f, mul(moe_act[True](gates[cell], act), ups[cell]))
    else:
        comptime for fm in range(MM_FM):
            var rp = p0 + (sgm * MM_FM + fm) * 8 + frow
            if rp < p1:
                var pair = Int(order.unsafe_load(rp))
                comptime for fq in range(FN):
                    comptime for c2 in range(2):
                        var f = q0 + (sgn * FN + fq) * 8 + fcol + c2
                        if f < F:
                            var g = ftz(accg[fm * FN + fq][c2])
                            var u = ftz(accu[fm * FN + fq][c2])
                            st(h, pair * F + f, mul(moe_act[False](g, 0), u))


def moe_out_mma_kernel(
    h: FP, dn: FP, order: FP, poff: FP, s: FP,
    d_model: Int32, n_ff: Int32, n_experts: Int32,
):
    """s[pair, d] = h[pair, :] . down[e, d, :] over a block 64 pairs x
    MM_BNO outputs of one expert, fragment products over f."""
    comptime FN = MM_FNO
    comptime BN = MM_BNO
    comptime NX = MM_BM * MM_KB // MM_NT
    comptime NW = BN * MM_KB // MM_NT
    var D = Int(d_model)
    var F = Int(n_ff)
    var En = Int(n_experts)
    var nq = (D + BN - 1) // BN
    var m = _mm_block_map(poff, En, nq, Int(block_idx.x))
    var e = m[0]
    if e < 0:
        return
    var ti = m[1] // nq
    var qi = m[1] - ti * nq
    var p0 = Int(poff.unsafe_load(e)) + ti * MM_BM
    var p1 = Int(poff.unsafe_load(e + 1))
    var q0 = qi * BN
    var tid = Int(thread_idx.x)
    var sg = tid // 32
    var lane = tid % 32
    var sgm = sg // MM_SGN
    var sgn = sg % MM_SGN
    var qd = lane // 4
    var frow = (qd & 4) + ((lane // 2) % 4)
    var fcol = (qd & 2) * 2 + (lane % 2) * 2
    var at = stack_allocation[MM_KB * MM_AST, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var wt = stack_allocation[BN * MM_BST, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var hrow = Array[Int, NX](fill=-1)
    comptime for j in range(NX):
        var rp = p0 + (tid + MM_NT * j) // MM_KB
        if rp < p1:
            hrow[j] = Int(order.unsafe_load(rp)) * F
    var wrow = Array[Int, NW](fill=-1)
    comptime for j in range(NW):
        var d = q0 + (tid + MM_NT * j) // MM_KB
        if d < D:
            wrow[j] = (e * D + d) * F
    var acc = Array[_M64, MM_FM * FN](fill=_M64(0))
    var hv = _mm_gload[NX](h, hrow, 0, F, tid)
    var wv = _mm_gload[NW](dn, wrow, 0, F, tid)
    var f0 = 0
    while f0 < F:
        comptime for j in range(NX):
            var q = tid + MM_NT * j
            var r = q // MM_KB
            at[unsafe_offset=(q - r * MM_KB) * MM_AST + r] = hv[j]
        comptime for j in range(NW):
            var q = tid + MM_NT * j
            var r = q // MM_KB
            wt[unsafe_offset=r * MM_BST + q - r * MM_KB] = wv[j]
        barrier()
        var f1 = f0 + MM_KB
        # TOMBSTONE: MOJOLEARN_MOE_FAST_MMA_PF (DROPPED-slower, bundle) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
        # Tried: MOE_FAST_MMA_PF's early slab load (out kernel).
        # Restore: git apply experiments/removed/MOJOLEARN_MOE_FAST_MMA_PF.patch; record in docs/TOMBSTONES.md.
        comptime for p8 in range(MM_KB // 8):
            var af = Array[_M64, MM_FM](fill=_M64(0))
            comptime for fm in range(MM_FM):
                af[fm] = _mm_load_t(at.unsafe_offset((8 * p8) * MM_AST).unsafe_offset((sgm * MM_FM + fm) * 8), MM_AST)
            comptime for fq in range(FN):
                var bf = _mm_load_t(wt.unsafe_offset(((sgn * FN + fq) * 8) * MM_BST).unsafe_offset(8 * p8), MM_BST)
                comptime for fm in range(MM_FM):
                    acc[fm * FN + fq] = _mm_mma(af[fm], bf, acc[fm * FN + fq])
        barrier()
        if f1 < F:
            hv = _mm_gload[NX](h, hrow, f1, F, tid)
            wv = _mm_gload[NW](dn, wrow, f1, F, tid)
        f0 = f1
    comptime for fm in range(MM_FM):
        var rp = p0 + (sgm * MM_FM + fm) * 8 + frow
        if rp < p1:
            var pair = Int(order.unsafe_load(rp))
            comptime for fq in range(FN):
                comptime for c2 in range(2):
                    var d = q0 + (sgn * FN + fq) * 8 + fcol + c2
                    if d < D:
                        st(s, pair * D + d, acc[fm * FN + fq][c2])
