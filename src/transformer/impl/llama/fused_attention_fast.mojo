# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE `fast` LLAMA ATTENTION FORWARD ON NVIDIA AND AMD: one pass, online softmax (lane fast-3-neural, 2026-12-02;
Andrew 2026-12-02: no A/B, what is known faster is THE fast path).

Reached only from `fused_forward_launch_ran` (transformer/impl/llama/fused_attention.mojo) through ONE comptime
dispatch on `NF_ATTN_FLASH` (core/neural_fast_nvamd.mojo: the NVIDIA and AMD columns of every `fast` build, never
an identical build, never Apple, never the host column). Every identical build compiles the identical launcher
exactly as before; this module is imported there but nothing in it is instantiated outside the fast branch.

WHAT THE IDENTICAL FORWARD DOES (and `fast` ran until now). The fused forward keeps the profile's fold: pass 1 the
row maximum, pass 2 the denominator as a serial ascending chain, pass 3 the weights and the context chain. Each
pass sweeps the row tile's visible key range and RECOMPUTES every score (three Q.K dots per visible cell, two
exps and a division), every chain step pins its rounding (`_step`: RN FMA then a flush) and, before the launch, a
device max-abs scan of Q, K and V is read back to the host (one wait) to prove the masked-cell regime, and after
the kernel the corner flag is read back (a second wait).

WHAT `fast` RUNS HERE. One sweep: per key tile, one Q.K dot per cell (hardware FMA, no flush), the running row
maximum m and sum l rescaled by exp(m_old - m_new) (the online softmax), and the context accumulated as
acc * alpha + p V in FP32. One dot, one exp per visible cell, one exp per row per key tile; no regime scan, no
corner flag, no host wait: the call is enqueued and returns. Outputs keep the launcher's contract so every
consumer is unchanged: `ctxv` the context, `amax` the row maximum of the scaled visible scores, `denom` the sum of
exp(score - amax) over the visible keys (what the backward kernels read to rebuild the weights).

Same algorithm (softmax(Q K^T * scale + mask) V with the causal / window visibility of `_row_range`), FP32
accumulation throughout. Bits change in `fast` only; quality to watch beside time: lm mean_nll, transformer and
samba loss (no gate).

Layout and work split are the measured register-blocked forward's (`fused_attn_forward_regblocked_kernel`):
256 threads, `TQ` query rows (64 at head_dim 16 and 64, 16 at 128) of one (batch, head), key tiles of 32, the
contracted dimension staged in windows of `KS` through one shared page; thread (tr, tc) owns rows tr + 16 u and
keys tc + 16 v of a tile, and output columns tc + 16 w. Only `barrier()` is used (no warp shuffle), so the same
source is correct for NVIDIA warps of 32 and AMD wavefronts of 64. Every thread reaches every barrier: the key
tile loop bounds are block-uniform.

EXP (lane fast-4-neural, 2026-12-03). Both exps (the cell weight and the per-tile rescale) are `fast_exp`
(core/neural_fast_math.mojo): one ex2.approx (NVIDIA) / v_exp_f32 (AMD) after one multiply by log2 e, in place of
the stdlib's range-reduced exp. Relative error about 2^-22 per weight; the weights and the denominator take the same
exp, so the normalisation cancels most of it, and the scores already carry TF32 projections (2^-11). The backward
rebuilds the weights from `amax` and `denom` with its own exp: they differ by that 2^-22 relative, far under FP32
accumulation of the gradient folds.

Self-contained on purpose: this module imports only leaves (std, max.gpu, core.step_phase, core.neural_fast_math), never
fused_attention.mojo, so the dispatch adds no import cycle.
"""
from std.math import fma
from std.memory import bitcast, stack_allocation
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from core.step_phase import step_count_launch
from autograd.neural_fast_math import fast_exp

comptime FLASH_THREADS = 256
comptime FLASH_BK = 32
comptime _FLASH_TILE_STRIDE = FLASH_BK + 1


def attention_flash_fast_supported(hd: Int) -> Bool:
    """The head dims the one-pass forward is instantiated for; any other head dim keeps the launcher's own route."""
    return hd == 16 or hd == 64 or hd == 128


@always_inline
def _flash_row_range(t: Int, pos0: Int, key_lo: Int, window: Int, s: Int) -> Tuple[Int, Int]:
    """The packed key indices `[lo, hi]` query row `t` sees: `_row_range` of fused_attention.mojo, spelled here so
    this module stays a leaf."""
    var p_q = pos0 + t
    var hi = p_q - key_lo
    if hi > s - 1:
        hi = s - 1
    var lo = 0
    if window > 0:
        lo = p_q - window + 1 - key_lo
        if lo < 0:
            lo = 0
    return (lo, hi)


def flash_attn_forward_fast_kernel[HD: Int](
    ctxv: MutPointer[Float32, MutAnyOrigin],
    amax: MutPointer[Float32, MutAnyOrigin],
    denom: MutPointer[Float32, MutAnyOrigin],
    q_rope: MutPointer[Float32, MutAnyOrigin],
    k_cache: MutPointer[Float32, MutAnyOrigin],
    v_cache: MutPointer[Float32, MutAnyOrigin],
    l_in: Int32,
    nh_in: Int32,
    nkv_in: Int32,
    s_in: Int32,
    pos0_in: Int32,
    key_lo_in: Int32,
    window_in: Int32,
    scale_in: Float32,
):
    """One block: `TQ` query rows of one (batch, head), one pass over the visible key tiles (module docstring)."""
    comptime TQ = 16 if HD == 128 else 64
    comptime RPT = TQ // 16
    comptime BK = FLASH_BK
    comptime KS = 64 if HD == 128 else 16
    comptime STRIDE = KS + 4
    comptime CPT = HD // 16
    comptime QK_STAGE = (TQ + BK) * STRIDE
    comptime V_STAGE = BK * HD
    comptime STG = QK_STAGE if QK_STAGE > V_STAGE else V_STAGE
    comptime LOAD_SLOTS = (TQ + BK) * KS // FLASH_THREADS
    comptime V_SLOTS = BK * HD // FLASH_THREADS
    comptime TS = _FLASH_TILE_STRIDE
    comptime assert HD % KS == 0 and HD % 16 == 0, "flash forward: head_dim must be 16, 64 or 128"
    comptime assert (TQ + BK) * KS % FLASH_THREADS == 0, "flash forward: Q/K staging must split evenly"
    comptime assert BK * HD % FLASH_THREADS == 0, "flash forward: V staging must split evenly"

    var stg = stack_allocation[STG, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var tile = stack_allocation[TQ * TS, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var stats = stack_allocation[2 * TQ, Scalar[DType.float32], address_space = AddressSpace.SHARED]()

    var tid = Int(thread_idx.x)
    var tr = tid // 16
    var tc = tid % 16
    var l = Int(l_in)
    var nh = Int(nh_in)
    var nkv = Int(nkv_in)
    var s = Int(s_in)
    var pos0 = Int(pos0_in)
    var key_lo = Int(key_lo_in)
    var window = Int(window_in)
    var ntb = (l + TQ - 1) // TQ
    var raw = Int(block_idx.x)
    var t0 = (raw % ntb) * TQ
    var h = (raw // ntb) % nh
    var bb = raw // ntb // nh
    var kvbase = (bb * nkv + h // (nh // nkv)) * s * HD
    var t1 = min(t0 + TQ - 1, l - 1)
    var r0 = _flash_row_range(t0, pos0, key_lo, window, s)
    var r1 = _flash_row_range(t1, pos0, key_lo, window, s)
    var kb_lo = r0[0] // BK
    var kb_hi = r1[1] // BK
    var negmax = bitcast[DType.float32](UInt32(0xFF7FFFFF))

    # Row owner state (thread `tid < TQ` owns row `tid`): the running maximum and the running sum relative to it.
    var m_run = negmax
    var l_run = Float32(0.0)
    var cacc = SIMD[DType.float32, RPT * CPT](0.0)

    for kb in range(kb_lo, kb_hi + 1):
        # ---- scores: one Q.K dot per (row, key) cell, the contracted dimension in windows of KS ----
        var dots = SIMD[DType.float32, RPT * 2](0.0)
        comptime for pw in range(HD // KS):
            comptime for si in range(LOAD_SLOTS):
                var i = tid + si * FLASH_THREADS
                var r = i // KS
                var p = i % KS
                var x = Float32(0.0)
                if r < TQ:
                    var t = t0 + r
                    if t < l:
                        x = q_rope.unsafe_load((bb * l + t) * nh * HD + h * HD + pw * KS + p)
                else:
                    var j = kb * BK + r - TQ
                    if j < s:
                        x = k_cache.unsafe_load(kvbase + j * HD + pw * KS + p)
                stg.unsafe_store(r * STRIDE + p, x)
            barrier()
            comptime for p in range(KS):
                var qa = SIMD[DType.float32, RPT](0.0)
                var ka = SIMD[DType.float32, 2](0.0)
                comptime for u in range(RPT):
                    qa[u] = stg.unsafe_load((tr + u * 16) * STRIDE + p)
                comptime for v in range(2):
                    ka[v] = stg.unsafe_load((TQ + tc + v * 16) * STRIDE + p)
                comptime for u in range(RPT):
                    comptime for v in range(2):
                        dots[u * 2 + v] = fma(qa[u], ka[v], dots[u * 2 + v])
            barrier()
        comptime for u in range(RPT):
            var r = tr + u * 16
            var t = t0 + r
            var rr = _flash_row_range(t, pos0, key_lo, window, s)
            comptime for v in range(2):
                var jj = tc + v * 16
                var j = kb * BK + jj
                var sc = negmax
                if t < l and j >= rr[0] and j <= rr[1]:
                    sc = dots[u * 2 + v] * scale_in
                tile.unsafe_store(r * TS + jj, sc)
        barrier()

        # ---- the online softmax step: new row maximum and the rescale of what was folded so far ----
        if tid < TQ:
            var bmax = negmax
            comptime for jj in range(BK):
                var x = tile.unsafe_load(tid * TS + jj)
                if x > bmax:
                    bmax = x
            var m_new = m_run
            if bmax > m_new:
                m_new = bmax
            stats.unsafe_store(tid, m_new)
            stats.unsafe_store(TQ + tid, fast_exp(m_run - m_new))
            m_run = m_new
        # The V tile reuses the staging page: every thread passed the last dot barrier.
        comptime for si in range(V_SLOTS):
            var i = tid + si * FLASH_THREADS
            var j = kb * BK + i // HD
            var x = Float32(0.0)
            if j < s:
                x = v_cache.unsafe_load(kvbase + j * HD + i % HD)
            stg.unsafe_store(i, x)
        barrier()

        # ---- weights of this tile against the new maximum (each thread its own cells, in place) ----
        comptime for u in range(RPT):
            var r = tr + u * 16
            var t = t0 + r
            var rr = _flash_row_range(t, pos0, key_lo, window, s)
            var m_r = stats.unsafe_load(r)
            comptime for v in range(2):
                var jj = tc + v * 16
                var j = kb * BK + jj
                var pr = Float32(0.0)
                if t < l and j >= rr[0] and j <= rr[1]:
                    pr = fast_exp(tile.unsafe_load(r * TS + jj) - m_r)
                tile.unsafe_store(r * TS + jj, pr)
        barrier()

        # ---- running sum and context: rescale, then add this tile's p V ----
        if tid < TQ:
            var bsum = Float32(0.0)
            comptime for jj in range(BK):
                bsum += tile.unsafe_load(tid * TS + jj)
            l_run = fma(l_run, stats.unsafe_load(TQ + tid), bsum)
        comptime for u in range(RPT):
            var alpha = stats.unsafe_load(TQ + tr + u * 16)
            comptime for w in range(CPT):
                cacc[u * CPT + w] = cacc[u * CPT + w] * alpha
        comptime for jj in range(BK):
            var va = SIMD[DType.float32, CPT](0.0)
            comptime for w in range(CPT):
                va[w] = stg.unsafe_load(jj * HD + tc + w * 16)
            comptime for u in range(RPT):
                var pr = tile.unsafe_load((tr + u * 16) * TS + jj)
                comptime for w in range(CPT):
                    cacc[u * CPT + w] = fma(pr, va[w], cacc[u * CPT + w])
        barrier()

    # ---- outputs: the row statistics the backward reads, then the normalized context ----
    if tid < TQ:
        stats.unsafe_store(TQ + tid, l_run)
        if t0 + tid < l:
            var row = (bb * nh + h) * l + t0 + tid
            amax.unsafe_store(row, m_run)
            denom.unsafe_store(row, l_run)
    barrier()
    comptime for u in range(RPT):
        var t = t0 + tr + u * 16
        if t < l:
            var lr = stats.unsafe_load(TQ + tr + u * 16)
            var inv = Float32(0.0)
            if lr > Float32(0.0):
                inv = Float32(1.0) / lr
            comptime for w in range(CPT):
                ctxv.unsafe_store((bb * l + t) * nh * HD + h * HD + tc + w * 16, cacc[u * CPT + w] * inv)


def fused_forward_flash_fast(
    ctx: DeviceContext,
    mut ctxv: DeviceBuffer[DType.float32],
    mut amax: DeviceBuffer[DType.float32],
    mut denom: DeviceBuffer[DType.float32],
    mut q_rope: DeviceBuffer[DType.float32],
    mut k_cache: DeviceBuffer[DType.float32],
    mut v_cache: DeviceBuffer[DType.float32],
    b: Int,
    l: Int,
    nh: Int,
    nkv: Int,
    hd: Int,
    s: Int,
    pos0: Int,
    key_lo: Int,
    window: Int,
    scale: Float32,
) raises:
    """Enqueue the one-pass forward; `ctxv`, `amax` and `denom` are written as by the identical launcher on
    `FUSED_RAN`. The caller has checked `attention_flash_fast_supported(hd)`. No wait, no host read."""
    if b < 1 or l < 1 or nh < 1 or nkv < 1 or s < 1:
        return
    if hd == 128:
        comptime k128 = flash_attn_forward_fast_kernel[128]
        step_count_launch()
        ctx.enqueue_function[k128](
            ctxv.unsafe_ptr(), amax.unsafe_ptr(), denom.unsafe_ptr(), q_rope.unsafe_ptr(),
            k_cache.unsafe_ptr(), v_cache.unsafe_ptr(), Int32(l), Int32(nh), Int32(nkv), Int32(s),
            Int32(pos0), Int32(key_lo), Int32(window), scale,
            grid_dim=(b * nh * ((l + 15) // 16), 1, 1), block_dim=(FLASH_THREADS, 1, 1),
        )
    elif hd == 64:
        comptime k64 = flash_attn_forward_fast_kernel[64]
        step_count_launch()
        ctx.enqueue_function[k64](
            ctxv.unsafe_ptr(), amax.unsafe_ptr(), denom.unsafe_ptr(), q_rope.unsafe_ptr(),
            k_cache.unsafe_ptr(), v_cache.unsafe_ptr(), Int32(l), Int32(nh), Int32(nkv), Int32(s),
            Int32(pos0), Int32(key_lo), Int32(window), scale,
            grid_dim=(b * nh * ((l + 63) // 64), 1, 1), block_dim=(FLASH_THREADS, 1, 1),
        )
    else:
        comptime k16 = flash_attn_forward_fast_kernel[16]
        step_count_launch()
        ctx.enqueue_function[k16](
            ctxv.unsafe_ptr(), amax.unsafe_ptr(), denom.unsafe_ptr(), q_rope.unsafe_ptr(),
            k_cache.unsafe_ptr(), v_cache.unsafe_ptr(), Int32(l), Int32(nh), Int32(nkv), Int32(s),
            Int32(pos0), Int32(key_lo), Int32(window), scale,
            grid_dim=(b * nh * ((l + 63) // 64), 1, 1), block_dim=(FLASH_THREADS, 1, 1),
        )
