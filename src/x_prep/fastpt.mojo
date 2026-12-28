# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Lane af-ptimpute (2026-10-03): PowerTransformer's evaluation and the
`col_stats` stage as ROW-TILED grids. FAST + Apple only, each switch behind its
own switch (SI_ONEPASS is the FAST + Apple default since lane/apple-fast-batchv;
its defines were deleted 2026-11-15; docs/apple-fast/ab/ptimpute.md@d1c4050591):

  (-D MOJOLEARN_PT_FOLD_NOX, pt_fold_fast_kernel reading X only at K = 0,
   was deleted 2026-10-09: DROP; see the TOMBSTONE below.)
  PT_COLBATCH (no define of its own since 2026-11-08; on with PT_SCORE)
                                  the (pt_map, pt_fold) pair as `pt_tile_kernel`
                                  + `pt_tile_finish_kernel`: no T block, no LG
                                  block, one coalesced read of X per evaluation.
  (-D MOJOLEARN_PT_SPEC, COLBATCH's kernel over the speculated search, was
   deleted 2026-10-09: DROP; see the TOMBSTONE at the guards below.)
  (-D MOJOLEARN_PT_FUSED_TRANSFORM, the standardize tail fused into
   `cs_tile_kernel`, was deleted 2026-10-09: DROP; see the TOMBSTONE below.)
  SI_ONEPASS                      every col_stats stage as `cs_tile_kernel` +
                                  `cs_tile_finish_kernel`: one coalesced pass
                                  instead of two strided ones.
  (-D MOJOLEARN_PTIMPUTE_ALL, all of the above, was deleted 2026-10-09:
   DROP quality; see the TOMBSTONE at the guards below.)

Why (docs/apple-fast/notes/ptimpute.md@d1c4050591): the FAST fold gives a block ONE
column, so its 256 threads read words d apart, a cache line each, for every
row of the 220-column Istella block at every one of the 50 evaluations
(board power-transformer Istella: FAST 2,957 ms, IDENTICAL 433 ms). Here a
block is (row chunk, 32-column group): thread t owns column group*tpb + t
over the chunk's rows, so a simdgroup reads consecutive words of one row;
each thread folds count / mean / M2 by Welford into per-(chunk, column)
partials and a finish kernel (a block a column, a tree) merges them by
Chan's formula. FAST promises quality, not bits: Welford + Chan is never
less accurate than the serial two-pass fold. IDENTICAL never compiles a
call to this file (x_prep/device.mojo gates every launch).
"""
from max.gpu import block_idx, thread_idx
from std.memory import stack_allocation
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from x_prep.common import FP, IP, STAGE_INTS, p, is_nan, sti
from x_prep.prims import logf, sub, mul
from x_prep.transform import PT_STATE, pt_finish, power_log, power_from_log
from x_prep.pt_score import SCORE_WORDS, score_tile, score_finish
#: the switches, in a file every build reads (audit w956a); their history and tombstones stay below
from x_prep.fastpt_switch import PT_COLBATCH, PT_SCORE, SI_ONEPASS

# TOMBSTONE: MOJOLEARN_AFCL_P01 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 9995c7281f.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_P01.patch
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_AFCL_P01: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch

# HOLD-quality, 2026-10-04, gap26-pt-score-quality, source bc112b172:
# stress worst per-column regressions: lambda .01330737 (gate 1e-5),
# NLL/sample 4.083e-7 (1e-7), transform RMS 9.606e-5 (1e-5);
# normality nonfinite/shape gate also failed. Timing correctly skipped.
# Near-constant stress cols6/7 still round per-row log/y/dy in f32;
# f64 optima52.61/-63.39 exceed fixed[-8,8]. Reference col7 transform
# itself has std0/NaN normality. Cols0-5 improve; no isolated fix accepted.
# See docs/apple-fast/PT_SCORE.md@d1c4050591; diagnostics preserve all thresholds.
# Explicitly disables speculation, whose objective tree is incompatible.
# TOMBSTONE: MOJOLEARN_PT_SCORE (DROP quality, EXP:2280; the stable score is the FAST+Apple default through PT_SCORE_STABLE) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 1de4f202c5.
# Restore: git apply experiments/removed/MOJOLEARN_PT_SCORE.patch
# TOMBSTONE: MOJOLEARN_PTIMPUTE_ALL (DROP quality: M3 batchv-pt-all-istella 2,258 -> 512 ms, but M2 lambda max relative
# shift 9.5e-3, sklearn-f64 lambda error 5.7e-3 -> 6.3e-3 fails the 1e-4 gate) deleted 2026-10-09 on lane/owed-deletions-D2:
# the bundle alias; code recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_PTIMPUTE_ALL.patch
# TOMBSTONE: MOJOLEARN_PT_FOLD_NOX (DROP: moot under COLBATCH, docs/apple-fast/notes/ptimpute.md@d1c4050591; ptimpute-pt-nox-* no recorded gain)
# deleted 2026-10-09 on lane/owed-deletions-D2; code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_PT_FOLD_NOX.patch
# TOMBSTONE: MOJOLEARN_PT_SPEC (DROP: M3 ptimpute-pt-spec-istella +10% vs COLBATCH, ptimpute-pt-spec-vs-colbatch-istella
# 910 -> 1,012 ms) deleted 2026-10-09 on lane/owed-deletions-D2; code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_PT_SPEC.patch
# DROP-quality, M3 batchv-pt-nospec-istella / batchv-pt-nospec-taxi2:
# COLBATCH + FUSED_TRANSFORM + SI_ONEPASS: 2262 -> 425 / 305 -> 54.5 ms.
# M2 quality attributes the 9.5e-3 relative lambda shift to COLBATCH;
# SI alone keeps lambdas exact. See docs/apple-fast/EXPERIMENTS.md.
# TOMBSTONE: MOJOLEARN_PT_COLBATCH (DROP quality: the opt-in name alone; its kernels stay as the PT_SCORE default path)
# deleted 2026-11-08 by 4da10a301b; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/MOJOLEARN_PT_COLBATCH.patch
# TOMBSTONE: MOJOLEARN_PT_FUSED_TRANSFORM (DROP quality, with COLBATCH: batchv-pt-nospec-* lambda shift 9.5e-3; never A/B-ed
# alone; off under the default PT_SCORE_STABLE) deleted 2026-10-09 on lane/owed-deletions-D2; code recoverable at
# b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_PT_FUSED_TRANSFORM.patch
#: SI_ONEPASS: FAST + Apple DEFAULT since lane/apple-fast-batchv (2026-10-03), M3 A/B vs main:
#: simple-imputer istella 303.7 -> 273.7 ms, taxi 26.4 -> 21.0 ms; quality (tools/batchv_quality.sh,
#: M2): median statistics exact, mean statistics within 1.2e-7 absolute (one float32 ulp).
# TOMBSTONE: MOJOLEARN_SI_ONEPASS (force-on knob; the one-pass col_stats is the FAST+Apple default, EXP:1888) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 11e4797706.
# Restore: git apply experiments/removed/MOJOLEARN_SI_ONEPASS.patch
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_SI_ONEPASS: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# TOMBSTONE: MOJOLEARN_SI_ONEPASS_OFF (old path; the one-pass col_stats is the FAST+Apple default, EXP:1888) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 8193833d2e.
# Restore: git apply experiments/removed/MOJOLEARN_SI_ONEPASS_OFF.patch
#: (PTIMPUTE_FLAGS, x_prep/fastpt_switch.mojo: bit 2 was PT_SPEC, bit 4 PT_FUSED_TRANSFORM and bit 16 PT_FOLD_NOX, all deleted
#: 2026-10-09)

#: threads per block of the finish kernels (a block a column, a tree)
comptime TGR = 256
#: the tile set: rows per chunk, picked by d at run time (`tile_rows`), a
#: range rule on occupancy, not a shape table: a block is one thread per
#: column (`tile_tpb`), so for d >= 64 a 256-row chunk already fills the
#: device; below 64 columns a block is at most two warps, and 64-row chunks
#: give 4x the blocks so the grid keeps ~1e5+ threads at 1M rows. The 64-column
#: cut is a measured value (two board widths, d = 11 and 220): needs
#: neighbor-shape validation (d = 32, 48, 63, 64, 96, 128)
comptime ROWS_WIDE = 256
comptime ROWS_NARROW = 64
#: the most speculated candidates a thread keeps in registers (S <= 3)
comptime PT_MAXM = 7

comptime OP_COL_STATS = 1
comptime OP_PT_FOLD = 106


#: lane apple-fast-no-narrow-2 (2026-10-04): the cut was d >= 64, measured
#: at the two board widths only (11 and 220); removed as benchmark-tuned,
#: replacement UNMEASURED. The rule is now the block's SIMD-group count: a
# TOMBSTONE: MOJOLEARN_LEGACY_NARROW_FASTPT_ROWS (old path, EXP:1333 OWED, no A/B recorded) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at b4c2d444d0.
# Restore: git apply experiments/removed/MOJOLEARN_LEGACY_NARROW_FASTPT_ROWS.patch
#: block of ONE SIMD group (d <= 32, `tile_tpb`) takes 64-row chunks, 4x the
#: blocks, so each core still holds several SIMD groups; a block of two or
#: more SIMD groups takes 256-row chunks.


@always_inline
def tile_rows(d: Int) -> Int:
    return ROWS_WIDE if tile_tpb(d) > 32 else ROWS_NARROW


@always_inline
def tile_chunks(n: Int, d: Int) -> Int:
    var r = tile_rows(d)
    return max((n + r - 1) // r, 1)


@always_inline
def tile_tpb(d: Int) -> Int:
    """threads per block: a multiple of 32 covering d, at most 256."""
    if d >= 256:
        return 256
    return ((d + 31) // 32) * 32


@always_inline
def tile_cgroups(d: Int) -> Int:
    var t = tile_tpb(d)
    return max((d + t - 1) // t, 1)


def pt_part_words(n: Int, d: Int, m: Int) -> Int:
    """Words of one evaluation's (chunk, column) partials over m candidates:
    count, sum J, then (mean, M2) per candidate."""
    comptime if PT_SCORE:
        return tile_chunks(n, d) * d * SCORE_WORDS
    return tile_chunks(n, d) * d * (2 + 2 * m)


def cs_part_words(n: Int, d: Int) -> Int:
    """Words of `cs_tile_kernel`'s partials: count, mean, M2, min, max, maxabs."""
    return tile_chunks(n, d) * d * 6


@always_inline
def _chan(mut na: Float32, mut ma: Float32, mut sa: Float32, nb: Float32, mb: Float32, sb: Float32):
    """Chan's merge of two (count, mean, M2) partials into the first."""
    if nb == Float32(0):
        return
    if na == Float32(0):
        na = nb
        ma = mb
        sa = sb
        return
    var n = na + nb
    var delta = mb - ma
    ma = ma + delta * (nb / n)
    sa = sa + sb + delta * delta * (na * nb / n)
    na = n


def pt_tile_kernel(f: FP, pp: FP, X: Int32, n: Int32, d: Int32, method: Int32, LAMS: Int32, lstride: Int32,
                   M: Int32, STATE: Int32, first: Int32, rows: Int32, tpb: Int32):
    """One evaluation's partials for block (chunk = block_idx.x, column group =
    block_idx.y): thread t owns column group*tpb + t over rows chunk*rows ..;
    for each non-NaN x it computes the lambda-free logarithm and, for each
    of the M candidates (lambda LAMS[c*lstride + j]: LEVAL[c] in the staged
    search, SPL[c*M + j] speculated), the transform `power_from_log` in
    registers and folds count / mean / M2 by Welford; `first` also folds sum
    J. Partials at pp[((chunk*d + c) * (2 + 2M)) ..]: count, sum J, then
    (mean, M2) per candidate. A skipped column (state word 7, a constant
    column) writes nothing."""
    var c = Int(block_idx.y) * Int(tpb) + Int(thread_idx.x)
    var dd = Int(d)
    if c >= dd:
        return
    var S = Int(STATE) + c * PT_STATE
    if f[unsafe_offset=S + 7] != Float32(0):
        return
    var m = Int(M)
    var meth = Int(method)
    var chunk = Int(block_idx.x)
    var row0 = chunk * Int(rows)
    var row1 = min(row0 + Int(rows), Int(n))
    var lam = Array[Float32, PT_MAXM](fill=Float32(0))
    var mean = Array[Float32, PT_MAXM](fill=Float32(0))
    var m2 = Array[Float32, PT_MAXM](fill=Float32(0))
    var lb = Int(LAMS) + c * Int(lstride)
    for j in range(m):
        lam[j] = f[unsafe_offset=lb + j]
    var cnt = Float32(0)
    var sj = Float32(0)
    var xb = Int(X)
    var want_j = first != 0
    for i in range(row0, row1):
        var x = f[unsafe_offset=xb + i * dd + c]
        if is_nan(x):
            continue
        cnt += Float32(1)
        var nonneg = x >= Float32(0)
        var lg = power_log(x, meth)
        if want_j:
            if meth == 1 or nonneg:
                sj += lg
            else:
                sj -= lg
        for j in range(m):
            var tv = power_from_log(lg, nonneg, lam[j], meth)
            var delta = tv - mean[j]
            mean[j] += delta / cnt
            m2[j] += delta * (tv - mean[j])
    var W = 2 + 2 * m
    var o = (chunk * dd + c) * W
    pp[unsafe_offset=o] = cnt
    pp[unsafe_offset=o + 1] = sj
    for j in range(m):
        pp[unsafe_offset=o + 2 + 2 * j] = mean[j]
        pp[unsafe_offset=o + 3 + 2 * j] = m2[j]


def pt_tile_finish_kernel(f: FP, pp: FP, q: IP, chunks: Int32):
    """The staged search's step for column block_idx.x from `pt_tile_kernel`'s
    partials (M = 1). q = pt_fold's [X, n, d, METHOD, T, K, STATE, LEVAL,
    LAMBDA]: the chunks merged by Chan on a tree, then `pt_finish` (the
    negative log-likelihood and the golden step) on thread 0; K = 0 keeps sum
    J and the count in the column's state as `pt_fold_unit` does."""
    var c = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var dd = p(q, 2)
    var S = p(q, 6) + c * PT_STATE
    if f[unsafe_offset=S + 7] != Float32(0):
        return
    var first = p(q, 5) == 0
    var sh_n = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_m = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_s = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_j = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var cn = Float32(0)
    var cm = Float32(0)
    var cs = Float32(0)
    var cj = Float32(0)
    for k in range(tid, Int(chunks), TGR):
        var o = (k * dd + c) * 4
        _chan(cn, cm, cs, pp[unsafe_offset=o], pp[unsafe_offset=o + 2], pp[unsafe_offset=o + 3])
        cj += pp[unsafe_offset=o + 1]
    sh_n[unsafe_offset=tid] = cn
    sh_m[unsafe_offset=tid] = cm
    sh_s[unsafe_offset=tid] = cs
    sh_j[unsafe_offset=tid] = cj
    barrier()
    var w = TGR // 2
    while w >= 1:
        if tid < w:
            var na = sh_n[unsafe_offset=tid]
            var ma = sh_m[unsafe_offset=tid]
            var sa = sh_s[unsafe_offset=tid]
            _chan(na, ma, sa, sh_n[unsafe_offset=tid + w], sh_m[unsafe_offset=tid + w], sh_s[unsafe_offset=tid + w])
            sh_n[unsafe_offset=tid] = na
            sh_m[unsafe_offset=tid] = ma
            sh_s[unsafe_offset=tid] = sa
            sh_j[unsafe_offset=tid] = sh_j[unsafe_offset=tid] + sh_j[unsafe_offset=tid + w]
        barrier()
        w //= 2
    if tid == 0:
        var total = sh_n[unsafe_offset=0]
        var sj = sh_j[unsafe_offset=0] if first else f[unsafe_offset=S + 8]
        if first:
            f[unsafe_offset=S + 8] = sj
            sti(f, S + 9, Int(total))
        pt_finish(c, f, q, Int(total), sj, sh_s[unsafe_offset=0])


# TOMBSTONE: MOJOLEARN_PT_SPEC (DROP: M3 ptimpute-pt-spec-istella +10% vs COLBATCH, ptimpute-pt-spec-vs-colbatch-istella
# 910 -> 1,012 ms) deleted 2026-10-09 on lane/owed-deletions-D2; code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_PT_SPEC.patch


def cs_tile_kernel(f: FP, pp: FP, X: Int32, n: Int32, d: Int32, rows: Int32, tpb: Int32):
    """`col_stats_unit`'s folds for block (chunk, column group), one pass: per
    non-NaN value count, mean, M2 (Welford), min, max, maxabs into pp[(chunk*d
    + c) * 6 ..]."""
    # TOMBSTONE: MOJOLEARN_PT_FUSED_TRANSFORM (DROP quality, with COLBATCH: batchv-pt-nospec-* lambda shift 9.5e-3; never A/B-ed
    # alone; off under the default PT_SCORE_STABLE) deleted 2026-10-09 on lane/owed-deletions-D2; code recoverable at
    # b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_PT_FUSED_TRANSFORM.patch
    var c = Int(block_idx.y) * Int(tpb) + Int(thread_idx.x)
    var dd = Int(d)
    if c >= dd:
        return
    var chunk = Int(block_idx.x)
    var row0 = chunk * Int(rows)
    var row1 = min(row0 + Int(rows), Int(n))
    var inf = Float32(3.4028235e38)
    var cnt = Float32(0)
    var mean = Float32(0)
    var m2 = Float32(0)
    var lo = inf
    var hi = -inf
    var ma = Float32(0)
    var xb = Int(X)
    for i in range(row0, row1):
        var x = f[unsafe_offset=xb + i * dd + c]
        if is_nan(x):
            continue
        var v = x
        # TOMBSTONE: MOJOLEARN_AFCL_P01 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 9995c7281f.
        # Restore: git apply experiments/removed/MOJOLEARN_AFCL_P01.patch
        # DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_AFCL_P01: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
        cnt += Float32(1)
        var delta = v - mean
        mean += delta / cnt
        m2 += delta * (v - mean)
        lo = min(lo, v)
        hi = max(hi, v)
        ma = max(ma, abs(v))
    var o = (chunk * dd + c) * 6
    pp[unsafe_offset=o] = cnt
    pp[unsafe_offset=o + 1] = mean
    pp[unsafe_offset=o + 2] = m2
    pp[unsafe_offset=o + 3] = lo
    pp[unsafe_offset=o + 4] = hi
    pp[unsafe_offset=o + 5] = ma


def cs_tile_finish_kernel(f: FP, pp: FP, chunks: Int32, d: Int32, O: Int32):
    """`col_stats_unit`'s six rows for column block_idx.x from `cs_tile_kernel`'s
    partials: count, mean, var (population), min, max, maxabs; zeros when
    the column is empty."""
    var c = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var dd = Int(d)
    var sh_n = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_m = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_s = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_lo = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_hi = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_ma = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var inf = Float32(3.4028235e38)
    var cn = Float32(0)
    var cm = Float32(0)
    var cs = Float32(0)
    var lo = inf
    var hi = -inf
    var ma = Float32(0)
    for k in range(tid, Int(chunks), TGR):
        var o = (k * dd + c) * 6
        _chan(cn, cm, cs, pp[unsafe_offset=o], pp[unsafe_offset=o + 1], pp[unsafe_offset=o + 2])
        if pp[unsafe_offset=o] > Float32(0):
            lo = min(lo, pp[unsafe_offset=o + 3])
            hi = max(hi, pp[unsafe_offset=o + 4])
            ma = max(ma, pp[unsafe_offset=o + 5])
    sh_n[unsafe_offset=tid] = cn
    sh_m[unsafe_offset=tid] = cm
    sh_s[unsafe_offset=tid] = cs
    sh_lo[unsafe_offset=tid] = lo
    sh_hi[unsafe_offset=tid] = hi
    sh_ma[unsafe_offset=tid] = ma
    barrier()
    var w = TGR // 2
    while w >= 1:
        if tid < w:
            var na = sh_n[unsafe_offset=tid]
            var mma = sh_m[unsafe_offset=tid]
            var sa = sh_s[unsafe_offset=tid]
            _chan(na, mma, sa, sh_n[unsafe_offset=tid + w], sh_m[unsafe_offset=tid + w], sh_s[unsafe_offset=tid + w])
            sh_n[unsafe_offset=tid] = na
            sh_m[unsafe_offset=tid] = mma
            sh_s[unsafe_offset=tid] = sa
            sh_lo[unsafe_offset=tid] = min(sh_lo[unsafe_offset=tid], sh_lo[unsafe_offset=tid + w])
            sh_hi[unsafe_offset=tid] = max(sh_hi[unsafe_offset=tid], sh_hi[unsafe_offset=tid + w])
            sh_ma[unsafe_offset=tid] = max(sh_ma[unsafe_offset=tid], sh_ma[unsafe_offset=tid + w])
        barrier()
        w //= 2
    if tid == 0:
        var O_ = Int(O)
        var total = sh_n[unsafe_offset=0]
        if total > Float32(0):
            f[unsafe_offset=O_ + c] = total
            f[unsafe_offset=O_ + dd + c] = sh_m[unsafe_offset=0]
            f[unsafe_offset=O_ + 2 * dd + c] = sh_s[unsafe_offset=0] / total
            f[unsafe_offset=O_ + 3 * dd + c] = sh_lo[unsafe_offset=0]
            f[unsafe_offset=O_ + 4 * dd + c] = sh_hi[unsafe_offset=0]
            f[unsafe_offset=O_ + 5 * dd + c] = sh_ma[unsafe_offset=0]
        else:
            for r in range(6):
                f[unsafe_offset=O_ + r * dd + c] = Float32(0)


# ------------------------------------------------------------ launches (host side, x_prep/device.mojo)
def pt_colbatch_fold(mut ctx: DeviceContext, f: FP, pp: FP, hq: IP, qp: IP) raises:
    """A `pt_fold` stage (hq its host params, qp the device copy) as the tiled
    evaluation and the finish; the `pt_map` stage before it is skipped by the
    caller (nothing reads T or LG)."""
    var n = Int(hq[unsafe_offset=1])
    var d = Int(hq[unsafe_offset=2])
    var chunks = tile_chunks(n, d)
    var tpb = tile_tpb(d)
    comptime if PT_SCORE:
        ctx.enqueue_function[score_tile](f, pp, qp, Int32(tile_rows(d)), Int32(tpb),
            grid_dim=(chunks, tile_cgroups(d)), block_dim=tpb)
        ctx.enqueue_function[score_finish](f, pp, qp, Int32(chunks), grid_dim=d, block_dim=TGR)
        return
    var first = Int32(1) if Int(hq[unsafe_offset=5]) == 0 else Int32(0)
    ctx.enqueue_function[pt_tile_kernel](
        f, pp, hq[unsafe_offset=0], hq[unsafe_offset=1], hq[unsafe_offset=2], hq[unsafe_offset=3], hq[unsafe_offset=7], Int32(1), Int32(1), hq[unsafe_offset=6], first, Int32(tile_rows(d)), Int32(tpb),
        grid_dim=(chunks, tile_cgroups(d)), block_dim=tpb,
    )
    ctx.enqueue_function[pt_tile_finish_kernel](f, pp, qp, Int32(chunks), grid_dim=d, block_dim=TGR)


def cs_tile_stats(mut ctx: DeviceContext, f: FP, pp: FP, X: Int, n: Int, d: Int, O: Int) raises:
    """`col_stats` of the n x d block at X into the six rows at O, one tiled
    pass."""
    if n <= 0 or d <= 0:
        return
    var chunks = tile_chunks(n, d)
    var tpb = tile_tpb(d)
    ctx.enqueue_function[cs_tile_kernel](
        f, pp, Int32(X), Int32(n), Int32(d), Int32(tile_rows(d)), Int32(tpb),
        grid_dim=(chunks, tile_cgroups(d)), block_dim=tpb,
    )
    ctx.enqueue_function[cs_tile_finish_kernel](f, pp, Int32(chunks), Int32(d), Int32(O), grid_dim=d, block_dim=TGR)


def ptimpute_part_words(host_q: IP, stages: Int) -> Int:
    """The partials buffer's words over the program (1 when nothing here runs)."""
    var words = 1
    for s in range(stages):  # small-loop(stages: program stages): reads the op words of one program, a plan list, never data
        var op = Int(host_q.unsafe_load(s * STAGE_INTS))
        var hq = host_q.unsafe_offset(s * STAGE_INTS + 2)
        comptime if PT_COLBATCH:
            if op == OP_PT_FOLD:
                words = max(words, pt_part_words(Int(hq[unsafe_offset=1]), Int(hq[unsafe_offset=2]), 1))
        comptime if SI_ONEPASS:
            if op == OP_COL_STATS:
                words = max(words, cs_part_words(Int(hq[unsafe_offset=1]), Int(hq[unsafe_offset=2])))
    return words


# TOMBSTONE: MOJOLEARN_PT_FUSED_TRANSFORM (DROP quality, with COLBATCH: batchv-pt-nospec-* lambda shift 9.5e-3; never A/B-ed
# alone; off under the default PT_SCORE_STABLE) deleted 2026-10-09 on lane/owed-deletions-D2; code recoverable at
# b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_PT_FUSED_TRANSFORM.patch
