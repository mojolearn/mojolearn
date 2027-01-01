# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""t-SNE on the device: one thread per cell of `x_ann/tsne_core.mojo`; the
symmetrization runs on the device too (`x_ann/tsne_sym_device.mojo`, the
host function `tsne_symmetrize`'s CSR and words)."""

from max.gpu import block_idx, block_dim, thread_idx
from std.memory import stack_allocation
from std.time import perf_counter_ns
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from max.gpu.host import DeviceBuffer, DeviceContext
from std.atomic import Atomic, Ordering, fence
from max.gpu import grid_dim
from checks.kernel_matrix import TARGET_COLUMN, COLUMN_NVIDIA, COLUMN_AMD
from x_ann.device_ctx import x_ann_ctx
from core.admitted_finite_status import enqueue_finite_word
from core.device_fold import device_sum_f32_fixed
from core.device_room import device_room
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from x_ann.tsne_sym_device import tsne_symmetrize_device
from x_ann.stage_timer import AnnStages
from x_ann.knn_device import knn_enqueue

from metrics.checks.device_io import upload_f32, upload_i32, download_f32, download_i32
from x_ann.io import given_f32  # lane w1132b: X from the caller's words, or from its slot
from checks.numerics import ftz, identical_log
from checks.numerics import identical_div, identical_mul
from x_ann.tsne_core import ts_q
from x_ann.tsne_core import (
    F32P, I32P, ts_kl_cell, ts_perplexity_cell, ts_repulse_fold, ts_repulse_pair, ts_repulse_terms, ts_step_cell, ts_z_add,
    ts_all_cell, ts_given_cell, ts_grad_square_cell, ts_sum_cell, tsne_block_rows, tsne_nn, tsne_symmetrize, tsne_validate,
)
from x_ann.tsne_core import TS_BLOCK_WORDS, TS_LANE_FOLD, TS_LANES
from x_ann.pq_launch_words import _dp  # a device buffer as a kernel's argument (this family's one place)
from x_ann.mani_tsne_run import TS_ITER_CHECK, TSNE_INPUT_NEGATIVE, TSNE_NO_STOPS, TsneRules, tsne_check_input_status
# lane w1050: the affinities by another metric, its distances pairwise_distances' own run
from core.device_lent import LENT_INFINITE, LENT_NAN, LENT_NEGATIVE, handed_words, lent_marks
from core.fold_x_device import fold_x_new, fold_x_release, fold_x_store_into
from core.pairwise_ask import PairwiseAsk, pairwise_ask_of_ints
from core.session_context import sequence_ctx
from neighbors.impl.distance.detail.distance_cells import PD_PRECOMPUTED
from spatial.seam_pairwise import seam_pairwise_rows
from core.fit_history import history_at

comptime TPB = 128


from core.launch_words import launch_tid as _tid


def _grid(count: Int) -> Int:
    return (count + TPB - 1) // TPB


def perplexity_kernel(n: Int32, nn_d: F32P, nn: Int32, log_perp: Float32, p: F32P):
    var i = _tid()
    if i < Int(n):
        ts_perplexity_cell(i, nn_d, Int(nn), log_perp, p)


#: rows per threadgroup and staged candidate rows per tile of the repulsion
# TOMBSTONE: MOJOLEARN_ANN3_TSNE_RB32 (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 0c729eaf23.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_TSNE_RB32.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_ANN3_TSNE_RB32: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# TOMBSTONE: MOJOLEARN_ANN3_TSNE_RB64 (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at e114af5d32.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_TSNE_RB64.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_ANN3_TSNE_RB64: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
comptime RTB = 128
comptime RTJ = 256


def repulse_tiled_kernel(n: Int32, y: F32P, row_z: F32P, rep: F32P):
    """`ts_repulse_cell` with the candidate rows staged in threadgroup memory
    (lane ann-apple): tiles and rows ascending, so row i folds j = 0, 1, ...,
    n - 1 in the cell's order, each j through the cell's own
    `ts_repulse_pair` on ftz(y) (the staged values are flushed once; ftz is
    idempotent). The same bits."""
    var t = Int(thread_idx.x)
    var nr = Int(n)
    var i = Int(block_idx.x) * RTB + t
    var tile = stack_allocation[2 * RTJ, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var live = i < nr
    var y0 = Float32(0.0)
    var y1 = Float32(0.0)
    if live:
        y0 = ftz(y.unsafe_load(2 * i))
        y1 = ftz(y.unsafe_load(2 * i + 1))
    var z = Float32(0.0)
    var r0 = Float32(0.0)
    var r1 = Float32(0.0)
    # TS_LANE_FOLD (x_ann/tsne_core.mojo): lane s = j mod TS_LANES; a tile
    # starts at a multiple of RTJ, itself a multiple of TS_LANES
    comptime assert RTJ % TS_LANES == 0, "the repulsion tile must hold whole lane groups"
    var lz = SIMD[DType.float32, TS_LANES](0.0)
    var l0 = SIMD[DType.float32, TS_LANES](0.0)
    var l1 = SIMD[DType.float32, TS_LANES](0.0)
    var j0 = 0
    while j0 < nr:
        for e in range(t, 2 * RTJ, RTB):
            var v = Float32(0.0)
            if 2 * j0 + e < 2 * nr:
                v = ftz(y.unsafe_load(2 * j0 + e))
            tile[unsafe_offset=e] = v
        barrier()
        if live:
            var jn = RTJ if nr - j0 > RTJ else nr - j0
            comptime if TS_LANE_FOLD:
                for g in range(RTJ // TS_LANES):
                    comptime for s in range(TS_LANES):
                        var rl = g * TS_LANES + s
                        if rl < jn and j0 + rl != i:
                            var tm = ts_repulse_terms(y0, y1, tile[unsafe_offset=2 * rl], tile[unsafe_offset=2 * rl + 1])
                            var zz = lz[s]
                            var aa = l0[s]
                            var bb = l1[s]
                            ts_repulse_fold(tm, zz, aa, bb)
                            lz[s] = zz
                            l0[s] = aa
                            l1[s] = bb
            else:
                # four j at a time: their terms are independent, so they are
                # formed first and folded after in ascending j (the same
                # statements in the same fold order; only the independent work
                # overlaps). The group holding row i itself takes the plain loop.
                var r = 0
                while r + 4 <= jn:
                    if i >= j0 + r and i < j0 + r + 4:
                        for u in range(4):
                            if j0 + r + u != i:
                                ts_repulse_pair(y0, y1, tile[unsafe_offset=2 * (r + u)], tile[unsafe_offset=2 * (r + u) + 1], z, r0, r1)
                    else:
                        var ta = ts_repulse_terms(y0, y1, tile[unsafe_offset=2 * r], tile[unsafe_offset=2 * r + 1])
                        var tb = ts_repulse_terms(y0, y1, tile[unsafe_offset=2 * r + 2], tile[unsafe_offset=2 * r + 3])
                        var tc = ts_repulse_terms(y0, y1, tile[unsafe_offset=2 * r + 4], tile[unsafe_offset=2 * r + 5])
                        var td = ts_repulse_terms(y0, y1, tile[unsafe_offset=2 * r + 6], tile[unsafe_offset=2 * r + 7])
                        ts_repulse_fold(ta, z, r0, r1)
                        ts_repulse_fold(tb, z, r0, r1)
                        ts_repulse_fold(tc, z, r0, r1)
                        ts_repulse_fold(td, z, r0, r1)
                    r += 4
                while r < jn:
                    if j0 + r != i:
                        ts_repulse_pair(y0, y1, tile[unsafe_offset=2 * r], tile[unsafe_offset=2 * r + 1], z, r0, r1)
                    r += 1
        barrier()
        j0 += RTJ
    comptime if TS_LANE_FOLD:
        # the lane partials, ascending s, each add flushed
        comptime for s in range(TS_LANES):
            z = ftz(z + lz[s])
            r0 = ftz(r0 + l0[s])
            r1 = ftz(r1 + l1[s])
    if live:
        row_z.unsafe_store(i, z)
        rep.unsafe_store(2 * i, r0)
        rep.unsafe_store(2 * i + 1, r1)
# TOMBSTONE: MOJOLEARN_TSNE_FAST_SPLIT (DROPPED-quality) deleted 2026-09-28 by 2c209a63f; code recoverable at 2c209a63f^.
# Restore: git apply experiments/removed/MOJOLEARN_TSNE_FAST_SPLIT.patch; record in docs/TOMBSTONES.md.


# TOMBSTONE: MOJOLEARN_ANN3_TSNE_STEP_ROWS (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at bf400e5cfd.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_TSNE_STEP_ROWS.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_ANN3_TSNE_STEP_ROWS: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch


def z_level_kernel(ln: Int32, src: F32P, dst: F32P):
    """One level of Z's pinned pairwise tree (`ts_sum_cell`): node q =
    ftz(c[2q] + c[2q + 1]), an odd last node carried up unchanged."""
    var q = _tid()
    var l = Int(ln)
    if q < (l + 1) // 2:
        if 2 * q + 1 < l:
            dst.unsafe_store(q, ts_z_add(src.unsafe_load(2 * q), src.unsafe_load(2 * q + 1)))
        else:
            dst.unsafe_store(q, src.unsafe_load(2 * q))


def z_root_kernel(ln: Int32, src: F32P, z: F32P):
    """z = ftz(root) (0 for no rows)."""
    if _tid() == 0:
        z.unsafe_store(0, ftz(src.unsafe_load(0)) if Int(ln) > 0 else Float32(0.0))


def _ts_z(
    ctx: DeviceContext, n: Int, mut drz: DeviceBuffer[DType.float32], mut dz: DeviceBuffer[DType.float32],
    mut dzs: DeviceBuffer[DType.float32],
) raises:
    """Z = `ts_sum_cell`'s pinned pairwise tree over row_z, one parallel
    launch per level (ping-pong between drz and dzs; row_z is not read
    after Z), then the root. cpu-gpu-cleanup c-ann (2026-10-02): replaces
    the one-thread chain (`sum_kernel`) and Apple's opt-in one-threadgroup
    sum; the same nodes as the host column's stack form."""
    var src: F32P = drz.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dst: F32P = dzs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ln = n
    while ln > 1:
        var h = (ln + 1) // 2
        ctx.enqueue_function[z_level_kernel](Int32(ln), src, dst, grid_dim=_grid(h), block_dim=TPB)
        var t = src
        src = dst
        dst = t
        ln = h
    ctx.enqueue_function[z_root_kernel](Int32(ln), src, dz.unsafe_ptr(), grid_dim=1, block_dim=1)


# lane/gap-nv-classical2: the repulsion and Z on NVIDIA and AMD. The tiled
# kernel above runs one row per thread, 20k threads for the whole GPU, each
# forming every pair's terms (a correctly rounded divide) in its own serial
# loop. `repulse_split_kernel` forms the terms of RS_ROWS rows x RS_TJ
# candidates with every thread of the block (`ts_repulse_terms`, the same
# words) into threadgroup memory, then row i's owner folds them with
#: lane idn-regress (2026-10-05): TS_LANE_FOLD on the tiled route (Apple)
#: kept all TS_LANES lanes of three sums in one thread, 192 live floats, and
#: M3 t-SNE ran 2.2-2.6x slower than the single chain (idn5 board). Here a
#: row's lanes are split over RLQ threads (thread q owns lanes q * RLS ..
#: q * RLS + RLS - 1, each folded j ascending with the same statements),
#: the lane partials meet in threadgroup memory and the row's owner adds
#: them in ascending s from +0, each add flushed: the same lanes, the same
#: order, the same bits as `repulse_tiled_kernel`. Launch shape only.
# TOMBSTONE: MOJOLEARN_IDN_TSNE_LANES_SPLIT_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at e516269a44.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_TSNE_LANES_SPLIT_OFF.patch; record in docs/TOMBSTONES.md.
comptime TS_LANES_SPLIT = TS_LANE_FOLD
comptime RLQ = 4
comptime RLS = TS_LANES // RLQ
comptime RLB = 32
comptime RL_TPB = RLB * RLQ


def repulse_lanes_kernel(n: Int32, y: F32P, row_z: F32P, rep: F32P):
    """`repulse_tiled_kernel` under TS_LANE_FOLD with RLQ threads a row
    (see TS_LANES_SPLIT): the same words."""
    comptime assert TS_LANES % RLQ == 0, "a row's lanes split evenly"
    comptime assert RTJ % TS_LANES == 0, "the repulsion tile must hold whole lane groups"
    var t = Int(thread_idx.x)
    var nr = Int(n)
    var rr = t // RLQ
    var q = t % RLQ
    var i = Int(block_idx.x) * RLB + rr
    var tile = stack_allocation[2 * RTJ, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var part = stack_allocation[3 * RLB * TS_LANES, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var live = i < nr
    var y0 = Float32(0.0)
    var y1 = Float32(0.0)
    if live:
        y0 = ftz(y.unsafe_load(2 * i))
        y1 = ftz(y.unsafe_load(2 * i + 1))
    var lz = SIMD[DType.float32, RLS](0.0)
    var l0 = SIMD[DType.float32, RLS](0.0)
    var l1 = SIMD[DType.float32, RLS](0.0)
    var j0 = 0
    while j0 < nr:
        for e in range(t, 2 * RTJ, RL_TPB):
            var v = Float32(0.0)
            if 2 * j0 + e < 2 * nr:
                v = ftz(y.unsafe_load(2 * j0 + e))
            tile[unsafe_offset=e] = v
        barrier()
        if live:
            var jn = RTJ if nr - j0 > RTJ else nr - j0
            for g in range(RTJ // TS_LANES):
                comptime for u in range(RLS):
                    var rl = g * TS_LANES + q * RLS + u
                    if rl < jn and j0 + rl != i:
                        var tm = ts_repulse_terms(y0, y1, tile[unsafe_offset=2 * rl], tile[unsafe_offset=2 * rl + 1])
                        var zz = lz[u]
                        var aa = l0[u]
                        var bb = l1[u]
                        ts_repulse_fold(tm, zz, aa, bb)
                        lz[u] = zz
                        l0[u] = aa
                        l1[u] = bb
        barrier()
        j0 += RTJ
    comptime for u in range(RLS):
        var s = q * RLS + u
        part[unsafe_offset=rr * TS_LANES + s] = lz[u]
        part[unsafe_offset=(RLB + rr) * TS_LANES + s] = l0[u]
        part[unsafe_offset=(2 * RLB + rr) * TS_LANES + s] = l1[u]
    barrier()
    if live and q == 0:
        # the lane partials, ascending s, each add flushed
        var z = Float32(0.0)
        var r0 = Float32(0.0)
        var r1 = Float32(0.0)
        for s in range(TS_LANES):
            z = ftz(z + part[unsafe_offset=rr * TS_LANES + s])
            r0 = ftz(r0 + part[unsafe_offset=(RLB + rr) * TS_LANES + s])
            r1 = ftz(r1 + part[unsafe_offset=(2 * RLB + rr) * TS_LANES + s])
        row_z.unsafe_store(i, z)
        rep.unsafe_store(2 * i, r0)
        rep.unsafe_store(2 * i + 1, r1)


def _enq_repulse(
    ctx: DeviceContext, n: Int, mut y: DeviceBuffer[DType.float32], mut drz: DeviceBuffer[DType.float32],
    mut drep: DeviceBuffer[DType.float32],
) raises:
    """The tiled route's repulsion launch (TS_LANES_SPLIT picks the shape)."""
    comptime if TS_LANES_SPLIT:
        ctx.enqueue_function[repulse_lanes_kernel](Int32(n), y.unsafe_ptr(), drz.unsafe_ptr(), drep.unsafe_ptr(),
                                                   grid_dim=(n + RLB - 1) // RLB, block_dim=RL_TPB)
    else:
        ctx.enqueue_function[repulse_tiled_kernel](Int32(n), y.unsafe_ptr(), drz.unsafe_ptr(), drep.unsafe_ptr(),
                                                   grid_dim=(n + RTB - 1) // RTB, block_dim=RTB)


# `ts_repulse_fold`'s statements in ascending j, skipping j == i: the same
# fold in the same order. Z is `ts_sum_cell`'s pinned pairwise tree, folded
# in parallel inside the same kernel (each block's rows, then the parts in
# the block that finishes last), so no one-block launch remains. Both
# coordinates' steps run in one thread (`step_rows_kernel`, the cell's
# statements in the cell's order).
# TOMBSTONE: MOJOLEARN_TSNE_SPLIT_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 691ab5ae34.
# Restore: git apply experiments/removed/MOJOLEARN_TSNE_SPLIT_OFF.patch; record in docs/TOMBSTONES.md.
comptime TS_SPLIT = TARGET_COLUMN == COLUMN_NVIDIA or TARGET_COLUMN == COLUMN_AMD
comptime RS_ROWS = 32
comptime RS_TJ = 64
comptime RS_TPB = 256
comptime RS_DS = RS_TJ + 1
#: (row, candidate) pairs a thread of the split kernel forms per tile
comptime RS_Q = RS_ROWS * RS_TJ // RS_TPB
#: the parts folded per pass by the last block (a power of two, <= 8 * RS_TPB)
comptime ZT_CHUNK = 2048
comptime ZS_CHUNK = 2048


def repulse_split_kernel(n: Int32, y: F32P, row_z: F32P, rep: F32P, z_out: F32P, done: I32P, parts: F32P):
    var tid = Int(thread_idx.x)
    var nr = Int(n)
    var i0 = Int(block_idx.x) * RS_ROWS
    var ys = stack_allocation[2 * RS_TJ, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var yi_s = stack_allocation[2 * RS_ROWS, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var q_s = stack_allocation[RS_ROWS * RS_DS, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var a_s = stack_allocation[RS_ROWS * RS_DS, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var b_s = stack_allocation[RS_ROWS * RS_DS, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    if tid < 2 * RS_ROWS:
        var v = Float32(0.0)
        if 2 * i0 + tid < 2 * nr:
            v = ftz(y.unsafe_load(2 * i0 + tid))
        yi_s[unsafe_offset=tid] = v
    var i = i0 + tid
    var owner = tid < RS_ROWS and i < nr
    var z = Float32(0.0)
    var r0 = Float32(0.0)
    var r1 = Float32(0.0)
    # TS_LANE_FOLD (x_ann/tsne_core.mojo): this thread's RS_Q (row, lane)
    # partials stay in registers for the whole pass; thread tid owns lane
    # tid mod RS_TJ of rows tid // RS_TJ + (RS_TPB // RS_TJ) q.
    comptime assert RS_TJ == TS_LANES, "a staged candidate tile is one lane group"
    var lz = SIMD[DType.float32, RS_Q](0.0)
    var l0 = SIMD[DType.float32, RS_Q](0.0)
    var l1 = SIMD[DType.float32, RS_Q](0.0)
    var j0 = 0
    while j0 < nr:
        if tid < 2 * RS_TJ:
            var v = Float32(0.0)
            if 2 * j0 + tid < 2 * nr:
                v = ftz(y.unsafe_load(2 * j0 + tid))
            ys[unsafe_offset=tid] = v
        barrier()
        comptime if TS_LANE_FOLD:
            comptime for q in range(RS_Q):
                var e = tid + q * RS_TPB
                var rr = e // RS_TJ
                var jj = e - rr * RS_TJ
                if j0 + jj < nr and j0 + jj != i0 + rr:
                    var tm = ts_repulse_terms(yi_s[unsafe_offset=2 * rr], yi_s[unsafe_offset=2 * rr + 1], ys[unsafe_offset=2 * jj], ys[unsafe_offset=2 * jj + 1])
                    var zz = lz[q]
                    var aa = l0[q]
                    var bb = l1[q]
                    ts_repulse_fold(tm, zz, aa, bb)
                    lz[q] = zz
                    l0[q] = aa
                    l1[q] = bb
            barrier()
        else:
            comptime for q in range(RS_ROWS * RS_TJ // RS_TPB):
                var e = tid + q * RS_TPB
                var rr = e // RS_TJ
                var jj = e - rr * RS_TJ
                var tm = ts_repulse_terms(yi_s[unsafe_offset=2 * rr], yi_s[unsafe_offset=2 * rr + 1], ys[unsafe_offset=2 * jj], ys[unsafe_offset=2 * jj + 1])
                q_s[unsafe_offset=rr * RS_DS + jj] = tm[0]
                a_s[unsafe_offset=rr * RS_DS + jj] = tm[1]
                b_s[unsafe_offset=rr * RS_DS + jj] = tm[2]
            barrier()
            if owner:
                var jn = RS_TJ if nr - j0 > RS_TJ else nr - j0
                var row = tid * RS_DS
                for r in range(jn):
                    if j0 + r != i:
                        var tm = SIMD[DType.float32, 4](q_s[unsafe_offset=row + r], a_s[unsafe_offset=row + r], b_s[unsafe_offset=row + r], Float32(0.0))
                        ts_repulse_fold(tm, z, r0, r1)
            barrier()
        j0 += RS_TJ
    comptime if TS_LANE_FOLD:
        # publish the lane partials; row i's owner adds its TS_LANES lanes
        # in ascending s, each add flushed
        comptime for q in range(RS_Q):
            var e = tid + q * RS_TPB
            var rr = e // RS_TJ
            var jj = e - rr * RS_TJ
            q_s[unsafe_offset=rr * RS_DS + jj] = lz[q]
            a_s[unsafe_offset=rr * RS_DS + jj] = l0[q]
            b_s[unsafe_offset=rr * RS_DS + jj] = l1[q]
        barrier()
        if owner:
            var row = tid * RS_DS
            for s in range(RS_TJ):
                z = ftz(z + q_s[unsafe_offset=row + s])
                r0 = ftz(r0 + a_s[unsafe_offset=row + s])
                r1 = ftz(r1 + b_s[unsafe_offset=row + s])
    if owner:
        row_z.unsafe_store(i, z)
        rep.unsafe_store(2 * i, r0)
        rep.unsafe_store(2 * i + 1, r1)
        fence[ordering = Ordering.RELEASE]()
    # Z: `ts_sum_cell`'s pinned pairwise tree, in parallel. This block's
    # RS_ROWS (a power of two, so the block is an aligned subtree) fold level
    # by level into parts[b]; the block that finishes last folds the parts,
    # ZT_CHUNK (aligned) at a time, the same levels in place, until one
    # node is left. The nodes are the tree's nodes, so the bits are the
    # host's and Apple's.
    var zs = stack_allocation[ZT_CHUNK, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var rows_here = RS_ROWS if nr - i0 > RS_ROWS else nr - i0
    if tid < rows_here:
        zs[unsafe_offset=tid] = z
    var root = _tree_shared_kern(zs, rows_here, tid, RS_TPB)
    if tid == 0:
        parts.unsafe_store(Int(block_idx.x), root)
        fence[ordering = Ordering.RELEASE]()
    var last = stack_allocation[1, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    barrier()
    if tid == 0:
        var old = Atomic.fetch_add(done, Int32(1))
        last[unsafe_offset=0] = Int32(1) if Int(old) == Int(grid_dim.x) - 1 else Int32(0)
    barrier()
    if last[unsafe_offset=0] == Int32(0):
        return
    fence[ordering = Ordering.ACQUIRE]()
    var count = Int(grid_dim.x)
    while count > 1:
        var c0 = 0
        var nc = 0
        while c0 < count:
            var w = ZT_CHUNK if count - c0 > ZT_CHUNK else count - c0
            for e in range(tid, w, RS_TPB):
                zs[unsafe_offset=e] = parts.unsafe_load(c0 + e)
            var r = _tree_shared_kern(zs, w, tid, RS_TPB)
            if tid == 0:
                parts.unsafe_store(nc, r)
            barrier()
            fence[ordering = Ordering.ACQUIRE]()
            c0 += ZT_CHUNK
            nc += 1
        count = nc
    if tid == 0:
        z_out.unsafe_store(0, ftz(parts.unsafe_load(0)))
        done.unsafe_store(0, Int32(0))


#: fg-tsne-dbscan T2 (IDENTICAL, NVIDIA and AMD, DEFAULT OFF, lane
#: fg-tsne-dbscan 2026-10-09): THE REPULSION IN 256-CANDIDATE TILES, ONE ROW
#: PER THREAD. `repulse_split_kernel` stages 64 candidates per tile (one lane
#: group) and gives each thread RS_Q = 8 (row, lane) pairs of 8 DIFFERENT
#: rows, so every pair reads both points from threadgroup memory and a
#: barrier pair falls every 8 pairs per thread (n / 64 tiles x 2 barriers per
#: block per iteration). `repulse_rep_tile_kernel` stages RT2_TJ = 256
#: candidates (4 lane groups) per tile; thread (rr, q) owns row
#: i0 + rr (its y in registers, loaded once) and the RT2_U = 4 lanes
#: s = q + RT2_LQ u of that row, and for each lane folds the tile's
#: candidates j = j0 + 64 g + s for g ascending: lane s still folds its own j
#: (j mod 64 = s) ascending from +0 with `ts_repulse_fold`'s statements, j ==
#: i skipped, exactly TS_LANE_FOLD's lanes. The row's sums are its 64 lane
#: partials added in ascending s from +0, each add flushed (the split
#: kernel's owner statements), and Z is the split kernel's pinned pairwise
#: tree over the rows (RT2_ROWS a power of two: each block is an aligned
#: subtree), its parts folded by the last block. The same words in the same
#: order: bits none. Cost: 16 pairs per thread per barrier pair (8 before),
#: n / 256 tiles (4x fewer barriers per block), one y_i load per row per
#: pass; n / RT2_ROWS blocks of 256 threads (2x the blocks of the split
#: kernel: more of the GPU busy at a few tens of thousands of rows). The
#: division and the flushes stay. Expected ~2x on the iteration stage.
#: Requires TS_LANE_FOLD (the single-chain arm keeps the split kernel).
#: Default on (NVIDIA and AMD, wherever TS_SPLIT and TS_LANE_FOLD hold)
#: since 2026-10-09 (lane/postmerge-act-4; post-merge A/B, one run per arm,
#: ratios arm / default, nv L40S n0608 -> v0979..v0981, amd MI325X a1067 ->
#: a1104..a1106): alone istella NV 1.42x / AMD 0.60x, taxi NV 1.20x / AMD
#: 0.59x; with IDN_TSNE_KNN_TILE_SELECT (both promoted together) istella NV
#: 1191 ms (0.86x) / AMD 1219 (0.62x), avg 0.74x; taxi NV 1831 (1.17x) / AMD
#: 1048 (0.55x), avg 0.86x. Vendor split: NV taxi 1.17x slower with both on
#: (the average of the two vendors decides). Trustworthiness@15 equal and
#: digests identical in every arm on both vendors (istella ce69cdffd6f889b6,
#: taxi cee32a8a52defb1c): no bit change.
# TOMBSTONE: MOJOLEARN_IDN_TSNE_REP_TILE_OFF (old path; EXP:1823 PROMOTED the rep tile, NV+AMD average) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 98ec52101e.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_TSNE_REP_TILE_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-37-series); code recoverable at 5648a4a2e2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.
comptime IDN_TSNE_REP_TILE = TS_SPLIT and TS_LANE_FOLD
#: threads per row, lanes per thread, rows per block, candidates per tile
comptime RT2_LQ = 16
comptime RT2_U = TS_LANES // RT2_LQ
comptime RT2_TPB = 256
comptime RT2_ROWS = RT2_TPB // RT2_LQ
comptime RT2_TJ = 4 * TS_LANES
#: the rows per Z part of the iteration's repulsion launch (dparts' size)
comptime TS_PART_ROWS = RT2_ROWS if IDN_TSNE_REP_TILE else RS_ROWS


def repulse_rep_tile_kernel(n: Int32, y: F32P, row_z: F32P, rep: F32P, z_out: F32P, done: I32P, parts: F32P):
    """`repulse_split_kernel` under TS_LANE_FOLD with 256-candidate tiles and
    one row per thread (IDN_TSNE_REP_TILE): the same words."""
    comptime assert RT2_U * RT2_LQ == TS_LANES, "a row's lanes split evenly over its threads"
    comptime assert RT2_TJ % TS_LANES == 0, "a tile holds whole lane groups"
    comptime assert RT2_ROWS * RT2_LQ == RT2_TPB, "the block is whole rows"
    comptime assert 2 * RT2_TJ == 2 * RT2_TPB, "one candidate staged per thread"
    var tid = Int(thread_idx.x)
    var nr = Int(n)
    var i0 = Int(block_idx.x) * RT2_ROWS
    var rr = tid // RT2_LQ
    var q = tid - rr * RT2_LQ
    var i = i0 + rr
    var live = i < nr
    var owner = live and q == 0
    var ys = stack_allocation[2 * RT2_TJ, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var part = stack_allocation[3 * RT2_ROWS * TS_LANES, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var y0 = Float32(0.0)
    var y1 = Float32(0.0)
    if live:
        y0 = ftz(y.unsafe_load(2 * i))
        y1 = ftz(y.unsafe_load(2 * i + 1))
    var lz = SIMD[DType.float32, RT2_U](0.0)
    var l0 = SIMD[DType.float32, RT2_U](0.0)
    var l1 = SIMD[DType.float32, RT2_U](0.0)
    var j0 = 0
    while j0 < nr:
        var v0 = Float32(0.0)
        var v1 = Float32(0.0)
        if j0 + tid < nr:
            v0 = ftz(y.unsafe_load(2 * (j0 + tid)))
            v1 = ftz(y.unsafe_load(2 * (j0 + tid) + 1))
        ys[unsafe_offset=2 * tid] = v0
        ys[unsafe_offset=2 * tid + 1] = v1
        barrier()
        if live:
            # lane s = q + RT2_LQ u folds j = j0 + 64 g + s, g ascending
            comptime for g in range(RT2_TJ // TS_LANES):
                comptime for u in range(RT2_U):
                    var jj = g * TS_LANES + q + RT2_LQ * u
                    if j0 + jj < nr and j0 + jj != i:
                        var tm = ts_repulse_terms(y0, y1, ys[unsafe_offset=2 * jj], ys[unsafe_offset=2 * jj + 1])
                        var zz = lz[u]
                        var aa = l0[u]
                        var bb = l1[u]
                        ts_repulse_fold(tm, zz, aa, bb)
                        lz[u] = zz
                        l0[u] = aa
                        l1[u] = bb
        barrier()
        j0 += RT2_TJ
    # publish the lane partials; row i's owner adds its TS_LANES lanes in
    # ascending s from +0, each add flushed
    comptime for u in range(RT2_U):
        var s = q + RT2_LQ * u
        part[unsafe_offset=rr * TS_LANES + s] = lz[u]
        part[unsafe_offset=(RT2_ROWS + rr) * TS_LANES + s] = l0[u]
        part[unsafe_offset=(2 * RT2_ROWS + rr) * TS_LANES + s] = l1[u]
    barrier()
    var z = Float32(0.0)
    var r0 = Float32(0.0)
    var r1 = Float32(0.0)
    if owner:
        for s in range(TS_LANES):
            z = ftz(z + part[unsafe_offset=rr * TS_LANES + s])
            r0 = ftz(r0 + part[unsafe_offset=(RT2_ROWS + rr) * TS_LANES + s])
            r1 = ftz(r1 + part[unsafe_offset=(2 * RT2_ROWS + rr) * TS_LANES + s])
        row_z.unsafe_store(i, z)
        rep.unsafe_store(2 * i, r0)
        rep.unsafe_store(2 * i + 1, r1)
        fence[ordering = Ordering.RELEASE]()
    # Z: `repulse_split_kernel`'s tail with RT2_ROWS rows per block
    var zs = stack_allocation[ZT_CHUNK, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var rows_here = RT2_ROWS if nr - i0 > RT2_ROWS else nr - i0
    if owner:
        zs[unsafe_offset=rr] = z
    var root = _tree_shared_kern(zs, rows_here, tid, RT2_TPB)
    if tid == 0:
        parts.unsafe_store(Int(block_idx.x), root)
        fence[ordering = Ordering.RELEASE]()
    var last = stack_allocation[1, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    barrier()
    if tid == 0:
        var old = Atomic.fetch_add(done, Int32(1))
        last[unsafe_offset=0] = Int32(1) if Int(old) == Int(grid_dim.x) - 1 else Int32(0)
    barrier()
    if last[unsafe_offset=0] == Int32(0):
        return
    fence[ordering = Ordering.ACQUIRE]()
    var count = Int(grid_dim.x)
    while count > 1:
        var c0 = 0
        var nc = 0
        while c0 < count:
            var w = ZT_CHUNK if count - c0 > ZT_CHUNK else count - c0
            for e in range(tid, w, RT2_TPB):
                zs[unsafe_offset=e] = parts.unsafe_load(c0 + e)
            var r = _tree_shared_kern(zs, w, tid, RT2_TPB)
            if tid == 0:
                parts.unsafe_store(nc, r)
            barrier()
            fence[ordering = Ordering.ACQUIRE]()
            c0 += ZT_CHUNK
            nc += 1
        count = nc
    if tid == 0:
        z_out.unsafe_store(0, ftz(parts.unsafe_load(0)))
        done.unsafe_store(0, Int32(0))


@always_inline
def _tree_shared_kern(
    buf: Pointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED], w_in: Int, tid: Int, nth: Int
) -> Float32:
    """The pinned pairwise tree over buf[0 : w_in] in place: level by level
    node q = ftz(c[2q] + c[2q + 1]), an odd last node carried; returns the
    root (unflushed when w_in == 1, as the tree carries it). Every thread of
    the block calls it."""
    barrier()
    var w = w_in
    while w > 1:
        var pairs = w // 2
        var vals = Array[Float32, 8](fill=Float32(0.0))
        var k = 0
        for q in range(tid, pairs, nth):
            vals[k] = ts_z_add(buf[unsafe_offset=2 * q], buf[unsafe_offset=2 * q + 1])
            k += 1
        barrier()
        k = 0
        for q in range(tid, pairs, nth):
            buf[unsafe_offset=q] = vals[k]
            k += 1
        if w % 2 == 1 and tid == 0:
            buf[unsafe_offset=pairs] = buf[unsafe_offset=w - 1]
        barrier()
        w = pairs + w % 2
    var r = buf[unsafe_offset=0]
    barrier()
    return r


def _step_tail(
    e: Int, yi: Float32, attr: Float32, y_new: F32P, rep: F32P, z: F32P, update: F32P, gains: F32P,
    exaggeration: Float32, momentum: Float32, learning_rate: Float32,
):
    """`ts_step_cell` after its attraction sum, statement for statement."""
    var neg = ftz(identical_div(rep.unsafe_load(e), z.unsafe_load(0)))
    var grad = ftz(identical_mul(Float32(4.0), ftz(ftz(identical_mul(exaggeration, attr)) - neg)))
    var upd = update.unsafe_load(e)
    var gain = gains.unsafe_load(e)
    if ftz(identical_mul(upd, grad)) < Float32(0.0):
        gain = ftz(gain + Float32(0.2))
    else:
        gain = ftz(identical_mul(gain, Float32(0.8)))
    if gain < Float32(0.01):
        gain = Float32(0.01)
    grad = ftz(identical_mul(grad, gain))
    upd = ftz(ftz(identical_mul(momentum, upd)) - ftz(identical_mul(learning_rate, grad)))
    gains.unsafe_store(e, gain)
    update.unsafe_store(e, upd)
    y_new.unsafe_store(e, ftz(yi + upd))


def step_rows_kernel(
    n: Int32, y: F32P, y_new: F32P, indptr: I32P, indices: I32P, values: F32P, rep: F32P,
    z: F32P, update: F32P, gains: F32P, exaggeration: Float32, momentum: Float32, lr: Float32,
):
    """FAST on Apple, OPT-IN (lane ann-apple3): `ts_step_cell` for both
    coordinates of row i in one thread. The attraction walks the row's CSR
    entries once and forms each neighbor's `ts_q` once (the cell forms it once
    per coordinate); each coordinate's sum and update are the cell's
    statements in the cell's order."""
    var i = _tid()
    if i < Int(n):
        var y0 = ftz(y.unsafe_load(2 * i))
        var y1 = ftz(y.unsafe_load(2 * i + 1))
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        for s in range(Int(indptr.unsafe_load(i)), Int(indptr.unsafe_load(i + 1))):
            var j = Int(indices.unsafe_load(s))
            var pq = ftz(identical_mul(ftz(values.unsafe_load(s)), ts_q(y, i, j)))
            a0 = ftz(a0 + ftz(identical_mul(pq, ftz(y0 - ftz(y.unsafe_load(2 * j))))))
            a1 = ftz(a1 + ftz(identical_mul(pq, ftz(y1 - ftz(y.unsafe_load(2 * j + 1))))))
        _step_tail(2 * i, y0, a0, y_new, rep, z, update, gains, exaggeration, momentum, lr)
        _step_tail(2 * i + 1, y1, a1, y_new, rep, z, update, gains, exaggeration, momentum, lr)


def step_kernel(
    count: Int32, y: F32P, y_new: F32P, indptr: I32P, indices: I32P, values: F32P, rep: F32P,
    z: F32P, update: F32P, gains: F32P, exaggeration: Float32, momentum: Float32, lr: Float32,
):
    var e = _tid()
    if e < Int(count):
        ts_step_cell(e, y, y_new, indptr, indices, values, rep, z, update, gains, exaggeration, momentum, lr)


def grad_square_kernel(
    count: Int32, y: F32P, indptr: I32P, indices: I32P, values: F32P, rep: F32P, z: F32P, update: F32P, gains: F32P,
    exaggeration: Float32, square: F32P,
):
    """`ts_grad_square_cell`, a thread a coordinate (lane w849: the steps whose stops are tested)."""
    var e = _tid()
    if e < Int(count):
        ts_grad_square_cell(e, y, indptr, indices, values, rep, z, update, gains, exaggeration, square)


def all_rows_kernel(n: Int32, d: Int32, x: F32P, nn_d: F32P, nn_i: I32P):
    """`ts_all_cell`, a thread a row (method='exact', lane w849)."""
    var i = _tid()
    if i < Int(n):
        ts_all_cell(i, x, Int(n), Int(d), nn_d, nn_i)


def given_rows_kernel(rows: Int32, first: Int32, n: Int32, dm: F32P, nn: Int32, nn_d: F32P, nn_i: I32P):
    """`ts_given_cell`, a thread a row of the block (lane w1050: another metric's distances, or a precomputed matrix)."""
    var t = _tid()
    if t < Int(rows):
        ts_given_cell(t, Int(first) + t, dm, Int(n), Int(nn), nn_d, nn_i)


def _given_launch(ctx: DeviceContext, rows: Int, first: Int, n: Int, mut dm: DeviceBuffer[DType.float32], nn: Int,
                  mut dnd: DeviceBuffer[DType.float32], mut dni: DeviceBuffer[DType.int32]) raises:
    """`given_rows_kernel` over `rows` rows from `first`, their distances in `dm`, enqueued: the caller waits, and holds the
    buffers past the wait."""
    ctx.enqueue_function[given_rows_kernel](Int32(rows), Int32(first), Int32(n), _dp(dm), Int32(nn), _dp(dnd), _dp(dni),
                                            grid_dim=_grid(rows), block_dim=TPB)


def _asked_rows[BLOCK_WORDS: Int](
    ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], n: Int, d: Int, nn: Int, ask: PairwiseAsk,
    mut dnd: DeviceBuffer[DType.float32], mut dni: DeviceBuffer[DType.int32],
) raises:
    """Every row's neighbours by the metric `ask`: a block of rows at a time (`tsne_block_rows`), its distances by
    pairwise_distances' run (spatial/seam_pairwise.mojo) and one launch of `given_rows_kernel`. X and a block's distances
    are slots of the fold store on the session's context, which that run reads and writes; nothing comes to the host."""
    var block = tsne_block_rows[BLOCK_WORDS](n)
    # (lane w1377: fewer where the device has less free, core/device_room.mojo; a row's neighbours read that row's distances)
    block = max(1, min(block, device_room(ctx, block * n, 4) // n))
    var x_word = fold_x_new(sequence_ctx(), n * d)
    var d_word = 0
    try:
        fold_x_store_into(ctx, x_word, dx, n * d)  # waits
        d_word = fold_x_new(sequence_ctx(), block * n)
        var dm = handed_words[DType.float32](ctx, d_word, block * n)  # (the slot's own words: the run writes, the launch reads)
        var first = 0
        while first < n:  # driver-loop: over the blocks of rows
            var rows = min(block, n - first)
            seam_pairwise_rows(x_word, n, d, first, rows, ask, d_word)
            _given_launch(ctx, rows, first, n, dm, nn, dnd, dni)
            ctx.synchronize()  # the next block's run rewrites the slot
            first += rows
        _ = dm^  # a view: the slot is freed below, after the last wait
    finally:
        fold_x_release(sequence_ctx(), x_word)
        fold_x_release(sequence_ctx(), d_word)


def kl_kernel(n: Int32, y: F32P, indptr: I32P, indices: I32P, values: F32P, z: F32P, kl: F32P):
    var i = _tid()
    if i < Int(n):
        ts_kl_cell(i, y, indptr, indices, values, z, kl)

# TOMBSTONE: MOJOLEARN_IDN_TSNE_REP_RB4 (LOSER: tsne istella 1.036, taxi 1.362 (NV 1.581, AMD 1.142), v0130/a1712 vs A v0128/a1710 + v0129/a1711) deleted 2026-10-11 by 826f3d57e; code recoverable at 826f3d57e^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_TSNE_REP_RB4.patch; record in docs/TOMBSTONES.md.

def _enq_repulse_split(
    ctx: DeviceContext, n: Int, mut ycur: DeviceBuffer[DType.float32], mut drz: DeviceBuffer[DType.float32],
    mut drep: DeviceBuffer[DType.float32], mut dz: DeviceBuffer[DType.float32], mut dcnt: DeviceBuffer[DType.int32],
    mut dparts: DeviceBuffer[DType.float32],
) raises:
    """TS_SPLIT's repulsion + Z launch (IDN_TSNE_REP_TILE picks the shape)."""
    # TOMBSTONE: MOJOLEARN_IDN_TSNE_REP_RB4 (LOSER: tsne istella 1.036, taxi 1.362 (NV 1.581, AMD 1.142), v0130/a1712 vs A v0128/a1710 + v0129/a1711) deleted 2026-10-11 by 826f3d57e; code recoverable at 826f3d57e^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_TSNE_REP_RB4.patch; record in docs/TOMBSTONES.md.
    comptime if IDN_TSNE_REP_TILE:
        ctx.enqueue_function[repulse_rep_tile_kernel](Int32(n), ycur.unsafe_ptr(), drz.unsafe_ptr(),
                                                      drep.unsafe_ptr(), dz.unsafe_ptr(), dcnt.unsafe_ptr(),
                                                      dparts.unsafe_ptr(), grid_dim=(n + RT2_ROWS - 1) // RT2_ROWS,
                                                      block_dim=RT2_TPB)
    else:
        ctx.enqueue_function[repulse_split_kernel](Int32(n), ycur.unsafe_ptr(), drz.unsafe_ptr(), drep.unsafe_ptr(),
                                                   dz.unsafe_ptr(), dcnt.unsafe_ptr(), dparts.unsafe_ptr(),
                                                   grid_dim=(n + RS_ROWS - 1) // RS_ROWS, block_dim=RS_TPB)


def _ts_iter(
    ctx: DeviceContext, mut ycur: DeviceBuffer[DType.float32], mut ynext: DeviceBuffer[DType.float32], n: Int,
    mut dptr: DeviceBuffer[DType.int32], mut dind: DeviceBuffer[DType.int32], mut dval: DeviceBuffer[DType.float32],
    mut drz: DeviceBuffer[DType.float32], mut drep: DeviceBuffer[DType.float32], mut dz: DeviceBuffer[DType.float32],
    mut dupd: DeviceBuffer[DType.float32], mut dgain: DeviceBuffer[DType.float32], ex: Float32, mom: Float32,
    lr: Float32, mut dcnt: DeviceBuffer[DType.int32], mut dparts: DeviceBuffer[DType.float32],
    mut dzs: DeviceBuffer[DType.float32],
) raises:
    """One step: the repulsion and Z of `ycur`, then the update."""
    _ts_forces(ctx, ycur, n, drz, drep, dz, dcnt, dparts, dzs)
    _ts_move(ctx, ycur, ynext, n, dptr, dind, dval, drep, dz, dupd, dgain, ex, mom, lr)


def _ts_forces(
    ctx: DeviceContext, mut ycur: DeviceBuffer[DType.float32], n: Int, mut drz: DeviceBuffer[DType.float32],
    mut drep: DeviceBuffer[DType.float32], mut dz: DeviceBuffer[DType.float32], mut dcnt: DeviceBuffer[DType.int32],
    mut dparts: DeviceBuffer[DType.float32], mut dzs: DeviceBuffer[DType.float32],
) raises:
    """A step's first half: the repulsive sums of `ycur` into drep and their Z into dz."""
    comptime if TS_SPLIT:
        _enq_repulse_split(ctx, n, ycur, drz, drep, dz, dcnt, dparts)
        return
    _enq_repulse(ctx, n, ycur, drz, drep)
    _ts_z(ctx, n, drz, dz, dzs)


def _ts_move(
    ctx: DeviceContext, mut ycur: DeviceBuffer[DType.float32], mut ynext: DeviceBuffer[DType.float32], n: Int,
    mut dptr: DeviceBuffer[DType.int32], mut dind: DeviceBuffer[DType.int32], mut dval: DeviceBuffer[DType.float32],
    mut drep: DeviceBuffer[DType.float32], mut dz: DeviceBuffer[DType.float32], mut dupd: DeviceBuffer[DType.float32],
    mut dgain: DeviceBuffer[DType.float32], ex: Float32, mom: Float32, lr: Float32,
) raises:
    """A step's second half: gains, momentum and the new coordinates."""
    comptime if TS_SPLIT:
        ctx.enqueue_function[step_rows_kernel](
            Int32(n), ycur.unsafe_ptr(), ynext.unsafe_ptr(), dptr.unsafe_ptr(), dind.unsafe_ptr(),
            dval.unsafe_ptr(), drep.unsafe_ptr(), dz.unsafe_ptr(), dupd.unsafe_ptr(), dgain.unsafe_ptr(), ex,
            mom, lr, grid_dim=_grid(n), block_dim=TPB,
        )
        return
    ctx.enqueue_function[step_kernel](
        Int32(2 * n), ycur.unsafe_ptr(), ynext.unsafe_ptr(), dptr.unsafe_ptr(), dind.unsafe_ptr(),
        dval.unsafe_ptr(), drep.unsafe_ptr(), dz.unsafe_ptr(), dupd.unsafe_ptr(), dgain.unsafe_ptr(), ex,
        mom, lr, grid_dim=_grid(2 * n), block_dim=TPB,
    )


def _ts_iter_tested(
    ctx: DeviceContext, mut ycur: DeviceBuffer[DType.float32], mut ynext: DeviceBuffer[DType.float32], n: Int,
    mut dptr: DeviceBuffer[DType.int32], mut dind: DeviceBuffer[DType.int32], mut dval: DeviceBuffer[DType.float32],
    mut drz: DeviceBuffer[DType.float32], mut drep: DeviceBuffer[DType.float32], mut dz: DeviceBuffer[DType.float32],
    mut dupd: DeviceBuffer[DType.float32], mut dgain: DeviceBuffer[DType.float32], ex: Float32, mom: Float32,
    lr: Float32, mut dcnt: DeviceBuffer[DType.int32], mut dparts: DeviceBuffer[DType.float32],
    mut dzs: DeviceBuffer[DType.float32], mut dsq: DeviceBuffer[DType.float32], mut dkl: DeviceBuffer[DType.float32],
    with_error: Bool,
) raises -> SIMD[DType.float32, 2]:
    """`_ts_iter` for a step whose stops are tested (lane w849; one step in TS_ITER_CHECK): between its halves, while
    the gains are the last step's, the squares of the gradient it takes and, `with_error`, the KL cells of `ycur` on
    the Z the step has formed anyway. Returns [the error or 0, the squared norm], each one read."""
    _ts_forces(ctx, ycur, n, drz, drep, dz, dcnt, dparts, dzs)
    ctx.enqueue_function[grad_square_kernel](
        Int32(2 * n), ycur.unsafe_ptr(), dptr.unsafe_ptr(), dind.unsafe_ptr(), dval.unsafe_ptr(), drep.unsafe_ptr(),
        dz.unsafe_ptr(), dupd.unsafe_ptr(), dgain.unsafe_ptr(), ex, dsq.unsafe_ptr(), grid_dim=_grid(2 * n),
        block_dim=TPB)
    if with_error:
        ctx.enqueue_function[kl_kernel](Int32(n), ycur.unsafe_ptr(), dptr.unsafe_ptr(), dind.unsafe_ptr(),
                                        dval.unsafe_ptr(), dz.unsafe_ptr(), dkl.unsafe_ptr(), grid_dim=_grid(n),
                                        block_dim=TPB)
    _ts_move(ctx, ycur, ynext, n, dptr, dind, dval, drep, dz, dupd, dgain, ex, mom, lr)
    var error = device_sum_f32_fixed(ctx, dkl, n) if with_error else Float32(0.0)
    return SIMD[DType.float32, 2](error, device_sum_f32_fixed(ctx, dsq, 2 * n))


def _ts_iter_timed(
    ctx: DeviceContext, mut ycur: DeviceBuffer[DType.float32], mut ynext: DeviceBuffer[DType.float32], n: Int,
    mut dptr: DeviceBuffer[DType.int32], mut dind: DeviceBuffer[DType.int32], mut dval: DeviceBuffer[DType.float32],
    mut drz: DeviceBuffer[DType.float32], mut drep: DeviceBuffer[DType.float32], mut dz: DeviceBuffer[DType.float32],
    mut dupd: DeviceBuffer[DType.float32], mut dgain: DeviceBuffer[DType.float32], ex: Float32, mom: Float32,
    lr: Float32, mut t_rep: Int, mut t_sum: Int, mut t_step: Int, mut dzs: DeviceBuffer[DType.float32],
    mut dcnt: DeviceBuffer[DType.int32], mut dparts: DeviceBuffer[DType.float32],
) raises:
    """`_ts_iter` for the stage pass only (MOJOLEARN_ANN_STAGES, lane
    ann-apple3): the same three launches, drained one by one, their wall
    times added to t_rep / t_sum / t_step (ns)."""
    var t0 = Int(perf_counter_ns())
    # fg-tsne-dbscan: on TS_SPLIT builds the stage pass times the launches
    # the fit runs (repulsion and Z in one launch, reported as repulse; sum
    # 0), not the tiled route's three
    comptime if TS_SPLIT:
        _enq_repulse_split(ctx, n, ycur, drz, drep, dz, dcnt, dparts)
        ctx.synchronize()
        var ts1 = Int(perf_counter_ns())
        ctx.enqueue_function[step_rows_kernel](
            Int32(n), ycur.unsafe_ptr(), ynext.unsafe_ptr(), dptr.unsafe_ptr(), dind.unsafe_ptr(),
            dval.unsafe_ptr(), drep.unsafe_ptr(), dz.unsafe_ptr(), dupd.unsafe_ptr(), dgain.unsafe_ptr(), ex,
            mom, lr, grid_dim=_grid(n), block_dim=TPB,
        )
        ctx.synchronize()
        var ts3 = Int(perf_counter_ns())
        t_rep += ts1 - t0
        t_step += ts3 - ts1
        return
    _enq_repulse(ctx, n, ycur, drz, drep)
    ctx.synchronize()
    var t1 = Int(perf_counter_ns())
    _ts_z(ctx, n, drz, dz, dzs)
    ctx.synchronize()
    var t2 = Int(perf_counter_ns())
    ctx.enqueue_function[step_kernel](
        Int32(2 * n), ycur.unsafe_ptr(), ynext.unsafe_ptr(), dptr.unsafe_ptr(), dind.unsafe_ptr(),
        dval.unsafe_ptr(), drep.unsafe_ptr(), dz.unsafe_ptr(), dupd.unsafe_ptr(), dgain.unsafe_ptr(), ex,
        mom, lr, grid_dim=_grid(2 * n), block_dim=TPB,
    )
    ctx.synchronize()
    var t3 = Int(perf_counter_ns())
    t_rep += t1 - t0
    t_sum += t2 - t1
    t_step += t3 - t2


def _ts_kl(
    ctx: DeviceContext, mut y: DeviceBuffer[DType.float32], n: Int, mut dptr: DeviceBuffer[DType.int32],
    mut dind: DeviceBuffer[DType.int32], mut dval: DeviceBuffer[DType.float32], mut drz: DeviceBuffer[DType.float32],
    mut drep: DeviceBuffer[DType.float32], mut dz: DeviceBuffer[DType.float32], mut dkl: DeviceBuffer[DType.float32],
    mut dzs: DeviceBuffer[DType.float32],
) raises:
    _enq_repulse(ctx, n, y, drz, drep)
    _ts_z(ctx, n, drz, dz, dzs)
    ctx.enqueue_function[kl_kernel](Int32(n), y.unsafe_ptr(), dptr.unsafe_ptr(), dind.unsafe_ptr(),
                                    dval.unsafe_ptr(), dz.unsafe_ptr(), dkl.unsafe_ptr(), grid_dim=_grid(n),
                                    block_dim=TPB)


def tsne_fit_device[BLOCK_WORDS: Int = TS_BLOCK_WORDS](
    x: List[Float32], n: Int, d: Int, y0: List[Float32], perplexity: Float32, exaggeration: Float32,
    learning_rate: Float32, post_exaggeration_lr_factor: Float32, max_iter: Int, exploration: Int,
    mut y_out: List[Float32], mut kl_out: Float32, finite_word: Int = 0, loop_word: Int = 0, history: Int = 0,
    exact: Bool = False, patience: Int = TSNE_NO_STOPS, min_grad_norm: Float64 = 0.0,
    asked: List[Int] = List[Int](), x_at: Int = 0, y_slot: Int = 0,
) raises -> Int:
    """`y_slot` (lane w1144; 0: none): the word of a hand-off slot of n x 2
    words that takes the embedding in `y_out`'s place, which is then not
    written. `x_at` (lane w1132b): X's address in `x`'s place, the caller's host
    words read in place or the hand-off slot a negative word names; 0: `x`.
    `asked` (lane w1050; empty: the euclidean distance): the words of
    another metric (core/pairwise_ask.mojo THE INTS), whose squared
    distances the affinities read; 'precomputed': X is the n x n matrix.
    Returns the steps run. `exact`, `patience` and `min_grad_norm` (lane
    w849; x_ann/mani_tsne_run.mojo TsneRules): method='exact' and the stops
    tested every TS_ITER_CHECK steps; the defaults are neither. `history` (lane w530-t11, store_history): the member state's core
    FitHistory; every TS_ITER_CHECK steps the KL of the step's embedding is
    formed (`_ts_kl` and the fixed fold, one read) and kept as [KL, steps
    run], the host column's rows; 0 adds nothing (the loop's one per-step
    test is the stage pass's own, widened to `special`).
    `finite_word` (lane a8d-device-x-decomp-manifold): when nonzero, the
    host address of one Int32 that receives X's finite status word
    (core/admitted_finite_status.mojo, 0 = every word finite), tested on the
    device over the upload and read at the perplexity step's
    synchronisation; a flagged X stops the fit there (y_out and kl_out are
    not written; the door refuses). `loop_word`: when nonzero, the host
    address of one Int that receives the gradient loop's nanoseconds
    (`fit_loop_`, core/fit_loop_clock.mojo): the clock is read after the
    graph and the optimizer state are uploaded, before the first step, and
    after ONE synchronization behind the last step's last launch."""
    tsne_validate(n, d, perplexity, max_iter, exploration)
    # release-0845: the step size after the exaggeration phase is learning_rate x
    # post_exaggeration_lr_factor (cuML's exact/barnes-hut schedule uses 2.0, t_sne.pyx
    # post_learning_rate). One float32 product, formed on the host once, the same here and in
    # x_ann/host/tsne_host.mojo; factor 1.0 gives learning_rate exactly (default bits unchanged).
    var post_lr = learning_rate * post_exaggeration_lr_factor
    var rules = TsneRules(exact, patience, min_grad_norm)
    rules.explore_end = exploration
    var nn = tsne_nn(n, perplexity, exact)
    var st = AnnStages("tsne_fit")
    var ctx = x_ann_ctx()
    var source = x_at if x_at != 0 else Int(x.unsafe_ptr())
    var dx = given_f32(ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=source), n * d)
    _ = len(x)  # read through its address by the upload above, which waits
    var dstatus = ctx.enqueue_create_buffer[DType.int32](1)
    var hstatus = ctx.enqueue_create_host_buffer[DType.int32](1)
    if finite_word != 0:
        enqueue_finite_word(ctx, dx.unsafe_ptr(), n * d, dstatus, 0)
        ctx.enqueue_copy(dst_ptr=hstatus.unsafe_ptr(), src_buf=dstatus)
    st.mark(ctx, "upload")
    var dnd = ctx.enqueue_create_buffer[DType.float32](n * nn)
    var dni = ctx.enqueue_create_buffer[DType.int32](n * nn)
    var dp = ctx.enqueue_create_buffer[DType.float32](n * nn)
    if len(asked) > 0:
        # lane w1050: one compare a fit for the euclidean distance
        var ask = pairwise_ask_of_ints(asked, 0)
        # X is refused here, before a distance is formed, in the words both columns share (`tsne_check_input_status`): the
        # euclidean fit reads its status word at the end
        var marks = lent_marks(ctx, Int(dx.unsafe_ptr()), n * d)
        if (marks & (LENT_NAN | LENT_INFINITE)) != 0:
            tsne_check_input_status(1)
        if ask.code != PD_PRECOMPUTED:
            _asked_rows[BLOCK_WORDS](ctx, dx, n, d, nn, ask, dnd, dni)
        else:
            if (marks & LENT_NEGATIVE) != 0:
                tsne_check_input_status(TSNE_INPUT_NEGATIVE)
            _given_launch(ctx, n, 0, n, dx, nn, dnd, dni)
    elif exact:
        ctx.enqueue_function[all_rows_kernel](Int32(n), Int32(d), dx.unsafe_ptr(), dnd.unsafe_ptr(), dni.unsafe_ptr(),
                                              grid_dim=_grid(n), block_dim=TPB)
    else:
        knn_enqueue(ctx, dx, n, d, nn, dnd, dni)
    # fg-tsne-dbscan: the kNN stage alone (MOJOLEARN_ANN_STAGES only; unset,
    # `mark` neither syncs nor prints)
    st.mark(ctx, "knn")
    ctx.enqueue_function[perplexity_kernel](Int32(n), dnd.unsafe_ptr(), Int32(nn), identical_log(perplexity),
                                            dp.unsafe_ptr(), grid_dim=_grid(n), block_dim=TPB)
    ctx.synchronize()
    if finite_word != 0:
        var flagged = hstatus.unsafe_ptr()[unsafe_offset=0]
        MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=finite_word)[] = flagged
        if flagged != 0:
            _ = dx^
            _ = dnd^
            _ = dni^
            _ = dp^
            _ = dstatus^
            _ = hstatus^
            return 0
    st.host("perplexity")
    # lane cgr4-download-loop: P symmetrized on the device
    # (x_ann/tsne_sym_device.mojo), the host function's CSR and words; the
    # graph never comes to the host
    var graph = tsne_symmetrize_device(ctx, dni, dp, n, nn)
    st.host("symmetrize")

    ref dptr = graph.indptr
    ref dind = graph.indices
    ref dval = graph.values
    var dy = upload_f32(ctx, y0)
    var dy2 = upload_f32(ctx, y0)
    var dupd = upload_f32(ctx, List[Float32](length=2 * n, fill=Float32(0.0)))
    var dgain = upload_f32(ctx, List[Float32](length=2 * n, fill=Float32(1.0)))
    var drz = ctx.enqueue_create_buffer[DType.float32](n)
    var drep = ctx.enqueue_create_buffer[DType.float32](2 * n)
    var dz = ctx.enqueue_create_buffer[DType.float32](1)
    var dcnt = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(dcnt, Int32(0))
    var dparts = ctx.enqueue_create_buffer[DType.float32]((n + TS_PART_ROWS - 1) // TS_PART_ROWS + 1)
    var dzs = ctx.enqueue_create_buffer[DType.float32]((n + 1) // 2 + 1)
    var dkl = ctx.enqueue_create_buffer[DType.float32](n)
    st.mark(ctx, "upload_graph")
    var t_rep = 0
    var t_sum = 0
    var t_step = 0
    # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
    # clock, outside the loop, so the loop region holds loop work only
    ctx.synchronize()
    # store_history (lane w530-t11): folded into the stage pass's one per-step test (`special`, once per fit), so a
    # fit without either runs the statements it had
    var keep = history != 0
    var special = st.on or keep
    var ran = max_iter
    # the squares of a tested step's gradient (lane w849)
    var dsq = ctx.enqueue_create_buffer[DType.float32](2 * n if patience != TSNE_NO_STOPS else 1)
    var loop_start = fit_loop_start()
    for it in range(max_iter):
        var early = it < rules.explore_end
        var ex = exaggeration if early else Float32(1.0)
        var mom = Float32(0.5) if early else Float32(0.8)
        var lr_it = learning_rate if early else post_lr
        var tested = rules.tests(it)
        var seen = SIMD[DType.float32, 2](0.0)
        if special or tested:
            if tested:
                if it % 2 == 0:
                    seen = _ts_iter_tested(ctx, dy, dy2, n, dptr, dind, dval, drz, drep, dz, dupd, dgain, ex, mom,
                                           lr_it, dcnt, dparts, dzs, dsq, dkl, not early)
                else:
                    seen = _ts_iter_tested(ctx, dy2, dy, n, dptr, dind, dval, drz, drep, dz, dupd, dgain, ex, mom,
                                           lr_it, dcnt, dparts, dzs, dsq, dkl, not early)
            elif st.on:
                # the stage pass: each launch drained and timed (ann-apple3)
                if it % 2 == 0:
                    _ts_iter_timed(ctx, dy, dy2, n, dptr, dind, dval, drz, drep, dz, dupd, dgain, ex, mom,
                                   lr_it, t_rep, t_sum, t_step, dzs, dcnt, dparts)
                else:
                    _ts_iter_timed(ctx, dy2, dy, n, dptr, dind, dval, drz, drep, dz, dupd, dgain, ex, mom,
                                   lr_it, t_rep, t_sum, t_step, dzs, dcnt, dparts)
            elif it % 2 == 0:
                _ts_iter(ctx, dy, dy2, n, dptr, dind, dval, drz, drep, dz, dupd, dgain, ex, mom, lr_it, dcnt, dparts,
                         dzs)
            else:
                _ts_iter(ctx, dy2, dy, n, dptr, dind, dval, drz, drep, dz, dupd, dgain, ex, mom, lr_it, dcnt, dparts,
                         dzs)
            if keep and (it + 1) % TS_ITER_CHECK == 0:
                # the KL of the step's embedding (dy2 after an even step), formed as the fit's final one is; the
                # scratch (drz, drep, dz, dkl, dzs) is rebuilt by the next step
                if it % 2 == 0:
                    _ts_kl(ctx, dy2, n, dptr, dind, dval, drz, drep, dz, dkl, dzs)
                else:
                    _ts_kl(ctx, dy, n, dptr, dind, dval, drz, drep, dz, dkl, dzs)
                history_at(history)[].add(Float64(device_sum_f32_fixed(ctx, dkl, n)), Float64(it + 1))
            if tested and rules.stops(it, seen[0], seen[1]):
                ran = it + 1
                break
        elif it % 2 == 0:
            _ts_iter(ctx, dy, dy2, n, dptr, dind, dval, drz, drep, dz, dupd, dgain, ex, mom, lr_it, dcnt, dparts, dzs)
        else:
            _ts_iter(ctx, dy2, dy, n, dptr, dind, dval, drz, drep, dz, dupd, dgain, ex, mom, lr_it, dcnt, dparts, dzs)
    ctx.synchronize()
    _ = dsq^
    var loop = fit_loop_stop(loop_start, max(ran, 0))
    if loop_word != 0:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=loop_word)[] = loop.loop_ns
    st.mark(ctx, "iterations")
    if st.on:
        print("ANN-STAGE tsne_iter repulse", Float64(t_rep) / 1.0e6)
        print("ANN-STAGE tsne_iter sum", Float64(t_sum) / 1.0e6)
        print("ANN-STAGE tsne_iter step", Float64(t_step) / 1.0e6)
    if ran % 2 == 0:
        _ts_kl(ctx, dy, n, dptr, dind, dval, drz, drep, dz, dkl, dzs)
    else:
        _ts_kl(ctx, dy2, n, dptr, dind, dval, drz, drep, dz, dkl, dzs)
    ctx.synchronize()
    _ = dcnt^
    _ = dparts^
    _ = dzs^
    if y_slot < 0 and ran % 2 == 0:
        fold_x_store_into(ctx, y_slot, dy, 2 * n)  # (device to device; waits)
    elif y_slot < 0:
        fold_x_store_into(ctx, y_slot, dy2, 2 * n)
    elif ran % 2 == 0:
        y_out = download_f32(ctx, dy, 2 * n)
    else:
        y_out = download_f32(ctx, dy2, 2 * n)
    # lane cgr4-download-loop: the KL total folds on the device in the fixed
    # order of core/device_fold.mojo (the host column folds the same order)
    kl_out = device_sum_f32_fixed(ctx, dkl, n)
    st.host("kl_download")
    _ = dkl^
    _ = dz^
    _ = drep^
    _ = drz^
    _ = dgain^
    _ = dupd^
    _ = dy2^
    _ = dy^
    _ = graph^
    _ = dp^
    _ = dni^
    _ = dnd^
    _ = dx^
    _ = ctx^
    return ran
