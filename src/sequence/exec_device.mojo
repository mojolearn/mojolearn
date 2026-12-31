# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`DeviceExec`: the lane's operations on the GPU, one thread per element,
over `sequence/ops.mojo::apply`, the body `HostExec` loops over on the CPU."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import unsafe_memcpy
from std.ffi import external_call
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from sequence.moe_group import (
    MOE_GROUP_TPB, moe_group_count_all_kernel, moe_group_offsets_all_kernel, moe_group_scatter_all_kernel,
    moe_group_zero_all_kernel,
)
from sequence.moe_reg import (
    MOE_DEVGROUP,
    MOE_REGTILE,
    RT as MOE_RT,
    moe_group_count_kernel,
    moe_group_offsets_kernel,
    moe_group_scatter_kernel,
    moe_group_zero_kernel,
    moe_logits_reg_kernel,
    moe_route_tail_kernel,
)
# lane gap-gemm-layers (2026-10-08): the expert products as grouped identical GEMMs
from sequence.moe_grouped_fold import MOE_GROUPED_GEMM, MOE_ONE_LAUNCH
from sequence.moe_grouped import moe_grouped_offsets, moe_grouped_workspace, moe_grouped_hidden, moe_grouped_out

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL

from core.fold_x_device import fold_x_fill, fold_x_view  # lane w1132d: `take`
from core.multi_gpu import transfer_bytes  # lane w1183: `take` of a slot on another device
from core.fold_x_wide import fold_x_leave
from core.fold_x_word import LEAVE_ROUNDED
from sequence.exec_trait import Exec
from sequence.exec_kept import ExecKept
from sequence.execution_profile import ExecutionProfile
from sequence.launch_profile import launch_profile_level, launch_profile_record
from sequence.launch_profile import launch_profile_record_drain, launch_profile_record_shape
from sequence.gemm_tiled import seq_gemm_profile_route
from sequence.ops import OP_GEMM_SPLITK
from std.time import perf_counter_ns
from autograd.ops import OP_AG_FIRST, OP_AG_LAST
from autograd.kernels.moe import OP_MOEB_HIDDEN_ACT
from sequence.dispatch import apply
from autograd.fold_kernels import ag_pass6_op, ag_pass6_launch
from sequence.ops import OP_MOE_ROUTE, OP_MOE_OUT, OP_MOE_HIDDEN, FP, Args, OP_AF_ALPHA, OP_AF_BLK_SUMSQ, OP_AF_DENOM, OP_GEMM, OP_LAMB_RATIO, OP_SEG_SUMSQ
from sequence.coop import COOP_W, apply_coop
# lane ag-pass6-rows: the softmax family's coop rows and the AUC in-block sort
from autograd.ops import OP_AG_SOFTMAX_FWD, OP_AG_SOFTMAX_VJP
from autograd.loss_ops import OP_LS_CE_FWD, OP_LS_CE_VJP, OP_LS_METRIC_TERM, MT_ARGMAX_EQUAL
# lane w601a: torch's class-code cross_entropy (ignore_index, class weight), the same rows on a cell
from autograd.loss_ops import OP_LS_CE_KEPT_FWD, OP_LS_CE_KEPT_WFWD, OP_LS_CE_KEPT_VJP, OP_LS_CE_KEPT_WVJP
from autograd.pass1_ops import OP_P1_SCE_VJP
from autograd.session_ops_extra_ops import OP_SOX_LSE, SOX_LSE_CELL
from autograd.row_ops import ROW_COOP, OP_ROW_BITONIC_BLOCK
from autograd.row_sort import row_bitonic_block_kernel
from sequence.gemm_tiled import GT_TPB, SEQ_GEMM_TILED, seq_gemm_tiled_blocks
from sequence.gemm_tiled import (
    GR_CELL, GR_TILE, GR_THIN_N, GR_THIN_M, GT_M, GT_N, GT_K, GT_THIN, GT_THIN_K,
    GK_PLAIN, GK_BIAS, GK_BIAS_RELU, GK_BIAS_ACT, GK_L2GRAD, GK_ACT_BWD,
    seq_gemm_route, seq_gemm_epi_kind, seq_gemm_tile_blocks, seq_gemm_tile_kernel,
)
from sequence.gemm_tiled import (
    GR_MICRO, GK_BIAS_LOGISTIC, GK_BIAS_TANH, seq_gemm_micro_kernel,
    seq_gemm_split_blocks, seq_gemm_split_kernel,
)
from sequence.gemm_split import GEMM_SPLITK, OP_GK_SPLIT, gemm_split_args, gemm_split_on
# lane fx-gemm-seq-packed: the large products on the neural packed body (default since 2026-11-19, confirmed 2026-11-20)
from sequence.gemm_packed_route import SEQ_GEMM_PACKED, SP_NONE, GR_PROF_PACKED, seq_gemm_packed_on, seq_gemm_packed_launch
# The matrix-units route of a `fast` build on NVIDIA and AMD (default there since 2026-11-20, A/B abf2).
# (its two size tests and two launches are in sequence/gemm_matrix_units_route_fast.mojo, fast-only: imported inside
# the `comptime if SEQ_GEMM_MATRIX_UNITS` branch of `_launch` below)
from sequence.gemm_matrix_units_route import SEQ_GEMM_MATRIX_UNITS, SMU_NONE
from sequence.ops import OP_GEMM_EPI_TAIL
from sequence.ops import OP_GEMM_EPI
from autograd.ops import OP_AGK_GEMM_EPI, agk_colsum_args
from sequence.ops import OP_COLSUM_DIV
from sequence.ops import OP_THETA
from sequence.ops import OP_LN_BWD_X, OP_LN_FWD, OP_AF_RMEAN, OP_AF_ROW, OP_AF_COL
from sequence.theta_spec import THETA_SPEC
from sequence.ets_spec import ETS_SPEC, op_ets_spec
from sequence.ops import OP_CHOLSOLVE, OP_VAR_FORECAST, OP_COLSCALE, OP_VAR_SIGMA, SEQ_FAST_VAR_COOP
from sequence.vecar_block import VAR_SMEM, VAR_TPB, var_chol_block_kernel, var_forecast_block_kernel
from sequence.fit_team import SeqTeam, garch_team, prophet_fit_team
from sequence.ets_team import ETS_TEAM, IDN_ETS_TEAM, ets_team
from sequence.prophet_coop import PROPHET_COOP, prophet_fit_coop
from sequence.prophet import OP_PROPHET_GROWTH_FIT
from sequence.ops import OP_ETS, OP_GARCH
from sequence.garch_spec import OP_GARCH_LAW, OP_GARCH_LAW_LAST, garch_op_density, garch_op_general
from sequence.garch_words import GARCH_DIST_NORMAL
from sequence.recurrent_scan import OP_CELL_BWD_SCAN, OP_CELL_FWD_SCAN, cell_fwd_scan_kernel, scan_bwd_block, scan_fwd_block
from autograd.kernels.recurrent_scan import cell_bwd_scan_kernel
from x_decomp.ops import IP
from x_linear.witness import witness_end
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

#: the simdgroup-cooperative long folds (sequence/coop.mojo): Apple, and
#: since nr-small D1/D11 (2026-10-04) NVIDIA and AMD in IDENTICAL. The
#: cooperative fold is the one-thread op's chain (same fmas, same values,
#: same order; only the loads are spread over the warp), so no bit moves on
#: any column; `coop_bcast` keeps a cell inside its 32-lane half of a CDNA
#: wavefront.
# TOMBSTONE: MOJOLEARN_IDN_SEQ_COOP_NVAMD_OFF (unmeasured old path: Apple-only coop folds in IDENTICAL) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 14eb8b482b.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SEQ_COOP_NVAMD_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, EXP:2438 DELETED; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 9cf14671a2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
from autograd.neural_fast_nvamd import NF_SEQ_COOP  # lane fast-2-neural: the NVIDIA/AMD `fast` set takes this route too
comptime SEQ_COOP_NVAMD = (
    (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or NF_SEQ_COOP)
)
comptime SEQ_COOP = TARGET_HAS_APPLE_GPU or SEQ_COOP_NVAMD
#: nr-small D10: LayerNorm forward / backward-x rows on a simdgroup (the
#: same chains over broadcast words, coalesced loads; sequence/coop.mojo),
#: IDENTICAL on every GPU.
#: nr-small D11: Adafactor's row factor (op_af_row) and row-var mean
#: (op_af_rmean, one thread) on a simdgroup, the same chains; IDENTICAL.
# TOMBSTONE: MOJOLEARN_IDN_SEQ_AF_COOP_OFF (unmeasured old path: one-thread Adafactor row factor in IDENTICAL) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 2794197ed7.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SEQ_AF_COOP_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, EXP:2438 DELETED; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 9cf14671a2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
comptime SEQ_AF_COOP = (
    (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or NF_SEQ_COOP)
)
# TOMBSTONE: MOJOLEARN_IDN_SEQ_LN_COOP_OFF (unmeasured old path: one thread per LayerNorm row in IDENTICAL) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 2c0d457d23.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SEQ_LN_COOP_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, EXP:2438 DELETED; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 9cf14671a2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
comptime SEQ_LN_COOP = (
    (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or NF_SEQ_COOP)
)

comptime TPB = 128

#: Apple FAST pipelined transport (lane apple-fast-regress, 2026-10-03;
#: docs/apple-fast/notes/regress-oct3.md@d1c4050591). cpu-gpu-cleanup n-seq
#: (1774263e0) made `_pcopy` one memcpy on the calling thread; at the
#: board's 64 MB tensors (layernorm, adafactor, the optimizers) each
#: transfer is then a serial DMA plus a serial single-thread copy, the
#: rows' regression against 0.8.34. Instead of restoring host threads, the
#: copy and the DMA overlap, chunk by chunk (SEQ_PIPE_CH floats):
#:  MOJOLEARN_SEQ_FAST_PIPE_UP: an upload copies chunk i into its stage and
#:    queues its DMA at once, so the DMA of chunk i runs while chunk i + 1
#:    is copied (the stage still holds every chunk until the next sync).
#:  MOJOLEARN_SEQ_FAST_PIPE_DOWN: the downloads of a sync go through two
#:    pinned halves: the DMA of chunk i overlaps the read of chunk i - 1
#:    (opt_resident's OPT_PIPE_DOWN, which took the optimizers 318 -> 191 ms
#:    on the M3, for every x_sequence download).
#: Copies only: the same bytes, the same launches, no bit moves. Default on
#: FAST + Apple since the M3 A/B (n=3, digests identical): layernorm
#: 76.0 -> 52.2 ms (UP + DOWN), adafactor 685.7 -> 390.0 ms (DOWN), adagrad
#: 195.5 -> 199.1 ms (neutral). The old -D MOJOLEARN_SEQ_FAST_PIPE_UP=1 /
#: _DOWN=1 are harmless. IDENTICAL and the other vendors compile the main
#: path unchanged.
# TOMBSTONE: MOJOLEARN_SEQ_FAST_PIPE_UP_OFF (superseded: SEQ_FAST_PIPE_UP KEPT f6a9e7c04, M3 regress-layernorm-pipe
# layernorm 76.0 -> 52.2 ms with PIPE_DOWN, digests identical) deleted 2026-11-15 by lane/expdel-04-neural; code
# recoverable at eff4ddd2d8.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_PIPE_UP_OFF.patch
# TOMBSTONE: MOJOLEARN_SEQ_FAST_PIPE_DOWN_OFF (superseded: SEQ_FAST_PIPE_DOWN KEPT f6a9e7c04, M3 regress-adafactor-down
# adafactor 684 -> 390 ms, adagrad neutral, digests identical) deleted 2026-11-15 by lane/expdel-04-neural; code
# recoverable at 2e31a412c9.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_PIPE_DOWN_OFF.patch
comptime _SEQ_APPLE_FAST = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
#: lane idn-opt-resident (2026-10-04): IDENTICAL takes the same pipelined
#: copies on every vendor (NVIDIA, AMD, Apple). Copies only: the same bytes,
#: the same launches, no bit moves.
#: FAST on NVIDIA and AMD is unchanged.
from autograd.neural_fast_nvamd import NF_SEQ_PIPE_UP  # lane fast-2-neural: the NVIDIA/AMD `fast` set takes this route too
comptime _SEQ_IDN = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or NF_SEQ_PIPE_UP)
# TOMBSTONE: MOJOLEARN_IDN_SEQ_PIPE_UP_OFF (unmeasured old path: IDENTICAL serial uploads) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at b25786e9b3.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SEQ_PIPE_UP_OFF.patch; record in docs/TOMBSTONES.md.
comptime SEQ_PIPE_UP = _SEQ_APPLE_FAST or (
    _SEQ_IDN
)
# TOMBSTONE: MOJOLEARN_IDN_SEQ_PIPE_DOWN_OFF (unmeasured old path: IDENTICAL serial downloads) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at c0a04b3bfd.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SEQ_PIPE_DOWN_OFF.patch; record in docs/TOMBSTONES.md.
comptime SEQ_PIPE_DOWN = _SEQ_APPLE_FAST or (
    _SEQ_IDN
)
#: the pipelined chunk, floats (8 MB).
# TOMBSTONE: MOJOLEARN_SEQ_FAST_PIPE_CH (unmeasured Apple FAST knob, EXP:680 MERGED-UNMEASURED; default 1 << 21 kept) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at c5730b729c.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_PIPE_CH.patch; record in docs/TOMBSTONES.md.
comptime SEQ_PIPE_CH = 1 << 21
#: lane apple-fast-gap-optim (2026-10-03, docs/apple-fast/notes/gap-optim.md@d1c4050591):
#: its two read-back candidates for the pipelined downloads (map_to_host,
#: raw chunked DMA) were deleted 2026-10-09 as losers (TOMBSTONES below).
# TOMBSTONE: MOJOLEARN_SEQ_FAST_MAP_DOWN (DROPPED-slower: M3 afc_ab_def 2026-10-04 layernorm 50.2 -> 79.8 ms; rab2-seqmapdown
# +58.7%) deleted 2026-10-09 on lane/owed-deletions-D2; code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_MAP_DOWN.patch
#: SEQ_FAST_VAR_COOP (sequence/ops.mojo): VAR's long folds as coop cells, routed in `launch`.
# TOMBSTONE: MOJOLEARN_SEQ_FAST_VAR_NODRAIN (DROPPED-slower: M3 afc_ab_def verdicts batch 6, 2026-10-05, mixed, var taxi-hourly
# +10.6%) deleted 2026-10-09 on lane/owed-deletions-D2; code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_VAR_NODRAIN.patch
# TOMBSTONE: MOJOLEARN_SEQ_FAST_RAW_DOWN (DROPPED-slower: M3 rab7-seqrawdown layernorm 48.99 -> 73.68 ms, +50.4%) deleted
# 2026-10-09 on lane/owed-deletions-D2; code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_RAW_DOWN.patch


# The ONE shared sequence context (`_SeqContext`, X_SEQUENCE_CONTEXT, `sequence_ctx`) lives in
# core/session_context.mojo (leftovers, 2026-12-07: moved unchanged so x_cnn can run on it without this module).
from core.session_context import sequence_ctx, X_SEQUENCE_CONTEXT
from core.device_lent import is_lent_word, lent_address  # lane w923a: exec_in and the entries after it


@always_inline
def _pack_ii(lo: Int, hi: Int) -> Int64:
    """Two Int32 values in one Int64 word (lo in the low half)."""
    return Int64(Int(UInt32(Int32(lo))) | (Int(UInt32(Int32(hi))) << 32))


@always_inline
def _lo(w: Int64) -> Int:
    return Int(Int32(w & 0xFFFFFFFF))


@always_inline
def _hi(w: Int64) -> Int:
    return Int(Int32((w >> 32) & 0xFFFFFFFF))


@always_inline
def _i32_out(v: Int) -> Bool:
    return v > 2147483647 or v < -2147483648


@always_inline
def _args_i32_out(a: Args) -> Bool:
    """True when any of the twelve integer slots does not fit Int32 (the
    launch packs them as Int32; lane ag-pass6-host idea G: no List a launch)."""
    return (
        _i32_out(a.i0) or _i32_out(a.i1) or _i32_out(a.i2) or _i32_out(a.i3)
        or _i32_out(a.i4) or _i32_out(a.i5) or _i32_out(a.i6) or _i32_out(a.i7)
        or _i32_out(a.i8) or _i32_out(a.i9) or _i32_out(a.i10) or _i32_out(a.i11)
    )


@always_inline
def _pack_ff(lo: Float32, hi: Float32) -> Int64:
    """Two floats' bit patterns in one Int64 word (exact)."""
    return Int64(Int(bitcast[DType.uint32](lo)) | (Int(bitcast[DType.uint32](hi)) << 32))


@always_inline
def _flo(w: Int64) -> Float32:
    return bitcast[DType.float32](UInt32(w & 0xFFFFFFFF))


@always_inline
def _fhi(w: Int64) -> Float32:
    return bitcast[DType.float32](UInt32((w >> 32) & 0xFFFFFFFF))



# Sequence executor routes (lane envgate-train-seq-mamba, 2026-11-15): build
# constants holding today's defaults (on). Before, each was an environment
# read per launch (MOE_TILED, VAR_BLOCK) or per executor construction (POOL).
# ROUTE-DEFAULT-SUSPECT then; every B arm is now decided in
# bench/results/paper_compare/owed-pre0867.json ("seq-moe-tiled-off",
# "seq-var-block-off", "seq-pool-off"; below).
# TOMBSTONE: MOJOLEARN_SEQ_MOE_TILED_OFF (old path, the untiled MoE items for expert-grouped entries; NV L40S moe fit / infer 1.00 / 1.00, 2 cells) deleted 2026-11-24 by lane/ab-outcome-3 (o3-nseq); code recoverable at 45fb45a679.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SEQ_MOE_TILED_OFF.ab-outcome-3.patch
# (the tiled MoE kernels take every entry that grouped the pairs by expert, a.i4 > 0; the one-thread-per-cell
# items stay for the entries that did not group them, a.i4 == 0.)
# TOMBSTONE: MOJOLEARN_SEQ_VAR_BLOCK_OFF (old path, VAR's Cholesky solve and forecast as one-thread ops even when they fit one threadgroup; NV L40S job nvc1-0003 2 cells 1.00 / 1.01) deleted 2026-11-24 by lane/ab-outcome-3 (o3-nseq); code recoverable at 04feb6f52d.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SEQ_VAR_BLOCK_OFF.ab-outcome-3.patch
# (the threadgroup kernels, sequence/vecar_block.mojo, take every VAR solve and forecast that fits VAR_SMEM; the
# one-thread ops stay for the shapes that do not. The FAST + Apple TSA2_VAR copy of the same two launches, which
# existed only to skip this switch, went with it.)
#: the executor's device buffer pool (always on for a shared executor; an owned executor keeps its own storage)
# A/B round 2, 2026-11-19 (lane fx-verdicts4; NVIDIA L40S host bd9c355c19c0, wheel 0c68d6cd27 and its B set, base and
# arm in one pod job, tag nvc-ab-20261119T154232Z-0642a5; digests and quality equal). Pool (default) -> no pool, ms:
# sequential-fit 279.9 -> 274.5 (0.98), sequential-predict 2.893 -> 2.751 (0.95, medians of 20; no NUMA record and no
# second base of either row in the job). NOT DECIDED: on these two rows fresh buffers are at least as fast, but they
# hold small buffers; the pool was built for calls with 64 MB stages (the note at "the buffer pool" below: a pinned
# allocation of that size costs tens of ms on CUDA, the layernorm cell 99.7 ms against a 1 ms kernel) and no such row
# was in the pair. Neither side is deleted on two small-buffer cells: the switch stays, owed RUN on the layer rows
# with large inputs beside these two (owed-pre0867.json seq-pool-off-envgate).
# A/B round 3, 2026-11-20 (lane fx-verdicts5; NVIDIA L40S host 2ef132a6de04, wheel 28a780604c and its B set, base and
# arm back to back in one pod job, tag nvc-ab-20261120T063324Z-c630ad; digests and quality equal). Pool -> no pool, ms:
# sequential-fit 272.7 -> 270.3 (0.991), sequential-predict 2.585 -> 2.644 (1.023, medians of 20, spreads 2.55..2.90
# / 2.61..2.93). NOISE a second time on the same two rows (round 2: 0.98, 0.95); the large-stage rows were again not
# in the pair, and the pool's own record stands for them (a 64 MB pinned allocation a call, the layernorm cell
# 99.7 ms against a 1 ms kernel). The pool stays; the build switch is deleted.
# TOMBSTONE: MOJOLEARN_SEQ_POOL_OFF (NOISE, A/B rounds 2 and 3 NVIDIA L40S, wheels 0c68d6cd27 and 28a780604c, one run per arm, digests equal: sequential-fit 0.98 / 0.991, sequential-predict 0.95 / 1.023) deleted 2026-11-20 by lane/fx-verdicts5; code recoverable at e25e35dab8.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_POOL_OFF.patch; record in docs/TOMBSTONES.md.


def seq_kernel[OP: Int](
    p0: FP, p1: FP, p2: FP, p3: FP, p4: FP, p5: FP,
    p6: FP, p7: FP, p8: FP, p9: FP, p10: FP, p11: FP,
    i01: Int64, i23: Int64, i45: Int64, i67: Int64, i89: Int64, i1011: Int64,
    f01: Int64, f23: Int64, f45: Int64, f67: Int64,
    n: Int64,
):
    """One thread per element. The twelve integers and eight floats travel
    packed two to an Int64 word (bit-exact): Metal binds every kernel
    argument to its own buffer slot and has 31, so the unpacked 33-argument
    signature failed to compile on Apple."""
    # Tried 2026-10-08 (MOJOLEARN_C58_FORECAST4, four series per thread for theta/ets/garch, run ge123e6f9): NV/AMD
    # 2.93x/2.58x synthetic, 2.81x/2.13x taxi-hourly on auto-theta and 2.5-3.2x on every theta/damped-ets cell, quality SAME
    # (4x less parallelism). Deleted, the define refused; recoverable at main bc10b8b56; row in docs/apple-fast/EXPERIMENTS.md.
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        var a = Args(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11,
                     _lo(i01), _hi(i01), _lo(i23), _hi(i23), _lo(i45), _hi(i45),
                     _lo(i67), _hi(i67), _lo(i89), _hi(i89), _lo(i1011), _hi(i1011),
                     _flo(f01), _fhi(f01), _flo(f23), _fhi(f23),
                     _flo(f45), _fhi(f45), _flo(f67), _fhi(f67))
        apply[OP](i, a)


def team_kernel[OP: Int](
    p0: FP, p1: FP, p2: FP, p3: FP, p4: FP, p5: FP,
    p6: FP, p7: FP, p8: FP, p9: FP, p10: FP, p11: FP,
    i01: Int64, i23: Int64, i45: Int64, i67: Int64, i89: Int64, i1011: Int64,
    f01: Int64, f23: Int64, f45: Int64, f67: Int64,
    n: Int64, wf: IP, woff: Int32, nonce: Int32,
):
    """One block per series of the group (the arguments packed as
    seq_kernel's). The early exit is block-uniform, and every thread then
    reaches the completion witness (x_linear/witness.mojo: on Apple each
    block's word reports the slice ran to its end; elsewhere nothing)."""
    var blk = Int(block_idx.x)
    if blk < Int(n):
        var a = Args(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11,
                     _lo(i01), _hi(i01), _lo(i23), _hi(i23), _lo(i45), _hi(i45),
                     _lo(i67), _hi(i67), _lo(i89), _hi(i89), _lo(i1011), _hi(i1011),
                     _flo(f01), _fhi(f01), _flo(f23), _fhi(f23),
                     _flo(f45), _fhi(f45), _flo(f67), _fhi(f67))
        var team = SeqTeam(Int(thread_idx.x), Int(block_dim.x))
        comptime if OP == OP_GARCH:
            garch_team[GARCH_DIST_NORMAL, False](blk, team, a)
        elif OP >= OP_GARCH_LAW and OP <= OP_GARCH_LAW_LAST:
            garch_team[garch_op_density(OP), garch_op_general(OP)](blk, team, a)
        elif (ETS_TEAM or IDN_ETS_TEAM) and OP == OP_ETS:
            # Apple FAST default (sequence/ets_team.mojo);
            # IDENTICAL default (the tree prefix)
            ets_team(blk, team, a)
        elif OP == OP_PROPHET_GROWTH_FIT:
            # a logistic or flat trend: the cooperative fit in every mode, on every vendor
            prophet_fit_coop[True](blk, team, a)
        elif PROPHET_COOP:
            # Apple FAST default (sequence/prophet_coop.mojo)
            # TOMBSTONE: MOJOLEARN_PROPHET_COOP_OFF (old path of the FAST Apple Prophet coop, EXP:537 KEPT 8c2b7de51; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 9c780e0ba9.
            # Restore: git apply experiments/removed/MOJOLEARN_PROPHET_COOP_OFF.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
            prophet_fit_coop(blk, team, a)
        else:
            prophet_fit_team(blk, team, a)
    witness_end(wf, woff, nonce)



#: Experiment MOJOLEARN_SEQ_FAST_LIBC_COPY (lane fb3-named, 2026-11-17; docs/apple-fast/EXPERIMENTS.md),
#: the DEFAULT since 2026-11-24 (PROMOTED below). The transport copies into and out of the pinned stages
#: (`_pcopy` and the pipelined upload chunks) call the C library's memcpy instead of the Mojo
#: `unsafe_memcpy`. Reason to try it: against 0.8.55 (Mojo 1.0 `memcpy`, same source otherwise) the rows whose
#: only large host pass is this copy grew by the same amount per staged megabyte on one box: mlp-reg/mlp-clf
#: fit at 1,000,000 x 220 float32 (880 MB staged) +331 / +310 ms = 0.35-0.38 ms/MB, cross_entropy (256 MB
#: logits up, 256 MB gradient down) +176 ms = 0.34 ms/MB, while the same box's C memcpy runs 16.7 GB/s
#: (0.06 ms/MB) and its H2D DMA is unchanged between the wheels (iforest: 1,798 MB in 81 vs 84 ms). The A/B
#: decides whether the copy is the cause; time it on a neighbouring shape (500,000 x 100) and a non-board
#: array as well. Bytes copied are the same: no bit moves on any vendor.
#: FIRST A/B 2026-11-18 (ab1, owed rows seq-libc-copy-mlp-istella / -cross-entropy, NVIDIA L40S host
#: 37f71a6102af, driver 595.112.07, wheel d652a4b0a1, base and arm back to back in one job, ONE run per arm,
#: digests equal on all 5 cells): arm/base mlp-reg istella infer 77.68 -> 73.40 ms (0.94), mlp-clf istella infer
#: 152.9 -> 147.4 (0.96), mlp-reg istella fit 1950 -> 1884 (0.97), mlp-clf istella fit 1965 -> 1914 (0.97),
#: cross-entropy synthetic fit 252.3 -> 266.3 (1.06). Mixed sign at one run per arm: NOT promoted, NOT deleted.
#: REPEAT OWED with the staging split from the call profile (how many ms of each row are the host copy into and
#: out of the pinned stage), so the verdict rests on the copy itself, not on run-to-run spread.
# PROMOTED 2026-11-24 (lane ab2-nseq of ab-outcome-2): A/B nvc-ab-20261124T095727Z-92fd9f (NVIDIA L40S, wheel
# 4519097d380a, job nvc1-0002, base and arm back to back, one scored run per arm, full datasets), 5 cells, none
# slower: mlp-clf istella infer 23.76 -> 20.39 ms (0.86), mlp-reg istella infer 11.86 -> 10.74 (0.91), mlp-clf
# istella fit 852 -> 827 (0.97), mlp-reg istella fit 848 -> 821 (0.97), cross-entropy synthetic fit 1.00; quality
# equal (mlp-clf accuracy 0.94326, logloss 0.14029; mlp-reg r2 0.52061, rmse 0.57837; cross-entropy rel err
# 4.56e-08) and output hashes and receipts equal on all three quality rows. AMD not measured (NVIDIA-only
# campaign, AGENTS.md part 8). No bits change on any column: the copy moves the same bytes (the host column
# has no pinned stage).
# OLD PATH DELETED 2026-11-24 (lane ab-outcome-4): A/B nvc-ab-20261124T182912Z-977cc8 (NVIDIA L40S, wheel 71db45de5d,
# job nvc1-0004, base and arm back to back, one scored run per arm, full datasets): the old Mojo `unsafe_memcpy`
# (`-D MOJOLEARN_SEQ_FAST_LIBC_COPY_OFF`) was not faster on any of 5 cells: mlp-clf istella infer 25.66 -> 28.83 ms
# (1.12 slower), mlp-reg istella infer 13.50 -> 16.34 (1.21 slower), mlp-clf / mlp-reg istella fit 1.05 / 1.04,
# cross-entropy synthetic fit 0.94 (within noise). The libc memcpy is the only form; the define is refused
# (core/experiment_guards_neural.mojo). AMD not measured (NVIDIA-only campaign, AGENTS.md part 8). No bit moves.
# TOMBSTONE: MOJOLEARN_SEQ_FAST_LIBC_COPY_OFF (old path not faster: NV L40S 5 cells, infer 1.12 / 1.21 slower) deleted 2026-11-24 by lane/ab-outcome-4; code recoverable at 059785de37.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SEQ_FAST_LIBC_COPY_OFF.ab-outcome-4.patch


def _pcopy(dst: FP, src: FP, n: Int):
    """A host transport copy: one memcpy on the calling thread (no host task
    pool on a GPU install; cpu-gpu-cleanup n-seq, 2026-10-02). Data movement
    only, the bytes are the same."""
    if n > 0:
        _ = external_call["memcpy", Optional[MutPointer[UInt8, MutUntrackedOrigin]]](dst, src, n * 4)


def coop_kernel[OP: Int](
    p0: FP, p1: FP, p2: FP, p3: FP, p4: FP, p5: FP,
    p6: FP, p7: FP, p8: FP, p9: FP, p10: FP, p11: FP,
    i01: Int64, i23: Int64, i45: Int64, i67: Int64, i89: Int64, i1011: Int64,
    f01: Int64, f23: Int64, f45: Int64, f67: Int64,
    n: Int64,
):
    """One simdgroup (COOP_W threads) per cell of OP (sequence/coop.mojo);
    TPB is a multiple of COOP_W, so a cell's lanes share one simdgroup and
    leave together."""
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var cell = g // COOP_W
    if cell < Int(n):
        var a = Args(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11,
                     _lo(i01), _hi(i01), _lo(i23), _hi(i23), _lo(i45), _hi(i45),
                     _lo(i67), _hi(i67), _lo(i89), _hi(i89), _lo(i1011), _hi(i1011),
                     _flo(f01), _fhi(f01), _flo(f23), _fhi(f23),
                     _flo(f45), _fhi(f45), _flo(f67), _fhi(f67))
        comptime if ETS_SPEC and OP == OP_ETS:
            # MOJOLEARN_IDN_NM_SPEC: no-season ETS with the Nelder-Mead
            # candidates on the cell's lanes (sequence/ets_spec.mojo)
            op_ets_spec(cell, g - cell * COOP_W, a)
        else:
            apply_coop[OP](cell, g - cell * COOP_W, a)



# ---- the buffer pool (lane neural-pass40, 2026-10-01) ----------------------------------------
#: Every binding call built a fresh DeviceExec that created its device
#: buffers and one PINNED host buffer per upload and per download, all
#: freed at the end of the call: at the board's layer cells (a 64 MB x in,
#: a 64 MB y out) that is three device allocations and two pinned
#: allocations of 64 MB per call, and on CUDA a pinned allocation of that
#: size costs tens of milliseconds (the layernorm cell: 99.7 ms on an L40S
#: against a ~1 ms kernel). The pool keeps the process's device buffers and
#: pinned stages across calls, handed out by exact count (device) or
#: capacity (pinned) and returned when the executor syncs (stages) or ends
#: (device buffers); the words are copied exactly as before, so no bit
#: moves. SEQ_POOL_BYTES bounds what is kept (the oldest free entries go first).
comptime SEQ_POOL_BYTES = 3 << 30
#: The bound of one owned executor's kept storage (DeviceExec.idle_*,
#: fable-perf-neural-0855): device memory, not a model or board dimension.
#: A byte LM train step at the board's control shape keeps about 300 MB of
#: per-step buffers and stages; a Mamba block program about 20 MB.
comptime SEQ_EXEC_IDLE_BYTES = 1 << 30


struct _SeqPool(Defaultable, Movable):
    var dev: List[DeviceBuffer[DType.float32]]
    var dev_n: List[Int]
    var dev_free: List[Bool]
    var host: List[HostBuffer[DType.float32]]
    var host_n: List[Int]
    var host_free: List[Bool]
    var bytes: Int
    #: lane devices-gaps-b (2026-11-29): the kept constant tables of a POOLED executor (sequence/exec_kept.mojo) live
    #: with its sub-pool, so the next executor that takes the sub-pool finds them: a Sequential model's AFNO2D runs on
    #: a fresh pooled DeviceExec per public call, and its FFT tables were made and uploaded at every call. Their
    #: device buffers are this sub-pool's `dev` entries, held out of every lease (`_pool_give` keeps them taken).
    var kept: ExecKept
    #: lane w1131: the device buffers this sub-pool's owners have MADE (a lease that found one free made none); read by
    #: an execution profile alone (`execution_profile_begin`)
    var made: Int

    def __init__(out self):
        self.made = 0
        self.dev = List[DeviceBuffer[DType.float32]]()
        self.dev_n = List[Int]()
        self.dev_free = List[Bool]()
        self.host = List[HostBuffer[DType.float32]]()
        self.host_n = List[Int]()
        self.host_free = List[Bool]()
        self.bytes = 0
        self.kept = ExecKept()


# OWNED SUB-POOLS (lane r5-proving, 2026-11-23). The pool was ONE process-wide
# `_SeqPool` that every executor leased from, grew and read with no lock. Two
# Python threads run device entries with the GIL released (the MLP door and its
# model-selection member, MEMBER_GIL_DOOR), so two executors could lease the same
# free buffer or index a list another thread was reallocating (L40S proving run
# nvc1-0001: cross_val_score(MLPRegressor) from two threads, "Fatal Python error:
# Illegal instruction"). Now each pooled executor OWNS one sub-pool for its
# lifetime (`DeviceExec.own`): every take, release, view and stage read touches
# only its owner's lists, with no lock. Cross-call reuse, which is why the pool
# exists (the note above: 64 MB pinned stages cost tens of ms per call on CUDA,
# the layernorm cell 99.7 ms against a ~1 ms kernel; A/B rounds 2 and 3 above kept
# it), is kept by this registry of idle sub-pools: an executor takes a whole one
# at construction and gives it back at its end, the only two locked operations,
# once per executor, never per take. Idle sub-pools together keep at most
# SEQ_POOL_BYTES; a returned one past that is dropped whole (its queue already
# drained by the executor's end).
struct _SeqPools(Defaultable, Movable):
    var idle: List[_SeqPool]
    var bytes: Int
    var lock: List[Int64]

    def __init__(out self):
        self.idle = List[_SeqPool]()
        self.bytes = 0
        self.lock = List[Int64](length=1, fill=Int64(0))


# V2: a registry of owned sub-pools replaced the one shared pool (new layout). V3 (lane devices-gaps-b): a sub-pool
# holds its kept tables (`_SeqPool.kept`), a new layout again. V4 (lane w1131): `_SeqPool.made`.
comptime _POOL_NAME = "MojolearnXSequencePoolsIdenticalV4" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXSequencePoolsFastV4"
comptime X_SEQUENCE_POOLS = SharedSlot[_SeqPools, _POOL_NAME, 4]


def _pools_lock(reg: Pointer[_SeqPools, MutUntrackedOrigin]):
    shared_slot_lock(rebind[MutPointer[Int64, MutUntrackedOrigin]](reg[].lock.unsafe_ptr()))


def _pools_unlock(reg: Pointer[_SeqPools, MutUntrackedOrigin]):
    shared_slot_unlock(rebind[MutPointer[Int64, MutUntrackedOrigin]](reg[].lock.unsafe_ptr()))


def _pool_take() raises -> _SeqPool:
    """A whole idle sub-pool for a new executor (the most recently returned,
    whose sizes most likely match), or an empty one. Locked: once per executor."""
    var reg = X_SEQUENCE_POOLS.get_or_create_ptr()
    _pools_lock(reg)
    if len(reg[].idle) > 0:
        var pool = reg[].idle.pop()
        reg[].bytes -= pool.bytes
        _pools_unlock(reg)
        return pool^
    _pools_unlock(reg)
    return _SeqPool()


def _pool_give(var pool: _SeqPool) raises:
    """Return an ended executor's sub-pool (its queue drained): every entry is
    free again. Kept for the next executor while the idle sub-pools hold at most
    SEQ_POOL_BYTES, else dropped whole, after the lock is released."""
    for i in range(len(pool.dev_free)):  # small-loop(pool: this owner's device buffers): free flags, no data
        pool.dev_free[i] = True
    if len(pool.kept.addrs) > 0:
        # the kept tables stay taken: the next owner reads them (`DeviceExec.kept_find`)
        for i in range(len(pool.dev)):  # small-loop(pool: this owner's device buffers): kept-address match, no data
            var at = Int(pool.dev[i].unsafe_ptr())
            for k in range(len(pool.kept.addrs)):  # small-loop(kept: a few tables): address match, no data
                if pool.kept.addrs[k] == at:
                    pool.dev_free[i] = False
    for i in range(len(pool.host_free)):  # small-loop(pool: this owner's pinned stages): free flags, no data
        pool.host_free[i] = True
    var reg = X_SEQUENCE_POOLS.get_or_create_ptr()
    _pools_lock(reg)
    var keep = pool.bytes > 0 and reg[].bytes + pool.bytes <= SEQ_POOL_BYTES
    if keep:
        reg[].bytes += pool.bytes
        reg[].idle.append(pool^)
        _pools_unlock(reg)
    else:
        _pools_unlock(reg)
        _ = pool^  # its buffers go here, outside the lock


def _pool_trim(ctx: DeviceContext, pool: MutPointer[_SeqPool, MutUntrackedOrigin], need: Int) raises:
    """Drop free entries' storage, oldest first, until `need` more bytes fit.
    The slot itself stays (a 1-float placeholder, size 0, free): every live
    executor holds pool INDICES (DeviceExec.pdev, retired_pdev, pstaged,
    ppend_host, opt_resident's stages), so removing an entry from the lists
    shifted every later index and a live buffer's index then named another
    buffer or ran past the list (lane ag-pass4-gemm: AMD opbench, Session.linear
    65536 x 256 after many smaller shapes, `index 236 ... valid range 0 to 119`
    at DeviceExec._sub). A size-0 slot never matches a request (count >= 1) and
    is refilled by the next new buffer."""
    while pool[].bytes + need > SEQ_POOL_BYTES:
        var dropped = False
        for i in range(len(pool[].dev)):  # small-loop(pool: pooled device buffers): free-slot search, no data
            if pool[].dev_free[i] and pool[].dev_n[i] > 0:
                pool[].bytes -= pool[].dev_n[i] * 4
                pool[].dev[i] = ctx.enqueue_create_buffer[DType.float32](1)
                pool[].dev_n[i] = 0
                dropped = True
                break
        if not dropped:
            for i in range(len(pool[].host)):  # small-loop(pool: pooled host stages): free-slot search, no data
                if pool[].host_free[i] and pool[].host_n[i] > 0:
                    pool[].bytes -= pool[].host_n[i] * 4
                    pool[].host[i] = ctx.enqueue_create_host_buffer[DType.float32](1)
                    pool[].host_n[i] = 0
                    dropped = True
                    break
        if not dropped:
            return


def _pool_dev(ctx: DeviceContext, pool: MutPointer[_SeqPool, MutUntrackedOrigin], count: Int) raises -> Int:
    """A free device buffer of exactly `count` floats from the pool, or a
    new one (in a trimmed slot if there is one, else appended); returns its
    index (held until released; indices never move). `pool` is the calling
    executor's own sub-pool: no other thread reads or writes it."""
    for i in range(len(pool[].dev)):  # small-loop(pool: pooled device buffers): free-buffer slot search, no data
        if pool[].dev_free[i] and pool[].dev_n[i] == count:
            pool[].dev_free[i] = False
            return i
    _pool_trim(ctx, pool, count * 4)
    var slot = -1
    for i in range(len(pool[].dev)):  # small-loop(pool: pooled device buffers): trimmed-slot search, no data
        if pool[].dev_free[i] and pool[].dev_n[i] == 0:
            slot = i
            break
    pool[].bytes += count * 4
    pool[].made += 1
    if slot >= 0:
        pool[].dev[slot] = ctx.enqueue_create_buffer[DType.float32](count)
        pool[].dev_n[slot] = count
        pool[].dev_free[slot] = False
        return slot
    pool[].dev.append(ctx.enqueue_create_buffer[DType.float32](count))
    pool[].dev_n.append(count)
    pool[].dev_free.append(False)
    return len(pool[].dev) - 1


def _pool_host(ctx: DeviceContext, pool: MutPointer[_SeqPool, MutUntrackedOrigin], n: Int) raises -> Int:
    """A free pinned stage of capacity >= n (the smallest that fits), or a
    new one of n floats (in a trimmed slot if there is one, else appended);
    returns its index (indices never move). `pool`: the caller's own sub-pool."""
    var best = -1
    for i in range(len(pool[].host)):
        if pool[].host_free[i] and pool[].host_n[i] > 0 and pool[].host_n[i] >= n:
            if best < 0 or pool[].host_n[i] < pool[].host_n[best]:
                best = i
    if best >= 0:
        pool[].host_free[best] = False
        return best
    _pool_trim(ctx, pool, n * 4)
    var slot = -1
    for i in range(len(pool[].host)):  # small-loop(pool: pooled host stages): trimmed-slot search, no data
        if pool[].host_free[i] and pool[].host_n[i] == 0:
            slot = i
            break
    pool[].bytes += n * 4
    if slot >= 0:
        pool[].host[slot] = ctx.enqueue_create_host_buffer[DType.float32](n)
        pool[].host_n[slot] = n
        pool[].host_free[slot] = False
        return slot
    pool[].host.append(ctx.enqueue_create_host_buffer[DType.float32](n))
    pool[].host_n.append(n)
    pool[].host_free.append(False)
    return len(pool[].host) - 1


def _pool_release_dev(pool: MutPointer[_SeqPool, MutUntrackedOrigin], i: Int):
    pool[].dev_free[i] = True


def _pool_release_host(pool: MutPointer[_SeqPool, MutUntrackedOrigin], i: Int):
    pool[].host_free[i] = True

# Movable (lane ag-ops-api): an operation session (autograd/ops_api.mojo)
# owns its executor across binding calls; moving changes no value.
struct DeviceExec(Exec, Movable):
    comptime IS_DEVICE: Bool = True
    var ctx: DeviceContext
    var bufs: List[DeviceBuffer[DType.float32]]
    var base: List[Int]
    var size: List[Int]
    #: upload staging buffers still read by queued copies; released at the
    #: next sync (an upload no longer waits for its own copy)
    var staged: List[HostBuffer[DType.float32]]
    #: download_async copies waiting for the next sync: (host buffer, dst, n)
    var pend_host: List[HostBuffer[DType.float32]]
    var pend_dst: List[Int]
    var pend_n: List[Int]
    #: the pool (lane neural-pass40): `pooled` says which route this
    #: executor took; `pdev` the pool indices of its device buffers;
    #: `pstaged` / `ppend_host` the pool indices of the stages in flight
    var pooled: Bool
    var pdev: List[Int]
    var pstaged: List[Int]
    var ppend_host: List[Int]
    #: SEQ_PIPE_DOWN: downloads deferred to the next sync's pipeline
    #: (destination address, device source address, count)
    var pipe_dst: List[Int]
    var pipe_src: List[Int]
    var pipe_n: List[Int]
    #: lane gap-gemm-layers: the pair offsets of the MoE grouping, on the host
    #: (MOE_GROUPED_GEMM: the hidden op downloads them, the out op reuses them)
    var moe_poff: List[Int]
    #: lane ag-fusion (`free`): buffers returned while kernels that use them
    #: may still be queued. They stay alive (owned) or held (pooled) until
    #: the next sync or the end of this Exec drains the queue.
    var retired: List[DeviceBuffer[DType.float32]]
    var retired_pdev: List[Int]
    #: the executor's OWN sub-pool (one element; a private empty one for an
    #: executor on a caller's context): a pooled executor takes it whole at
    #: construction and gives it back whole at its end (`_pool_take` / `_pool_give`); every lease in between is this
    #: executor's alone, so no lock (lane r5-proving).
    var own: List[_SeqPool]
    #: lane fable-perf-neural-0855 (2026-11-13): an OWNED executor (the
    #: `__init__(ctx)` form: the Mamba block programs, the byte LM and Samba
    #: training programs, the CausalLM program, the transformer step arms)
    #: keeps the device buffers it freed and the pinned stages its syncs
    #: drained, and serves the next `_alloc` of the same count and the next
    #: upload/download of a fitting size from them. Before this every such
    #: call created a pinned HostBuffer (`enqueue_create_host_buffer`) and
    #: dropped it at the sync: a Mamba-1 per-call forward paid 6 pinned
    #: allocations and frees (x, two state pieces in, y, two pieces out), a
    #: Mamba-2 forward 10, a byte LM train step 5 plus 13 device buffers.
    #: cudaHostAlloc/cudaFreeHost are slow calls on NVIDIA (the 0.8.55
    #: bodies allocated once per session and copied from pageable pointers):
    #: candidate 4c2340386abc vs 0.8.55 on the L40S read mamba2-forward 5.57
    #: -> 7.58 ms, mamba1-forward 3.43 -> 4.08, lm-train-step 35.5 -> 48.9,
    #: with AMD unchanged on the Mamba rows. The pooled executor already
    #: reuses through its own sub-pool (`own`); this is the same rule per owned
    #: executor (exact count for device buffers, smallest fit for stages),
    #: bounded by SEQ_EXEC_IDLE_BYTES, oldest dropped first. Copies only: no
    #: bit moves on any vendor.
    var idle_dev: List[DeviceBuffer[DType.float32]]
    var idle_dev_n: List[Int]
    var idle_host: List[HostBuffer[DType.float32]]
    var idle_host_n: List[Int]
    var idle_bytes: Int
    #: lane fft-3: buffers kept for this executor's life (sequence/exec_kept.mojo; the spectral tape's tables)
    var kept: ExecKept
    #: lane ag-pass2-kernels: MOJOLEARN_AG_PROFILE read once at construction
    #: (0 off, 1 count launches, 2 count and time them; sequence/launch_profile.mojo)
    var profile: Int
    var execution_profile: ExecutionProfile
    # TOMBSTONE: MOJOLEARN_IDN_MOE_RESIDENT (LOSER 4.64x moe synthetic) deleted 2026-10-11 by 978e7f43b; code recoverable at 978e7f43b^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_MOE_RESIDENT.patch

    def __init__(out self) raises:
        self.ctx = sequence_ctx()
        self.bufs = List[DeviceBuffer[DType.float32]]()
        self.base = List[Int]()
        self.size = List[Int]()
        self.staged = List[HostBuffer[DType.float32]]()
        self.pend_host = List[HostBuffer[DType.float32]]()
        self.pend_dst = List[Int]()
        self.pend_n = List[Int]()
        self.pooled = True
        self.own = List[_SeqPool]()
        self.own.append(_pool_take())
        self.pdev = List[Int]()
        self.pstaged = List[Int]()
        self.ppend_host = List[Int]()
        self.pipe_dst = List[Int]()
        self.pipe_src = List[Int]()
        self.pipe_n = List[Int]()
        self.moe_poff = List[Int]()
        self.retired = List[DeviceBuffer[DType.float32]]()
        self.retired_pdev = List[Int]()
        self.idle_dev = List[DeviceBuffer[DType.float32]]()
        self.idle_dev_n = List[Int]()
        self.idle_host = List[HostBuffer[DType.float32]]()
        self.idle_host_n = List[Int]()
        self.idle_bytes = 0
        self.kept = ExecKept()
        self.profile = launch_profile_level()
        self.execution_profile = ExecutionProfile(True)

    def __init__(out self, ctx: DeviceContext) raises:
        """An executor on a caller's context (lane ag-transformer: the
        autograd tape records over the transformer's own DeviceContext, so
        its launches and the transformer's kernels share one in-order queue).
        It never takes pooled storage: the pool's buffers belong to the
        shared sequence context. Its destructor drains `ctx`."""
        self.ctx = ctx.copy()
        self.bufs = List[DeviceBuffer[DType.float32]]()
        self.base = List[Int]()
        self.size = List[Int]()
        self.staged = List[HostBuffer[DType.float32]]()
        self.pend_host = List[HostBuffer[DType.float32]]()
        self.pend_dst = List[Int]()
        self.pend_n = List[Int]()
        self.pooled = False
        # A private, empty sub-pool so `_own_pool` is always valid; its
        # entries (if a caller ever stages through it) are on `ctx` and are
        # never given to the registry, only dropped with this executor.
        self.own = List[_SeqPool]()
        self.own.append(_SeqPool())
        self.pdev = List[Int]()
        self.pstaged = List[Int]()
        self.ppend_host = List[Int]()
        self.pipe_dst = List[Int]()
        self.pipe_src = List[Int]()
        self.pipe_n = List[Int]()
        self.moe_poff = List[Int]()
        self.retired = List[DeviceBuffer[DType.float32]]()
        self.retired_pdev = List[Int]()
        self.idle_dev = List[DeviceBuffer[DType.float32]]()
        self.idle_dev_n = List[Int]()
        self.idle_host = List[HostBuffer[DType.float32]]()
        self.idle_host_n = List[Int]()
        self.idle_bytes = 0
        self.kept = ExecKept()
        self.profile = launch_profile_level()
        self.execution_profile = ExecutionProfile(True)

    def alloc(mut self, n: Int) raises -> FP:
        return self._alloc(n, True)

    def alloc_unfilled(mut self, n: Int) raises -> FP:
        return self._alloc(n, n <= 0)  # (as `bind`: a buffer of no element keeps its one zero)

    def free(mut self, p: FP) raises:
        # Drop p from the lookup lists now (a later copy naming it refuses);
        # the storage itself goes at the next sync, after every queued kernel
        # that reads or writes it has run.
        var addr = Int(p)
        for i in range(len(self.base)):  # small-loop(base: buffers this Exec allocated): address lookup, no data
            if self.base[i] == addr:
                _ = self.base.pop(i)
                _ = self.size.pop(i)
                self.execution_profile.release(addr)
                if self.pooled:
                    self.retired_pdev.append(self.pdev.pop(i))
                else:
                    self.retired.append(self.bufs.pop(i))  # (one row a base entry, in its order)
                return
        raise Error("sequence: free names no buffer this device Exec allocated")

    # lane w880 begin: DEVICE WORDS ANOTHER OWNER KEEPS, named as a buffer of this executor (a RESULT's device field that
    # a Session's function node made: autograd/function_lend.mojo). They get a row of the same lookup lists every
    # allocation has, over a view that owns nothing, so every reader (`_find`, `_sub`) finds them by the tests it already
    # makes. Called by function nodes only.
    def adopt(mut self, p: FP, n: Int) raises:
        """Name the n words at p, device memory on this executor's own context whose owner keeps them until `disown`."""
        var view = DeviceBuffer[DType.float32](self.ctx, p.unsafe_origin_cast[MutAnyOrigin](), n, owning=False)
        self.base.append(Int(p))
        self.size.append(n)
        if self.pooled:
            # a slot of the sub-pool held out of every lease; its size is 0, so no request of a later owner matches it
            var pool = self._own_pool()
            pool[].dev.append(view^)
            pool[].dev_n.append(0)
            pool[].dev_free.append(False)
            self.pdev.append(len(pool[].dev) - 1)
            return
        self.bufs.append(view^)

    def disown(mut self, p: FP) raises:
        """Forget the words `adopt` named at p, before their owner frees them. The caller has drained the queue
        (`sync`). A pooled slot becomes a trimmed one (`_pool_trim`), refilled by the next new buffer."""
        var addr = Int(p)
        for i in range(len(self.base)):  # small-loop(base: buffers this Exec holds): address lookup, no data
            if self.base[i] != addr:
                continue
            _ = self.base.pop(i)
            _ = self.size.pop(i)
            if self.pooled:
                var slot = self.pdev.pop(i)
                var pool = self._own_pool()
                pool[].dev[slot] = self.ctx.enqueue_create_buffer[DType.float32](1)
                pool[].dev_free[slot] = True
                return
            _ = self.bufs.pop(i)
            return
    # lane w880 end

    # lane w1252: WORDS NAMED FOR ONE CALL (a program replayed on slots a solver lends: autograd/program_slots.mojo).
    def lend_back(mut self, p: FP) raises:
        """`disown` for words `adopt` named for one call, after the caller's wait. Where their slot of the sub-pool is
        its last one (nothing was made after them: every replay of a program but its first, whose storage the tape
        keeps), the slot goes with them and nothing is allocated; else `disown`, whose placeholder the next new buffer
        takes. No other row holds the index of the last slot (it is the named view's own), so none moves. Called by
        program_slots.mojo alone, once a lent buffer a call."""
        var addr = Int(p)
        for i in range(len(self.base)):  # small-loop(base: buffers this Exec holds): address lookup, no data
            if self.base[i] != addr:
                continue
            if self.pooled:
                var slot = self.pdev[i]
                var pool = self._own_pool()
                if slot == len(pool[].dev) - 1 and pool[].dev_n[slot] == 0:
                    _ = self.base.pop(i)
                    _ = self.size.pop(i)
                    _ = self.pdev.pop(i)
                    _ = pool[].dev.pop()
                    _ = pool[].dev_n.pop()
                    _ = pool[].dev_free.pop()
                    return
            self.disown(p)
            return

    def _alloc(mut self, n: Int, zero: Bool) raises -> FP:
        var count = n if n > 0 else 1
        if self.pooled:
            var i = _pool_dev(self.ctx, self._own_pool(), count)
            var pool = self._own_pool()
            if zero:
                pool[].dev[i].enqueue_fill(Float32(0.0))
            var pp = FP(unsafe_from_address=Int(pool[].dev[i].unsafe_ptr()))
            self.base.append(Int(pp))
            self.size.append(count)
            self.pdev.append(i)
            self.execution_profile.allocation(Int(pp), count * 4)
            if zero:
                self.execution_profile.fill(count * 4)
            return pp
        var buf = self._idle_dev_take(count)
        if zero:
            buf.enqueue_fill(Float32(0.0))
        var p = FP(unsafe_from_address=Int(buf.unsafe_ptr()))
        self.base.append(Int(p))
        self.size.append(count)
        self.bufs.append(buf^)
        self.execution_profile.allocation(Int(p), count * 4)
        if zero:
            self.execution_profile.fill(count * 4)
        return p

    # ------------------------------------------------------------ owned reuse
    def _idle_dev_take(mut self, count: Int) raises -> DeviceBuffer[DType.float32]:
        """A kept device buffer of exactly `count` floats (the queue that
        last used it has drained: it entered the list at a sync), else a
        new one."""
        for i in range(len(self.idle_dev_n)):  # small-loop(idle_dev: kept device buffers): exact-count search, no data
            if self.idle_dev_n[i] == count:
                self.idle_bytes -= count * 4
                _ = self.idle_dev_n.pop(i)
                return self.idle_dev.pop(i)
        self._own_pool()[].made += 1  # (an owned executor's private sub-pool: the count alone)
        return self.ctx.enqueue_create_buffer[DType.float32](count)

    def _workspace(mut self, count: Int) raises -> DeviceBuffer[DType.float32]:
        """A launch's own workspace of `count` floats, handed back by `_workspace_done` once its launches are queued."""
        var buf = self._idle_dev_take(count)
        self.execution_profile.allocation(Int(buf.unsafe_ptr()), count * 4)
        return buf^

    def _workspace_done(mut self, var buf: DeviceBuffer[DType.float32]) raises:
        """The workspace's storage goes at the next sync, after the launches that use it (kept then for the next one)."""
        self.execution_profile.release(Int(buf.unsafe_ptr()))
        self.retired.append(buf^)

    def _idle_host_take(mut self, n: Int) raises -> HostBuffer[DType.float32]:
        """A kept pinned stage of at least `n` floats (the smallest that
        fits; its last copy drained at the sync that kept it), else a new
        one of `n` floats."""
        var best = -1
        for i in range(len(self.idle_host_n)):  # small-loop(idle_host: kept pinned stages): smallest-fit search, no data
            if self.idle_host_n[i] >= n and (best < 0 or self.idle_host_n[i] < self.idle_host_n[best]):
                best = i
        if best >= 0:
            self.idle_bytes -= self.idle_host_n[best] * 4
            _ = self.idle_host_n.pop(best)
            return self.idle_host.pop(best)
        return self.ctx.enqueue_create_host_buffer[DType.float32](n)

    def _idle_trim(mut self, need: Int) raises:
        """Drop kept storage, oldest first, until `need` more bytes fit
        under SEQ_EXEC_IDLE_BYTES (a buffer larger than the bound alone is
        not kept)."""
        while self.idle_bytes + need > SEQ_EXEC_IDLE_BYTES and (len(self.idle_dev) > 0 or len(self.idle_host) > 0):
            if len(self.idle_host) > 0:
                self.idle_bytes -= self.idle_host_n[0] * 4
                _ = self.idle_host_n.pop(0)
                _ = self.idle_host.pop(0)
            else:
                self.idle_bytes -= self.idle_dev_n[0] * 4
                _ = self.idle_dev_n.pop(0)
                _ = self.idle_dev.pop(0)

    def _idle_dev_keep(mut self, var buf: DeviceBuffer[DType.float32]) raises:
        """Keep a drained device buffer for `_idle_dev_take`."""
        var count = len(buf)
        self._idle_trim(count * 4)
        if self.idle_bytes + count * 4 > SEQ_EXEC_IDLE_BYTES:
            _ = buf^
            return
        self.idle_bytes += count * 4
        self.idle_dev_n.append(count)
        self.idle_dev.append(buf^)

    def _idle_host_keep(mut self, var host: HostBuffer[DType.float32]) raises:
        """Keep a drained pinned stage for `_idle_host_take`."""
        var n = len(host)
        self._idle_trim(n * 4)
        if self.idle_bytes + n * 4 > SEQ_EXEC_IDLE_BYTES:
            _ = host^
            return
        self.idle_bytes += n * 4
        self.idle_host_n.append(n)
        self.idle_host.append(host^)

    def _sub(self, slot: Int, off: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
        """The view [off, off + n) of this executor's slot (pooled or owned)."""
        if self.pooled:
            var pool = self._own_pool()
            return pool[].dev[self.pdev[slot]].create_sub_buffer[DType.float32](off, n)
        # an owned executor's `bufs` has one row a `base` entry, in its order (a launch's workspace is never in it:
        # `_workspace_done`)
        return self.bufs[slot].create_sub_buffer[DType.float32](off, n)

    def __deinit__(deinit self):
        # The context outlives this Exec: drain its queue before the buffers
        # go, so no queued kernel reads a freed buffer.
        # TOMBSTONE: MOJOLEARN_SEQ_FAST_VAR_NODRAIN (DROPPED-slower, var taxi-hourly +10.6%) deleted 2026-10-09 on
        # lane/owed-deletions-D2: the drained flag; code recoverable at b639a2bd2.
        # Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_VAR_NODRAIN.patch
        try:
            self._synchronize()
        except:
            pass
        # The queue is drained: the whole sub-pool goes back (every entry
        # free again), so no per-lease release is needed here.
        try:
            if self.pooled and len(self.own) > 0:
                _pool_give(self.own.pop())
        except:
            pass

    def _own_pool(self) -> MutPointer[_SeqPool, MutUntrackedOrigin]:
        """This executor's own sub-pool; the list's heap cell stays put when
        the executor moves."""
        return MutPointer[_SeqPool, MutUntrackedOrigin](unsafe_from_address=Int(self.own.unsafe_ptr()))

    @always_inline
    def _find_at(self, p: FP, n: Int) -> Tuple[Int, Int]:
        """_find without the refusal: (-1, 0) when no buffer this executor allocated holds [p, p + n)
        (lane care-review-neural: autograd/block_step_ops.mojo _view tests a training session's storage with it,
        where a raised and caught refusal built an error string a view, several views a block layer a step)."""
        var addr = Int(p)
        for i in range(len(self.base)):  # small-loop(base: buffers this Exec allocated): address-to-buffer lookup, no data
            var off = (addr - self.base[i]) // 4
            if addr >= self.base[i] and off + n <= self.size[i]:
                return (i, off)
        return (-1, 0)

    def _find(self, p: FP, n: Int) raises -> Tuple[Int, Int]:
        var found = self._find_at(p, n)
        if found[0] < 0:
            raise Error("sequence: a copy names no buffer this device Exec allocated")
        return found

    def upload(mut self, dst: FP, src: FP, n: Int) raises:
        var started = self.execution_profile.clock()
        self._profiled_upload(dst, src, n)
        self.execution_profile.copy_timed(0, started)

    def _profiled_upload(mut self, dst: FP, src: FP, n: Int) raises:
        """The caller's floats are copied (memcpy, bit for bit) into a staging
        buffer at once, so `src` may change as soon as this returns; the
        device copy is queued behind the work already queued, and the staging
        buffer lives until the next sync. No wait here (Apple speed,
        2026-09-28: every upload was a synchronize, about 4 ms on Metal, and
        an element-at-a-time host loop)."""
        if n <= 0:
            return
        var found = self._find(dst, n)
        var view = self._sub(found[0], found[1], n)
        if self.pooled:
            var hi = _pool_host(self.ctx, self._own_pool(), n)
            self._profile_stage(hi, True)
            var pool = self._own_pool()
            var hp = pool[].host[hi].unsafe_ptr()
            comptime if SEQ_PIPE_UP:
                if n >= 2 * SEQ_PIPE_CH:
                    # chunk i's DMA is queued as soon as it is staged, and
                    # runs while chunk i + 1 is copied
                    _ = view^
                    var hpf = FP(unsafe_from_address=Int(hp))
                    var done = 0
                    while done < n:
                        var cnt = min(SEQ_PIPE_CH, n - done)
                        _pcopy(hpf.unsafe_offset(done), src.unsafe_offset(done), cnt)
                        self.execution_profile.copied(3, cnt * 4)
                        var cv = self._sub(found[0], found[1] + done, cnt)
                        self.ctx.enqueue_copy(dst_buf=cv, src_ptr=hpf.unsafe_offset(done))
                        self.execution_profile.copied(0, cnt * 4)
                        _ = cv^
                        done += cnt
                    self.pstaged.append(hi)
                    return
            _pcopy(hp, src, n)
            self.execution_profile.copied(3, n * 4)
            self.ctx.enqueue_copy(dst_buf=view, src_ptr=hp)
            self.execution_profile.copied(0, n * 4)
            self.pstaged.append(hi)
            _ = view^
            return
        var host = self._idle_host_take(n)
        self.execution_profile.staging(n * 4)
        _pcopy(host.unsafe_ptr(), src, n)
        self.execution_profile.copied(3, n * 4)
        self.ctx.enqueue_copy(dst_buf=view, src_ptr=host.unsafe_ptr())
        self.execution_profile.copied(0, n * 4)
        _ = view^
        self.staged.append(host^)

    def bind(mut self, src: FP, n: Int) raises -> FP:
        # every word is uploaded over at once: no zero fill first (apple2)
        var p = self._alloc(n, n <= 0)
        self.upload(p, src, n)
        return p

    def leave(mut self, word: Int, src: FP, n: Int, form: Int) raises:
        var words = 2 * n if form == LEAVE_ROUNDED else n
        var found = self._find(src, words)
        var view = self._sub(found[0], found[1], words)
        var started = self.execution_profile.clock()
        fold_x_leave(self.ctx, view, word, n, form)  # (waits)
        self.execution_profile.waited(started)
        _ = view^

    def take(mut self, dst: FP, src: FP, n: Int) raises:
        if Int(src) >= 0:
            self.upload(dst, src, n)
            return
        if n <= 0:
            return
        var found = self._find(dst, n)
        var view = self._sub(found[0], found[1], n)
        var held = fold_x_view(Int(src), n)
        if Int(held.context().id()) == Int(self.ctx.id()):
            fold_x_fill(self.ctx, view, Int(src), n)
        else:
            # (lane w1183) an executor of another device than the store's, a fit's on named devices: the one rule of a
            # copy between two (staged on AMD). It waits on the store's queue, and here for the words
            var home = held.context()
            self.ctx.synchronize()
            transfer_bytes[DType.float32](home, self.ctx, held, view, n, True)
            self.ctx.synchronize()
        _ = held^
        _ = view^

    def download(mut self, dst: FP, src: FP, n: Int) raises:
        var started = self.execution_profile.clock()
        self._profiled_download(dst, src, n)
        self.execution_profile.copy_timed(1, started)

    def _profiled_download(mut self, dst: FP, src: FP, n: Int) raises:
        if n <= 0:
            return
        comptime if SEQ_PIPE_DOWN:
            if self.pooled and n >= 2 * SEQ_PIPE_CH:
                self._profiled_download_async(dst, src, n)
                self.sync()
                return
        var found = self._find(src, n)
        var view = self._sub(found[0], found[1], n)
        if self.pooled:
            var hi = _pool_host(self.ctx, self._own_pool(), n)
            self._profile_stage(hi, True)
            var pool = self._own_pool()
            var hp = pool[].host[hi].unsafe_ptr()
            self.ctx.enqueue_copy(dst_ptr=hp, src_buf=view)
            self.execution_profile.copied(1, n * 4)
            self.sync()
            _pcopy(dst, hp, n)
            self.execution_profile.copied(3, n * 4)
            self._profile_stage(hi, False)
            _pool_release_host(self._own_pool(), hi)
            _ = view^
            return
        var host = self._idle_host_take(n)
        self.execution_profile.staging(n * 4)
        self.ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=view)
        self.execution_profile.copied(1, n * 4)
        self.sync()
        _pcopy(dst, host.unsafe_ptr(), n)
        self.execution_profile.copied(3, n * 4)
        _ = view^
        self.execution_profile.staging(-n * 4)
        self._idle_host_keep(host^)

    def download_async(mut self, dst: FP, src: FP, n: Int) raises:
        var started = self.execution_profile.clock()
        self._profiled_download_async(dst, src, n)
        self.execution_profile.copy_timed(1, started)

    def _profiled_download_async(mut self, dst: FP, src: FP, n: Int) raises:
        """The copy is queued now; `dst` is written at the next sync, so
        several downloads share one wait (apple2)."""
        if n <= 0:
            return
        var found = self._find(src, n)
        comptime if SEQ_PIPE_DOWN:
            if self.pooled and n >= 2 * SEQ_PIPE_CH:
                # nothing queued now: the next sync runs the pipeline
                self.pipe_dst.append(Int(dst))
                self.pipe_src.append(Int(src))
                self.pipe_n.append(n)
                return
        if self.pooled:
            var hi = _pool_host(self.ctx, self._own_pool(), n)
            self._profile_stage(hi, True)
            var pool = self._own_pool()
            var hp = pool[].host[hi].unsafe_ptr()
            var pview = self._sub(found[0], found[1], n)
            self.ctx.enqueue_copy(dst_ptr=hp, src_buf=pview)
            self.execution_profile.copied(1, n * 4)
            _ = pview^
            self.ppend_host.append(hi)
            self.pend_dst.append(Int(dst))
            self.pend_n.append(n)
            return
        var host = self._idle_host_take(n)
        self.execution_profile.staging(n * 4)
        var view = self._sub(found[0], found[1], n)
        self.ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=view)
        self.execution_profile.copied(1, n * 4)
        _ = view^
        self.pend_host.append(host^)
        self.pend_dst.append(Int(dst))
        self.pend_n.append(n)

    def launch[OP: Int](mut self, a: Args, n: Int) raises:
        var started = self.execution_profile.clock()
        self._profiled_launch[OP](a, n)
        self.execution_profile.launched(OP, n, started)

    def _profiled_launch[OP: Int](mut self, a: Args, n: Int) raises:
        # lane ag-pass2-kernels: the launch profile (MOJOLEARN_AG_PROFILE).
        # Off, one Int test. Level 2 drains the queue before and after the
        # launch so the host clock brackets this launch alone: a relative
        # profile, the syncs change the timing.
        if self.profile == 0:
            self._launch[OP](a, n)
            return
        if n <= 0:
            return
        var t0 = 0
        if self.profile >= 2:
            self.sync()
            t0 = Int(perf_counter_ns())
        self._launch[OP](a, n)
        var ns = 0
        if self.profile >= 2:
            self.sync()
            ns = Int(perf_counter_ns()) - t0
            # lane ag-pass5-gemm: the drain line, one synchronize on the
            # now-empty queue (outside this launch's bracket)
            var t1 = Int(perf_counter_ns())
            self._synchronize()
            launch_profile_record_drain(Int(perf_counter_ns()) - t1)
        launch_profile_record(OP, n, ns, self.profile)
        # lane ag-pass5-gemm: one row per (code, route, M, N, K) for the GEMMs
        comptime if OP == OP_GEMM or OP == OP_AGK_GEMM_EPI or OP == OP_GEMM_EPI or OP == OP_GEMM_SPLITK:
            comptime if SEQ_GEMM_PACKED and OP != OP_GEMM_SPLITK:
                # lane fx-gemm-seq-packed (the default route): _launch asks the packed rule where the
                # split and coop rules passed, i.e. where the row would read the tile family
                var prof_route = seq_gemm_profile_route[OP](a, SEQ_COOP, SEQ_FAST_VAR_COOP)
                if prof_route == GR_TILE and seq_gemm_packed_on[OP](a) != SP_NONE:
                    prof_route = GR_PROF_PACKED
                launch_profile_record_shape(OP, prof_route, a.i0, a.i1, a.i2, ns)
            else:
                launch_profile_record_shape(
                    OP, seq_gemm_profile_route[OP](a, SEQ_COOP, SEQ_FAST_VAR_COOP), a.i0, a.i1, a.i2, ns,
                )

    def _launch[OP: Int](mut self, a: Args, n: Int) raises:
        if n <= 0:
            return
        # The autograd family (OP_AG_FIRST..OP_AG_LAST, autograd/ops.mojo) runs
        # here like every other code: qualified 2026-10-18 with the 97-case
        # gradient suite giving the same digests on Metal, NVIDIA L40S and AMD
        # MI325X (plan NATIVE_AUTOGRAD (git history), "GPU status").
        # lane ag-pass6-host (idea G): twelve comparisons, no List literal per
        # launch; the List walk runs only on the refusal, to name the value.
        if _args_i32_out(a):
            comptime I32_MAX = 2147483647
            for v in [a.i0, a.i1, a.i2, a.i3, a.i4, a.i5, a.i6, a.i7, a.i8, a.i9, a.i10, a.i11]:
                if v > I32_MAX or v < -I32_MAX - 1:
                    raise Error("sequence DeviceExec: an integer argument does not fit Int32 (" + String(v) + ")")
        # TOMBSTONE (lane/postmerge-act-5, 2026-10-09: -D MOJOLEARN_IDN_AF_VEC_FUSED (Adafactor fused vector step)): the OP_AF_VFUSE / OP_AF_VFIN
        # launches were NOISE: NV 13.671 -> 13.738 ms (1.00x, nv2 v1010/v1012), AMD 8.620 -> 8.186 ms (0.95x, a1141/a1143), avg 0.98x, digest aa99a3dc unchanged; recoverable at main 0a7b206f1.
        # TOMBSTONE: MOJOLEARN_IDN_AF_COL_CHUNK_FOLD (unmeasured opt-in arm: NI54 64-row leaf column fold for Adafactor) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at ab421749bb.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_AF_COL_CHUNK_FOLD.patch; record in docs/TOMBSTONES.md.
        # lane apple-fast-gap-lstm (sequence/recurrent_scan.mojo): the whole
        # recurrence of a layer, one block per batch row (n = B rows); the
        # integers packed as seq_kernel's (lane ag-pass5-recurrent)
        comptime if OP == OP_CELL_FWD_SCAN:
            self.ctx.enqueue_function[cell_fwd_scan_kernel](
                a.p0, a.p1, a.p2, a.p3, a.p4, a.p5, a.p6, a.p7, a.p8, a.p9, a.p10, a.p11,
                _pack_ii(a.i0, a.i1), _pack_ii(a.i2, a.i3), _pack_ii(a.i4, a.i5), _pack_ii(a.i6, a.i7), Int64(n),
                grid_dim=(n, 1, 1), block_dim=(scan_fwd_block(a.i0, a.i2), 1, 1),
            )
            self.execution_profile.kernel()
            return
        comptime if OP == OP_CELL_BWD_SCAN:
            self.ctx.enqueue_function[cell_bwd_scan_kernel](
                a.p0, a.p1, a.p2, a.p3, a.p4, a.p5, a.p6, a.p7, a.p8, a.p9, a.p10, a.p11,
                _pack_ii(a.i0, a.i1), _pack_ii(a.i2, a.i3), _pack_ii(a.i4, a.i5), _pack_ii(a.i6, a.i7), Int64(n),
                grid_dim=(n, 1, 1), block_dim=(scan_bwd_block(a.i2), 1, 1),
            )
            self.execution_profile.kernel()
            return
        # lane ag-pass6-fold (autograd/fold_kernels.mojo): the staged fold
        # leaves, four elements a thread, the transpose tile; the scalar
        # bodies' words. False: the route rule keeps seq_kernel below.
        comptime if ag_pass6_op[OP]():
            if ag_pass6_launch[OP](self.ctx, a, n):
                # This helper returns True only after exactly one enqueue.
                self.execution_profile.kernel()
                return
        # The MoE products as tiled kernels with the items' chains (lane
        # neural-pass29, `fast`: sequence/moe_products_fast.mojo) or as grouped
        # GEMMs (`identical`: sequence/moe_grouped.mojo) when the entry grouped
        # the pairs by expert (a.i4 = the block count); an ungrouped entry
        # (a.i4 == 0) keeps the one-thread-per-cell items.
        # Apple FAST and every identical build (lane apple-fast-moespeed,
        # sequence/moe_reg.mojo): MOJOLEARN_MOE_REGTILE, the router's logits
        # tiled, the same chains; MOJOLEARN_MOE_DEVGROUP, the pairs grouped by
        # expert on the device (a.i6 = 1 from the entry).
        # lane cgr5-owed: the pairs grouped by expert on the device for any E
        # (sequence/moe_group.mojo), a.i6 = 2 from the entry: p2 the picks,
        # p4 order, p5 poff, p6 boff_h, p7 counts | cursors (2E int32
        # words), p8 boff_o; i3 E, i5 / i7 the F / D tiles.
        # lane w995: OP_MOEB_HIDDEN_ACT is the same product with the activation of code a.i8 (sequence/moe_act.mojo)
        comptime if OP == OP_MOE_HIDDEN or OP == OP_MOEB_HIDDEN_ACT:
            if a.i6 == 2:
                var gp = n // a.i1
                var gt = MOE_GROUP_TPB
                self.ctx.enqueue_function[moe_group_zero_all_kernel](
                    a.p7, Int32(2 * a.i3), grid_dim=((2 * a.i3 + gt - 1) // gt, 1, 1), block_dim=(gt, 1, 1),
                )
                self.execution_profile.kernel()
                self.ctx.enqueue_function[moe_group_count_all_kernel](
                    a.p2, a.p7, Int32(gp), grid_dim=((gp + gt - 1) // gt, 1, 1), block_dim=(gt, 1, 1),
                )
                self.execution_profile.kernel()
                self.ctx.enqueue_function[moe_group_offsets_all_kernel](
                    a.p7, a.p5, a.p6, a.p8, Int32(a.i3), Int32(a.i5), Int32(a.i7),
                    grid_dim=((a.i3 + gt) // gt, 1, 1), block_dim=(gt, 1, 1),
                )
                self.execution_profile.kernel()
                self.ctx.enqueue_function[moe_group_scatter_all_kernel](
                    a.p2, a.p7, a.p5, a.p4, Int32(gp), Int32(a.i3),
                    grid_dim=((gp + gt - 1) // gt, 1, 1), block_dim=(gt, 1, 1),
                )
                self.execution_profile.kernel()
        comptime if MOE_REGTILE and OP == OP_MOE_ROUTE:
            if a.i1 <= MOE_RT:
                var bt = MOE_RT // a.i1
                self.ctx.enqueue_function[moe_logits_reg_kernel](
                    a.p0, a.p1, a.p2, Int32(n), Int32(a.i0), Int32(a.i1),
                    grid_dim=((n + bt - 1) // bt, 1, 1), block_dim=(MOE_RT, 1, 1),
                )
                self.execution_profile.kernel()
                self.ctx.enqueue_function[moe_route_tail_kernel](
                    a.p2, a.p3, a.p4, a.p5, Int32(n), Int32(a.i1), Int32(a.i2), Int32(a.i3),
                    grid_dim=((n + TPB - 1) // TPB, 1, 1), block_dim=(TPB, 1, 1),
                )
                self.execution_profile.kernel()
                return
        comptime if MOE_REGTILE and (OP == OP_MOE_HIDDEN or OP == OP_MOEB_HIDDEN_ACT):
            if a.i4 > 0:
                if n % a.i1 != 0:
                    raise Error("moe_reg hidden: the cell count is not pairs x F")
                var npairs = n // a.i1
                comptime if MOE_DEVGROUP:
                    if a.i6 == 1:
                        # a.p7 the int32 counts | cursors (2E words)
                        self.ctx.enqueue_function[moe_group_zero_kernel](
                            a.p7, Int32(a.i3), grid_dim=(1, 1, 1), block_dim=(MOE_RT, 1, 1),
                        )
                        self.execution_profile.kernel()
                        self.ctx.enqueue_function[moe_group_count_kernel](
                            a.p2, a.p7, Int32(npairs),
                            grid_dim=((npairs + TPB - 1) // TPB, 1, 1), block_dim=(TPB, 1, 1),
                        )
                        self.execution_profile.kernel()
                        self.ctx.enqueue_function[moe_group_offsets_kernel](
                            a.p7, a.p5, Int32(a.i3), grid_dim=(1, 1, 1), block_dim=(MOE_RT, 1, 1),
                        )
                        self.execution_profile.kernel()
                        self.ctx.enqueue_function[moe_group_scatter_kernel](
                            a.p2, a.p7, a.p5, a.p4, Int32(npairs), Int32(a.i3),
                            grid_dim=((npairs + TPB - 1) // TPB, 1, 1), block_dim=(TPB, 1, 1),
                        )
                        self.execution_profile.kernel()
                comptime if MOE_GROUPED_GEMM and not MOE_ONE_LAUNCH:
                    # lane gap-gemm-layers: each expert's gate|up product on
                    # identical_gemm_into (sequence/moe_grouped.mojo); h in
                    # slot order, read by the out op's grouped path below.
                    # Lane w1051: EVERY grouped entry of an identical build, the
                    # any-E grouping (a.i6 = 2, sequence/moe_reg.mojo
                    # MOE_BLOCK_EXPERTS) too: it took the register tile's
                    # single chain, which is not the host's cell once D or F
                    # passes one leaf. The leaves and their tree are the form
                    # that splits across threads, so the products moved to the
                    # host's order and not the host to the chain.
                    self.execution_profile.opaque()
                    self.moe_poff = moe_grouped_offsets(self.ctx, a.p5, a.i3)
                    var xg = self._alloc(npairs * a.i0, False)
                    var gu = self._alloc(npairs * 2 * a.i1, False)
                    var wsb = self._workspace(moe_grouped_workspace(self.moe_poff, a.i3, a.i0, a.i1))
                    self.execution_profile.opaque()
                    moe_grouped_hidden[OP == OP_MOEB_HIDDEN_ACT](
                        self.ctx, a.p0, a.p1, a.p4, xg, gu, a.p3, wsb, self.moe_poff,
                        a.i0, a.i1, a.i2, a.i3, npairs, a.i8,
                    )
                    self._workspace_done(wsb^)
                    self.free(xg)
                    self.free(gu)
                    return
        # MOJOLEARN_IDN_MOE_ONE_LAUNCH (lane w1059; default off, A/B owed): every expert's product in one launch, after
        # the grouping above, h in slot order as the grouped GEMMs leave it (sequence/moe_one_launch.mojo)
        comptime if MOE_ONE_LAUNCH and (OP == OP_MOE_HIDDEN or OP == OP_MOEB_HIDDEN_ACT):
            from sequence.moe_one_launch import moe_one_launch_hidden
            if a.i4 > 0:
                self.execution_profile.opaque()
                moe_one_launch_hidden[OP == OP_MOEB_HIDDEN_ACT](
                    self.ctx, a.p0, a.p1, a.p4, a.p5, a.p3, a.i0, a.i1, a.i2, a.i3, n // a.i1, a.i8,
                )
                return
        # A `fast` build's products (audit w1051a: sequence/moe_products_fast.mojo, fast-only), after the grouping above
        comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL and (OP == OP_MOE_HIDDEN or OP == OP_MOEB_HIDDEN_ACT):
            from sequence.moe_products_fast import moe_fast_hidden
            if a.i4 > 0:
                moe_fast_hidden[OP == OP_MOEB_HIDDEN_ACT](self.ctx, a, n)
                self.execution_profile.kernel()
                return
        # TOMBSTONE: IDN_MOE_REGTILE_ABOVE_ONE_BLOCK (an identical build's register tile above 127 experts: its chain was not
        # the host's cell; no measured winner) deleted 2026-12-28 by a4b2da7204 (lane w1051); code recoverable at a4b2da7204^.
        # Restore: git apply experiments/removed/IDN_MOE_REGTILE_ABOVE_ONE_BLOCK.patch; record in docs/TOMBSTONES.md.
        comptime if MOE_ONE_LAUNCH and OP == OP_MOE_OUT:
            from sequence.moe_one_launch import moe_one_launch_out
            if a.i4 > 0:
                var pairs = (n // a.i0) * a.i2
                var slots = self._alloc(pairs, False)
                self.execution_profile.opaque()
                moe_one_launch_out(
                    self.ctx, a.p0, a.p1, a.p3, a.p6, a.p7, slots, a.p5, a.p4, a.i0, a.i1, a.i2, a.i3, pairs, n // a.i0,
                )
                self.free(slots)  # (its storage goes at the next wait, after the launches that read it)
                return
        comptime if MOE_GROUPED_GEMM and not MOE_ONE_LAUNCH and OP == OP_MOE_OUT:
            if a.i4 > 0:
                var npairs = (n // a.i0) * a.i2
                # lane gap-gemm-layers: each expert's down product on
                # identical_gemm_into, the combine through slot_of (every
                # grouped entry of an identical build, as the hidden op's)
                if len(self.moe_poff) != a.i3 + 1:
                    raise Error("moe grouped out: the hidden op's pair offsets are missing")
                var slot_of = self._alloc(npairs, False)
                var wsb = self._workspace(moe_grouped_workspace(self.moe_poff, a.i3, a.i0, a.i1))
                self.execution_profile.opaque()
                moe_grouped_out(
                    self.ctx, a.p0, a.p1, a.p3, a.p6, slot_of, a.p5, a.p4, wsb, self.moe_poff,
                    a.i0, a.i1, a.i2, a.i3, npairs, n // a.i0,
                )
                self._workspace_done(wsb^)
                self.free(slot_of)  # (as the one-launch route's table above)
                return
        comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL and OP == OP_MOE_OUT:
            from sequence.moe_products_fast import moe_fast_out
            if a.i4 > 0:
                moe_fast_out(self.ctx, a, n)
                self.execution_profile.kernel()
                self.execution_profile.kernel()
                return
        # lane ag-pass6-gemm (BIT VERSION, sequence/gemm_split.mojo): the
        # products the shape rule selects take the split-K order on every GPU
        # column (Apple too), ahead of the coop and tile routes; HostExec takes
        # the same rule, so the same words.
        # TOMBSTONE: MOJOLEARN_IDN_GEMM_SPLITK_OFF (unmeasured old path, EXP:2180 PENDING: the GEMM without the split-K order; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at f15596c0c6.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_GEMM_SPLITK_OFF.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
        comptime if GEMM_SPLITK and (OP == OP_GEMM or OP == OP_GEMM_EPI or OP == OP_AGK_GEMM_EPI):
            if gemm_split_on[OP](a):
                self._gemm_split[OP](a)
                return
        comptime if OP == OP_GK_SPLIT:
            self._gemm_split_kernel(a)
            return
        # VAR's one-thread ops on one threadgroup (sequence/vecar_block.mojo):
        # the same chain per cell, so the same words; every column and mode
        # (the FAST + Apple TSA2_VAR fit path included) takes them where the
        # shape fits VAR_SMEM
        comptime if OP == OP_CHOLSOLVE:
            if a.i0 * a.i0 + a.i0 * a.i1 <= VAR_SMEM:
                self.ctx.enqueue_function[var_chol_block_kernel](
                    a.p0, a.p1, a.p2, Int32(a.i0), Int32(a.i1),
                    grid_dim=(1, 1, 1), block_dim=(VAR_TPB, 1, 1),
                )
                self.execution_profile.kernel()
                return
        comptime if OP == OP_VAR_FORECAST:
            if (a.i1 + a.i3) * a.i0 <= VAR_SMEM:
                self.ctx.enqueue_function[var_forecast_block_kernel](
                    a.p0, a.p1, a.p2, a.p3, Int32(a.i0), Int32(a.i1), Int32(a.i2), Int32(a.i3), Int32(a.i4),
                    grid_dim=(1, 1, 1), block_dim=(VAR_TPB, 1, 1),
                )
                self.execution_profile.kernel()
                return
        # lane ag-pass6-rows (pass-6 idea I, MOJOLEARN_IDN_AUC_BLOCK_SORT): the
        # AUC sort's in-block stages, one threadgroup of i2 / 2 threads per
        # i2 elements (autograd/row_sort.mojo; op_row_bitonic_block is the
        # host twin, the same exchanges). Never one thread a block.
        comptime if OP == OP_ROW_BITONIC_BLOCK:
            self.ctx.enqueue_function[row_bitonic_block_kernel](
                a.p0, a.p1, Int32(a.i0), Int32(a.i1), Int32(a.i2),
                grid_dim=(n, 1, 1), block_dim=(a.i2 // 2, 1, 1),
            )
            self.execution_profile.kernel()
            return
        # THETA_SPEC: FAST + Apple, and the IDENTICAL twin by default
        # (sequence/theta_spec.mojo); ETS_SPEC: that define's no-season ETS (sequence/ets_spec.mojo).
        # Both admitted on NVIDIA/AMD by SEQ_COOP_NVAMD; same bits as op_theta / op_ets.
        comptime if (SEQ_COOP and (OP == OP_AF_ALPHA or OP == OP_AF_DENOM or OP == OP_SEG_SUMSQ
                                   or OP == OP_LAMB_RATIO or OP == OP_GEMM or OP == OP_AF_BLK_SUMSQ
                                   or (THETA_SPEC and OP == OP_THETA)
                                   or (ETS_SPEC and OP == OP_ETS)
                                   or (SEQ_FAST_VAR_COOP and (OP == OP_COLSCALE or OP == OP_VAR_SIGMA)))) or (
                SEQ_LN_COOP and (OP == OP_LN_FWD or OP == OP_LN_BWD_X)) or (
                SEQ_AF_COOP and (OP == OP_AF_ROW or OP == OP_AF_RMEAN)) or (
                ROW_COOP and (OP == OP_AG_SOFTMAX_FWD or OP == OP_AG_SOFTMAX_VJP or OP == OP_LS_CE_FWD
                              or OP == OP_LS_CE_VJP or OP == OP_P1_SCE_VJP or OP == OP_LS_METRIC_TERM
                              or OP == OP_LS_CE_KEPT_FWD or OP == OP_LS_CE_KEPT_WFWD or OP == OP_LS_CE_KEPT_VJP
                              or OP == OP_LS_CE_KEPT_WVJP or (SOX_LSE_CELL and OP == OP_SOX_LSE))):
            var coop = True
            comptime if OP == OP_LN_FWD or OP == OP_LN_BWD_X or OP == OP_AF_ROW or OP == OP_AF_RMEAN:
                coop = a.i0 >= COOP_W
            elif (OP == OP_AG_SOFTMAX_FWD or OP == OP_AG_SOFTMAX_VJP or OP == OP_LS_CE_FWD or OP == OP_LS_CE_VJP
                  or OP == OP_P1_SCE_VJP or OP == OP_LS_CE_KEPT_FWD or OP == OP_LS_CE_KEPT_WFWD
                  or OP == OP_LS_CE_KEPT_VJP or OP == OP_LS_CE_KEPT_WVJP):
                # lane ag-pass6-rows (MOJOLEARN_IDN_ROW_COOP): a row of at least
                # one cell's width (i1 = cols) on a cell; a narrower row would
                # idle lanes and runs one thread a row (row_ops' fold32 twin,
                # the same adds), so the route never moves a bit
                coop = a.i1 >= COOP_W
            elif OP == OP_SOX_LSE:
                # lane w886a: the launch of a logsumexp function's gradient (i3 = 1, autograd/row_adjoint.mojo), as the
                # softmax launch it replaced: only under MOJOLEARN_AG_FAST_LSE_ROW_CELL
                coop = a.i3 == 1 and a.i0 >= COOP_W
            elif OP == OP_LS_METRIC_TERM:
                # only the argmax rows; every other metric kind is one term a thread
                coop = a.i0 == MT_ARGMAX_EQUAL and a.i1 >= COOP_W
            elif OP == OP_GEMM:
                coop = a.i0 * a.i1 <= 1024 and a.i2 >= 32768
                comptime if SEQ_FAST_VAR_COOP:
                    coop = coop or a.i11 == 1
            elif OP == OP_AF_ALPHA or OP == OP_AF_DENOM:
                coop = a.i0 >= 4096
            elif OP == OP_ETS:
                # MOJOLEARN_IDN_NM_SPEC: the model form decides, never a size: only
                # a model without a season (a.i6 == 0, SEAS_N) has a side-effect-free
                # objective the four candidate lanes can share; seasonal models keep op_ets
                coop = a.i6 == 0
            if coop:
                self.ctx.enqueue_function[coop_kernel[OP]](
                    a.p0, a.p1, a.p2, a.p3, a.p4, a.p5, a.p6, a.p7, a.p8, a.p9, a.p10, a.p11,
                    _pack_ii(a.i0, a.i1), _pack_ii(a.i2, a.i3), _pack_ii(a.i4, a.i5),
                    _pack_ii(a.i6, a.i7), _pack_ii(a.i8, a.i9), _pack_ii(a.i10, a.i11),
                    _pack_ff(a.f0, a.f1), _pack_ff(a.f2, a.f3), _pack_ff(a.f4, a.f5), _pack_ff(a.f6, a.f7),
                    Int64(n),
                    grid_dim=((n * COOP_W + TPB - 1) // TPB, 1, 1),
                    block_dim=(TPB, 1, 1),
                )
                self.execution_profile.kernel()
                return
        # TOMBSTONE: MOJOLEARN_GEMM_FAST_BF16_UNITS (A/B abf2, NVIDIA L40S: median 0.96 but mlp-clf/taxi infer 8.49 ->
        # 15.82 ms, 1.86; dominated by the TF32 route on every cell) deleted 2026-11-20 by lane/fx-verdicts6; code
        # recoverable at 06d1e8ff34.
        # Restore: git apply experiments/removed/MOJOLEARN_GEMM_FAST_BF16_UNITS.patch
        # The matrix-units route (DEFAULT in a `fast` build on NVIDIA and AMD since 2026-11-20: A/B abf2, mlp fits
        # 0.96-0.97, infers 0.85-0.95, quality equal; the `_OFF` define of the old exact route is deleted
        # 2026-11-25, TOMBSTONE in checks/mode_policy.mojo; never compiled in an identical build): a large plain dense product with row-major operands runs
        # the matrix-unit product, FP32 accumulation (sequence/gemm_matrix_units_route.mojo: the rule, what is not
        # routed, the error bound). An epilogue opcode then runs its follower in FP32 as OP_GEMM_EPI_TAIL on the
        # stored words, the launch pair of the packed route below. After the split-K and coop tests above, which
        # keep their products; ahead of the packed rule, whose body is the FP32 chain. Per call on the route:
        # seven integer tests, one launch, and one more for an epilogue; no lookup, allocation or wait.
        comptime if SEQ_GEMM_MATRIX_UNITS and (
                OP == OP_GEMM or OP == OP_AGK_GEMM_EPI or OP == OP_GEMM_EPI):
            from sequence.gemm_matrix_units_route_fast import seq_gemm_matrix_units_on, seq_gemm_matrix_units_launch
            from sequence.gemm_matrix_units_route_fast import seq_gemm_matrix_units_ta_on, seq_gemm_matrix_units_ta_launch
            var units_form = seq_gemm_matrix_units_on[OP](a)
            if units_form != SMU_NONE:
                seq_gemm_matrix_units_launch(self.ctx, a, units_form)
                self.execution_profile.kernel()
                comptime if OP != OP_GEMM:
                    if seq_gemm_epi_kind(a.i9, a.i10) != GK_PLAIN:
                        self._launch[OP_GEMM_EPI_TAIL](a, a.i0 * a.i1)
                return
            # lane fx-fast-nvidia-routes (2026-11-19): the same route for a transposed A (the tape's weight
            # gradient X^T dY), so a training step's three products are all on the matrix unit. The m k
            # scratch is the executor's own allocation (exact-count reuse from its idle list or pool after
            # the first step) and is freed here: `free` retires it until the next sync, after the two
            # launches that use it. Per call on the route: the integer tests, one take, one free, two
            # launches; no wait. Not compiled where the route is False.
            var units_ta_form = seq_gemm_matrix_units_ta_on[OP](a)
            if units_ta_form != SMU_NONE:
                var units_scratch = self._alloc(a.i0 * a.i2, False)
                seq_gemm_matrix_units_ta_launch(
                    self.ctx, a, units_ta_form, units_scratch.unsafe_origin_cast[MutAnyOrigin]()
                )
                self.execution_profile.kernel()
                self.execution_profile.kernel()
                self.free(units_scratch)
                comptime if OP != OP_GEMM:
                    if seq_gemm_epi_kind(a.i9, a.i10) != GK_PLAIN:
                        self._launch[OP_GEMM_EPI_TAIL](a, a.i0 * a.i1)
                return
        # lane fx-gemm-seq-packed (DEFAULT since 2026-11-19, promoted on the A/B beside SEQ_GEMM_PACKED in
        # sequence/gemm_packed_route.mojo: mlp fit 0.59-0.66, infer 0.43-0.68, digests equal): a large
        # plain dense product (the size rule and the order argument are sequence/gemm_packed_route.mojo's
        # docstring) runs the neural packed body with ONE leaf of K terms: per cell the same chain,
        # acc = ftz(fma(ld a, ld b, acc)), k ascending from +0.0, so the tile's word. An epilogue opcode
        # then runs its follower as OP_GEMM_EPI_TAIL on the stored words, the launch pair HostExec runs
        # (the same operands and operations as the tile's in-register epilogue). After the split-K and
        # coop tests above, which are their own orders; accumulate, a non-dense C and the column sums
        # keep the routes below. Per call: five integer tests, one launch, and one more
        # launch for an epilogue; no lookup, allocation or wait.
        comptime if SEQ_GEMM_PACKED and (
                OP == OP_GEMM or OP == OP_AGK_GEMM_EPI or OP == OP_GEMM_EPI):
            var packed_geom = seq_gemm_packed_on[OP](a)
            if packed_geom != SP_NONE:
                # TOMBSTONE: MOJOLEARN_GEMM_FAST_EPI (MIXED, not promoted: A/B round 3 NVIDIA L40S, wheel 28a780604c, job nvc-ab-20261120T063324Z-c630ad, one run per arm, digests equal on 8 cells: mlp fits 0.984-0.987, infer taxi 0.971 / 0.975, infer istella 1.218 / 1.048) the fused-store branch ahead of the product and follower launch pair deleted 2026-11-22 by lane/verdicts-apply; code recoverable at 5dfd4a2e67.
                # Restore: git apply experiments/removed/MOJOLEARN_GEMM_FAST_EPI.patch; record in docs/TOMBSTONES.md.
                seq_gemm_packed_launch(self.ctx, a, packed_geom)
                self.execution_profile.kernel()
                comptime if OP != OP_GEMM:
                    if seq_gemm_epi_kind(a.i9, a.i10) != GK_PLAIN:
                        self._launch[OP_GEMM_EPI_TAIL](a, a.i0 * a.i1)
                return
        # lane ag-pass4-gemm: OP_GEMM, the tape's OP_AGK_GEMM_EPI and the hand
        # MLP's OP_GEMM_EPI take the shape-aware route (sequence/gemm_tiled.mojo
        # seq_gemm_route: one thread a cell for K < 4, the 16 x 16 tile when
        # both edges are >= 8, else the thin tile along the long edge when the
        # launch fuses an epilogue or column sums, one thread a cell if not); every
        # route is op_gemm's chain and op_gemm_epi's follower, the same words.
        comptime if SEQ_GEMM_TILED and (
                OP == OP_GEMM or OP == OP_AGK_GEMM_EPI or OP == OP_GEMM_EPI):
            # fused work: an epilogue (not the plain kind) or the column sums
            var fused = False
            comptime if OP != OP_GEMM:
                fused = seq_gemm_epi_kind(a.i9, a.i10) != GK_PLAIN
                comptime if OP == OP_AGK_GEMM_EPI:
                    fused = fused or a.i11 != 0
            self.gemm_launch_route[OP](a, n, seq_gemm_route(a.i0, a.i1, a.i2, fused))
            return
        # (Sweep 2026-11-15: the GEMM_DISPATCH_V1 pass-3 tiled routes (False on every build) removed.)
        comptime if OP != OP_CELL_FWD_SCAN and OP != OP_CELL_BWD_SCAN:
            # Tried 2026-10-08: MOJOLEARN_C58_FORECAST4 (four series per thread, tasks = ceil(n/4)), NV/AMD 2.1-3.2x
            # SLOWER on every theta/damped-ets cell of run ge123e6f9, quality SAME; deleted, recoverable at main bc10b8b56.
            self.ctx.enqueue_function[seq_kernel[OP]](
                a.p0, a.p1, a.p2, a.p3, a.p4, a.p5, a.p6, a.p7, a.p8, a.p9, a.p10, a.p11,
                _pack_ii(a.i0, a.i1), _pack_ii(a.i2, a.i3), _pack_ii(a.i4, a.i5),
                _pack_ii(a.i6, a.i7), _pack_ii(a.i8, a.i9), _pack_ii(a.i10, a.i11),
                _pack_ff(a.f0, a.f1), _pack_ff(a.f2, a.f3), _pack_ff(a.f4, a.f5), _pack_ff(a.f6, a.f7),
                Int64(n),
                grid_dim=((n + TPB - 1) // TPB, 1, 1),
                block_dim=(TPB, 1, 1),
            )
            self.execution_profile.kernel()
        comptime if OP == OP_AGK_GEMM_EPI:
            # the GEMM ran off the tile (one-thread launch, Apple): its
            # column sums are the hand path's own OP_COLSUM_DIV launch
            if a.i11 != 0:
                self.launch[OP_COLSUM_DIV](agk_colsum_args(a), a.i1)

    def gemm_launch_route[OP: Int](mut self, a: Args, n: Int, route: Int) raises:
        """OP_GEMM, OP_AGK_GEMM_EPI or OP_GEMM_EPI on the given route (GR_*,
        sequence/gemm_tiled.mojo): `_launch` passes seq_gemm_route's, and the
        GEMM shape check (autograd/checks/gemm_cases.mojo) passes each in
        turn to compare their words. A tile route on an epilogue opcode needs
        a dense C without accumulate (i7 = 0, i8 = i1, as every caller
        launches it); otherwise, and for GR_CELL, one thread a cell
        (seq_kernel), then, for OP_AGK_GEMM_EPI with i11 = 1, the column sums'
        own OP_COLSUM_DIV launch."""
        comptime assert OP == OP_GEMM or OP == OP_AGK_GEMM_EPI or OP == OP_GEMM_EPI, "gemm_launch_route: a GEMM opcode"
        if n <= 0:
            return
        comptime if SEQ_GEMM_TILED:
            if route != GR_CELL:
                var ek = GK_PLAIN
                var dense = True
                comptime if OP != OP_GEMM:
                    ek = seq_gemm_epi_kind(a.i9, a.i10)
                    dense = a.i7 == 0 and a.i8 == a.i1
                if dense:
                    # op_gemm_epi (60) has no column sums; the tape's 1401 does (i11)
                    var colsum = a.i11 if OP == OP_AGK_GEMM_EPI else 0
                    if route == GR_THIN_N:
                        self._gemm_tile[GT_THIN, 1, GT_THIN_K](a, ek, colsum, seq_gemm_tile_blocks(route, a.i0, a.i1))
                    elif route == GR_THIN_M:
                        self._gemm_tile[1, GT_THIN, GT_THIN_K](a, ek, colsum, seq_gemm_tile_blocks(route, a.i0, a.i1))
                    elif route == GR_MICRO:
                        # lane ag-pass6-gemm: GR_TILE on both edges >= 64 (or
                        # forced): the micro-tile, 4 x 4 register cells a thread
                        self._gemm_micro(a, ek, colsum, seq_gemm_tile_blocks(GR_MICRO, a.i0, a.i1))
                    else:
                        # GR_TILE below the micro edge, or GR_TILE16 forced
                        self._gemm_tile[GT_M, GT_N, GT_K](a, ek, colsum, seq_gemm_tiled_blocks(a.i0, a.i1))
                    return
        self.ctx.enqueue_function[seq_kernel[OP]](
            a.p0, a.p1, a.p2, a.p3, a.p4, a.p5, a.p6, a.p7, a.p8, a.p9, a.p10, a.p11,
            _pack_ii(a.i0, a.i1), _pack_ii(a.i2, a.i3), _pack_ii(a.i4, a.i5),
            _pack_ii(a.i6, a.i7), _pack_ii(a.i8, a.i9), _pack_ii(a.i10, a.i11),
            _pack_ff(a.f0, a.f1), _pack_ff(a.f2, a.f3), _pack_ff(a.f4, a.f5), _pack_ff(a.f6, a.f7),
            Int64(n),
            grid_dim=((n + TPB - 1) // TPB, 1, 1),
            block_dim=(TPB, 1, 1),
        )
        self.execution_profile.kernel()
        comptime if OP == OP_AGK_GEMM_EPI:
            # off the tile: the column sums are the hand path's OP_COLSUM_DIV
            if a.i11 != 0:
                self.launch[OP_COLSUM_DIV](agk_colsum_args(a), a.i1)

    def _gemm_tile[TM: Int, TN: Int, TK: Int](mut self, a: Args, ek: Int, colsum: Int, blocks: Int) raises:
        """seq_gemm_tile_kernel[TM, TN, TK, ek] (the epilogue kind is a
        compile-time parameter of the kernel, chosen here)."""
        if ek == GK_BIAS:
            self._gemm_tile_k[TM, TN, TK, GK_BIAS](a, colsum, blocks)
        elif ek == GK_BIAS_RELU:
            self._gemm_tile_k[TM, TN, TK, GK_BIAS_RELU](a, colsum, blocks)
        elif ek == GK_BIAS_ACT:
            self._gemm_tile_k[TM, TN, TK, GK_BIAS_ACT](a, colsum, blocks)
        elif ek == GK_L2GRAD:
            self._gemm_tile_k[TM, TN, TK, GK_L2GRAD](a, colsum, blocks)
        elif ek == GK_ACT_BWD:
            self._gemm_tile_k[TM, TN, TK, GK_ACT_BWD](a, colsum, blocks)
        elif ek == GK_BIAS_LOGISTIC:
            self._gemm_tile_k[TM, TN, TK, GK_BIAS_LOGISTIC](a, colsum, blocks)
        elif ek == GK_BIAS_TANH:
            self._gemm_tile_k[TM, TN, TK, GK_BIAS_TANH](a, colsum, blocks)
        else:
            self._gemm_tile_k[TM, TN, TK, GK_PLAIN](a, colsum, blocks)

    def _gemm_tile_k[TM: Int, TN: Int, TK: Int, EK: Int](mut self, a: Args, colsum: Int, blocks: Int) raises:
        comptime kern = seq_gemm_tile_kernel[TM, TN, TK, EK]
        self.ctx.enqueue_function[kern](
            a.p0, a.p1, a.p2, a.p3, a.p4,
            Int32(a.i0), Int32(a.i1), Int32(a.i2),
            Int32(a.i3), Int32(a.i4), Int32(a.i5), Int32(a.i6),
            Int32(a.i7), Int32(a.i8), Int32(a.i10), Int32(colsum), a.f0, a.f1,
            grid_dim=(blocks, 1, 1),
            block_dim=(GT_TPB, 1, 1),
        )
        self.execution_profile.kernel()

    def _gemm_micro(mut self, a: Args, ek: Int, colsum: Int, blocks: Int) raises:
        """seq_gemm_micro_kernel[ek] (lane ag-pass6-gemm, idea A)."""
        if ek == GK_BIAS:
            self._gemm_micro_k[GK_BIAS](a, colsum, blocks)
        elif ek == GK_BIAS_RELU:
            self._gemm_micro_k[GK_BIAS_RELU](a, colsum, blocks)
        elif ek == GK_BIAS_ACT:
            self._gemm_micro_k[GK_BIAS_ACT](a, colsum, blocks)
        elif ek == GK_L2GRAD:
            self._gemm_micro_k[GK_L2GRAD](a, colsum, blocks)
        elif ek == GK_ACT_BWD:
            self._gemm_micro_k[GK_ACT_BWD](a, colsum, blocks)
        elif ek == GK_BIAS_LOGISTIC:
            self._gemm_micro_k[GK_BIAS_LOGISTIC](a, colsum, blocks)
        elif ek == GK_BIAS_TANH:
            self._gemm_micro_k[GK_BIAS_TANH](a, colsum, blocks)
        else:
            self._gemm_micro_k[GK_PLAIN](a, colsum, blocks)

    def _gemm_micro_k[EK: Int](mut self, a: Args, colsum: Int, blocks: Int) raises:
        comptime kern = seq_gemm_micro_kernel[EK]
        self.ctx.enqueue_function[kern](
            a.p0, a.p1, a.p2, a.p3, a.p4,
            Int32(a.i0), Int32(a.i1), Int32(a.i2),
            Int32(a.i3), Int32(a.i4), Int32(a.i5), Int32(a.i6),
            Int32(a.i7), Int32(a.i8), Int32(a.i10), Int32(colsum), a.f0, a.f1,
            grid_dim=(blocks, 1, 1),
            block_dim=(GT_TPB, 1, 1),
        )
        self.execution_profile.kernel()

    def _gemm_split[OP: Int](mut self, a: Args) raises:
        """OP_GEMM, OP_GEMM_EPI or OP_AGK_GEMM_EPI in the split-K order (lane
        ag-pass6-gemm, idea B): one OP_GK_SPLIT launch (for OP_AGK_GEMM_EPI
        with i11 = 1 the column sums ride in it, OP_COLSUM_DIV's words)."""
        self._launch[OP_GK_SPLIT](gemm_split_args[OP](a), a.i0 * a.i1)

    def _gemm_split_kernel(mut self, a: Args) raises:
        """seq_gemm_split_kernel[kind] for OP_GK_SPLIT's arguments (i9 / i10
        the epilogue, as op_gemm_epi's; i11 the column sums into p4)."""
        var ek = seq_gemm_epi_kind(a.i9, a.i10)
        if ek == GK_BIAS:
            self._gemm_split_k[GK_BIAS](a)
        elif ek == GK_BIAS_RELU:
            self._gemm_split_k[GK_BIAS_RELU](a)
        elif ek == GK_BIAS_ACT:
            self._gemm_split_k[GK_BIAS_ACT](a)
        elif ek == GK_L2GRAD:
            self._gemm_split_k[GK_L2GRAD](a)
        elif ek == GK_ACT_BWD:
            self._gemm_split_k[GK_ACT_BWD](a)
        elif ek == GK_BIAS_LOGISTIC:
            self._gemm_split_k[GK_BIAS_LOGISTIC](a)
        elif ek == GK_BIAS_TANH:
            self._gemm_split_k[GK_BIAS_TANH](a)
        else:
            self._gemm_split_k[GK_PLAIN](a)

    def _gemm_split_k[EK: Int](mut self, a: Args) raises:
        comptime kern = seq_gemm_split_kernel[EK]
        self.ctx.enqueue_function[kern](
            a.p0, a.p1, a.p2, a.p3, a.p4,
            Int32(a.i0), Int32(a.i1), Int32(a.i2),
            Int32(a.i3), Int32(a.i4), Int32(a.i5), Int32(a.i6),
            Int32(a.i7), Int32(a.i8), Int32(a.i10), Int32(a.i11), a.f0, a.f1,
            grid_dim=(seq_gemm_split_blocks(a.i0, a.i1, a.i2, a.i11), 1, 1),
            block_dim=(GT_TPB, 1, 1),
        )
        self.execution_profile.kernel()

    def launch_team[OP: Int](mut self, a: Args, nblocks: Int, tpb: Int, wf: IP, woff: Int, nonce: Int32) raises:
        """`team_kernel[OP]` (lane neural-pass143): one block of tpb threads
        per series of a group of nblocks (sequence/fit_team.mojo)."""
        if nblocks <= 0:
            return
        self.ctx.enqueue_function[team_kernel[OP]](
            a.p0, a.p1, a.p2, a.p3, a.p4, a.p5, a.p6, a.p7, a.p8, a.p9, a.p10, a.p11,
            _pack_ii(a.i0, a.i1), _pack_ii(a.i2, a.i3), _pack_ii(a.i4, a.i5),
            _pack_ii(a.i6, a.i7), _pack_ii(a.i8, a.i9), _pack_ii(a.i10, a.i11),
            _pack_ff(a.f0, a.f1), _pack_ff(a.f2, a.f3), _pack_ff(a.f4, a.f5), _pack_ff(a.f6, a.f7),
            Int64(nblocks), wf, Int32(woff), nonce,
            grid_dim=(nblocks, 1, 1),
            block_dim=(tpb, 1, 1),
        )
        self.execution_profile.kernel()

    def copy(mut self, dst: FP, src: FP, n: Int) raises:
        var started = self.execution_profile.clock()
        self._profiled_copy(dst, src, n)
        self.execution_profile.copy_timed(2, started)

    def _profiled_copy(mut self, dst: FP, src: FP, n: Int) raises:
        """A device-to-device copy of n words between this executor's
        buffers, queued (no wait)."""
        if n <= 0:
            return
        var fd = self._find(dst, n)
        var fs = self._find(src, n)
        var vd = self._sub(fd[0], fd[1], n)
        var vs = self._sub(fs[0], fs[1], n)
        self.ctx.enqueue_copy(dst_buf=vd, src_buf=vs)
        self.execution_profile.copied(2, n * 4)
        _ = vd^
        _ = vs^

    def kept_find(mut self, key: Int) -> Int:
        # lane devices-gaps-b: a pooled executor's kept tables are its sub-pool's (`_SeqPool.kept`), so they outlive
        # the executor with the sub-pool and the next owner finds them
        if self.pooled:
            var pool = self._own_pool()
            return pool[].kept.find(key)
        return self.kept.find(key)

    def kept_add(mut self, key: Int, p: FP, n: Int) raises:
        # an evicted buffer is freed like any other: its storage goes at the next sync, after the queued kernels
        if self.pooled:
            var pool = self._own_pool()
            pool[].kept.add(key, Int(p), n)
            while True:  # driver-loop: over the kept store's evictions (a few tables)
                var gone = pool[].kept.evict()
                if gone == 0:
                    break
                self._free_kept_pooled(gone)
            return
        self.kept.add(key, Int(p), n)
        while True:  # driver-loop: over the kept store's evictions (a few tables)
            var gone = self.kept.evict()
            if gone == 0:
                break
            self.free(FP(unsafe_from_address=gone))

    def _free_kept_pooled(mut self, addr: Int) raises:
        """An evicted kept table of the sub-pool: this executor's own lease goes through `free`; a table an earlier
        owner kept is the sub-pool's entry, released at the next sync like a freed lease (after the queued kernels)."""
        for i in range(len(self.base)):  # small-loop(base: buffers this Exec allocated): address lookup, no data
            if self.base[i] == addr:
                self.free(FP(unsafe_from_address=addr))
                return
        var pool = self._own_pool()
        for j in range(len(pool[].dev)):  # small-loop(pool: this owner's device buffers): address lookup, no data
            if Int(pool[].dev[j].unsafe_ptr()) == addr:
                self.retired_pdev.append(j)
                return
        raise Error("sequence: an evicted kept table names no buffer of this executor's sub-pool")

    def sync(mut self) raises:
        var staged_bytes = self._profile_staged_bytes()
        try:
            self._synchronize()
        except failed:
            self._forget_downloads()
            raise failed^
        self.execution_profile.drained()
        # the queue is drained: the upload stages and the freed buffers of an
        # owned executor are kept for its next calls (fable-perf-neural-0855)
        while len(self.staged) > 0:
            self._idle_host_keep(self.staged.pop())
        # lane ag-fusion: the queue is drained, so freed buffers can go
        while len(self.retired) > 0:
            self._idle_dev_keep(self.retired.pop())
        for i in range(len(self.retired_pdev)):
            _pool_release_dev(self._own_pool(), self.retired_pdev[i])
        self.retired_pdev.clear()
        for i in range(len(self.pstaged)):
            _pool_release_host(self._own_pool(), self.pstaged[i])
        self.pstaged.clear()
        if self.pooled:
            var pool = self._own_pool()
            for i in range(len(self.pend_dst)):
                _pcopy(FP(unsafe_from_address=self.pend_dst[i]), pool[].host[self.ppend_host[i]].unsafe_ptr(), self.pend_n[i])
                self.execution_profile.copied(3, self.pend_n[i] * 4)
                _pool_release_host(self._own_pool(), self.ppend_host[i])
            self.ppend_host.clear()
        else:
            for i in range(len(self.pend_dst)):
                _pcopy(FP(unsafe_from_address=self.pend_dst[i]), self.pend_host[i].unsafe_ptr(), self.pend_n[i])
                self.execution_profile.copied(3, self.pend_n[i] * 4)
            while len(self.pend_host) > 0:
                self._idle_host_keep(self.pend_host.pop())
        self.pend_host.clear()
        self.pend_dst.clear()
        self.pend_n.clear()
        self.execution_profile.staging(-staged_bytes)
        comptime if SEQ_PIPE_DOWN:
            if len(self.pipe_n) > 0:
                try:
                    self._pipe_down()
                except failed:
                    self._forget_downloads()
                    raise failed^

    def _forget_downloads(mut self):
        """After a wait that failed: no queued read-back lands, now or at a later wait, so no `dst` is kept past the call that
        gave it (that call raises, and its host memory goes; lane w1131). The stages a queued copy may still write stay held,
        as an upload's do, until a wait succeeds or this Exec ends."""
        for i in range(len(self.ppend_host)):  # small-loop(ppend_host: pooled stages in flight): hand-over, no data
            self.pstaged.append(self.ppend_host[i])
        self.ppend_host.clear()
        while len(self.pend_host) > 0:
            self.staged.append(self.pend_host.pop())
        self.pend_dst.clear()
        self.pend_n.clear()
        self.pipe_dst.clear()
        self.pipe_src.clear()
        self.pipe_n.clear()

    def _pipe_down(mut self) raises:
        """SEQ_PIPE_DOWN: the deferred downloads through two pinned halves of
        SEQ_PIPE_CH floats, after the queue has drained (every kernel that
        writes them is done): the DMA of chunk i runs into one half while
        chunk i - 1 is read out of the other. Each chunk's wait comes before
        its half is reused (that half was last read for chunk i - 2, before
        the previous wait). Returns with every byte in place."""
        # TOMBSTONE: MOJOLEARN_SEQ_FAST_MAP_DOWN (DROPPED-slower: M3 afc_ab_def 2026-10-04 layernorm 50.2 -> 79.8 ms; rab2-seqmapdown
        # +58.7%) deleted 2026-10-09 on lane/owed-deletions-D2; code recoverable at b639a2bd2.
        # Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_MAP_DOWN.patch
        # TOMBSTONE: MOJOLEARN_SEQ_FAST_RAW_DOWN (DROPPED-slower: M3 rab7-seqrawdown layernorm 48.99 -> 73.68 ms, +50.4%) deleted
        # 2026-10-09 on lane/owed-deletions-D2; code recoverable at b639a2bd2.
        # Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_RAW_DOWN.patch
        var h0 = _pool_host(self.ctx, self._own_pool(), SEQ_PIPE_CH)
        var h1 = _pool_host(self.ctx, self._own_pool(), SEQ_PIPE_CH)
        self._profile_stage(h0, True)
        self._profile_stage(h1, True)
        var pool = self._own_pool()
        var st0 = FP(unsafe_from_address=Int(pool[].host[h0].unsafe_ptr()))
        var st1 = FP(unsafe_from_address=Int(pool[].host[h1].unsafe_ptr()))
        var have_prev = False
        var prev_dst = 0
        var prev_cnt = 0
        var prev_half = 0
        var half = 0
        for j in range(len(self.pipe_n)):
            var nj = self.pipe_n[j]
            var done = 0
            while done < nj:
                var cnt = min(SEQ_PIPE_CH, nj - done)
                var f = self._find(FP(unsafe_from_address=self.pipe_src[j] + done * 4), cnt)
                var v = self._sub(f[0], f[1], cnt)
                self.ctx.enqueue_copy(dst_ptr=st0 if half == 0 else st1, src_buf=v)
                self.execution_profile.copied(1, cnt * 4)
                _ = v^
                if have_prev:
                    # overlaps the DMA just queued, into the other half
                    unsafe_memcpy(dest=FP(unsafe_from_address=prev_dst), src=st0 if prev_half == 0 else st1,
                           count=prev_cnt)
                    self.execution_profile.copied(3, prev_cnt * 4)
                self._synchronize()
                have_prev = True
                prev_dst = self.pipe_dst[j] + done * 4
                prev_cnt = cnt
                prev_half = half
                half = 1 - half
                done += cnt
        if have_prev:
            unsafe_memcpy(dest=FP(unsafe_from_address=prev_dst), src=st0 if prev_half == 0 else st1, count=prev_cnt)
            self.execution_profile.copied(3, prev_cnt * 4)
        self._profile_stage(h0, False)
        self._profile_stage(h1, False)
        _pool_release_host(self._own_pool(), h0)
        _pool_release_host(self._own_pool(), h1)
        self.pipe_dst.clear()
        self.pipe_src.clear()
        self.pipe_n.clear()

    def _synchronize(mut self) raises:
        var started = self.execution_profile.clock()
        self.ctx.synchronize()
        self.execution_profile.waited(started)

    def _profile_stage(mut self, index: Int, acquire: Bool) raises:
        if self.execution_profile.enabled:
            var pool = self._own_pool()
            self.execution_profile.staging(pool[].host_n[index] * (4 if acquire else -4))

    def _profile_staged_bytes(self) raises -> Int:
        if not self.execution_profile.enabled:
            return 0
        var size = 0
        for i in range(len(self.staged)):  # driver-loop: over upload staging owners
            size += len(self.staged[i]) * 4
        for i in range(len(self.pend_host)):  # driver-loop: over download staging owners
            size += len(self.pend_host[i]) * 4
        if self.pooled:
            var pool = self._own_pool()
            for i in range(len(self.pstaged)):  # driver-loop: over pooled upload stages
                size += pool[].host_n[self.pstaged[i]] * 4
            for i in range(len(self.ppend_host)):  # driver-loop: over pooled download stages
                size += pool[].host_n[self.ppend_host[i]] * 4
        return size

    def execution_profile_begin(mut self) raises:
        if self.execution_profile.enabled:
            raise Error("ValueError: an execution profile is already active")
        self.execution_profile = ExecutionProfile(True)
        self.execution_profile.enabled = True
        self.execution_profile.made = -self._own_pool()[].made  # (the end adds the count then: what was made between)
        for i in range(len(self.bufs)):  # driver-loop: over owned executor allocations
            self.execution_profile.allocation(Int(self.bufs[i].unsafe_ptr()), len(self.bufs[i]) * 4, True)
        for i in range(len(self.retired)):  # driver-loop: over in-flight released allocations
            var size = len(self.retired[i]) * 4
            self.execution_profile.retired_bytes += size
            self.execution_profile.retained_bytes += size
        if self.pooled:
            var pool = self._own_pool()
            for i in range(len(self.pdev)):  # driver-loop: over leased device allocations
                var j = self.pdev[i]
                self.execution_profile.allocation(Int(pool[].dev[j].unsafe_ptr()), pool[].dev_n[j] * 4, True)
            for i in range(len(self.retired_pdev)):  # driver-loop: over in-flight released pool leases
                var size = pool[].dev_n[self.retired_pdev[i]] * 4
                self.execution_profile.retired_bytes += size
                self.execution_profile.retained_bytes += size
        self.execution_profile.peak_retained_bytes = self.execution_profile.retained_bytes
        var staged_bytes = self._profile_staged_bytes()
        self.execution_profile.staging(staged_bytes, True)

    def execution_profile_end(mut self) raises -> ExecutionProfile:
        if not self.execution_profile.enabled:
            raise Error("ValueError: no execution profile is active")
        self.sync()
        self.execution_profile.made += self._own_pool()[].made
        self.execution_profile.enabled = False
        return self.execution_profile.copy()

    # Lane x7b: the step ops' host-arm hooks (sequence/exec_trait.mojo). A
    # device session runs the device table itself (autograd/block_step_ops.mojo).
    def step_run(mut self, code: Int, bufs: List[FP], counts: List[Int], ints: List[Int], fs: List[Float32],
                 y_out: FP, record: Bool) raises:
        raise Error("ops: a device session runs the block step ops' device table")

    def step_backward(mut self, w: FP, s: FP, q: FP, d_out: FP, d_x: FP, d_w: FP) raises:
        raise Error("ops: a device session runs the attention step's device backward")

    def step_reports(mut self, code: Int, w_addr: Int, s_addr: Int, dsts: List[Int]) raises:
        raise Error("ops: a device session reads its reports from the device table")

    def step_forget(mut self, addr: Int):
        pass

    def step_append_restore(mut self, kvs: List[Int], words: List[Int]) raises:
        raise Error("ops: a device session restores its append-only caches in the device table")

    def step_weights_changed(mut self, addr: Int):
        pass

    def step_clear(mut self):
        pass

    # Lane x56d: the generation ops' host-arm hooks; a device session runs
    # the device bodies (autograd/generation_ops.mojo).
    def gen_pick(mut self, logits: FP, n_logits: Int, rows: FP, n_rows: Int, ints: List[Int], fs: List[Float32],
                 ids: FP) raises:
        raise Error("ops: a device session runs lm_pick's device body")

    def gen_alive(mut self, rows: FP, n_rows: Int, b: Int, dst: FP) raises:
        raise Error("ops: a device session runs lm_alive's device body")

    def lm_head_v2_host(mut self, backward: Bool, bufs: List[FP], rows: Int, vocab: Int, width: Int) raises:
        raise Error("ops: a device session launches the lm_head_v2 kernels itself")

    def small_mlp_host(mut self, backward: Bool, bufs: List[FP], dims: List[Int]) raises:
        raise Error("ops: a device session launches the small_mlp kernels itself")

    def cnn_op_host(mut self, op: Int, bufs: List[FP], cprm: List[Int32], pprm: List[Int32],
                    words: List[Int]) raises:
        raise Error("ops: a device session calls the CNN block entries itself")


# lane w923a begin: AN EXECUTOR'S ARRAYS GIVEN BY ADDRESS WORD (a layer function through its table: a host address, or the
# hand-off word of an array lent on the device, core/device_lent.mojo). A kernel of this executor takes pointers into its own
# buffers, so lent words are named as one of them (`DeviceExec.adopt`) for the call and forgotten after its wait
# (`exec_free`); nothing is copied or allocated for one. An ordinary call pays one compare an array; an executor on the
# host, which is lent nothing, compiles none.


@always_inline
def exec_lent[E: Exec](word: Int) -> Bool:
    """Whether `word` is a hand-off word of this executor's call."""
    comptime if E.IS_DEVICE:
        return is_lent_word(word)
    else:
        return False


def exec_in[E: Exec](mut ex: E, word: Int, count: Int) raises -> FP:
    """The executor-side words of an input of `count` 4-byte elements: the lent ones, or a new buffer they are uploaded
    into."""
    comptime if E.IS_DEVICE:
        if is_lent_word(word):
            var there = FP(unsafe_from_address=lent_address(word, count))
            rebind[DeviceExec](ex).adopt(there, count)
            return there
    var words = ex.alloc(count)
    ex.upload(words, FP(unsafe_from_address=word), count)
    return words


def exec_out[E: Exec](mut ex: E, word: Int, count: Int) raises -> FP:
    """Where the launches write an answer of `count` elements: its own device words (not cleared), or a new buffer."""
    if exec_lent[E](word):
        return exec_in(ex, word, count)
    return ex.alloc(count)


def exec_land[E: Exec](mut ex: E, word: Int, words: FP, count: Int) raises:
    """The end of `exec_out`'s answer: its download, queued (written at the next sync); nothing for one that stays."""
    if not exec_lent[E](word):
        ex.download_async(FP(unsafe_from_address=word), words, count)


def exec_put[E: Exec](mut ex: E, words: FP, value: FP, count: Int) raises:
    """`count` words of the executor's own at `value` copied into the lent answer `words` (`exec_out`), queued: for an
    answer a graph made in storage of its own."""
    comptime if E.IS_DEVICE:
        rebind[DeviceExec](ex).copy(words, value, count)


def exec_free[E: Exec](mut ex: E, word: Int, words: FP) raises:
    """The end of `exec_in` / `exec_out` after the executor's wait: `ex.free` of a buffer made here, the lent words
    forgotten (they stay their owner's)."""
    comptime if E.IS_DEVICE:
        if is_lent_word(word):
            rebind[DeviceExec](ex).disown(words)
            return
    ex.free(words)
# lane w923a end
