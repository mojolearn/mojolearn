# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CNN LANE ON THE DEVICE: x_cnn/ops.mojo's element functions, one
thread per element, and the pinned GEMM (`identical_gemm_into`, full FP32, never
the vendor route) for every contraction. The `*_into` entries take the
caller's host addresses in and out (the binding's path, DEVIATION 5716); the
List-returning forms wrap them for the seam check. Every entry runs on the
one process-lifetime context and synchronizes before it returns.

The host twin is x_cnn/host/ops_host.mojo: the same element functions in a
loop and `gemm_oracle` for the contractions."""
from max.gpu import block_idx, block_dim, thread_idx
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL, ftz, identical_div, identical_mul, identical_rsqrt
from checks.rtf_seam import rtf_mul_add
from gemm.neural_dispatch import identical_gemm_into, identical_gemm_workspace_max_floats, NEURAL_GEMM_EXPERIMENT_ENABLED
from gemm.experiments.neural_profile import NEURAL_PROFILE_CHANGED
from gemm.checks.gemm_identical import (
    identical_gemm_with_plan, identical_gemm_workspace_floats, PLAN_SPLIT_32_2X2, PLAN_SPLIT_64_4X4,
    PLAN_SPLIT_16_1X1, PLAN_APPLE_MMA, PLAN_TUNED_32_2X2, PLAN_SPLITK, apple_mma_applies, apple_mma_applies_one_leaf, PLAN_APPLE_MMA_SPLIT, PLAN_APPLE_MMA_SPLIT_BIG,
    identical_gemm_splitk_fits, choose_gemm_plan,
)
from gemm.checks.gemm_identical import (
    GEMM_FOLD_SLOTS, _fold_drain, _fold_push, _rtf_leaf_partial, contract_partition, gemm_operand_strides,
)
# lane gap-gemm-layers (NI12 implicit conv): the tuned kernel's thread-local
# fold stack and the split plans' fold launches, reused unchanged
from gemm.checks.gemm_identical import (
    TUNED_FOLD_SLOTS, _fold_push_local, _fold_drain_local, SPLIT_BLOCK_FOLD_MAX_CELLS, SPLITK_FOLD_TPB, FLAT_TPB,
    identical_gemm_fold_kernel, identical_gemm_fold_stack_kernel,
)
from checks.kernel_matrix import TARGET_COLUMN, COLUMN_APPLE, COLUMN_AMD, COLUMN_NVIDIA
from gemm.contract import OP_NN, OP_NT, OP_TN
from gemm.experiments.neural_tiled_v2 import NI09_TILED_BIAS, neural_bias_gemm
from metrics.checks.device_io import upload_f32, upload_i32, download_f32, download_i32
from core.staged_download import download_f32_into
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len
# TOMBSTONE: MOJOLEARN_AFN_CNN_DIRECT (DELETE-ARM, neural MERGED-UNMEASURED, rule f) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_CNN_DIRECT.expdel2-35-neural.patch
# TOMBSTONE: MOJOLEARN_AFN_CNN_DIRECT, MOJOLEARN_AFN26_CNN_ROWS32, MOJOLEARN_AFN26_CNN_CHANNELS16, MOJOLEARN_AFN26_CNN_K16, MOJOLEARN_AFN26_CNN_COLS_ONCE (DELETE-ARM: restored Apple fast opt-in, never measured in four weeks) deleted again 2026-12-03 by lane/purge-neural with x_cnn/afn_direct.mojo; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFN_CNN_DIRECT.purge-neural.patch
# TOMBSTONE: MOJOLEARN_AFN26_CNN_ROWS32 (with MOJOLEARN_AFN26_CNN_CHANNELS16, MOJOLEARN_AFN26_CNN_K16, MOJOLEARN_AFN26_CNN_COLS_ONCE: the tile knobs of the deleted direct convolution) deleted again 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFN_CNN_DIRECT.purge-neural.patch
# TOMBSTONE: MOJOLEARN_NN14_BOUNDED_IM2COL (DELETE-ARM, EXP:1943 record read, rule e) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_NN14_BOUNDED_IM2COL.expdel2-35-neural.patch
# TOMBSTONE: MOJOLEARN_IDN_CNN_CONV_RELU (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CNN_CONV_RELU.expdel2-35-neural.patch
# TOMBSTONE: MOJOLEARN_NN47_APPLY_RUNNING (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_NN47_APPLY_RUNNING.expdel2-35-neural.patch
from x_cnn.ops import (
    FP, IP, ElemFn, CP_N, CP_C, CP_H, CP_W, CP_OC, CP_KH, CP_KW, CP_OH, CP_OW,
    CP_SH, CP_SW, CP_PH, CP_PW, CP_DH, CP_DW,
    im2col_val, im2col_taps_at, dout_rows_at, col2im_at, fill_one_at,
    PP_N, PP_C, PP_H, PP_W, PP_OH, PP_OW,
    maxpool_fwd_at, maxpool_bwd_at, avgpool_fwd_at, avgpool_bwd_at, relu_maxpool_fwd_at, pool_relu_rows_bwd_at,
    conv_out_val, pool_relu_row_val, bn_mean_row, BN_MEAN, BN_VAR, BN_INVSTD, BN_SUMG, BN_SUMGX,
    relu_fwd_at, relu_bwd_at, relu_val, conv_relu_out_at, add_at, bias_rows_at, linear_bias_val, softmax_xent_row_at, seq_mean, sgd_at,
    bn_stats_at, bn_eval_stats_at, bn_apply_at, bn_running_at, bn_bwd_red_at, bn_bwd_dx_at, bn_bwd_eval_dx_at,
    dropout2d_at, mul_at, spmm_at, gcn_deg_at, gcn_norm_at,
    BN_FOLD_BLOCK, bn_fold_blocks, bn_blk_sum_at, bn_blk_mean_at, bn_blk_sq_at, bn_blk_var_at,
    bn_blk_red_at, bn_blk_red_fin_at, DROPOUT2D_CH_MASK, dropout2d_chan_at, dropout2d_apply_at,
    pad_fwd_at, pad_bwd_at, adapt_avg_fwd_at, adapt_avg_bwd_at, adapt_max_fwd_at, adapt_max_bwd_at,
    sage_max_fwd_at, sage_max_bwd_at, l2norm_fwd_at, l2norm_bwd_at, adam_at,
    chan_slice_at, chan_place_at,
)
# lane fix-n1-lm-neural (2026-10-04): the blocked adaptive average fold (audit B9)
from x_cnn.ops import IDN_GAP_BLOCK_FOLD, gap_fold_blocks, adapt_avg_blk_at, adapt_avg_fin_at
# lane bn-grid-stats (2026-10-11, G5): coalesced two-level BN statistics folds
from x_cnn.ops import (
    IDN_BN_GRID_STATS, BN_GS_LANES, bn_gs_chunks, bn_gs_lane, bn_gs_mean_at, bn_gs_var_at, bn_gs_red_fin_at,
    bn_gs_var_running_at, bn_blk_var_running_at,
)
# lane fam2-neural (2026-10-04): the device loss fold
from x_cnn.ops import IDN_XENT_DEV_FOLD, LOSS_FOLD_BLOCK, blk_fold_at, fold_plan
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from sequence.seq_context import sequence_ctx
# lane max-kernels-ab (2026-12-08): EXPERIMENT MOJOLEARN_CNN_FAST_MAX_CONV, default off (x_cnn/max_conv_arm.mojo)
from x_cnn.max_conv_arm import CNN_FAST_MAX_CONV, max_conv_nhwc_into
from gemm.fast_matrix_units import GEMM_FAST_MAX_MATMUL

comptime TPB = 256
# Neural 2026-10-06 source-only experiment controls. Every new control is
# default OFF and compiled only for IDENTICAL; ALL_OFF restores reference.
# No compilation, identity, quality, or performance qualification was run.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (DELETE-OLD-PATH, EXP:2438 umbrella old path, rule e) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-35-neural.patch
comptime _NI_CNN_ENABLED = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
# TOMBSTONE: MOJOLEARN_NI11_DIRECT_CONV_TAPS64 (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_NI11_DIRECT_CONV_TAPS64.patch
# NI12 implicit conv: the IDENTICAL default since 2026-10-09 (lane/postmerge-act-6;
# the old on-define is refused in core/six_lane_experiment_guards.mojo; the
# materialized-everywhere -D MOJOLEARN_NI12_IMPLICIT_CONV_OFF was deleted 2026-11-24, see below). Post-merge
# A/B on main, one run per arm (nv2 L40S v1052 -> v1053, MI325X a1152 -> a1153):
# conv2d NV 9.62 -> 7.12 ms (0.74x) / AMD 9.02 -> 6.23 ms (0.69x), resnet-block
# NV 21.43 -> 15.76 ms (0.74x) / AMD 22.06 -> 15.37 ms (0.70x); digests unchanged
# (conv2d 9782257b, resnet-block 263c26c1): no bit change. (The bounded im2col arm,
# MOJOLEARN_NN14_BOUNDED_IM2COL, was deleted 2026-11-15 by lane/expdel2-35-neural.)
# KEPT 2026-11-15 (lane/expdel2-35-neural): the _OFF arm is a measured winner on cnn-clf
# (grid g50ebe26a5 below), so it is not deleted on reasoning (AGENTS.md).
# MEASURE OWED / SPLIT CANDIDATE (2026-10-11): grid g50ebe26a5 has the _OFF arm FASTER on cnn-clf synthetic (NV L40S 193.6 -> 173.9 ms,
# v1446; AMD 303.5 -> 274.0 ms, b0080; avg 0.90x) while the 2026-10-10 promotion A/B had implicit conv winning on conv2d and
# resnet-block (0.69x-0.74x). Decide per algorithm (cnn-clf off, conv2d/resnet-block on) after one confirm run on both vendors.
# DECIDED PER LAYER 2026-11-15 (lane fix-cnn-clf-implicit-conv): not per algorithm but by the
# layer's own tile fill, `ni12_implicit_layer` below.
# VERDICT 2026-11-24 on `-D MOJOLEARN_NI12_IMPLICIT_CONV_OFF` (the materialized cols on every layer, the g50ebe26a5
# cnn-clf arm; A/B nvc-ab-20261124T095727Z-92fd9f, NVIDIA L40S, wheel 4519097d380a, job nvc1-0002, one run per arm):
# the old path was 1.40..1.70 slower over 6 cells (median 1.51). The fill rule stays the one form.
# TOMBSTONE: MOJOLEARN_NI12_IMPLICIT_CONV_OFF (old path, LOSER: NV L40S 6 cells, median 1.51, 1.40..1.70 slower) deleted 2026-11-24 by lane/ab2-nseq (ab-outcome-2); code recoverable at ba83d4655f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NI12_IMPLICIT_CONV_OFF.ab-outcome-2.patch
# The implicit kernels compile for IDENTICAL only; `fast` and every narrow layer take the materialized cols.
comptime NI12_IMPLICIT_CONV = _NI_CNN_ENABLED
# NI12 FILL RULE (lane fix-cnn-clf-implicit-conv, 2026-11-15). Why implicit conv lost on cnn-clf:
# `implicit_conv_kernel` is a 64-row x 64-channel register tile and `implicit_wgrad_leaf_kernel`
# a 64-channel x 64-tap tile; a block costs the same (its staging, its 16-tap slabs, its two
# barriers a slab) whether or not its channels / taps are live, so a narrow layer pays the full
# 64-wide tile. cnn-clf's layers (OC 8 over 9 taps, OC 16 over 72 taps) fill 1/8 and 1/4 of the
# channel axis forward and 1/8 x 9/64 and 1/4 x 72/128 of the wgrad tile, i.e. 2% and 14% of the
# FMA lanes do work, while the materialized arm scales with OC: the first layer (k <= DC_MAXK)
# runs `direct_conv_kernel` (one thread a row, which the implicit branch preempted) and the
# weight gradient the pinned GEMM's TN plan on the saved cols, which picks narrow tiles. Conv2d and
# resnet-block (OC 64 over 576 taps) fill the tile completely, where the gather saves the cols
# write + read and implicit wins 0.69x-0.74x. Rule: implicit only when at least half of each tile
# axis is live on the layer, OC >= 32 and C*KH*KW >= 32 (`NI12_FILL_MIN` = NI12_TN / 2, a
# property of the tile, not of a board shape: every OC / tap count from 32 up keeps implicit, every
# narrower layer keeps the measured materialized/direct path). The band 32..63 is unmeasured
# (owed row ni12-fill-rule-neighbour). Bits: the arms are the same contract words (the
# promotion's digests did not move), so the per-layer choice moves no bits; the host column has
# no implicit/materialized split.
# VERDICT 2026-11-18 on `-D MOJOLEARN_NI12_FILL_RULE_OFF` (implicit conv on every layer, the 2026-10-10 default;
# A/B ab1, owed row ni12-fill-rule, NVIDIA L40S host 37f71a6102af, driver 595.112.07, wheel d652a4b0a1, base and
# arm back to back in one job, one run per arm, digests equal on all 6 cells): cnn-clf fit 189.9 -> 218.2 ms (1.15x
# SLOWER with the arm), resnet-block fit 15.50 -> 16.14 (1.04), conv2d fit / infer and resnet-block infer
# 1.00-1.01, cnn-clf infer 10.55 -> 10.04 (0.95, a 10 ms cell). No gain: the per-layer fill rule stays the
# default and the arm is deleted. Limits: NVIDIA only (AGENTS.md part 8); ni12-fill-rule-neighbour (OC 32..63)
# and the ni12-implicit-conv-off arm are still owed.
# TOMBSTONE: MOJOLEARN_NI12_FILL_RULE_OFF (DROPPED-slower: implicit on every layer 1.15x on cnn-clf fit, rest 0.95-1.04, NV L40S 2026-11-18) deleted 2026-11-18 by lane/fb15-ab-verdicts; code recoverable at c989eb9222.
# Restore: git apply experiments/removed/MOJOLEARN_NI12_FILL_RULE_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_NI14_COL2IM (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_NI14_COL2IM.patch
# (Sweep 2026-11-15: NI14_BOUNDED_COL2IM = False removed with its reader in autograd/kernels/cnn.mojo.)
# TOMBSTONE: MOJOLEARN_NI15_BIAS_NO_ONES (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_NI15_BIAS_NO_ONES.patch
# (Sweep 2026-11-15: NI15_BIAS_NO_ONES and NI16_CONV_RELU_FUSED (False) removed with their readers in autograd/kernels/cnn.mojo.)
# TOMBSTONE: MOJOLEARN_NI18_FUSED_EPOCH_GATHER (removed with its route, the classifier device epoch) deleted 2026-11-09 by lane/x8-cnn-on-executor; code recoverable at f59d913b0b.
# Restore: git apply experiments/removed/X8_CNN_HAND_EPOCH.patch
# TOMBSTONE: MOJOLEARN_IDN_CNN_BN_FUSE (DROPPED-noise) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
# Tried: IDN_CNN_BN_FUSE, the BasicBlock's BatchNorm epilogues fused (x_cnn_idn_flags bit 6); resnet-block NV 0.94x / AMD 1.02x, conv2d NV 1.14x / AMD 1.03x: noise / slower.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CNN_BN_FUSE.patch; record in docs/TOMBSTONES.md.
#: lane/cnn-apple2: the FAST tier on Apple measures its GEMM plans (the
#: simdgroup matrix plans among them).
#: lane/cnn-apple2: IDENTICAL on Apple also times APPLE_MMA against the
#: dispatcher outside the weight gradients.
# TOMBSTONE: MOJOLEARN_XCNN_NO_FAST_TUNE (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_XCNN_NO_FAST_TUNE.patch
# TOMBSTONE: MOJOLEARN_XCNN_NO_FAST_TUNE (DELETE-ARM: restored Apple fast opt-out, never measured in four weeks; the FAST tune is the only Apple fast form) deleted again 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XCNN_NO_FAST_TUNE.purge-neural.patch
# TOMBSTONE: MOJOLEARN_XCNN_NO_NT_TUNE (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_XCNN_NO_NT_TUNE.patch
comptime APPLE_NT_TUNE = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    and TARGET_COLUMN == COLUMN_APPLE
)
comptime APPLE_FAST_TUNE = (
    GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL
    and TARGET_COLUMN == COLUMN_APPLE
)


struct _CnnContext(Defaultable, Movable):
    """ONE process-lifetime DeviceContext for every x_cnn entry. A context
    per call exhausted Metal's per-process command queues on the M2 Pro
    ("Failed to create Metal command queue for context") within one trainer
    fit (memory: METAL QUEUE LIMIT IS PER-PROCESS). Storage is
    `std.ffi._Global` (the pattern of the trees, RF and byte LM bindings),
    one slot per numeric tier so a FAST and an IDENTICAL .so in one process
    never share it."""
    var ctx: Optional[DeviceContext]
    #: Lane fx-gil (2026-11-21): the first creation was serialized by the
    #: GIL, which a door releases around its kernels and a member's worker
    #: never holds. Held for the test, the creation and the handle copy.
    var ctx_lock: List[Int64]
    #: The workspace (DEVIATION 5718): one cached device buffer per slot,
    #: grown on demand and kept for the process.
    var ws: List[DeviceBuffer[DType.float32]]
    #: The resident arrays (DEVIATION 5718): owning buffers the caller holds
    #: by device address between entries (`res_alloc` / `res_free`).
    var res: List[DeviceBuffer[DType.float32]]
    #: Apple IDENTICAL (DEVIATION 5720): (m, n, k, plan) quads, the measured
    #: fastest weight/bias-gradient plan per shape.
    var tuned: List[Int]
    #: lane/cnn-apple2: freed resident arrays kept for reuse by `res_alloc`
    #: (at most `RES_POOL_MAX_FLOATS` in all).
    var pool: List[DeviceBuffer[DType.float32]]
    #: lane idn-cnn-resident: the leading words of workspace slot
    #: `ONES_WS_SLOT` that already hold 1.0f (`ones_buf`).
    var ones_n: Int
    #: lane fb15-sync-counts: the parameter blocks already on the device
    #: (`put_prm`, `put_hyper`), keyed by their 4-byte words, with the clock
    #: tick of their last use (the least recently used one is rewritten).
    var prm_keys: List[List[Int32]]
    var prm_bufs: List[DeviceBuffer[DType.int32]]
    var prm_used: List[Int]
    var prm_clock: Int

    def __init__(out self):
        self.ctx = Optional[DeviceContext]()
        self.ctx_lock = List[Int64](length=1, fill=Int64(0))
        self.ws = List[DeviceBuffer[DType.float32]]()
        self.res = List[DeviceBuffer[DType.float32]]()
        self.tuned = List[Int]()
        self.pool = List[DeviceBuffer[DType.float32]]()
        self.ones_n = 0
        self.prm_keys = List[List[Int32]]()
        self.prm_bufs = List[DeviceBuffer[DType.int32]]()
        self.prm_used = List[Int]()
        self.prm_clock = 0


#: The pinned stages of this binding's downloads (core/staged_download.mojo),
#: one pool per binding and tier like the context.
comptime _XCNN_STAGE_POOL = "MojolearnDownloadStagesXCnnIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnDownloadStagesXCnnFastV1"
# lane fb15-sync-counts: V4 / layout version 2 (the parameter-block cache fields)
comptime _CTX_NAME = "MojolearnXCnnContextIdenticalV5" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXCnnContextFastV5"
# Name V<n> and version made equal (lane fix-slots, 2026-12-06): the layout is unchanged; the lower of the two moved up.
comptime X_CNN_CONTEXT = SharedSlot[_CnnContext, _CTX_NAME, 5]


def cnn_ctx() raises -> DeviceContext:
    """The shared context: the image's ONE sequence context (sequence/seq_context.mojo), the queue an ops.Session's
    executor runs on. Leftovers (2026-12-07, audit-nn 12b): Conv2d / Conv1d `forward_tensor` / `backward_tensor`
    read and write session tensors; on one in-order queue with the session neither side is drained per call (was:
    the session's queue synced before, a one-word read-back of the layer's queue after, as two contexts required;
    Python's DeviceTensor path pays neither). The slot's own `ctx` field is no longer set (layout unchanged)."""
    return sequence_ctx()


def elem_kernel[f: ElemFn](a: FP, b: FP, c: FP, d: FP, q: IP, p: IP, total: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(total):
        f(i, a, b, c, d, q, p)


@always_inline
def fp(mut buf: DeviceBuffer[DType.float32]) -> FP:
    return buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def ip(mut buf: DeviceBuffer[DType.int32]) -> IP:
    return buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def launch[f: ElemFn](ctx: DeviceContext, a: FP, b: FP, c: FP, d: FP, q: IP, p: IP, total: Int) raises:
    if total <= 0:
        return
    comptime k = elem_kernel[f]
    ctx.enqueue_function[k](a, b, c, d, q, p, Int32(total), grid_dim=(total + TPB - 1) // TPB, block_dim=TPB)


# lane/cnn-apple2: the two layout changes of the conv block (GEMM rows
# [n*S + s, oc] <-> NCHW [n, oc, s], S = OH*OW) as 32x32 tiles through
# threadgroup memory, so both the reads and the writes are coalesced (the
# one-thread-per-element forms read or write with stride OC or S). Each
# stored word is the element function's (`conv_out_val`,
# `pool_relu_row_val`); only which thread computes it changes. Threadgroup
# memory only between the barrier's two sides (no device-memory ordering is
# assumed).
# TOMBSTONE: MOJOLEARN_XCNN_NO_TILED_LAYOUT (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_XCNN_NO_TILED_LAYOUT.patch
# (Sweep 2026-11-15: TILED_LAYOUT = True removed; its one reader in autograd/kernels/cnn.mojo takes the tiled launch.)
#: The pooled backward's rows tiled (`rows_bwd_tiled_kernel`) measured
#: SLOWER on the M4 Pro (block 1 1.44 -> 1.73 ms, block 2 0.75 -> 0.96:
#: each thread runs four max-pool gathers in series).
# TOMBSTONE: MOJOLEARN_XCNN_TILED_ROWS (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_XCNN_TILED_ROWS.patch
# TOMBSTONE: MOJOLEARN_XCNN_TILED_ROWS (DELETE-ARM: restored Apple fast opt-in, never measured in four weeks) deleted again 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XCNN_TILED_ROWS.purge-neural.patch
comptime _LT = 32
comptime _LR = 8


def conv_out_tiled_kernel(y2: FP, bias: FP, dst: FP, p: IP, S: Int32, OC: Int32):
    """dst[n, oc, s] = conv_out_val(y2[n*S + s, oc]); block (32, 8), grid
    (ceil(S/32), ceil(OC/32), N)."""
    var t = stack_allocation[_LT * (_LT + 1), Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var tx = Int(thread_idx.x)
    var ty = Int(thread_idx.y)
    var s0 = Int(block_idx.x) * _LT
    var c0 = Int(block_idx.y) * _LT
    var n = Int(block_idx.z)
    var ss = Int(S)
    var cc = Int(OC)
    comptime for j in range(_LT // _LR):
        var s = s0 + ty + j * _LR
        var oc = c0 + tx
        if s < ss and oc < cc:
            t[(ty + j * _LR) * (_LT + 1) + tx] = y2.unsafe_load((n * ss + s) * cc + oc)
    barrier()
    comptime for j in range(_LT // _LR):
        var oc = c0 + ty + j * _LR
        var s = s0 + tx
        if s < ss and oc < cc:
            dst.unsafe_store((n * cc + oc) * ss + s, conv_out_val(t[tx * (_LT + 1) + ty + j * _LR], bias, oc, p))


#: lane/cnn-apple2: im2col one thread per (row, channel) (`im2col_taps_at`).
# TOMBSTONE: MOJOLEARN_XCNN_NO_IM2COL_TAPS (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_XCNN_NO_IM2COL_TAPS.patch


def _im2col(
    ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], mut cols: DeviceBuffer[DType.float32],
    mut dp: DeviceBuffer[DType.int32], rows: Int, ckk: Int, C: Int,
) raises:
    launch[im2col_taps_at](ctx, fp(dx), fp(cols), fp(cols), fp(cols), ip(dp), ip(dp), rows * C)


# lane/cnn-apple2: THE DIRECT FIRST-LAYER CONVOLUTION. Where k = C*KH*KW is
# ONE leaf of at most DC_MAXK words (P == 1; the first block's 27), each
# output cell of y2 = cols . W^T is the contract's serial chain: acc from
# +0.0, `rtf_mul_add(ftz(a_p), ftz(w_p), acc)` for p ascending (the exact
# step the pinned GEMM runs on every window it does not admit), then the
# stored ftz. One thread per output row keeps its k taps in registers (the
# im2col words, stored to cols only when the backward reads them) and the
# weights sit flushed in threadgroup memory; the NCHW store is
# `conv_out_val` of that cell. No GEMM launch, no y2 round trip, no
# conv_out launch.
# TOMBSTONE: MOJOLEARN_XCNN_NO_DIRECT_CONV (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_XCNN_NO_DIRECT_CONV.patch
#: Apple since lane/cnn-apple2; NVIDIA and AMD since nr-small D6
#: (2026-10-04, roadmap D6 / review "ALREADY WRITTEN, gated"): the cell is
#: the pinned contract's one-leaf chain on every column (k <= DC_MAXK is one
#: leaf; the leaf bound is 128, DC_MAXK = 32 is the register staging of the
#: taps), and the kernel uses only `barrier()` over threadgroup memory, so
#: the words are the GEMM path's. Needs the NV/AMD ID check.
#: IDENTICAL only on NV/AMD.
# TOMBSTONE: MOJOLEARN_IDN_DIRECT_CONV_NVAMD_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_DIRECT_CONV_NVAMD_OFF.patch
comptime DIRECT_CONV_NVAMD = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
comptime DIRECT_CONV = (
    TARGET_COLUMN == COLUMN_APPLE
    or (DIRECT_CONV_NVAMD and (TARGET_COLUMN == COLUMN_NVIDIA or TARGET_COLUMN == COLUMN_AMD))
) and not NEURAL_GEMM_EXPERIMENT_ENABLED
comptime DC_MAXK = 32
comptime DC_MAXW = 2048  # 8 KB of threadgroup memory: four blocks fit a core
comptime DC_TPB = 256


def direct_conv_kernel(x: FP, w: FP, bias: FP, cols: FP, yconv: FP, p: IP, rows_in: Int32, save_cols: Int32, relu_out: FP, fuse_relu: Int32):
    var wsh = stack_allocation[DC_MAXW, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var C = _gp(p, CP_C); var H = _gp(p, CP_H); var W = _gp(p, CP_W)
    var KH = _gp(p, CP_KH); var KW = _gp(p, CP_KW)
    var OH = _gp(p, CP_OH); var OW = _gp(p, CP_OW); var OC = _gp(p, CP_OC)
    var ckk = C * KH * KW
    var t = tid
    while t < OC * ckk:
        wsh[t] = ftz(w.unsafe_load(t))
        t += DC_TPB
    barrier()
    var r = Int(block_idx.x) * DC_TPB + tid
    if r >= Int(rows_in):
        return
    var S = OH * OW
    var n = Int(UInt32(r) // UInt32(S))
    var rem = r - n * S
    var oh = Int(UInt32(rem) // UInt32(OW))
    var ow = rem - oh * OW
    var h0 = oh * _gp(p, CP_SH) - _gp(p, CP_PH)
    var w0 = ow * _gp(p, CP_SW) - _gp(p, CP_PW)
    var DH = _gp(p, CP_DH); var DW = _gp(p, CP_DW)
    var a = Array[Float32, DC_MAXK](fill=Float32(0))
    var q = 0
    for c in range(C):
        for kh in range(KH):
            var h = h0 + kh * DH
            for kw in range(KW):
                var ww = w0 + kw * DW
                var v = Float32(0)
                if h >= 0 and h < H and ww >= 0 and ww < W:
                    v = ftz(x.unsafe_load(((n * C + c) * H + h) * W + ww))
                a[q] = v
                if save_cols != 0:
                    cols.unsafe_store(r * ckk + q, v)
                q += 1
    for oc in range(OC):
        var acc = Float32(0)
        var wb = oc * ckk
        comptime for qq in range(DC_MAXK):
            if qq < ckk:
                acc = rtf_mul_add(a[qq], wsh[wb + qq], acc)
        var out_index = (n * OC + oc) * S + rem
        var value = conv_out_val(ftz(acc), bias, oc, p)
        yconv.unsafe_store(out_index, value)
        if fuse_relu != 0:
            relu_out.unsafe_store(out_index, relu_val(ftz(value)))


# NI12, THE IMPLICIT CONVOLUTION (lane gap-gemm-layers, 2026-10-08; plan
# plan gaps-2026-10-08 (git history) section 8). `y2 = cols . W^T` under profile
# mojolearn.identical.gemm.fp32.v1 WITHOUT the cols matrix: the A tile is
# gathered from x by the im2col index arithmetic (`im2col_val`'s word, the
# same +0.0 for a padded tap, flushed as loaded), so the N*OH*OW x C*KH*KW
# scratch (462 MB at the resnet-block shape) is never written or read.
# Every output cell is the contract's cell: leaves of `contract_partition(k)`
# over k = C*KH*KW in (c, kh, kw) order, `rtf_mul_add(ftz(a), ftz(b), acc)`
# ascending inside a leaf from +0.0, the leaf partial `ftz(acc)` pushed on the
# contract's balanced tree (`_fold_push_local`, the tuned kernel's stack in
# thread-local memory), the root `ftz`'d and stored through `conv_out_val`.
# So the words equal im2col + `identical_gemm_into` on every column: bits do
# not move. The tile is the register tile of sequence/moe_reg.mojo: a block
# 64 rows x 64 channels, 256 threads, 4 x 4 cells a thread, the operands
# staged 16 taps at a time (two transposed, padded pages: 2 x 16 x 65 words,
# 8.3 KB), so a slab step is 8 page reads for 16 fmas instead of 2 reads per
# fma (the 8 x 16 one-cell-per-thread tile this replaces). Staging maps each
# thread to ONE row of the tile for its whole life (the row's (n, oh, ow) and
# the x base are decoded once) and to 4 taps per slab (one (c, kh, kw) decode
# each); a warp's 32 threads read 32 consecutive rows of one tap, which are
# consecutive x words along ow. A slab never straddles a leaf: the page loop
# runs inside the leaf loop and the tail slab runs its `cnt` taps only.
# Masked rows (past N*OH*OW) and channels (past OC) stage +0.0 and are never
# stored; every thread reaches every barrier.
# The backward's weight gradient `dW = g^T . cols` (k = the N*OH*OW rows) is
# the same idea in split-k form (`implicit_wgrad_leaf_kernel`): one block per
# (64 x 64 output tile, logical leaf) writes the leaf partial `ftz(acc)` to
# the workspace at `ws[t * mn + cell]` (contract 7.2.2's leaf-major layout),
# and the fold is the GEMM's own `identical_gemm_fold_kernel[True]` /
# `identical_gemm_fold_stack_kernel`, exactly `_launch_split`'s two launches,
# so dW's words equal `device_gemm(..., OP_TN)`'s on the materialized cols.
# Under this switch the backward never builds cols either (the input
# gradient keeps `dcols = g . W` + col2im, whose fold order is col2im's).
# The IDENTICAL default since 2026-10-09 (bits equal; conv2d NV 0.74x / AMD
# 0.69x, resnet-block NV 0.74x / AMD 0.70x, see NI12_IMPLICIT_CONV above), per
# layer by the fill rule (ni12_implicit_layer).
comptime NI12_TM = 64
comptime NI12_TN = 64
comptime NI12_KS = 16
comptime NI12_THREADS = 256
#: threads along each tile axis (NI12_THREADS = NI12_RS * NI12_RS), cells a thread per axis
comptime NI12_RS = 16
comptime NI12_RC = 4
#: padded page row stride (the pages are written transposed: no bank conflicts)
comptime NI12_TMP = NI12_TM + 1
comptime NI12_TNP = NI12_TN + 1
comptime NI12_NCELL = NI12_RC * NI12_RC
#: half a tile axis: the least live channels / taps a layer needs to run implicit (ni12_implicit_layer)
comptime NI12_FILL_MIN = NI12_TN // 2


@always_inline
def ni12_implicit_layer(OC: Int, ckk: Int) -> Bool:
    """Whether a conv layer with OC output channels over ckk = C*KH*KW taps
    runs the implicit conv (forward and weight gradient) or the materialized
    cols (direct conv / im2col + GEMM). One decision per layer, read by the
    forward, the backward and the tape's save sizing alike (the fill rule, see the verdict above NI12_IMPLICIT_CONV)."""
    comptime if not NI12_IMPLICIT_CONV:
        return False
    return OC >= NI12_FILL_MIN and ckk >= NI12_FILL_MIN


@always_inline
def _ni12_udiv(a: Int, b: Int) -> Int:
    """Unsigned 32-bit quotient (the indices are below 2^31)."""
    return Int(UInt32(a) // UInt32(b))


def implicit_conv_kernel(
    x: FP, w: FP, bias: FP, yconv: FP, p: IP, rows_in: Int32,
    leaf_in: Int32, count_in: Int32, relu_out: FP, fuse_relu: Int32,
):
    """yconv[n, oc, oh, ow] = conv_out_val(cell(row, oc)) with the cols
    operand gathered from x; a block 64 rows x 64 channels of one leaf
    sequence, 4 x 4 cells a thread. `leaf_in`, `count_in` are
    `contract_partition(C*KH*KW)` and nothing else."""
    var atile = stack_allocation[NI12_KS * NI12_TMP, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var btile = stack_allocation[NI12_KS * NI12_TNP, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var tr = tid // NI12_RS
    var tc = tid - tr * NI12_RS
    var row0 = Int(block_idx.x) * NI12_TM
    var col0 = Int(block_idx.y) * NI12_TN
    var rows = Int(rows_in)
    var C = _gp(p, CP_C); var H = _gp(p, CP_H); var W = _gp(p, CP_W)
    var KH = _gp(p, CP_KH); var KW = _gp(p, CP_KW)
    var OH = _gp(p, CP_OH); var OW = _gp(p, CP_OW); var OC = _gp(p, CP_OC)
    var SH = _gp(p, CP_SH); var SW = _gp(p, CP_SW)
    var PH = _gp(p, CP_PH); var PW = _gp(p, CP_PW)
    var DH = _gp(p, CP_DH); var DW = _gp(p, CP_DW)
    var KK = KH * KW
    var ckk = C * KK
    var S = OH * OW
    # staging: this thread owns tile row `srow` (= tid % 64) for 4 taps
    # `page + skk + 4 l` of every slab (q = tid + 256 l over the 16 x 64 page)
    var srow = tid - (tid // NI12_TM) * NI12_TM
    var skk = tid // NI12_TM
    var grow = row0 + srow
    var slive = grow < rows
    var sxb = 0
    var sh0 = 0
    var sw0 = 0
    if slive:
        var n = _ni12_udiv(grow, S)
        var rem = grow - n * S
        var oh = _ni12_udiv(rem, OW)
        var ow = rem - oh * OW
        sxb = n * C * H * W
        sh0 = oh * SH - PH
        sw0 = ow * SW - PW
    # B staging: this thread owns tap `page + sbk` of 4 channels `col0 + sboc
    # + 16 l` (q = tid + 256 l over the 64 x 16 page, taps fastest: 16
    # consecutive words of one W row per 16 threads)
    var sboc = tid // NI12_KS
    var sbk = tid - sboc * NI12_KS
    var fl = stack_allocation[TUNED_FOLD_SLOTS * NI12_NCELL, Scalar[DType.float32]]()
    var occ = 0
    var leaf = Int(leaf_in)
    for t in range(Int(count_in)):
        var lo = t * leaf
        var hi = min(lo + leaf, ckk)
        var acc = SIMD[DType.float32, NI12_NCELL](0.0)
        var page = lo
        while page < hi:
            var cnt = min(NI12_KS, hi - page)
            comptime for l in range(NI12_RC):
                var k_a = skk + NI12_RC * l
                var av = Float32(0.0)
                if slive and k_a < cnt:
                    var kk = page + k_a
                    var c = _ni12_udiv(kk, KK)
                    var t2 = kk - c * KK
                    var kh = _ni12_udiv(t2, KW)
                    var kw = t2 - kh * KW
                    var h = sh0 + kh * DH
                    var wv = sw0 + kw * DW
                    if h >= 0 and h < H and wv >= 0 and wv < W:
                        av = ftz(x.unsafe_load(sxb + (c * H + h) * W + wv))
                atile[k_a * NI12_TMP + srow] = av
            comptime for l in range(NI12_RC):
                var boc = sboc + NI12_RS * l
                var soc = col0 + boc
                var bv = Float32(0.0)
                if soc < OC and sbk < cnt:
                    bv = ftz(w.unsafe_load(soc * ckk + page + sbk))
                btile[sbk * NI12_TNP + boc] = bv
            barrier()
            if cnt == NI12_KS:
                comptime for i in range(NI12_KS):
                    var av = Array[Float32, NI12_RC](fill=Float32(0.0))
                    var bv = Array[Float32, NI12_RC](fill=Float32(0.0))
                    comptime for c in range(NI12_RC):
                        av[c] = atile[i * NI12_TMP + tr + NI12_RS * c]
                        bv[c] = btile[i * NI12_TNP + tc + NI12_RS * c]
                    comptime for a in range(NI12_RC):
                        comptime for b in range(NI12_RC):
                            acc[a * NI12_RC + b] = rtf_mul_add(av[a], bv[b], acc[a * NI12_RC + b])
            else:
                for i in range(cnt):
                    var av = Array[Float32, NI12_RC](fill=Float32(0.0))
                    var bv = Array[Float32, NI12_RC](fill=Float32(0.0))
                    comptime for c in range(NI12_RC):
                        av[c] = atile[i * NI12_TMP + tr + NI12_RS * c]
                        bv[c] = btile[i * NI12_TNP + tc + NI12_RS * c]
                    comptime for a in range(NI12_RC):
                        comptime for b in range(NI12_RC):
                            acc[a * NI12_RC + b] = rtf_mul_add(av[a], bv[b], acc[a * NI12_RC + b])
            barrier()
            page += NI12_KS
        # 5d: the leaf partial as written, on the contract's tree.
        var part = SIMD[DType.float32, NI12_NCELL](0.0)
        comptime for e in range(NI12_NCELL):
            part[e] = ftz(acc[e])
        _ = _fold_push_local[NI12_NCELL, TUNED_FOLD_SLOTS](fl, occ, part)
    var out = _fold_drain_local[NI12_NCELL, TUNED_FOLD_SLOTS](fl, occ)
    comptime for a in range(NI12_RC):
        var row = row0 + tr + NI12_RS * a
        if row < rows:
            var n = _ni12_udiv(row, S)
            var rem = row - n * S
            comptime for b in range(NI12_RC):
                var oc = col0 + tc + NI12_RS * b
                if oc < OC:
                    var out_index = (n * OC + oc) * S + rem
                    var value = conv_out_val(ftz(out[a * NI12_RC + b]), bias, oc, p)
                    yconv.unsafe_store(out_index, value)
                    if fuse_relu != 0:
                        relu_out.unsafe_store(out_index, relu_val(ftz(value)))


@always_inline
def _gp(p: IP, k: Int) -> Int:
    return Int(p.unsafe_load(k))


def _tiled_grid(N: Int, S: Int, OC: Int) -> Tuple[Int, Int, Int]:
    return ((S + _LT - 1) // _LT, (OC + _LT - 1) // _LT, N)


def _apple_tn_candidates(m: Int, n: Int, k: Int, default: Int) -> List[Int]:
    """The weight/bias-gradient (OP_TN) plans that were ever competitive on
    an Apple GPU at the x_cnn shapes (lane/cnn-apple sweeps)."""
    var cand = List[Int]()
    cand.append(default)
    if n == 1:
        cand.append(PLAN_SPLIT_16_1X1)
        if m * n <= 4096 and identical_gemm_splitk_fits(m, n, k):
            cand.append(PLAN_SPLITK)
        # TOMBSTONE: MOJOLEARN_XCNN_NO_MMA_SPLIT (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
        # Restore: git apply experiments/removed/MOJOLEARN_XCNN_NO_MMA_SPLIT.patch
        if apple_mma_applies(m, n, k):
            cand.append(PLAN_APPLE_MMA_SPLIT)
    else:
        cand.append(PLAN_SPLIT_16_1X1)
        if n >= 64:
            cand.append(PLAN_TUNED_32_2X2)
            if apple_mma_applies(m, n, k):
                cand.append(PLAN_APPLE_MMA)
        # lane/cnn-apple2: the simdgroup matrix kernel over leaf groups
        # (the weight gradient's long k on grid.y).
        if n >= 8 and apple_mma_applies(m, n, k):
            cand.append(PLAN_APPLE_MMA_SPLIT)
            if m >= 64 and n >= 64:
                cand.append(PLAN_APPLE_MMA_SPLIT_BIG)
    return cand^


def _apple_tuned_plan(
    ctx: DeviceContext, mut c: DeviceBuffer[DType.float32], mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32], m: Int, n: Int, k: Int, op: Int, cand: List[Int],
) raises -> Int:
    """The fastest of `cand` for this shape and orientation on this device,
    timed once (one run each, after a wait for the entry's earlier work) and
    cached for the process. In IDENTICAL every candidate writes the same
    words into `c` (contract 6.1); in FAST the candidates are the same
    leaves and fold on different units (the FAST tier's plan choice)."""
    var s = _slots()
    var i = 0
    while i + 4 < len(s[].tuned):
        if s[].tuned[i] == m and s[].tuned[i + 1] == n and s[].tuned[i + 2] == k and s[].tuned[i + 3] == op:
            return s[].tuned[i + 4]
        i += 5
    var need = 0
    for j in range(len(cand)):  # small-loop(cand: GEMM plan candidates, a handful): largest workspace over the plans
        need = max(need, identical_gemm_workspace_floats(m, n, k, cand[j]))
    var wp = ws(ctx, GEMM_WS_SLOT, need)
    ctx.synchronize()
    var best = cand[0]
    var best_ns = perf_counter_ns()  # replaced by the first candidate
    for j in range(len(cand)):
        # lane/cnn-apple2: one untimed run first, so a candidate's first-use
        # cost (its pipeline) does not decide against it
        identical_gemm_with_plan(ctx, c, a, b, wp, m, n, k, op, cand[j])
        ctx.synchronize()
        var t0 = perf_counter_ns()
        identical_gemm_with_plan(ctx, c, a, b, wp, m, n, k, op, cand[j])
        ctx.synchronize()
        var dt = perf_counter_ns() - t0
        if j == 0 or dt < best_ns:
            best_ns = dt
            best = cand[j]
    _ = wp^
    s[].tuned.append(m)
    s[].tuned.append(n)
    s[].tuned.append(k)
    s[].tuned.append(op)
    s[].tuned.append(best)
    return best


def device_gemm(
    ctx: DeviceContext, mut c: DeviceBuffer[DType.float32], mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32], m: Int, n: Int, k: Int, op: Int,
) raises:
    """`C = op(A) . op(B)` under mojolearn.identical.gemm.fp32.v1, full FP32
    in both tiers (allow_vendor=False: the NVIDIA vendor route is TF32).
    Asynchronous: the entry's own synchronize ends it."""
    # lane max-kernels-ab (Andrew, 2026-12-08: MAX's matmul for every fp32 product of `fast`): in a `fast` build on
    # NVIDIA and AMD every CNN contraction, the weight and bias gradients' named TN plans below included, goes to
    # the neural entry, whose matrix-units route runs MAX's matmul (gemm/fast_matrix_units.mojo, decision and owed
    # rows beside GEMM_FAST_MAX_MATMUL); the workspace slot holds the TN transpose of A. Not compiled in an
    # identical build, on Apple or on the host; -D MOJOLEARN_GEMM_FAST_MAX_MATMUL_OFF restores the lines below.
    comptime if GEMM_FAST_MAX_MATMUL:
        var wq = ws(ctx, GEMM_WS_SLOT, max(identical_gemm_workspace_max_floats(m, n, k), m * k if op == OP_TN else 0))
        identical_gemm_into[False](ctx, c, a, b, wq, m, n, k, op)
        _ = wq^
        return
    # Neural experiment arms own every contraction, including small TN and
    # direct-convolution bypasses. Host selects the same arithmetic profile.
    if NEURAL_GEMM_EXPERIMENT_ENABLED:
        var wp = ws(ctx, GEMM_WS_SLOT, identical_gemm_workspace_max_floats(m, n, k))
        identical_gemm_into[False](ctx, c, a, b, wp, m, n, k, op)
        _ = wp^
    # (the NI02 stream_all pre-check, identical_gemm_streaming_applies, was deleted 2026-10-08 with that grid
    # ge123e6f9 loser arm; recoverable at main bc10b8b56)
    # DEVIATION 5718: the shipped dispatcher (`identical_gemm_into`, the plan
    # `choose_gemm_plan` picks) on a cached workspace, instead of
    # `identical_gemm`'s allocate, run, synchronize and free per call.
    # The weight and bias gradients (OP_TN, a small m x n output over the
    # N*OH*OW rows) name their split plan: the dispatcher's SPLIT 16x16 and,
    # on NVIDIA, the long-k group rule's own workspace and wait were 2x to 7x
    # slower on the RTX 4090 at the CNNClassifier and Conv2d shapes, bits
    # equal on every plan (the forced-plan sweep).
    # A plan is the EXECUTION plan: the partition and fold come from `k`.
    # No floor on `k`, so the lane checks' small fixtures take this path on
    # every column too.
    if op == OP_TN and m * n <= 65536:
        var plan = PLAN_SPLIT_64_4X4 if (m >= 64 and n >= 64) else PLAN_SPLIT_32_2X2
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and TARGET_COLUMN == COLUMN_APPLE:
            # DEVIATION 5720 (lane/cnn-apple, forced-plan sweeps, every plan
            # bit-equal, tools/apple_speed_cnn/gemm_plans.mojo): on Apple the
            # fastest weight/bias-gradient plan depends on the GPU's size.
            # The M4 (10 cores) wants the simdgroup matrix or the 32x32
            # register tile (64 x 576 x 262144: SPLIT 64x64 130.6, MMA 52.4
            # ms; 64 x 288 x 65536: 24.0 vs TUNED 32x32 11.0 ms); the M3
            # Ultra wants the split plans (the same two: 26.6 vs 68.6 ms and
            # 4.4 vs 9.3 ms). So the plan is MEASURED once per shape per
            # process among the plans that were ever competitive and cached
            # (`_apple_tuned_plan`). Execution plan only: the partition and
            # the fold come from `k`, so every candidate stores the same bits.
            plan = _apple_tuned_plan(ctx, c, a, b, m, n, k, op, _apple_tn_candidates(m, n, k, plan))
        comptime if APPLE_FAST_TUNE:
            # lane/cnn-apple2: the FAST tier measures the same candidates,
            # the simdgroup matrix plans among them (APPLE_MMA_FAST)
            plan = _apple_tuned_plan(ctx, c, a, b, m, n, k, op, _apple_tn_candidates(m, n, k, plan))
        var wp = ws(ctx, GEMM_WS_SLOT, identical_gemm_workspace_floats(m, n, k, plan))
        identical_gemm_with_plan(ctx, c, a, b, wp, m, n, k, op, plan)
        _ = wp^
        return
    comptime if APPLE_FAST_TUNE or APPLE_NT_TUNE:
        # lane/cnn-apple2: FAST on Apple has no simdgroup matrix plan in the
        # shipped dispatcher (it is IDENTICAL's), and neither tier's
        # dispatcher takes it for a one-leaf ragged k (the first block's
        # k = 27); where it applies, time it against the dispatcher's pick
        # once per shape.
        if m >= 8 and n >= 8 and apple_mma_applies_one_leaf(m, n, k):
            var fc = List[Int]()
            fc.append(choose_gemm_plan(m, n, k))
            if fc[0] != PLAN_APPLE_MMA:
                fc.append(PLAN_APPLE_MMA)
            var fplan = _apple_tuned_plan(ctx, c, a, b, m, n, k, op, fc)
            var fw = ws(ctx, GEMM_WS_SLOT, identical_gemm_workspace_max_floats(m, n, k))
            identical_gemm_with_plan(ctx, c, a, b, fw, m, n, k, op, fplan)
            _ = fw^
            return
    var w = ws(ctx, GEMM_WS_SLOT, identical_gemm_workspace_max_floats(m, n, k))
    identical_gemm_into[False](ctx, c, a, b, w, m, n, k, op)
    _ = w^


# ------------------------------------------------------------------ host I/O
# DEVIATION 5716 (phase d, 2026-09-27): the binding hands the device entries
# the caller's HOST ADDRESSES and they copy straight between those and the
# device, once each way. Before, every array made five host copies around one
# transfer (read_f32 into a List, a copy inside upload_f32, the pinned
# staging buffer, an element-by-element append out of it, copy_f32 into the
# caller's array): measured on the RTX 4090 at N 256, 64x32x32, the
# forward's two transfers cost 30 ms against 2.9 ms of kernels. Copies only:
# no value is touched, so neither tier's bits move. Every `*_into` entry
# enqueues its uploads, kernels and downloads on the one in-order context and
# synchronizes ONCE before its buffers drop (`[[mojo-buffer-freed-at-last-use]]`:
# the trailing `_ = buf^` lines keep them alive past that wait). The caller's
# arrays stay alive for the whole call (the binding holds them).


def up(ctx: DeviceContext, src: FP, n: Int) raises -> DeviceBuffer[DType.float32]:
    """A device copy of `n` floats at host address `src` (no staging copy)."""
    var buf = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
    if n > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=src)
    return buf^


def up_i(ctx: DeviceContext, src: IP, n: Int) raises -> DeviceBuffer[DType.int32]:
    var buf = ctx.enqueue_create_buffer[DType.int32](n if n > 0 else 1)
    if n > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=src)
    return buf^


def down(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], dst: FP, n: Int) raises:
    """The first `n` floats of `buf` into host address `dst`, through THE
    ONE download (`core/staged_download.mojo::download_f32_into`: two pooled
    pinned stages and a chunk pipeline from DOWNLOAD_STAGE_MIN floats, the
    raw host-pointer copy below it). It waits inside, so every work item
    enqueued before it has finished when it returns.
    lane gap-neural-overhead2 (2026-10-02): was a raw `enqueue_copy` into
    the caller's pageable memory per call. Copies only: no bit moves."""
    if n <= 0:
        return
    var b = view(ctx, FP(unsafe_from_address=Int(buf.unsafe_ptr())), len(buf))
    download_f32_into[_XCNN_STAGE_POOL](ctx, b, n, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(dst)))
    _ = b^


def down_i(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], dst: IP, n: Int) raises:
    """`down` for 4-byte integer words: the same bytes through the same
    staged download (a float view of the integer storage; nothing is
    converted)."""
    if n <= 0:
        return
    var b = view(ctx, FP(unsafe_from_address=Int(buf.unsafe_ptr())), len(buf))
    download_f32_into[_XCNN_STAGE_POOL](
        ctx, b, n, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(dst))
    )
    _ = b^


# ------------------------------------------------ workspace + resident arrays
# DEVIATION 5718 (phase 4, IDENTICAL speed, 2026-09-27). Measured on the RTX
# 4090 (the block backward at N 256, 64x64x32x32): freeing an entry's
# eighteen device buffers took 12.3 ms and allocating them 1.2 ms, against
# 9.2 ms of kernels; in CNNClassifier's step every activation also crossed
# PCIe two or three times. Two changes, both plumbing:
# - THE WORKSPACE: an entry's device buffers are views of per-slot buffers
#   cached for the process (`ws`), grown when a call needs more. Every entry
#   synchronizes before it returns and uses each slot once, so no two live
#   views of one entry share a slot and no entry sees another's.
# - RESIDENT ARRAYS: `res_alloc` hands the caller a device address it keeps
#   between entries; the `[resident=True]` form of an entry reads and writes
#   those addresses in place of uploading and downloading host arrays. The
#   CPU twin's resident arrays are host allocations and its resident entries
#   are its ordinary ones.
# Neither changes a kernel, a GEMM plan choice, an operand, or the order of
# anything: the same launches on the same values. Neither tier's bits move.


def _slots() raises -> UnsafePointer[_CnnContext, MutAnyOrigin]:
    return X_CNN_CONTEXT.get_or_create_ptr().unsafe_origin_cast[MutAnyOrigin]()


def view(ctx: DeviceContext, p: FP, n: Int) raises -> DeviceBuffer[DType.float32]:
    """A non-owning device buffer over `n` floats at device address `p`."""
    return DeviceBuffer[DType.float32](ctx, p, n if n > 0 else 1, owning=False)


def view_i(ctx: DeviceContext, p: IP, n: Int) raises -> DeviceBuffer[DType.int32]:
    return DeviceBuffer[DType.int32](ctx, p, n if n > 0 else 1, owning=False)


#: The pinned GEMM's workspace; every entry's other slots are below it.
comptime GEMM_WS_SLOT = 31


def ws(ctx: DeviceContext, slot: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """Workspace slot `slot` as `n` floats (at least 1)."""
    var need = n if n > 0 else 1
    var s = _slots()
    while len(s[].ws) <= slot:
        s[].ws.append(ctx.enqueue_create_buffer[DType.float32](1))
    if len(s[].ws[slot]) < need:
        # the old buffer may still be read by work enqueued earlier in this
        # entry (the GEMM workspace slot serves every GEMM of an entry)
        ctx.synchronize()
        s[].ws[slot] = ctx.enqueue_create_buffer[DType.float32](need)
    return view(ctx, s[].ws[slot].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), need)


def ws_i(ctx: DeviceContext, slot: Int, n: Int) raises -> DeviceBuffer[DType.int32]:
    """Workspace slot `slot` as `n` Int32 words (the same 4-byte storage)."""
    var b = ws(ctx, slot, n)
    return view_i(ctx, b.unsafe_ptr().bitcast[Int32]().unsafe_origin_cast[MutAnyOrigin](), n)


#: lane idn-cnn-resident (2026-10-04): THE DEVICE ONES VECTOR. The bias
#: gradient is the pinned GEMM's fold of G against a vector of ones; every
#: backward filled that vector again (a launch over the rows, or a fill).
#: IDENTICAL now keeps one resident vector of 1.0f words in its own
#: workspace slot, filled when it first grows to a size and read by every
#: later backward. The same operand words into the same GEMM: no bit moves.
# TOMBSTONE: MOJOLEARN_XCNN_ONES_CACHE_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_XCNN_ONES_CACHE_OFF.patch
from autograd.neural_fast_nvamd import NF_ONES_CACHE  # lane fast-2-neural: the NVIDIA/AMD `fast` set takes this route too
comptime ONES_CACHE = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or NF_ONES_CACHE)
comptime ONES_WS_SLOT = 30


#: nr-small D8 (2026-10-04): THE BIAS GRADIENT AS A COLUMN FOLD. gb[oc] =
#: sum over the rows of G[row, oc] was the pinned GEMM (OP_TN, n = 1)
#: against the ones vector, on a split plan sized for a matrix. It is now
#: two launches that ARE that GEMM's cell: one thread per (leaf, oc) runs
#: `_rtf_leaf_partial` (the contract's leaf, the exact rtf step, against the
#: same ones words), then one thread per oc pushes the leaf partials in
#: order through `_fold_push` / `_fold_drain` (the contract's tree) and
#: stores ftz of the root: `_rtf_cell`'s arithmetic, which every plan equals
#: (contract 7), with the partition from `contract_partition(k)` alone. Same
#: bits on every column (the host keeps its pinned host GEMM). Needs the
#: NV/AMD ID check. IDENTICAL, NVIDIA and AMD
#: (Apple keeps its measured plan pick; `_rtf_leaf_partial` is not inlined).
# TOMBSTONE: MOJOLEARN_IDN_XCNN_BIAS_FOLD_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_XCNN_BIAS_FOLD_OFF.patch
comptime XCNN_BIAS_FOLD = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and TARGET_COLUMN != COLUMN_APPLE
comptime BIAS_WS_SLOT = 29
comptime BIAS_TPB = 128


def put[resident: Bool](ctx: DeviceContext, slot: Int, src: FP, n: Int) raises -> DeviceBuffer[DType.float32]:
    """An entry's input: the resident array itself, or host `src` copied into slot `slot`."""
    comptime if resident:
        return view(ctx, src, n)
    var b = ws(ctx, slot, n)
    if n > 0:
        ctx.enqueue_copy(dst_buf=b, src_ptr=src)
    return b^


def put_i[resident: Bool](ctx: DeviceContext, slot: Int, src: IP, n: Int) raises -> DeviceBuffer[DType.int32]:
    comptime if resident:
        return view_i(ctx, src, n)
    var b = ws_i(ctx, slot, n)
    if n > 0:
        ctx.enqueue_copy(dst_buf=b, src_ptr=src)
    return b^


# lane fb15-sync-counts (2026-11-18): THE PARAMETER-BLOCK CACHE. Every entry
# uploaded its parameter block (a few dozen shape words) on every call: one
# cuMemcpyHtoDAsync (6-11 us of API time on the L40S, plus the runtime's
# capture queries) for words that are the same on every call of a layer
# (global-avgpool infer: 1 of its 1 H2D; batchnorm: 1 of 2; dropout2d: 2 of
# 2). A block is now uploaded once into its own small device buffer and found
# again by its words. Bound: `PRM_CACHE_MAX` blocks of at most
# `PRM_CACHE_WORDS` words; a longer block takes the workspace slot as before.
# A miss in a full cache rewrites the least recently used block: the rewrite
# is stream-ordered after every earlier reader on this one context, and an
# entry uses at most three blocks, so the victim is never one this entry
# already holds. Kernels only read their parameter blocks. No bit moves.
comptime PRM_CACHE_MAX = 32
comptime PRM_CACHE_WORDS = 64

# Resident entries return without their wait (lane fx-rnn-cnn-fit, 2026-11-19; the experiment
# MOJOLEARN_CNN_FAST_OP_NOWAIT, DEFAULT ON since 2026-11-20, A/B round 3 below; the old form, every entry waits,
# is deleted: tombstone below). Every entry ends in `ctx.synchronize()` so that its host uploads and
# downloads are finished and its host arrays may go. The CNN program's ops (autograd/cnn_block_op.mojo: the conv
# block and the head, forward and backward) call the RESIDENT forms from a session that owns every argument as a
# device buffer, shares this one in-order context and reads nothing on the host before its own wait (the fit's one
# sync at the end, a predict's download). There the six waits a training step (2 blocks + head, forward and
# backward; 1,884 in the board's 314-step fit) only stop the host from enqueuing the next launches while the device
# works. Such a caller passes `may_defer` and the entry returns after its last launch.
# What still forces the wait (entry_end): a non-resident form (host arrays in flight), and a parameter block too
# long for the cache (its upload reads the caller's list: prm_block_cached). The cache's own copy of a block is
# read by a queued upload until that upload runs, so a full cache waits before it rewrites a
# victim (_prm_cached). Workspace slots are safe without the wait: the context runs launches in order, so an
# entry's kernels finish before the next entry's launches touch the slot, and `ws` waits before it replaces a
# buffer. The same launches in the same order on the same words: no bit moves.
# General, not a shape: any resident caller on this context may pass it. Rows: algos/cnn-clf fit and predict; a
# neighbouring shape (3 x 32 x 32 images, channels 16, 32) and a non-board model (one block without a pool).
# MODEL (unmeasured): 6 waits x 20-50 us of a 0.56 ms step.
# A/B round 2, 2026-11-19 (lane fx-verdicts4; NVIDIA L40S host bd9c355c19c0, wheel 0c68d6cd27 and its B set, base and
# arm in one pod job, tag nvc-ab-20261119T154232Z-0642a5; digests and quality equal). Base -> arm ms: cnn-clf fit 208.9
# -> 166.9 (0.80), infer 11.85 -> 11.96 (1.01); driver CNNClassifier.fit channels [16, 32] 365.4 -> 313.0 (0.86), [24]
# 240.4 -> 206.7 (0.86). NOT A VERDICT: the harness bound no worker to a NUMA node on that pod and the board pair ran
# on different nodes (base node 1, arm node 0); the row's other base in the job (node 1) is 187.1, so the row's bases
# are 12 % apart. Every reading is in the arm's favour and the size is the model's; stays opt-in, owed RUN: re-time
# with both workers bound to the GPU's node (the harness fix of lane fx-cagra-taxi), then promote on a same-node pair.
# A/B round 3, 2026-11-20 (lane fx-verdicts5; NVIDIA L40S host 2ef132a6de04, wheel 28a780604c and its B set, base and
# arm back to back in one pod job, tag nvc-ab-20261120T063324Z-c630ad, both workers bound to the GPU's NUMA node 0;
# digests and quality equal). Base -> arm ms: cnn-clf fit 182.28 -> 162.95 (0.894), infer 10.40 -> 10.11 (0.972);
# driver CNNClassifier.fit channels [16, 32] (neighbouring shape) 349.1 -> 309.6 (0.887), one block [24] (non-board
# model) 230.3 -> 204.0 (0.886). PROMOTED: faster on every cell of both rounds, same launches, same bits.
# TOMBSTONE: MOJOLEARN_CNN_FAST_OP_NOWAIT_OFF (removed: decided A/B, the no-wait form won rounds 2 and 3, L40S
# bd9c355c19c0 and 2ef132a6de04, cnn-clf fit 0.80 / 0.894, infer 1.01 / 0.972, digests equal) deleted 2026-11-23 by
# lane/ab-prep-neural; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CNN_FAST_OP_NOWAIT_OFF.patch; record in docs/TOMBSTONES.md.


@always_inline
def prm_block_cached(words: List[Int32]) -> Bool:
    """Whether `put_prm` uploads nothing from the caller's own list for
    this block: the cache holds its copy, or the block is empty."""
    return len(words) <= PRM_CACHE_WORDS


def entry_end(ctx: DeviceContext, resident: Bool, may_defer: Bool, blocks_cached: Bool) raises:
    """The wait that ends an entry. Skipped for a resident call whose caller
    allowed it and whose parameter blocks all came from the cache (see
    above)."""
    # TOMBSTONE: MOJOLEARN_CNN_FAST_OP_NOWAIT_OFF (removed: decided A/B rounds 2+3) deleted 2026-11-23 by lane/ab-prep-neural; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CNN_FAST_OP_NOWAIT_OFF.patch; record in docs/TOMBSTONES.md.
    if resident and may_defer and blocks_cached:
        return
    ctx.synchronize()


def _prm_cached(ctx: DeviceContext, words: List[Int32]) raises -> Int:
    """The device address of a cached block holding `words` (uploaded on a
    miss from the cache's own copy), or 0 when the block is too long for the
    cache."""
    var n = len(words)
    if n == 0 or n > PRM_CACHE_WORDS:
        return 0
    var s = _slots()
    s[].prm_clock += 1
    var victim = -1
    for i in range(len(s[].prm_keys)):  # small-loop(prm cache: at most PRM_CACHE_MAX blocks): lookup by words, no data
        if len(s[].prm_keys[i]) == n:
            var same = True
            for j in range(n):  # small-loop(one parameter block: at most PRM_CACHE_WORDS words)
                if s[].prm_keys[i][j] != words[j]:
                    same = False
                    break
            if same:
                s[].prm_used[i] = s[].prm_clock
                return Int(s[].prm_bufs[i].unsafe_ptr())
        if victim < 0 or s[].prm_used[i] < s[].prm_used[victim]:
            victim = i
    if len(s[].prm_keys) < PRM_CACHE_MAX:
        s[].prm_bufs.append(ctx.enqueue_create_buffer[DType.int32](PRM_CACHE_WORDS))
        s[].prm_keys.append(words.copy())
        s[].prm_used.append(s[].prm_clock)
        victim = len(s[].prm_keys) - 1
    else:
        # an entry that returned without its wait may have left the upload of this victim's words queued
        ctx.synchronize()
        s[].prm_keys[victim] = words.copy()
        s[].prm_used[victim] = s[].prm_clock
    var addr = Int(s[].prm_bufs[victim].unsafe_ptr())
    var b = view_i(ctx, IP(unsafe_from_address=addr), n)
    # the source is the cache's own copy of the words: it lives until this
    # block is the victim of a later miss, after this entry's synchronize
    ctx.enqueue_copy(dst_buf=b, src_ptr=s[].prm_keys[victim].unsafe_ptr())
    _ = b^
    return addr


def put_prm(ctx: DeviceContext, slot: Int, prm: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    """A parameter block on the device: the cached copy of its words
    (`_prm_cached`), or slot `slot` for a block too long for the cache (the
    caller keeps `prm` alive past its synchronize)."""
    var addr = _prm_cached(ctx, prm)
    if addr != 0:
        return view_i(ctx, IP(unsafe_from_address=addr), len(prm))
    var b = ws_i(ctx, slot, len(prm))
    if len(prm) > 0:
        ctx.enqueue_copy(dst_buf=b, src_ptr=prm.unsafe_ptr())
    return b^


def put_hyper(ctx: DeviceContext, slot: Int, h: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    """A float hyperparameter block: the parameter-block cache keyed by its
    4-byte words (the same bytes; nothing is converted), or slot `slot`."""
    if len(h) > 0 and len(h) <= PRM_CACHE_WORDS:
        var words = List[Int32](capacity=len(h))
        var src = h.unsafe_ptr().bitcast[Int32]()
        for i in range(len(h)):  # small-loop(one hyperparameter block: at most PRM_CACHE_WORDS words)
            words.append(src[i])
        var addr = _prm_cached(ctx, words)
        _ = words^
        if addr != 0:
            return view(ctx, FP(unsafe_from_address=addr), len(h))
    var b = ws(ctx, slot, len(h))
    if len(h) > 0:
        ctx.enqueue_copy(dst_buf=b, src_ptr=h.unsafe_ptr())
    return b^


def outb[resident: Bool](ctx: DeviceContext, slot: Int, dst: FP, n: Int) raises -> DeviceBuffer[DType.float32]:
    """An entry's output: the resident array itself, or slot `slot` (downloaded by `fetch`)."""
    comptime if resident:
        return view(ctx, dst, n)
    return ws(ctx, slot, n)


def outb_i[resident: Bool](ctx: DeviceContext, slot: Int, dst: IP, n: Int) raises -> DeviceBuffer[DType.int32]:
    comptime if resident:
        return view_i(ctx, dst, n)
    return ws_i(ctx, slot, n)


def fetch[resident: Bool](ctx: DeviceContext, buf: DeviceBuffer[DType.float32], dst: FP, n: Int) raises:
    comptime if not resident:
        down(ctx, buf, dst, n)


def fetch_i[resident: Bool](ctx: DeviceContext, buf: DeviceBuffer[DType.int32], dst: IP, n: Int) raises:
    comptime if not resident:
        down_i(ctx, buf, dst, n)


#: lane/cnn-apple2: the most freed resident storage kept for reuse (floats;
#: 256 MB).
# TOMBSTONE: MOJOLEARN_XCNN_NO_RES_POOL (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_XCNN_NO_RES_POOL.patch
comptime RES_POOL_MAX_FLOATS = 64 * 1024 * 1024


#: lane neural-io-2 (MOJOLEARN_XCNN_RES_NEW_NOZERO, read
#: ~/mojolearn-evidence/neural-gaps-20261009/read.md section 2, batchnorm2d /
#: dropout2d): `res_alloc` fills every new resident array with +0.0, also the
#: outputs whose every word the op stores (BatchNorm's y and dx, Dropout2d's
#: y and dx): one extra pass of 4 n bytes each (two ~51 MB fills per
#: Dropout2d fit at 64 x 64 x 56 x 56, about 0.12 ms of an L40S's bandwidth
#: plus their launches). `res_alloc_nofill` hands out the same array unfilled
#: for those callers only (`DeviceTensor._new_out` in
#: bindings/mojolearn/_expansion_cnn.py). Every word is written before any read,
#: so no bit moves.
# TOMBSTONE: MOJOLEARN_XCNN_RES_NEW_NOZERO_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_XCNN_RES_NEW_NOZERO_OFF.patch
comptime XCNN_RES_NEW_NOZERO = True
#: lane neural-io-2 (MOJOLEARN_XCNN_RES_FREE_ASYNC): `res_free` waited for the
#: whole queue before it returned an array to the reuse pool, a host round
#: trip per freed tensor (each fit frees its previous y and dx). An array kept
#: in the pool is only handed out again by `res_alloc` on the same one in-order
#: context, so every later use is queued behind every earlier one: the wait
#: ordered nothing. It stays where the array is destroyed (pool over its cap,
#: or no pool). No bit moves.
# TOMBSTONE: MOJOLEARN_XCNN_RES_FREE_ASYNC_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_XCNN_RES_FREE_ASYNC_OFF.patch


def res_alloc(n: Int) raises -> Int:
    """A resident array of `n` floats (4-byte words), zero filled; its device address."""
    return _res_alloc(n, True)


def res_alloc_nofill(n: Int) raises -> Int:
    """`res_alloc` without the +0.0 fill (XCNN_RES_NEW_NOZERO), for an output
    whose every word the op stores."""
    return _res_alloc(n, False)


def _res_alloc(n: Int, fill: Bool) raises -> Int:
    var ctx = cnn_ctx()
    var need = n if n > 0 else 1
    # lane/cnn-apple2: a freed array of at least `need` and at most twice
    # it (the smallest such) instead of a new allocation; zero filled the
    # same way, so the caller sees the same words.
    var s = _slots()
    var pick = -1
    for j in range(len(s[].pool)):  # small-loop(pool: freed resident arrays, under the pool cap): smallest fitting slot search, no data
        var ln = len(s[].pool[j])
        if ln >= need and ln <= 2 * need and (pick < 0 or ln < len(s[].pool[pick])):
            pick = j
    if pick >= 0:
        var pb = s[].pool.pop(pick)
        if fill:
            pb.enqueue_fill(Float32(0))
        var paddr = Int(pb.unsafe_ptr())
        s[].res.append(pb^)
        _ = ctx^
        return paddr
    var b = ctx.enqueue_create_buffer[DType.float32](need)
    if fill:
        b.enqueue_fill(Float32(0))
    # No wait (lane/cnn-apple): the fill is ordered before every later use
    # on the one in-order context, and every host read (res_download) waits.
    var addr = Int(b.unsafe_ptr())
    _slots()[].res.append(b^)
    _ = ctx^
    return addr


def res_free(addr: Int) raises:
    # the array may still be read or written by enqueued work
    var ctx = cnn_ctx()
    var s = _slots()
    for k in range(len(s[].res)):  # small-loop(res: live resident arrays of the session): address lookup, no data
        if Int(s[].res[k].unsafe_ptr()) == addr:
            var b = s[].res.pop(k)
            # keep it for reuse while the pool stays under its cap
            # (its next user is queued behind its earlier uses on this context)
            var held = len(b)
            for j in range(len(s[].pool)):  # small-loop(pool: freed resident arrays, under the pool cap): pool size total for the cap test
                held += len(s[].pool[j])
            if held <= RES_POOL_MAX_FLOATS:
                s[].pool.append(b^)
                _ = ctx^
                return
            # destroyed here: end every queued use of it first
            ctx.synchronize()
            _ = b^
            _ = ctx^
            return
    _ = ctx^
    raise Error("x_cnn: res_free of an address res_alloc did not return")


def res_upload(addr: Int, src: FP, n: Int) raises:
    """n 4-byte words from host `src` into the resident array at `addr`."""
    if n <= 0:
        return
    var ctx = cnn_ctx()
    var b = view(ctx, FP(unsafe_from_address=addr), n)
    ctx.enqueue_copy(dst_buf=b, src_ptr=src)
    ctx.synchronize()
    _ = b^
    _ = ctx^


# TOMBSTONE: x_cnn_res_gather (res_gather, the resident batch row gather; unused: no caller since lane x8, only python/mojolearn/tests/test_x_cnn_repeat.py) deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/XCNN_RES_GATHER.patch


# TOMBSTONE: x_cnn_res_argmax (CNNClassifier.predict's device argmax; the classifier predicts on the x_sequence program executor since lane x8) deleted 2026-11-09 by lane/x8b-cnn-resident-predict; code recoverable at 7c9d9d5575.
# Restore: git apply experiments/removed/X8B_XCNN_RES_ARGMAX.patch


def res_download(addr: Int, dst: FP, n: Int) raises:
    if n <= 0:
        return
    var ctx = cnn_ctx()
    var b = view(ctx, FP(unsafe_from_address=addr), n)
    down(ctx, b, dst, n)
    _ = b^
    _ = ctx^


@always_inline
def lp(mut l: List[Float32]) -> FP:
    """A List's storage as an entry's host address (the List must outlive the call)."""
    return l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def lpi(mut l: List[Int32]) -> IP:
    return l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


# ------------------------------------------------ mixed residency
# lane gap-neural-overhead2 (2026-10-02). Each single-op entry has ONE body,
# the `_m` form, whose array arguments are each EITHER a host address
# (copied in through the entry's workspace slot, or out through `down`) OR
# a resident device address (`res_alloc`'s), bit k of `dev` naming which
# for argument k. With `dev == 0` it is the host entry it always was (the
# `_into` functions below are that call); with resident bits a layer keeps
# an intermediate on the device between entries (MaxPool2d's winners,
# Dropout2d's mask, BatchNorm's input, a BasicBlock's whole chain, a graph
# layer's propagation) instead of downloading it and uploading it again.
# The same kernels, launches, operands and order on the same words: only
# where an argument's bytes live changes, so no bit moves on any column.


@always_inline
def isdev(dev: Int, k: Int) -> Bool:
    return ((dev >> k) & 1) == 1


def m_in(ctx: DeviceContext, slot: Int, addr: Int, n: Int, d: Bool) raises -> DeviceBuffer[DType.float32]:
    """Argument input: the resident array itself, or host `addr` copied into slot `slot`."""
    if d:
        return view(ctx, FP(unsafe_from_address=addr), n)
    var b = ws(ctx, slot, n)
    if n > 0:
        ctx.enqueue_copy(dst_buf=b, src_ptr=FP(unsafe_from_address=addr))
    return b^


def m_in_i(ctx: DeviceContext, slot: Int, addr: Int, n: Int, d: Bool) raises -> DeviceBuffer[DType.int32]:
    if d:
        return view_i(ctx, IP(unsafe_from_address=addr), n)
    var b = ws_i(ctx, slot, n)
    if n > 0:
        ctx.enqueue_copy(dst_buf=b, src_ptr=IP(unsafe_from_address=addr))
    return b^


def m_out(ctx: DeviceContext, slot: Int, addr: Int, n: Int, d: Bool) raises -> DeviceBuffer[DType.float32]:
    """Argument output: the resident array itself, or slot `slot` (downloaded by `m_fetch`)."""
    if d:
        return view(ctx, FP(unsafe_from_address=addr), n)
    return ws(ctx, slot, n)


def m_out_i(ctx: DeviceContext, slot: Int, addr: Int, n: Int, d: Bool) raises -> DeviceBuffer[DType.int32]:
    if d:
        return view_i(ctx, IP(unsafe_from_address=addr), n)
    return ws_i(ctx, slot, n)


def m_fetch(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], addr: Int, n: Int, d: Bool) raises:
    if not d:
        down(ctx, buf, FP(unsafe_from_address=addr), n)


def m_fetch_i(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], addr: Int, n: Int, d: Bool) raises:
    if not d:
        down_i(ctx, buf, IP(unsafe_from_address=addr), n)


@always_inline
def _a(p: FP) -> Int:
    return Int(p)


@always_inline
def _ai(p: IP) -> Int:
    return Int(p)


# ------------------------------------------------------------------ entries


def gemm_m(a: List[Int], dev: Int, m: Int, n: Int, k: Int, op: Int) raises:
    """C (m x n) = op(A) op(B); a = [A, B, C]."""
    var ctx = cnn_ctx()
    var da = m_in(ctx, 0, a[0], m * k, isdev(dev, 0))
    var db = m_in(ctx, 1, a[1], n * k, isdev(dev, 1))
    var dc = m_out(ctx, 2, a[2], m * n, isdev(dev, 2))
    device_gemm(ctx, dc, da, db, m, n, k, op)
    m_fetch(ctx, dc, a[2], m * n, isdev(dev, 2))
    ctx.synchronize()
    _ = da^
    _ = db^
    _ = dc^
    _ = ctx^


def gemm_into(a: FP, b: FP, c: FP, m: Int, n: Int, k: Int, op: Int) raises:
    gemm_m([_a(a), _a(b), _a(c)], 0, m, n, k, op)


# TOMBSTONE: MOJOLEARN_NN14_BOUNDED_IM2COL (DELETE-ARM, EXP:1943 record read, rule e) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_NN14_BOUNDED_IM2COL.expdel2-35-neural.patch


def conv2d_forward_m(a: List[Int], dev: Int, prm: List[Int32]) raises:
    """a = [x, w, bias, out]."""
    var N = Int(prm[CP_N]); var C = Int(prm[CP_C]); var OC = Int(prm[CP_OC])
    var ckk = C * Int(prm[CP_KH]) * Int(prm[CP_KW])
    var rows = N * Int(prm[CP_OH]) * Int(prm[CP_OW])
    var ctx = cnn_ctx()
    var dx = m_in(ctx, 0, a[0], N * C * Int(prm[CP_H]) * Int(prm[CP_W]), isdev(dev, 0))
    var dw = m_in(ctx, 1, a[1], OC * ckk, isdev(dev, 1))
    var dbias = m_in(ctx, 2, a[2], OC, isdev(dev, 2))
    var dp = put_prm(ctx, 3, prm)
    var implicit = ni12_implicit_layer(OC, ckk)
    var cols = ws(ctx, 4, 1 if implicit else rows * ckk)
    var y2 = ws(ctx, 5, 1 if implicit else rows * OC)
    var dout = m_out(ctx, 6, a[3], rows * OC, isdev(dev, 3))
    comptime if CNN_FAST_MAX_CONV:
        _ = _max_conv_relu_on_device(ctx, dx, dw, dbias, dp, cols, y2, dout, rows, OC, ckk, N, C, False, 0, prm)
    else:
        _conv_relu_on_device(ctx, dx, dw, dbias, dp, cols, y2, dout, rows, OC, ckk, N, C, False)
    m_fetch(ctx, dout, a[3], rows * OC, isdev(dev, 3))
    ctx.synchronize()
    _ = dx^
    _ = dw^
    _ = dbias^
    _ = dp^
    _ = cols^
    _ = y2^
    _ = dout^
    _ = ctx^


def conv2d_forward_into(x: FP, w: FP, bias: FP, prm: List[Int32], dst: FP) raises:
    conv2d_forward_m([_a(x), _a(w), _a(bias), _a(dst)], 0, prm)


def _pool_sizes(prm: List[Int32]) -> Tuple[Int, Int]:
    var nc = Int(prm[PP_N]) * Int(prm[PP_C])
    return (nc * Int(prm[PP_H]) * Int(prm[PP_W]), nc * Int(prm[PP_OH]) * Int(prm[PP_OW]))


def maxpool2d_forward_m(a: List[Int], dev: Int, prm: List[Int32]) raises:
    """a = [x, out, idx (int32)]."""
    var sizes = _pool_sizes(prm)
    var no = sizes[1]
    var ctx = cnn_ctx()
    var dx = m_in(ctx, 0, a[0], sizes[0], isdev(dev, 0))
    var dp = put_prm(ctx, 1, prm)
    var dout = m_out(ctx, 2, a[1], no, isdev(dev, 1))
    var di = m_out_i(ctx, 3, a[2], no, isdev(dev, 2))
    # TOMBSTONE: MOJOLEARN_IDN_GPOOL_WARP (noise/NV spike, bits changed on global-avgpool) deleted 2026-10-11 by f5aafae7f; code recoverable at f5aafae7f^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_GPOOL_WARP.patch
    launch[maxpool_fwd_at](ctx, fp(dx), fp(dout), fp(dout), fp(dout), ip(di), ip(dp), no)
    m_fetch(ctx, dout, a[1], no, isdev(dev, 1))
    m_fetch_i(ctx, di, a[2], no, isdev(dev, 2))
    ctx.synchronize()
    _ = dx^
    _ = dp^
    _ = dout^
    _ = di^
    _ = ctx^


def maxpool2d_forward_into(x: FP, prm: List[Int32], dst: FP, idx_out: IP) raises:
    maxpool2d_forward_m([_a(x), _a(dst), _ai(idx_out)], 0, prm)


def maxpool2d_forward_device(x: List[Float32], prm: List[Int32], mut idx: List[Int32]) raises -> List[Float32]:
    var no = _pool_sizes(prm)[1]
    var sx = x.copy()
    var out = List[Float32](length=no, fill=Float32(0))
    idx = List[Int32](length=no, fill=Int32(0))
    maxpool2d_forward_into(lp(sx), prm, lp(out), lpi(idx))
    _ = sx^
    return out^


def maxpool2d_backward_m(a: List[Int], dev: Int, prm: List[Int32]) raises:
    """a = [dout, idx (int32), dx]."""
    var sizes = _pool_sizes(prm)
    var nx = sizes[0]
    var ctx = cnn_ctx()
    var dd = m_in(ctx, 0, a[0], sizes[1], isdev(dev, 0))
    var di = m_in_i(ctx, 1, a[1], sizes[1], isdev(dev, 1))
    var dp = put_prm(ctx, 2, prm)
    var gx = m_out(ctx, 3, a[2], nx, isdev(dev, 2))
    launch[maxpool_bwd_at](ctx, fp(dd), fp(gx), fp(gx), fp(gx), ip(di), ip(dp), nx)
    m_fetch(ctx, gx, a[2], nx, isdev(dev, 2))
    ctx.synchronize()
    _ = dd^
    _ = di^
    _ = dp^
    _ = gx^
    _ = ctx^


def maxpool2d_backward_into(dout: FP, idx: IP, prm: List[Int32], gx_out: FP) raises:
    maxpool2d_backward_m([_a(dout), _ai(idx), _a(gx_out)], 0, prm)


def avgpool2d_forward_m(a: List[Int], dev: Int, prm: List[Int32]) raises:
    """a = [x, out]."""
    var sizes = _pool_sizes(prm)
    var no = sizes[1]
    var ctx = cnn_ctx()
    var dx = m_in(ctx, 0, a[0], sizes[0], isdev(dev, 0))
    var dp = put_prm(ctx, 1, prm)
    var dout = m_out(ctx, 2, a[1], no, isdev(dev, 1))
    # TOMBSTONE: MOJOLEARN_IDN_GPOOL_WARP (noise/NV spike, bits changed on global-avgpool) deleted 2026-10-11 by f5aafae7f; code recoverable at f5aafae7f^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_GPOOL_WARP.patch
    launch[avgpool_fwd_at](ctx, fp(dx), fp(dout), fp(dout), fp(dout), ip(dp), ip(dp), no)
    m_fetch(ctx, dout, a[1], no, isdev(dev, 1))
    ctx.synchronize()
    _ = dx^
    _ = dp^
    _ = dout^
    _ = ctx^


def avgpool2d_forward_into(x: FP, prm: List[Int32], dst: FP) raises:
    avgpool2d_forward_m([_a(x), _a(dst)], 0, prm)


def avgpool2d_forward_device(x: List[Float32], prm: List[Int32]) raises -> List[Float32]:
    var sx = x.copy()
    var out = List[Float32](length=_pool_sizes(prm)[1], fill=Float32(0))
    avgpool2d_forward_into(lp(sx), prm, lp(out))
    _ = sx^
    return out^


def avgpool2d_backward_m(a: List[Int], dev: Int, prm: List[Int32]) raises:
    """a = [dout, dx]."""
    var sizes = _pool_sizes(prm)
    var nx = sizes[0]
    var ctx = cnn_ctx()
    var dd = m_in(ctx, 0, a[0], sizes[1], isdev(dev, 0))
    var dp = put_prm(ctx, 1, prm)
    var gx = m_out(ctx, 2, a[1], nx, isdev(dev, 1))
    launch[avgpool_bwd_at](ctx, fp(dd), fp(gx), fp(gx), fp(gx), ip(dp), ip(dp), nx)
    m_fetch(ctx, gx, a[1], nx, isdev(dev, 1))
    ctx.synchronize()
    _ = dd^
    _ = dp^
    _ = gx^
    _ = ctx^


def avgpool2d_backward_into(dout: FP, prm: List[Int32], gx_out: FP) raises:
    avgpool2d_backward_m([_a(dout), _a(gx_out)], 0, prm)


def map2_m[f: ElemFn](a: List[Int], dev: Int, na: Int, nb: Int, n_out: Int, prm: List[Int32]) raises:
    """dst[i] = f(a, b) for i < n_out; a = [a, b, dst]; `nb == 0` reuses a."""
    var ctx = cnn_ctx()
    var da = m_in(ctx, 0, a[0], na, isdev(dev, 0))
    var db = m_in(ctx, 1, a[1], nb, isdev(dev, 1))
    var dp = put_prm(ctx, 2, prm)
    var dout = m_out(ctx, 3, a[2], n_out, isdev(dev, 2))
    if nb > 0:
        launch[f](ctx, fp(da), fp(db), fp(dout), fp(dout), ip(dp), ip(dp), n_out)
    else:
        launch[f](ctx, fp(da), fp(da), fp(dout), fp(dout), ip(dp), ip(dp), n_out)
    m_fetch(ctx, dout, a[2], n_out, isdev(dev, 2))
    ctx.synchronize()
    _ = da^
    _ = db^
    _ = dp^
    _ = dout^
    _ = ctx^


def map2_into[f: ElemFn](a: FP, na: Int, b: FP, nb: Int, n_out: Int, prm: List[Int32], dst: FP) raises:
    """dst[i] = f(a, b) for i < n_out (slots a, b, dst); `nb == 0` reuses a."""
    map2_m[f]([_a(a), _a(b), _a(dst)], 0, na, nb, n_out, prm)


def relu_forward_into(x: FP, n: Int, dst: FP) raises:
    var prm: List[Int32] = [0, 0, 0]
    map2_into[relu_fwd_at](x, n, x, 0, n, prm, dst)


def relu_backward_into(x: FP, g: FP, n: Int, dst: FP) raises:
    var prm: List[Int32] = [0, 0, 0]
    map2_into[relu_bwd_at](x, n, g, n, n, prm, dst)


def add_into(a: FP, b: FP, n: Int, dst: FP) raises:
    var prm: List[Int32] = [0, 0, 0]
    map2_into[add_at](a, n, b, n, n, prm, dst)


def mul_into(a: FP, b: FP, n: Int, dst: FP) raises:
    var prm: List[Int32] = [0, 0, 0]
    map2_into[mul_at](a, n, b, n, n, prm, dst)


def linear_forward_m(a: List[Int], dev: Int, n: Int, d_in: Int, d_out: Int, may_defer: Bool = False) raises:
    """y = x W^T + b: the pinned GEMM NT, then one add per element; a = [x, w, b, y].
    `may_defer`: see entry_end (all four arguments resident, dev = 15)."""
    var ctx = cnn_ctx()
    var dx = m_in(ctx, 0, a[0], n * d_in, isdev(dev, 0))
    var dw = m_in(ctx, 1, a[1], d_out * d_in, isdev(dev, 1))
    var db = m_in(ctx, 2, a[2], d_out, isdev(dev, 2))
    var prm: List[Int32] = [Int32(n), Int32(d_in), Int32(d_out)]
    var dp = put_prm(ctx, 3, prm)
    var y = ws(ctx, 4, 1 if NI09_TILED_BIAS else n * d_out)
    var dout = m_out(ctx, 5, a[3], n * d_out, isdev(dev, 3))
    var fused = False
    comptime if NI09_TILED_BIAS:
        fused = neural_bias_gemm[linear_bias_val](ctx, dout, dx, dw, db, n, d_out, d_in, OP_NT)
    if not fused:
        comptime if NI09_TILED_BIAS:
            # Overlapping public buffers keep the incumbent intermediate
            # product; the fused body must not overwrite unread inputs.
            y = ws(ctx, 4, n * d_out)
        device_gemm(ctx, y, dx, dw, n, d_out, d_in, OP_NT)
        launch[bias_rows_at](ctx, fp(y), fp(db), fp(dout), fp(dout), ip(dp), ip(dp), n * d_out)
    m_fetch(ctx, dout, a[3], n * d_out, isdev(dev, 3))
    entry_end(ctx, dev == 15, may_defer, prm_block_cached(prm))
    _ = prm^
    _ = dx^
    _ = dw^
    _ = db^
    _ = dp^
    _ = y^
    _ = dout^
    _ = ctx^


def linear_forward_into[resident: Bool = False](
    x: FP, w: FP, bias: FP, n: Int, d_in: Int, d_out: Int, dst: FP, may_defer: Bool = False,
) raises:
    """y = x W^T + b (every argument resident, or every one host).
    `may_defer`: see entry_end."""
    linear_forward_m([_a(x), _a(w), _a(bias), _a(dst)], 15 if resident else 0, n, d_in, d_out, may_defer)


def fold_launch(ctx: DeviceContext, a: FP, b: FP, final_dst: FP, pp: IP, count: Int) raises:
    """lane fam2-neural: the blocked fold of a[0:count] (`blk_fold_at`, the
    levels of `fold_plan` at `pp`): level sums ping-pong between `a` and
    `b` (b holds ceil(count / LOSS_FOLD_BLOCK) words); the last level writes
    its one word to final_dst[the plan's index]. Enqueues only."""
    var c = count
    var src = a
    var dst = b
    var lvl = 0
    while True:
        var nb = (c + LOSS_FOLD_BLOCK - 1) // LOSS_FOLD_BLOCK
        var lp_ = pp + 3 * lvl
        if nb <= 1:
            launch[blk_fold_at](ctx, src, final_dst, final_dst, final_dst, lp_, lp_, 1)
            break
        launch[blk_fold_at](ctx, src, dst, dst, dst, lp_, lp_, nb)
        var t = src
        src = dst
        dst = t
        c = nb
        lvl += 1


def softmax_xent_into[resident: Bool = False](
    logits: FP, labels: IP, n: Int, k: Int, grad_out: FP, proba_out: FP
) raises -> Float32:
    """grad and proba (n*k each) into the caller's arrays; returns the mean loss."""
    var ctx = cnn_ctx()
    var dl = put[resident](ctx, 0, logits, n * k)
    var dy = put_i[resident](ctx, 1, labels, n)
    var prm: List[Int32] = [Int32(n), Int32(k)]
    var dp = put_prm(ctx, 2, prm)
    var grad = outb[resident](ctx, 3, grad_out, n * k)
    var proba = outb[resident](ctx, 4, proba_out, n * k)
    var rl = ws(ctx, 5, n)
    grad.enqueue_fill(Float32(0))
    rl.enqueue_fill(Float32(0))
    launch[softmax_xent_row_at](ctx, fp(dl), fp(grad), fp(proba), fp(rl), ip(dy), ip(dp), n)
    comptime if IDN_XENT_DEV_FOLD:
        # lane fam2-neural: the mean is folded on the device (`blk_fold_at`,
        # the host column's fold too); one word comes down instead of n
        if n > 0:
            var fprm = fold_plan(n, n, 0)
            var dfp = put_prm(ctx, 7, fprm)
            var pong = ws(ctx, 6, (n + LOSS_FOLD_BLOCK - 1) // LOSS_FOLD_BLOCK)
            var red = ws(ctx, 8, 1)
            fold_launch(ctx, fp(rl), fp(pong), fp(red), ip(dfp), n)
            var mean = List[Float32](length=1, fill=Float32(0))
            fetch[resident](ctx, grad, grad_out, n * k)
            fetch[resident](ctx, proba, proba_out, n * k)
            down(ctx, red, lp(mean), 1)
            ctx.synchronize()
            var loss = mean[0]
            _ = mean^
            _ = fprm^
            _ = prm^
            _ = dfp^
            _ = pong^
            _ = red^
            _ = dl^
            _ = dy^
            _ = dp^
            _ = grad^
            _ = proba^
            _ = rl^
            _ = ctx^
            return loss
    var rows = List[Float32](length=n, fill=Float32(0))
    fetch[resident](ctx, grad, grad_out, n * k)
    fetch[resident](ctx, proba, proba_out, n * k)
    down(ctx, rl, lp(rows), n)
    ctx.synchronize()
    _ = prm^
    _ = dl^
    _ = dy^
    _ = dp^
    _ = grad^
    _ = proba^
    _ = rl^
    _ = ctx^
    return seq_mean(rows, n)


def softmax_xent_device(logits: List[Float32], labels: List[Int32], n: Int, k: Int) raises -> List[Float32]:
    """[grad (n*k) | proba (n*k) | mean loss (1)] (the List form, for the seam check)."""
    var sl = logits.copy()
    var sy = labels.copy()
    var out = List[Float32](length=2 * n * k + 1, fill=Float32(0))
    var base = lp(out)
    var loss = softmax_xent_into(lp(sl), lpi(sy), n, k, base, base + n * k)
    out[2 * n * k] = loss
    _ = sl^
    _ = sy^
    return out^


def sgd_into[resident: Bool = False](w: FP, g: FP, v: FP, hyper: List[Float32], n: Int) raises:
    """In place: w and the momentum buffer v."""
    var ctx = cnn_ctx()
    var dw = put[resident](ctx, 0, w, n)
    var dg = put[resident](ctx, 1, g, n)
    var dv = put[resident](ctx, 2, v, n)
    var dh = put_hyper(ctx, 3, hyper)
    var prm: List[Int32] = [Int32(n)]
    var dp = put_prm(ctx, 4, prm)
    launch[sgd_at](ctx, fp(dw), fp(dg), fp(dv), fp(dh), ip(dp), ip(dp), n)
    fetch[resident](ctx, dw, w, n)
    fetch[resident](ctx, dv, v, n)
    ctx.synchronize()
    _ = prm^
    _ = dw^
    _ = dg^
    _ = dv^
    _ = dh^
    _ = dp^
    _ = ctx^


def sgd_device(w: List[Float32], g: List[Float32], v: List[Float32], hyper: List[Float32]) raises -> List[Float32]:
    """[w' | v'] (the List form, for the seam check)."""
    var n = len(w)
    var sw = w.copy()
    var sg = g.copy()
    var sv = v.copy()
    sgd_into(lp(sw), lp(sg), lp(sv), hyper, n)
    sw.extend(sv^)
    _ = sg^
    return sw^


# lane/cnn-apple2: BatchNorm's per-channel folds (x_cnn/ops.mojo bn_stats_at,
# bn_bwd_red_at) are serial chains, 64 threads each walking N*HW words one
# dependent load at a time (23 ms for 64 x 64 x 32 x 32 on the M4 Pro). Here
# one THREADGROUP per channel: all its threads stage BN_TILE words of the
# channel in threadgroup memory (coalesced), then thread 0 folds them in the
# same (n, hw) order with the same steps, so every sum is the element
# function's. Threadgroup memory only across the barriers.
# TOMBSTONE: MOJOLEARN_XCNN_NO_BN_BLOCK (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_XCNN_NO_BN_BLOCK.patch
comptime BN_TILE = 2048
comptime BN_TPB = 256


def bn_stats_block_kernel(x: FP, aux: FP, p: IP):
    var t = stack_allocation[BN_TILE, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var c = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var N = _gp(p, 0); var C = _gp(p, 1); var HW = _gp(p, 2)
    var count = Float32(N * HW)
    var acc = Float32(0)
    for a in range(N):
        var n = bn_mean_row(a, N)
        var base = (n * C + c) * HW
        var k0 = 0
        while k0 < HW:
            var cnt = min(BN_TILE, HW - k0)
            var j = tid
            while j < cnt:
                t[j] = x.unsafe_load(base + k0 + j)
                j += BN_TPB
            barrier()
            if tid == 0:
                # eight words read ahead of their eight dependent adds (the
                # same adds in the same order)
                var q = 0
                while q + 8 <= cnt:
                    var v = SIMD[DType.float32, 8](0)
                    comptime for e in range(8):
                        v[e] = t[q + e]
                    comptime for e in range(8):
                        acc = ftz(acc + ftz(v[e]))
                    q += 8
                while q < cnt:
                    acc = ftz(acc + ftz(t[q]))
                    q += 1
            barrier()
            k0 += cnt
    var mean = ftz(identical_div(acc, count))
    var sq = Float32(0)
    for n in range(N):
        var base = (n * C + c) * HW
        var k0 = 0
        while k0 < HW:
            var cnt = min(BN_TILE, HW - k0)
            var j = tid
            while j < cnt:
                t[j] = x.unsafe_load(base + k0 + j)
                j += BN_TPB
            barrier()
            if tid == 0:
                var q = 0
                while q + 8 <= cnt:
                    var v = SIMD[DType.float32, 8](0)
                    comptime for e in range(8):
                        v[e] = t[q + e]
                    comptime for e in range(8):
                        var d = ftz(ftz(v[e]) - mean)
                        sq = ftz(sq + ftz(identical_mul(d, d)))
                    q += 8
                while q < cnt:
                    var d = ftz(ftz(t[q]) - mean)
                    sq = ftz(sq + ftz(identical_mul(d, d)))
                    q += 1
            barrier()
            k0 += cnt
    if tid == 0:
        var var_b = ftz(identical_div(sq, count))
        aux.unsafe_store(2 + BN_MEAN * C + c, mean)
        aux.unsafe_store(2 + BN_VAR * C + c, var_b)
        aux.unsafe_store(2 + BN_INVSTD * C + c, ftz(identical_rsqrt(ftz(var_b + aux.unsafe_load(0)))))


def bn_bwd_red_block_kernel(x: FP, g: FP, aux: FP, p: IP):
    comptime HT = BN_TILE // 2
    var tx = stack_allocation[HT, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var tg = stack_allocation[HT, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var c = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var N = _gp(p, 0); var C = _gp(p, 1); var HW = _gp(p, 2)
    var mean = aux.unsafe_load(2 + BN_MEAN * C + c)
    var invstd = aux.unsafe_load(2 + BN_INVSTD * C + c)
    var sg = Float32(0)
    var sgx = Float32(0)
    for n in range(N):
        var base = (n * C + c) * HW
        var k0 = 0
        while k0 < HW:
            var cnt = min(HT, HW - k0)
            var j = tid
            while j < cnt:
                tx[j] = x.unsafe_load(base + k0 + j)
                tg[j] = g.unsafe_load(base + k0 + j)
                j += BN_TPB
            barrier()
            if tid == 0:
                var q = 0
                while q + 8 <= cnt:
                    var vg = SIMD[DType.float32, 8](0)
                    var vx = SIMD[DType.float32, 8](0)
                    comptime for e in range(8):
                        vg[e] = tg[q + e]
                        vx[e] = tx[q + e]
                    comptime for e in range(8):
                        var gv = ftz(vg[e])
                        var xhat = ftz(identical_mul(ftz(ftz(vx[e]) - mean), invstd))
                        sg = ftz(sg + gv)
                        sgx = ftz(sgx + ftz(identical_mul(gv, xhat)))
                    q += 8
                while q < cnt:
                    var gv = ftz(tg[q])
                    var xhat = ftz(identical_mul(ftz(ftz(tx[q]) - mean), invstd))
                    sg = ftz(sg + gv)
                    sgx = ftz(sgx + ftz(identical_mul(gv, xhat)))
                    q += 1
            barrier()
            k0 += cnt
    if tid == 0:
        aux.unsafe_store(2 + BN_SUMG * C + c, sg)
        aux.unsafe_store(2 + BN_SUMGX * C + c, sgx)


def _bn_use_block[fwd: Bool](
    ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], mut dg: DeviceBuffer[DType.float32],
    mut da: DeviceBuffer[DType.float32], mut dp: DeviceBuffer[DType.int32], N: Int, C: Int, HW: Int,
) raises -> Bool:
    """lane/cnn-apple2: whether the threadgroup fold is the faster of the two
    on this device at this shape, measured once per process (each form run
    twice, the second timed, after a wait) and cached. Both forms store the
    same aux words, so the measuring runs leave nothing behind. The M4
    measured the threadgroup fold slower, the M4 Pro and M3 Ultra faster."""
    var tag = -1 if fwd else -2
    var s = _slots()
    var i = 0
    while i + 4 < len(s[].tuned):
        if s[].tuned[i] == N and s[].tuned[i + 1] == C and s[].tuned[i + 2] == HW and s[].tuned[i + 3] == tag:
            return s[].tuned[i + 4] == 1
        i += 5
    ctx.synchronize()
    var ns = List[Int]()
    for form in range(2):
        var dt = 0
        for rep in range(2):
            var t0 = perf_counter_ns()
            if form == 1:
                comptime if fwd:
                    ctx.enqueue_function[bn_stats_block_kernel](fp(dx), fp(da), ip(dp), grid_dim=(C, 1, 1), block_dim=(BN_TPB, 1, 1))
                else:
                    ctx.enqueue_function[bn_bwd_red_block_kernel](fp(dx), fp(dg), fp(da), ip(dp), grid_dim=(C, 1, 1), block_dim=(BN_TPB, 1, 1))
            else:
                comptime if fwd:
                    launch[bn_stats_at](ctx, fp(dx), fp(da), fp(da), fp(da), ip(dp), ip(dp), C)
                else:
                    launch[bn_bwd_red_at](ctx, fp(dx), fp(dg), fp(da), fp(da), ip(dp), ip(dp), C)
            ctx.synchronize()
            dt = perf_counter_ns() - t0
        ns.append(dt)
    var pick = 1 if ns[1] < ns[0] else 0
    s[].tuned.append(N)
    s[].tuned.append(C)
    s[].tuned.append(HW)
    s[].tuned.append(tag)
    s[].tuned.append(pick)
    return pick == 1


# lane bn-grid-stats (2026-10-11, G5, IDENTICAL default since 2026-10-11, `_OFF` restores; x_cnn/ops.mojo
# IDN_BN_GRID_STATS): one BN_GS_LANES-thread block per (channel, chunk).
# Each thread takes its lane sum (bn_gs_lane, the host twin's function),
# then the fixed halving tree v[i] += v[i + s], s = 128 .. 1, folds the
# lane sums in shared memory (shared memory only between barriers; every
# thread reaches every barrier). MODE as bn_gs_lane; part as the host twin.
def bn_gs_chunk_kernel[MODE: Int](x: FP, g: FP, aux: FP, part: FP, p: IP):
    var sh0 = stack_allocation[BN_GS_LANES, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var sh1 = stack_allocation[BN_GS_LANES, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var t = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var r = bn_gs_lane[MODE](t, tid, x, g, aux, p)
    sh0[tid] = r[0]
    comptime if MODE == 2:
        sh1[tid] = r[1]
    barrier()
    var s = BN_GS_LANES // 2
    while s > 0:
        if tid < s:
            sh0[tid] = ftz(sh0[tid] + sh0[tid + s])
            comptime if MODE == 2:
                sh1[tid] = ftz(sh1[tid] + sh1[tid + s])
        barrier()
        s //= 2
    if tid == 0:
        part.unsafe_store(t, sh0[0])
        comptime if MODE == 2:
            var N = _gp(p, 0); var C = _gp(p, 1); var HW = _gp(p, 2)
            part.unsafe_store(C * bn_gs_chunks(N * HW) + t, sh1[0])


def batchnorm_forward_m(a: List[Int], dev: Int, prm: List[Int32], training: Bool, aux_src: Int = 0) raises:
    """a = [x, running (2C, in place), aux (2 + 7C, in place: the statistics
    the backward reads), y]. `aux_src` (lane fb15-sync-counts): a host aux
    block copied into the RESIDENT aux on this entry's stream before the
    launches (0: none), in place of a separate upload entry and its wait."""
    var C = Int(prm[1])
    var total = Int(prm[0]) * C * Int(prm[2])
    var nr = 2 * C
    var na = 2 + 7 * C
    var ctx = cnn_ctx()
    # lane/cnn-apple2: the cached workspace slots (DEVIATION 5718's), not a
    # fresh device allocation per call
    var dx = m_in(ctx, 0, a[0], total, isdev(dev, 0))
    var dr = m_in(ctx, 1, a[1], nr, isdev(dev, 1))
    var da = m_in(ctx, 2, a[2], na, isdev(dev, 2))
    if aux_src != 0 and isdev(dev, 2):
        ctx.enqueue_copy(dst_buf=da, src_ptr=FP(unsafe_from_address=aux_src))
    var dp = put_prm(ctx, 3, prm)
    var dout = m_out(ctx, 4, a[3], total, isdev(dev, 3))
    # lane idn-loss-norm-folds: the blocked folds' partials (x_cnn/ops.mojo
    # BN_FOLD_BLOCK), C * NB words; one word when the single chain runs
    var nblk = C * bn_fold_blocks(Int(prm[0]) * Int(prm[2])) if BN_FOLD_BLOCK else 1
    comptime if IDN_BN_GRID_STATS:
        nblk = C * bn_gs_chunks(Int(prm[0]) * Int(prm[2]))
    var dpart = ws(ctx, 5, nblk)
    if training:
        comptime if IDN_BN_GRID_STATS:
            ctx.enqueue_function[bn_gs_chunk_kernel[0]](fp(dx), fp(dx), fp(da), fp(dpart), ip(dp), grid_dim=(nblk, 1, 1), block_dim=(BN_GS_LANES, 1, 1))
            launch[bn_gs_mean_at](ctx, fp(dpart), fp(da), fp(da), fp(da), ip(dp), ip(dp), C)
            ctx.enqueue_function[bn_gs_chunk_kernel[1]](fp(dx), fp(dx), fp(da), fp(dpart), ip(dp), grid_dim=(nblk, 1, 1), block_dim=(BN_GS_LANES, 1, 1))
            # lane fb15-sync-counts: the running update rides this launch (x_cnn/ops.mojo)
            launch[bn_gs_var_running_at](ctx, fp(dpart), fp(da), fp(dr), fp(da), ip(dp), ip(dp), C)
        elif BN_FOLD_BLOCK:
            launch[bn_blk_sum_at](ctx, fp(dx), fp(dpart), fp(dpart), fp(dpart), ip(dp), ip(dp), nblk)
            launch[bn_blk_mean_at](ctx, fp(dpart), fp(da), fp(da), fp(da), ip(dp), ip(dp), C)
            launch[bn_blk_sq_at](ctx, fp(dx), fp(dpart), fp(da), fp(da), ip(dp), ip(dp), nblk)
            launch[bn_blk_var_running_at](ctx, fp(dpart), fp(da), fp(dr), fp(da), ip(dp), ip(dp), C)
        else:
            var blk = _bn_use_block[True](ctx, dx, dr, da, dp, Int(prm[0]), C, Int(prm[2]))
            if blk:
                ctx.enqueue_function[bn_stats_block_kernel](fp(dx), fp(da), ip(dp), grid_dim=(C, 1, 1), block_dim=(BN_TPB, 1, 1))
            else:
                launch[bn_stats_at](ctx, fp(dx), fp(da), fp(da), fp(da), ip(dp), ip(dp), C)
    else:
        launch[bn_eval_stats_at](ctx, fp(dr), fp(da), fp(da), fp(da), ip(dp), ip(dp), C)
    launch[bn_apply_at](ctx, fp(dx), fp(da), fp(dout), fp(dout), ip(dp), ip(dp), total)
    comptime if not IDN_BN_GRID_STATS and not BN_FOLD_BLOCK:
        # (the blocked and grid statistics ran it inside their variance launch)
        if training:
            launch[bn_running_at](ctx, fp(dr), fp(da), fp(da), fp(da), ip(dp), ip(dp), C)
    m_fetch(ctx, dout, a[3], total, isdev(dev, 3))
    m_fetch(ctx, dr, a[1], nr, isdev(dev, 1))
    m_fetch(ctx, da, a[2], na, isdev(dev, 2))
    ctx.synchronize()
    _ = dx^
    _ = dr^
    _ = dpart^
    _ = da^
    _ = dp^
    _ = dout^
    _ = ctx^


def batchnorm_forward_into(x: FP, running: FP, aux: FP, prm: List[Int32], training: Bool, y_out: FP) raises:
    """y into y_out; running (2C) and aux (2 + 7C, the statistics the backward reads) in place."""
    batchnorm_forward_m([_a(x), _a(running), _a(aux), _a(y_out)], 0, prm, training)


def batchnorm_forward_device(
    x: List[Float32], running: List[Float32], aux: List[Float32], prm: List[Int32], training: Bool
) raises -> List[Float32]:
    """[y | running' | aux'] (the List form, for the seam check)."""
    var sx = x.copy()
    var sr = running.copy()
    var sa = aux.copy()
    var out = List[Float32](length=len(x), fill=Float32(0))
    batchnorm_forward_into(lp(sx), lp(sr), lp(sa), prm, training, lp(out))
    out.extend(sr^)
    out.extend(sa^)
    _ = sx^
    return out^


def batchnorm_backward_m(a: List[Int], dev: Int, prm: List[Int32], training: Bool) raises:
    """a = [x, g, aux (in place: sum_g = dbeta and sum_gx = dgamma), dx]."""
    var C = Int(prm[1])
    var total = Int(prm[0]) * C * Int(prm[2])
    var na = 2 + 7 * C
    var ctx = cnn_ctx()
    var dx = m_in(ctx, 0, a[0], total, isdev(dev, 0))
    var dg = m_in(ctx, 1, a[1], total, isdev(dev, 1))
    var da = m_in(ctx, 2, a[2], na, isdev(dev, 2))
    var dp = put_prm(ctx, 3, prm)
    var dout = m_out(ctx, 4, a[3], total, isdev(dev, 3))
    # lane idn-loss-norm-folds: blocked folds (x_cnn/ops.mojo BN_FOLD_BLOCK),
    # partials [sum_g C * NB | sum_gx C * NB]
    var nblk = C * bn_fold_blocks(Int(prm[0]) * Int(prm[2])) if BN_FOLD_BLOCK else 1
    comptime if IDN_BN_GRID_STATS:
        nblk = C * bn_gs_chunks(Int(prm[0]) * Int(prm[2]))
    var dpart = ws(ctx, 5, 2 * nblk)
    comptime if IDN_BN_GRID_STATS:
        ctx.enqueue_function[bn_gs_chunk_kernel[2]](fp(dx), fp(dg), fp(da), fp(dpart), ip(dp), grid_dim=(nblk, 1, 1), block_dim=(BN_GS_LANES, 1, 1))
        launch[bn_gs_red_fin_at](ctx, fp(dpart), fp(da), fp(da), fp(da), ip(dp), ip(dp), C)
    elif BN_FOLD_BLOCK:
        launch[bn_blk_red_at](ctx, fp(dx), fp(dg), fp(da), fp(dpart), ip(dp), ip(dp), nblk)
        launch[bn_blk_red_fin_at](ctx, fp(dpart), fp(da), fp(da), fp(da), ip(dp), ip(dp), C)
    else:
        var blk = _bn_use_block[False](ctx, dx, dg, da, dp, Int(prm[0]), C, Int(prm[2]))
        if blk:
            ctx.enqueue_function[bn_bwd_red_block_kernel](fp(dx), fp(dg), fp(da), ip(dp), grid_dim=(C, 1, 1), block_dim=(BN_TPB, 1, 1))
        else:
            launch[bn_bwd_red_at](ctx, fp(dx), fp(dg), fp(da), fp(da), ip(dp), ip(dp), C)
    if training:
        launch[bn_bwd_dx_at](ctx, fp(dx), fp(dg), fp(da), fp(dout), ip(dp), ip(dp), total)
    else:
        launch[bn_bwd_eval_dx_at](ctx, fp(dx), fp(dg), fp(da), fp(dout), ip(dp), ip(dp), total)
    m_fetch(ctx, dout, a[3], total, isdev(dev, 3))
    m_fetch(ctx, da, a[2], na, isdev(dev, 2))
    ctx.synchronize()
    _ = dx^
    _ = dg^
    _ = dpart^
    _ = da^
    _ = dp^
    _ = dout^
    _ = ctx^


def batchnorm_backward_into(x: FP, g: FP, aux: FP, prm: List[Int32], training: Bool, dx_out: FP) raises:
    """dx into dx_out; aux in place (sum_g = dbeta and sum_gx = dgamma)."""
    batchnorm_backward_m([_a(x), _a(g), _a(aux), _a(dx_out)], 0, prm, training)


# TOMBSTONE: MOJOLEARN_IDN_CNN_BN_FUSE (DROPPED-noise) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
# Tried: the fused BatchNorm entries batchnorm_forward_fused_m / batchnorm_backward_relu_m and their kernels.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CNN_BN_FUSE.patch; record in docs/TOMBSTONES.md.


def dropout2d_m(a: List[Int], dev: Int, n: Int, prm: List[Int32], hyper: List[Float32]) raises:
    """a = [x, y, mask]. lane gap-neural-overhead2: workspace slots, not
    five fresh device buffers per call."""
    var ctx = cnn_ctx()
    var dx = m_in(ctx, 0, a[0], n, isdev(dev, 0))
    var dp = put_prm(ctx, 1, prm)
    var dh = put_hyper(ctx, 2, hyper)
    var mask = m_out(ctx, 3, a[2], n, isdev(dev, 2))
    var dout = m_out(ctx, 4, a[1], n, isdev(dev, 1))
    # lane idn-loss-norm-folds: one draw per (n, c) channel into a table,
    # then the element pass (x_cnn/ops.mojo DROPOUT2D_CH_MASK); same words
    var nch = Int(prm[0]) * Int(prm[1]) if DROPOUT2D_CH_MASK else 1
    var dtab = ws(ctx, 5, nch)
    # TOMBSTONE: MOJOLEARN_NI59_DROPOUT_CHANNEL (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
    # Restore: git apply experiments/removed/MOJOLEARN_NI59_DROPOUT_CHANNEL.patch
    # TOMBSTONE: MOJOLEARN_NI60_DROPOUT_APPLY4 (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
    # Restore: git apply experiments/removed/MOJOLEARN_NI60_DROPOUT_APPLY4.patch
    comptime if DROPOUT2D_CH_MASK:
        launch[dropout2d_chan_at](ctx, fp(dtab), fp(dh), fp(dh), fp(dh), ip(dp), ip(dp), nch)
        launch[dropout2d_apply_at](ctx, fp(dx), fp(mask), fp(dout), fp(dtab), ip(dp), ip(dp), n)
    else:
        launch[dropout2d_at](ctx, fp(dx), fp(mask), fp(dout), fp(dh), ip(dp), ip(dp), n)
    m_fetch(ctx, dout, a[1], n, isdev(dev, 1))
    m_fetch(ctx, mask, a[2], n, isdev(dev, 2))
    ctx.synchronize()
    _ = dtab^
    _ = dx^
    _ = dp^
    _ = dh^
    _ = mask^
    _ = dout^
    _ = ctx^


def dropout2d_into(x: FP, n: Int, prm: List[Int32], hyper: List[Float32], y_out: FP, mask_out: FP) raises:
    dropout2d_m([_a(x), _a(y_out), _a(mask_out)], 0, n, prm, hyper)


def dropout2d_device(x: List[Float32], prm: List[Int32], hyper: List[Float32]) raises -> List[Float32]:
    """[y | mask] (the List form, for the seam check)."""
    var n = len(x)
    var sx = x.copy()
    var out = List[Float32](length=2 * n, fill=Float32(0))
    var base = lp(out)
    dropout2d_into(lp(sx), n, prm, hyper, base, base + n)
    _ = sx^
    return out^


# TOMBSTONE: MOJOLEARN_NN48_CSR_TILES (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_NN48_CSR_TILES.patch


def spmm_m(a: List[Int], dev: Int, nvals: Int, ncsr: Int, prm: List[Int32]) raises:
    """a = [vals, h, csr (int32, ncsr words), out]."""
    var total = Int(prm[0]) * Int(prm[1])
    var ctx = cnn_ctx()
    # lane/cnn-apple2: the cached workspace slots (one copy of each input,
    # no staging list), not fresh buffers per call
    var dv = m_in(ctx, 0, a[0], nvals, isdev(dev, 0))
    var dh = m_in(ctx, 1, a[1], total, isdev(dev, 1))
    var dq = m_in_i(ctx, 2, a[2], ncsr, isdev(dev, 2))
    var dp = put_prm(ctx, 3, prm)
    var dout = m_out(ctx, 4, a[3], total, isdev(dev, 3))
    # TOMBSTONE: MOJOLEARN_NI55_GRAPH_FEATURE4 (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
    # Restore: git apply experiments/removed/MOJOLEARN_NI55_GRAPH_FEATURE4.patch
    launch[spmm_at](ctx, fp(dv), fp(dh), fp(dout), fp(dout), ip(dq), ip(dp), total)
    m_fetch(ctx, dout, a[3], total, isdev(dev, 3))
    ctx.synchronize()
    _ = dv^
    _ = dh^
    _ = dq^
    _ = dp^
    _ = dout^
    _ = ctx^


def spmm_into(vals: FP, nvals: Int, h: FP, csr: List[Int32], prm: List[Int32], dst: FP) raises:
    var c = csr.copy()
    spmm_m([_a(vals), _a(h), Int(c.unsafe_ptr()), _a(dst)], 0, nvals, len(c), prm)
    _ = c^


def spmm_device(vals: List[Float32], h: List[Float32], csr: List[Int32], prm: List[Int32]) raises -> List[Float32]:
    var sv = vals.copy()
    var sh = h.copy()
    var out = List[Float32](length=Int(prm[0]) * Int(prm[1]), fill=Float32(0))
    spmm_into(lp(sv), len(sv), lp(sh), csr, prm, lp(out))
    _ = sv^
    _ = sh^
    return out^


def gcn_norm_device(w: List[Float32], csr: List[Int32], prm: List[Int32]) raises -> List[Float32]:
    var n = Int(prm[0])
    var nnz = Int(prm[2])
    var ctx = cnn_ctx()
    var dw = upload_f32(ctx, w)
    var dq = upload_i32(ctx, csr)
    var dp = upload_i32(ctx, prm)
    var dis = ctx.enqueue_create_buffer[DType.float32](n)
    var vals = ctx.enqueue_create_buffer[DType.float32](nnz)
    launch[gcn_deg_at](ctx, fp(dw), fp(dis), fp(dis), fp(dis), ip(dq), ip(dp), n)
    launch[gcn_norm_at](ctx, fp(dw), fp(dis), fp(vals), fp(vals), ip(dq), ip(dp), nnz)
    var result = download_f32(ctx, vals, nnz)
    _ = dw^
    _ = dq^
    _ = dp^
    _ = dis^
    _ = vals^
    _ = ctx^
    return result^


def pad2d_forward_into(x: FP, prm: List[Int32], dst: FP) raises:
    var nc = Int(prm[0]) * Int(prm[1])
    var nx = nc * Int(prm[2]) * Int(prm[3])
    var n_out = nc * (Int(prm[2]) + Int(prm[4]) + Int(prm[5])) * (Int(prm[3]) + Int(prm[6]) + Int(prm[7]))
    map2_into[pad_fwd_at](x, nx, x, 0, n_out, prm, dst)


def pad2d_backward_into(g: FP, prm: List[Int32], dst: FP) raises:
    var nc = Int(prm[0]) * Int(prm[1])
    var ng = nc * (Int(prm[2]) + Int(prm[4]) + Int(prm[5])) * (Int(prm[3]) + Int(prm[6]) + Int(prm[7]))
    var n_out = nc * Int(prm[2]) * Int(prm[3])
    map2_into[pad_bwd_at](g, ng, g, 0, n_out, prm, dst)


def pad2d_backward_device(g: List[Float32], prm: List[Int32]) raises -> List[Float32]:
    var sg = g.copy()
    var out = List[Float32](length=Int(prm[0]) * Int(prm[1]) * Int(prm[2]) * Int(prm[3]), fill=Float32(0))
    pad2d_backward_into(lp(sg), prm, lp(out))
    _ = sg^
    return out^


def adaptive_device[f: ElemFn](a: List[Float32], idx: List[Int32], n_out: Int, prm: List[Int32], mut idx_out: List[Int32]) raises -> List[Float32]:
    """One adaptive-pool element function over n_out outputs; `idx` in, `idx_out` out (max pooling)."""
    var ctx = cnn_ctx()
    var da = upload_f32(ctx, a)
    var di = upload_i32(ctx, idx)
    var dp = upload_i32(ctx, prm)
    var out = ctx.enqueue_create_buffer[DType.float32](n_out)
    launch[f](ctx, fp(da), fp(da), fp(out), fp(out), ip(di), ip(dp), n_out)
    var result = download_f32(ctx, out, n_out)
    idx_out = download_i32(ctx, di, len(idx))
    _ = da^
    _ = di^
    _ = dp^
    _ = out^
    _ = ctx^
    return result^


def adaptive_pool_device(x: List[Float32], idx: List[Int32], prm: List[Int32], kind: Int, mut idx_out: List[Int32]) raises -> List[Float32]:
    """kind 0 avg forward, 1 avg backward, 2 max forward (idx_out = winners), 3 max backward (idx = winners)."""
    var nc = Int(prm[0]) * Int(prm[1])
    var nin = nc * Int(prm[2]) * Int(prm[3])
    var nout = nc * Int(prm[4]) * Int(prm[5])
    if kind == 0:
        comptime if IDN_GAP_BLOCK_FOLD:
            var nb = gap_fold_blocks(Int(prm[2]), Int(prm[3]), Int(prm[4]), Int(prm[5]))
            if nb > 1:
                # lane fix-n1-lm-neural: one thread per (output, block), then one per output
                var ctx = cnn_ctx()
                var da = upload_f32(ctx, x)
                var di = upload_i32(ctx, idx)
                var dp = upload_i32(ctx, prm)
                var part = ctx.enqueue_create_buffer[DType.float32](nout * nb)
                var out = ctx.enqueue_create_buffer[DType.float32](nout)
                launch[adapt_avg_blk_at](ctx, fp(da), fp(da), fp(part), fp(part), ip(di), ip(dp), nout * nb)
                launch[adapt_avg_fin_at](ctx, fp(part), fp(part), fp(out), fp(out), ip(di), ip(dp), nout)
                var result = download_f32(ctx, out, nout)
                idx_out = download_i32(ctx, di, len(idx))
                _ = da^
                _ = di^
                _ = dp^
                _ = part^
                _ = out^
                _ = ctx^
                return result^
        return adaptive_device[adapt_avg_fwd_at](x, idx, nout, prm, idx_out)
    if kind == 1:
        return adaptive_device[adapt_avg_bwd_at](x, idx, nin, prm, idx_out)
    if kind == 2:
        var slots = List[Int32](length=nout, fill=Int32(0))
        return adaptive_device[adapt_max_fwd_at](x, slots, nout, prm, idx_out)
    return adaptive_device[adapt_max_bwd_at](x, idx, nin, prm, idx_out)


def graph4_device[f: ElemFn](a: List[Float32], b: List[Float32], aux: List[Float32], csr: List[Int32], prm: List[Int32], total: Int, n_out: Int) raises -> List[Float32]:
    """[dst (n_out) | aux'] of one element function over `total` items (slots a, b, aux, dst)."""
    var ctx = cnn_ctx()
    var da = upload_f32(ctx, a)
    var db = upload_f32(ctx, b)
    var dx = upload_f32(ctx, aux)
    var dq = upload_i32(ctx, csr)
    var dp = upload_i32(ctx, prm)
    var out = ctx.enqueue_create_buffer[DType.float32](n_out)
    launch[f](ctx, fp(da), fp(db), fp(dx), fp(out), ip(dq), ip(dp), total)
    var result = download_f32(ctx, out, n_out)
    var raux = download_f32(ctx, dx, len(aux))
    _ = da^
    _ = db^
    _ = dx^
    _ = dq^
    _ = dp^
    _ = out^
    _ = ctx^
    result.extend(raux^)
    return result^


def graph_op_device(a: List[Float32], b: List[Float32], aux: List[Float32], csr: List[Int32], prm: List[Int32], kind: Int) raises -> List[Float32]:
    """kind 0 sage max forward, 1 sage max backward, 2 l2 normalize forward, 3 its backward; [dst | aux']."""
    var n = Int(prm[0])
    var F = Int(prm[1])
    if kind == 0:
        # TOMBSTONE: MOJOLEARN_NI58_SAGE_FEATURE4 (DELETE-ARM, unmeasured opt-in, rule a) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
        # Restore: git apply experiments/removed/MOJOLEARN_NI58_SAGE_FEATURE4.patch
        return graph4_device[sage_max_fwd_at](a, b, aux, csr, prm, n * F, n * F)
    if kind == 1:
        return graph4_device[sage_max_bwd_at](a, b, aux, csr, prm, n * F, n * F)
    if kind == 2:
        return graph4_device[l2norm_fwd_at](a, b, aux, csr, prm, n, n * F)
    return graph4_device[l2norm_bwd_at](a, b, aux, csr, prm, n, n * F)


# ------------------------------------------------ lane fam-neural: `_m` forms
# lane fam-neural (2026-10-04). The entries above this line that had no
# mixed-residency form (adaptive pooling, the graph element ops, gcn_norm,
# padding, a grouped convolution's channel slice) took Lists: the binding
# copied each host array into a List, the entry uploaded it into fresh device
# buffers, downloaded the result into another List, and the binding copied
# that out; a layer chain crossed the bus both ways around each of them. The
# `_m` forms below are the same launches of the same element functions on the
# same words through the workspace slots, each argument a host address or a
# resident one (`isdev`), so they sit in a resident chain with no transfer
# and, on host addresses, copy once each way with no List. Plumbing only: no
# kernel, operand or order changes, so no bit moves on any column.
# IDENTICAL only. The entries are always compiled; `idn_flags()` tells the
# Python glue which of them to use (bit k = switch k is on), so each has its
# own bit.
# cpu2-l11-neural (2026-10-04): FAST takes these plumbing forms too, on every
# vendor (no bit moves, so nothing for FAST to keep on the host).
comptime _FAM_IDN = GLOBAL_NUMERIC_MODE == NUMERIC_FAST or GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
#: bit 0: adaptive pooling through `adaptive_pool_m`.
# TOMBSTONE: MOJOLEARN_IDN_ADAPT_M_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ADAPT_M_OFF.patch
comptime IDN_ADAPT_M = _FAM_IDN
#: bit 1: SAGE max / L2 normalize / gcn_norm through `graph_op_m`, `gcn_norm_m`.
# TOMBSTONE: MOJOLEARN_IDN_GRAPH_M_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GRAPH_M_OFF.patch
comptime IDN_GRAPH_M = _FAM_IDN
#: bit 2: an explicitly padded convolution stays resident (`pad2d_m`).
# TOMBSTONE: MOJOLEARN_IDN_PAD_M_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_PAD_M_OFF.patch
comptime IDN_PAD_M = _FAM_IDN
#: bit 3: a grouped convolution stays resident (`chan_copy_m`).
# TOMBSTONE: MOJOLEARN_IDN_GROUP_M_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GROUP_M_OFF.patch
comptime IDN_GROUP_M = _FAM_IDN
#: bit 4: BatchNorm, Dropout2d and ReLU take and return resident tensors
#: (glue only; the entries are the existing `_m` ones).
# TOMBSTONE: MOJOLEARN_IDN_LAYER_DEV_IO_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LAYER_DEV_IO_OFF.patch
comptime IDN_LAYER_DEV_IO = _FAM_IDN
#: bit 5 (lane fam2-neural): `layer.pin_weights()` keeps a layer's weights
#: resident and the `_m` entries read them there (glue only; the entries are
#: the existing ones).
# TOMBSTONE: MOJOLEARN_IDN_PIN_WEIGHTS_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_PIN_WEIGHTS_OFF.patch
comptime IDN_PIN_WEIGHTS = _FAM_IDN
#: bit 7 (lane cnn-resident-glue, 2026-10-11, G3) CNN resident grads, PROMOTED to the
#: IDENTICAL default 2026-10-11 (lane/w2-decide-neural; A/B on main c8ef6c66d, one run per
#: arm, same bits NV==AMD: avg 0.754 over the 9 layer lanes, global-avgpool 0.092,
#: global-maxpool 0.078, avgpool2d 0.750, batchnorm1d 0.920, batchnorm2d 0.966, conv2d
#: 0.967, resnet-block 0.982, maxpool1d 0.915, conv1d 1.111 (NV spike); nv2 v0085 / A v0082,
#: amd a1667 / A a1664). The CNN glue keeps everything of a resident call on the
#: device: Conv2d/BasicBlock weights auto-pinned on first use (re-pinned when
#: `weight_`/`bias_` is reassigned), dW/db and BatchNorm's running statistics
#: and aux block left in resident arrays (`grad_weight_`, `grad_bias_`,
#: `running_mean_`, `running_var_` download on first host read), the global
#: pools take resident tensors (`_AdaptivePool._device_io`) with a cached pool
#: layer, and outputs whose every word is stored come from the unfilled
#: allocation. Structural reason: a resnet-block fit made ~24 host waits
#: (each BN forward downloads running + aux, each backward aux and each conv
#: backward dW/db) and three H2D weight copies per conv call; expected
#: resnet-block NV 16.2 -> ~11 ms, AMD 15.5 -> ~10, conv2d -0.4 ms,
#: global-maxpool 2.9 -> ~1.2 NV. Glue and buffer residency only: the same
#: entries, kernels and operands, so no bit moves.
# TOMBSTONE: MOJOLEARN_IDN_CNN_RESIDENT_GRADS_OFF (DELETE-OLD-PATH, EXP:2084 the default is the measured winner, rule e) deleted 2026-11-15 by lane/expdel2-35-neural; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CNN_RESIDENT_GRADS_OFF.patch
comptime IDN_CNN_RESIDENT_GRADS = _FAM_IDN


def idn_flags() -> Int:
    """The lane fam-neural switches this build has on, one bit each."""
    var f = 0
    comptime if IDN_ADAPT_M:
        f |= 1
    comptime if IDN_GRAPH_M:
        f |= 2
    comptime if IDN_PAD_M:
        f |= 4
    comptime if IDN_GROUP_M:
        f |= 8
    comptime if IDN_LAYER_DEV_IO:
        f |= 16
    comptime if IDN_PIN_WEIGHTS:
        f |= 32
    comptime if IDN_CNN_RESIDENT_GRADS:
        f |= 128
    # TOMBSTONE: MOJOLEARN_IDN_CNN_BN_FUSE (DROPPED-noise) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
    # Tried: bit 6 (64) of x_cnn_idn_flags, the fused BatchNorm entries.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_CNN_BN_FUSE.patch; record in docs/TOMBSTONES.md.
    return f


def _adapt_idx(ctx: DeviceContext, addr: Int, n: Int, d: Bool, kind: Int) raises -> DeviceBuffer[DType.int32]:
    """The adaptive entry's winners: read by the max backward, written by
    the max forward, a one-word placeholder for the average kinds."""
    if kind == 3:
        return m_in_i(ctx, 3, addr, n, d)
    if kind == 2:
        return m_out_i(ctx, 3, addr, n, d)
    return ws_i(ctx, 3, 1)


def adaptive_pool_m(a: List[Int], dev: Int, prm: List[Int32], kind: Int) raises:
    """a = [in, out, idx (int32)]; prm = [N, C, H, W, OH, OW]. kind 0 avg
    forward (in x, out y), 1 avg backward (in g, out dx), 2 max forward
    (idx written), 3 max backward (idx read): `adaptive_pool_device`'s
    launches. The average kinds never touch a[2]."""
    var nc = Int(prm[0]) * Int(prm[1])
    var nin = nc * Int(prm[2]) * Int(prm[3])
    var nout = nc * Int(prm[4]) * Int(prm[5])
    var fwd = kind == 0 or kind == 2
    var n_read = nin if fwd else nout
    var n_write = nout if fwd else nin
    var ctx = cnn_ctx()
    var da = m_in(ctx, 0, a[0], n_read, isdev(dev, 0))
    var dp = put_prm(ctx, 1, prm)
    var dout = m_out(ctx, 2, a[1], n_write, isdev(dev, 1))
    var di = _adapt_idx(ctx, a[2], nout, isdev(dev, 2), kind)
    var gap_nb = 1
    comptime if IDN_GAP_BLOCK_FOLD:
        if kind == 0:
            gap_nb = gap_fold_blocks(Int(prm[2]), Int(prm[3]), Int(prm[4]), Int(prm[5]))
    if kind == 0 and gap_nb > 1:
        # lane fix-n1-lm-neural (IDN_GAP_BLOCK_FOLD): the blocked window fold
        var part = ws(ctx, 4, n_write * gap_nb)
        launch[adapt_avg_blk_at](ctx, fp(da), fp(da), fp(part), fp(part), ip(di), ip(dp), n_write * gap_nb)
        launch[adapt_avg_fin_at](ctx, fp(part), fp(part), fp(dout), fp(dout), ip(di), ip(dp), n_write)
        _ = part^
    elif kind == 0:
        launch[adapt_avg_fwd_at](ctx, fp(da), fp(da), fp(dout), fp(dout), ip(di), ip(dp), n_write)
    elif kind == 1:
        launch[adapt_avg_bwd_at](ctx, fp(da), fp(da), fp(dout), fp(dout), ip(di), ip(dp), n_write)
    elif kind == 2:
        launch[adapt_max_fwd_at](ctx, fp(da), fp(da), fp(dout), fp(dout), ip(di), ip(dp), n_write)
    else:
        launch[adapt_max_bwd_at](ctx, fp(da), fp(da), fp(dout), fp(dout), ip(di), ip(dp), n_write)
    m_fetch(ctx, dout, a[1], n_write, isdev(dev, 1))
    if kind == 2:
        m_fetch_i(ctx, di, a[2], nout, isdev(dev, 2))
    ctx.synchronize()
    _ = da^
    _ = dp^
    _ = dout^
    _ = di^
    _ = ctx^


def _graph_in(ctx: DeviceContext, slot: Int, addr: Int, n: Int, d: Bool, used: Bool) raises -> DeviceBuffer[DType.float32]:
    """A graph-op float argument the kind reads, or a one-word placeholder."""
    if used:
        return m_in(ctx, slot, addr, n, d)
    return ws(ctx, slot, 1)


def _graph_aux(ctx: DeviceContext, addr: Int, n: Int, d: Bool, reads_input: Bool) raises -> DeviceBuffer[DType.float32]:
    """The graph op's aux block: read by a backward, written by a forward."""
    if reads_input:
        return m_in(ctx, 2, addr, n, d)
    return m_out(ctx, 2, addr, n, d)


def _graph_csr(ctx: DeviceContext, addr: Int, n: Int, d: Bool, used: Bool) raises -> DeviceBuffer[DType.int32]:
    if used:
        return m_in_i(ctx, 3, addr, n, d)
    return ws_i(ctx, 3, 1)


def graph_op_m(a: List[Int], dev: Int, prm: List[Int32], kind: Int) raises:
    """a = [a, b, aux, out, csr (int32, n + 1 + 2 * nnz words)]; prm = [n, F,
    nnz, 0]. kind 0 SAGE max forward (a = h; aux 2nF written), 1 its
    backward (a = h, b = g, aux read; the TRANSPOSED csr), 2 row L2
    normalize forward (a = x; aux n written), 3 its backward (a = y, b = g,
    aux read): `graph_op_device`'s launches. b is touched only by the
    backwards, csr only by the SAGE kinds."""
    var n = Int(prm[0])
    var F = Int(prm[1])
    var nnz = Int(prm[2])
    var nf = n * F
    var naux = 2 * nf if kind < 2 else n
    var bwd = kind == 1 or kind == 3
    var ctx = cnn_ctx()
    var da = m_in(ctx, 0, a[0], nf, isdev(dev, 0))
    var db = _graph_in(ctx, 1, a[1], nf, isdev(dev, 1), bwd)
    var dx = _graph_aux(ctx, a[2], naux, isdev(dev, 2), bwd)
    var dq = _graph_csr(ctx, a[4], n + 1 + 2 * nnz, isdev(dev, 4), kind < 2)
    var dp = put_prm(ctx, 4, prm)
    var dout = m_out(ctx, 5, a[3], nf, isdev(dev, 3))
    if kind == 0:
        launch[sage_max_fwd_at](ctx, fp(da), fp(db), fp(dx), fp(dout), ip(dq), ip(dp), nf)
    elif kind == 1:
        launch[sage_max_bwd_at](ctx, fp(da), fp(db), fp(dx), fp(dout), ip(dq), ip(dp), nf)
    elif kind == 2:
        launch[l2norm_fwd_at](ctx, fp(da), fp(db), fp(dx), fp(dout), ip(dq), ip(dp), n)
    else:
        launch[l2norm_bwd_at](ctx, fp(da), fp(db), fp(dx), fp(dout), ip(dq), ip(dp), n)
    m_fetch(ctx, dout, a[3], nf, isdev(dev, 3))
    if not bwd:
        m_fetch(ctx, dx, a[2], naux, isdev(dev, 2))
    ctx.synchronize()
    _ = da^
    _ = db^
    _ = dx^
    _ = dq^
    _ = dp^
    _ = dout^
    _ = ctx^


def gcn_norm_m(a: List[Int], dev: Int, prm: List[Int32]) raises:
    """a = [w (nnz), vals (nnz), csr (int32, n + 1 + 2 * nnz words)]; prm =
    [n, F, nnz, mode]: `gcn_norm_device`'s two launches."""
    var n = Int(prm[0])
    var nnz = Int(prm[2])
    var ctx = cnn_ctx()
    var dw = m_in(ctx, 0, a[0], nnz, isdev(dev, 0))
    var dq = m_in_i(ctx, 1, a[2], n + 1 + 2 * nnz, isdev(dev, 2))
    var dp = put_prm(ctx, 2, prm)
    var dis = ws(ctx, 3, n)
    var vals = m_out(ctx, 4, a[1], nnz, isdev(dev, 1))
    launch[gcn_deg_at](ctx, fp(dw), fp(dis), fp(dis), fp(dis), ip(dq), ip(dp), n)
    launch[gcn_norm_at](ctx, fp(dw), fp(dis), fp(vals), fp(vals), ip(dq), ip(dp), nnz)
    m_fetch(ctx, vals, a[1], nnz, isdev(dev, 1))
    ctx.synchronize()
    _ = dw^
    _ = dq^
    _ = dp^
    _ = dis^
    _ = vals^
    _ = ctx^


def pad2d_m(a: List[Int], dev: Int, prm: List[Int32], backward: Bool) raises:
    """a = [in, out]; prm = [N, C, H, W, top, bottom, left, right, mode].
    Forward: in x (N, C, H, W), out the padded tensor; backward: in the
    padded gradient, out dx. `pad2d_forward_into` / `pad2d_backward_into`'s
    launch (`map2_m` with the second operand unused)."""
    var nc = Int(prm[0]) * Int(prm[1])
    var nx = nc * Int(prm[2]) * Int(prm[3])
    var np_ = nc * (Int(prm[2]) + Int(prm[4]) + Int(prm[5])) * (Int(prm[3]) + Int(prm[6]) + Int(prm[7]))
    # map2's addresses are [a, b (unused, nb == 0), dst]: bit 0 stays the
    # input's, the output's bit moves from 1 to 2, the unused b is a host slot
    var d3 = (dev & 1) | (((dev >> 1) & 1) << 2)
    if backward:
        map2_m[pad_bwd_at]([a[0], a[0], a[1]], d3, np_, 0, nx, prm)
    else:
        map2_m[pad_fwd_at]([a[0], a[0], a[1]], d3, nx, 0, np_, prm)


def chan_copy_m(a: List[Int], dev: Int, prm: List[Int32], place: Bool) raises:
    """a = [src, dst]; prm = [N, C, HW, cg, c0] (x_cnn/ops.mojo "channel
    groups"). Slice: src the full (N, C, HW) tensor, dst the (N, cg, HW)
    part. Place: src the part, dst the full tensor, which must be resident
    (only the group's words are written; a host dst has no full copy to
    download)."""
    var N = Int(prm[0])
    var hw = Int(prm[2])
    var full = N * Int(prm[1]) * hw
    var part = N * Int(prm[3]) * hw
    if place and not isdev(dev, 1):
        raise Error("x_cnn chan place: the destination must be a resident array")
    var ctx = cnn_ctx()
    var ds = m_in(ctx, 0, a[0], part if place else full, isdev(dev, 0))
    var dp = put_prm(ctx, 1, prm)
    var dd = m_out(ctx, 2, a[1], full if place else part, isdev(dev, 1))
    if place:
        launch[chan_place_at](ctx, fp(ds), fp(ds), fp(dd), fp(dd), ip(dp), ip(dp), part)
    else:
        launch[chan_slice_at](ctx, fp(ds), fp(ds), fp(dd), fp(dd), ip(dp), ip(dp), part)
        m_fetch(ctx, dd, a[1], part, isdev(dev, 1))
    ctx.synchronize()
    _ = ds^
    _ = dp^
    _ = dd^
    _ = ctx^


def adam_into[resident: Bool = False](w: FP, g: FP, mv: FP, hyper: List[Float32], n: Int) raises:
    """In place: w and mv = [m (n) | v (n)]."""
    var ctx = cnn_ctx()
    var dw = put[resident](ctx, 0, w, n)
    var dg = put[resident](ctx, 1, g, n)
    var dm = put[resident](ctx, 2, mv, 2 * n)
    var dh = put_hyper(ctx, 3, hyper)
    var prm: List[Int32] = [Int32(n)]
    var dp = put_prm(ctx, 4, prm)
    launch[adam_at](ctx, fp(dw), fp(dg), fp(dm), fp(dh), ip(dp), ip(dp), n)
    fetch[resident](ctx, dw, w, n)
    fetch[resident](ctx, dm, mv, 2 * n)
    ctx.synchronize()
    _ = prm^
    _ = dw^
    _ = dg^
    _ = dm^
    _ = dh^
    _ = dp^
    _ = ctx^


def adam_device(w: List[Float32], g: List[Float32], mv: List[Float32], hyper: List[Float32]) raises -> List[Float32]:
    """[w' | mv'] (the List form, for the seam check)."""
    var n = len(w)
    var sw = w.copy()
    var sg = g.copy()
    var sm = mv.copy()
    adam_into(lp(sw), lp(sg), lp(sm), hyper, n)
    sw.extend(sm^)
    _ = sg^
    return sw^


def opt_many_resident[adam: Bool](
    ws_: List[Int], gs: List[Int], bs: List[Int], ns: List[Int], hyper: List[Float32]
) raises:
    """lane/cnn-apple2: one optimizer step over EVERY parameter of a trainer
    step in one entry (one wait instead of one per parameter): per parameter
    `j` the same launch `sgd_into` / `adam_into` makes (`sgd_at` / `adam_at`
    on resident w, g and buffer, the step's one hyper block, p[0] = n_j), in
    the caller's order. Each launch touches only its own parameter's arrays,
    so the words are the per-parameter entries' words."""
    var ctx = cnn_ctx()
    var dh = put_hyper(ctx, 3, hyper)
    var prm = List[Int32]()
    for j in range(len(ns)):  # small-loop(ns: parameter tensors of the model): per-launch length list for the device
        prm.append(Int32(ns[j]))
    var dp = put_prm(ctx, 4, prm)
    var pp = ip(dp)
    for j in range(len(ns)):
        var pw = FP(unsafe_from_address=ws_[j])
        var pg = FP(unsafe_from_address=gs[j])
        var pb = FP(unsafe_from_address=bs[j])
        comptime if adam:
            launch[adam_at](ctx, pw, pg, pb, fp(dh), pp + j, pp + j, ns[j])
        else:
            launch[sgd_at](ctx, pw, pg, pb, fp(dh), pp + j, pp + j, ns[j])
    ctx.synchronize()
    _ = prm^
    _ = dh^
    _ = dp^
    _ = ctx^


# TOMBSTONE: x_cnn_res_gather (res_gather_pair, its two-gather form; unused: no caller since lane x8, only python/mojolearn/tests/test_x_cnn_repeat.py) deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/XCNN_RES_GATHER.patch


# TOMBSTONE: the classifier's device epoch pieces (epoch_rows_download, res_gather_pair_perm and its gather kernel, adam_hyper_resident, adam_hyper_download, opt_many_resident_h, softmax_xent_res_loss) deleted 2026-11-09 by lane/x8-cnn-on-executor; code recoverable at f59d913b0b.
# Restore: git apply experiments/removed/X8_CNN_HAND_EPOCH.patch


# ------------------------------------------------------------ the conv block
# DEVIATION 5717 (phase d, 2026-09-27): CNNClassifier's block, Conv2d ->
# ReLU -> MaxPool2d, in ONE entry each way, so the activations between the
# three stay on the device. The same element functions and the same GEMMs,
# launched in the same order on the same values as the three separate layer
# entries: neither tier's bits move. The backward RECOMPUTES the conv output
# (im2col, GEMM NT, conv_out) from the input it uploads anyway for the
# weight gradient, instead of carrying it through the host; the recompute is
# the forward's own kernels on the forward's own inputs, so its bits are the
# forward's. `pool` False is Conv2d -> ReLU (the map is smaller than the
# window). `need_dx` False skips col2im and the NN GEMM (the first block's
# input gradient, which the trainer never reads).


def _conv_relu_on_device(
    ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], mut dw: DeviceBuffer[DType.float32],
    mut dbias: DeviceBuffer[DType.float32], mut dp: DeviceBuffer[DType.int32], mut cols: DeviceBuffer[DType.float32],
    mut y2: DeviceBuffer[DType.float32], mut yconv: DeviceBuffer[DType.float32], rows: Int, OC: Int, ckk: Int,
    N: Int, C: Int, need_cols: Bool = True, relu_addr: Int = 0,
) raises -> Bool:
    """Returns whether the optional NN45 ReLU output was written.
    cols = im2col(x); y2 = cols . W^T; yconv = the NCHW conv output (+ bias).
    lane/cnn-apple2: a one-leaf k of at most DC_MAXK (the first block, C*9
    = 27) runs `direct_conv_kernel` instead: the same cols words (written
    only when `need_cols`), each output cell the contract's one-leaf chain,
    no y2."""
    var relu_out = FP(unsafe_from_address=relu_addr) if relu_addr != 0 else fp(yconv)
    var fuse_relu = Int32(1 if relu_addr != 0 else 0)
    comptime if NI12_IMPLICIT_CONV:
        if rows > 0 and OC > 0 and ni12_implicit_layer(OC, ckk):
            # lane gap-gemm-layers: the backward's dW gathers the columns
            # too (`_implicit_wgrad`, the same per-layer rule), so `need_cols`
            # never builds them. A narrow layer (ni12_implicit_layer) falls through
            # to the direct conv / im2col + GEMM below, which honour `need_cols`.
            var lp = contract_partition(ckk)
            ctx.enqueue_function[implicit_conv_kernel](
                fp(dx), fp(dw), fp(dbias), fp(yconv), ip(dp), Int32(rows),
                Int32(lp[0]), Int32(lp[1]), relu_out, fuse_relu,
                grid_dim=((rows + NI12_TM - 1) // NI12_TM, (OC + NI12_TN - 1) // NI12_TN, 1),
                block_dim=(NI12_THREADS, 1, 1),
            )
            return relu_addr != 0
    comptime if DIRECT_CONV:
        if ckk <= DC_MAXK and OC * ckk <= DC_MAXW and rows > 0:
            ctx.enqueue_function[direct_conv_kernel](
                fp(dx), fp(dw), fp(dbias), fp(cols), fp(yconv), ip(dp), Int32(rows), Int32(1 if need_cols else 0), relu_out, fuse_relu,
                grid_dim=((rows + DC_TPB - 1) // DC_TPB, 1, 1), block_dim=(DC_TPB, 1, 1),
            )
            return False
    _im2col(ctx, dx, cols, dp, rows, ckk, C)
    device_gemm(ctx, y2, cols, dw, rows, OC, ckk, OP_NT)
    _conv_out(ctx, y2, dbias, yconv, dp, N, rows // N, OC)
    return False


def _conv_out(
    ctx: DeviceContext, mut y2: DeviceBuffer[DType.float32], mut dbias: DeviceBuffer[DType.float32],
    mut yconv: DeviceBuffer[DType.float32], mut dp: DeviceBuffer[DType.int32], N: Int, S: Int, OC: Int,
) raises:
    """The GEMM rows to NCHW (+ bias): the tiled kernel."""
    if N > 0 and S > 0 and OC > 0:
        var g = _tiled_grid(N, S, OC)
        ctx.enqueue_function[conv_out_tiled_kernel](
            fp(y2), fp(dbias), fp(yconv), ip(dp), Int32(S), Int32(OC),
            grid_dim=(g[0], g[1], g[2]), block_dim=(_LT, _LR, 1),
        )


#: lane max-kernels-ab: the arm's two workspace slots (above GEMM_WS_SLOT, used by no other entry): the NHWC copy
#: of x and MAX's NHWC output when the caller's y2 is a one-word implicit-layer slot.
comptime MAX_CONV_XT_SLOT = 32
comptime MAX_CONV_Y_SLOT = 33


def _max_conv_relu_on_device(
    ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], mut dw: DeviceBuffer[DType.float32],
    mut dbias: DeviceBuffer[DType.float32], mut dp: DeviceBuffer[DType.int32], mut cols: DeviceBuffer[DType.float32],
    mut y2: DeviceBuffer[DType.float32], mut yconv: DeviceBuffer[DType.float32], rows: Int, OC: Int, ckk: Int,
    N: Int, C: Int, need_cols: Bool, relu_addr: Int, prm: List[Int32],
) raises -> Bool:
    """EXPERIMENT MOJOLEARN_CNN_FAST_MAX_CONV (x_cnn/max_conv_arm.mojo; default off, called only under
    `comptime if CNN_FAST_MAX_CONV`): `_conv_relu_on_device` with the convolution on MAX's conv_gpu where no
    im2col columns are owed to a backward (`need_cols` False, or an implicit layer, which keeps none); yconv
    is then `_conv_out` of MAX's NHWC rows, the same epilogue as after our GEMM, and the ReLU is the caller's
    (returns False). Every other call is `_conv_relu_on_device` unchanged. Per call on the arm: one NCHW ->
    NHWC launch, MAX's launches, the bias / layout launch; no wait, no allocation once the slots have grown."""
    comptime if CNN_FAST_MAX_CONV:
        # lane w491 (2026-12-18): MAX's convolution is cuDNN on sm_80 / sm_89 and aborts the process where cuDNN
        # is not loadable; then our kernels below (x_cnn/max_conv_backend_fast.mojo, one probe per process)
        from x_cnn.max_conv_backend_fast import max_conv_backend_available
        if rows > 0 and OC > 0 and N > 0 and (not need_cols or ni12_implicit_layer(OC, ckk)) and max_conv_backend_available():
            var H = Int(prm[CP_H]); var W = Int(prm[CP_W])
            var xt = ws(ctx, MAX_CONV_XT_SLOT, N * C * H * W)
            var yt = ws(ctx, MAX_CONV_Y_SLOT, rows * OC)
            max_conv_nhwc_into(
                ctx, fp(dx), fp(dw), fp(xt), fp(yt), N, C, H, W, OC,
                Int(prm[CP_KH]), Int(prm[CP_KW]), Int(prm[CP_SH]), Int(prm[CP_SW]),
                Int(prm[CP_PH]), Int(prm[CP_PW]), Int(prm[CP_DH]), Int(prm[CP_DW]),
                Int(prm[CP_OH]), Int(prm[CP_OW]),
            )
            _conv_out(ctx, yt, dbias, yconv, dp, N, rows // N, OC)
            _ = xt^
            _ = yt^
            return False
    return _conv_relu_on_device(ctx, dx, dw, dbias, dp, cols, y2, yconv, rows, OC, ckk, N, C, need_cols, relu_addr)


def conv_block_forward_into[resident: Bool = False](
    x: FP, w: FP, bias: FP, cprm: List[Int32], pprm: List[Int32], pool: Bool, dst: FP, idx_out: IP,
    save_cols: Int = 0, save_y: Int = 0, may_defer: Bool = False,
) raises:
    """dst = maxpool(relu(conv(x))) (idx_out its winners), or relu(conv(x)) when `pool` is False.
    Resident with `save_cols` and `save_y` (device addresses, rows*C*KH*KW and
    N*OC*OH*OW floats): the im2col matrix and the conv output are written
    there for the backward to read instead of recomputing them.
    `may_defer`: see entry_end."""
    var N = Int(cprm[CP_N]); var C = Int(cprm[CP_C]); var OC = Int(cprm[CP_OC])
    var ckk = C * Int(cprm[CP_KH]) * Int(cprm[CP_KW])
    var rows = N * Int(cprm[CP_OH]) * Int(cprm[CP_OW])
    var ny = rows * OC
    var no = _pool_sizes(pprm)[1] if pool else ny
    var ctx = cnn_ctx()
    var dx = put[resident](ctx, 0, x, N * C * Int(cprm[CP_H]) * Int(cprm[CP_W]))
    var dw = put[resident](ctx, 1, w, OC * ckk)
    var dbias = put[resident](ctx, 2, bias, OC)
    var dp = put_prm(ctx, 3, cprm)
    var saved = resident and save_y != 0 and save_cols != 0
    # an implicit layer's save slot is one word (cnn_block_saved_sizes): nothing writes cols
    var implicit = ni12_implicit_layer(OC, ckk)
    var ncols = 1 if implicit else rows * ckk
    var cols = view(ctx, FP(unsafe_from_address=save_cols), ncols) if saved else ws(ctx, 4, ncols)
    var y2 = ws(ctx, 5, 1 if implicit else rows * OC)
    var yconv = view(ctx, FP(unsafe_from_address=save_y), ny) if saved else ws(ctx, 6, ny)
    var pout = outb[resident](ctx, 7, dst, no)
    var relu_addr = 0
    var fused_relu: Bool
    comptime if CNN_FAST_MAX_CONV:
        fused_relu = _max_conv_relu_on_device(ctx, dx, dw, dbias, dp, cols, y2, yconv, rows, OC, ckk, N, C, saved, relu_addr, cprm)
    else:
        fused_relu = _conv_relu_on_device(ctx, dx, dw, dbias, dp, cols, y2, yconv, rows, OC, ckk, N, C, saved, relu_addr)
    # the block's output: the pool's, or the ReLU's when there is no pool
    if pool:
        var dpp = put_prm(ctx, 9, pprm)
        var di = outb_i[resident](ctx, 10, idx_out, no)
        # DEVIATION 5720: ReLU and the max pool in one launch (the same values)
        launch[relu_maxpool_fwd_at](ctx, fp(yconv), fp(pout), fp(pout), fp(pout), ip(di), ip(dpp), no)
        fetch[resident](ctx, pout, dst, no)
        fetch_i[resident](ctx, di, idx_out, no)
        entry_end(ctx, resident, may_defer, prm_block_cached(cprm) and prm_block_cached(pprm))
        _ = dpp^
        _ = di^
    else:
        if not fused_relu:
            launch[relu_fwd_at](ctx, fp(yconv), fp(yconv), fp(pout), fp(pout), ip(dp), ip(dp), ny)
        fetch[resident](ctx, pout, dst, ny)
        entry_end(ctx, resident, may_defer, prm_block_cached(cprm))
    _ = dx^
    _ = dw^
    _ = dbias^
    _ = dp^
    _ = cols^
    _ = y2^
    _ = yconv^
    _ = pout^
    _ = ctx^


# ---------------------------------------------------------------------------
# THE GRAPH LAYERS' CSR VIEWS, BUILT ON THE DEVICE (cpu-gpu-cleanup n-pyneural,
# 2026-10-02). `_expansion_cnn._Graph` sorted the edge list on the host in
# NumPy (a stable argsort of `row * n + col`, a bincount and a cumsum), host
# work that dominated a graph layer's forward at a million edges. Here: two
# stable LSD radix sorts of (u32 key, edge id) pairs (`core/fast_radix_sort`,
# by column, then by row: the lexsort order exactly, ties in edge order), a
# gather and a row-pointer kernel. Integer work only: the answer is unique,
# so every vendor and the host twin agree on every word.
# ---------------------------------------------------------------------------

comptime UP = MutPointer[UInt32, MutAnyOrigin]


def _csr_key_init_kernel(keys: UP, ids: UP, cols: IP, nnz: Int32):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(nnz):
        return
    keys[e] = cols[e].cast[DType.uint32]()
    ids[e] = UInt32(e)


def _csr_key_rows_kernel(keys: UP, ids: UP, rows: IP, nnz: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(nnz):
        return
    keys[i] = rows[Int(ids[i])].cast[DType.uint32]()


def _csr_gather_kernel(csr: IP, order: IP, ids: UP, rows: IP, cols: IP, n: Int32, nnz: Int32):
    """`[rowptr | col | row]`'s two edge blocks in sorted order, and the order."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var m = Int(nnz)
    if i >= m:
        return
    var e = Int(ids[i])
    var base = Int(n) + 1
    csr[base + i] = cols[e]
    csr[base + m + i] = rows[e]
    order[i] = Int32(e)


def _csr_rowptr_kernel(csr: IP, sorted_rows: UP, n_in: Int32, nnz: Int32):
    """`rowptr[r]` = the first sorted position whose row is >= r, one thread
    per row `r` in [0, n] by a binary search of the sorted rows (no thread
    walks a run of empty rows, so a skewed graph costs no serial tail)."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(n_in)
    if r > n:
        return
    var lo = 0
    var hi = Int(nnz)
    while lo < hi:
        var mid = (lo + hi) // 2
        if Int(sorted_rows[mid]) < r:
            lo = mid + 1
        else:
            hi = mid
    csr[r] = Int32(lo)


def csr_build_device(rows_h: IP, cols_h: IP, nnz: Int, n: Int, csr_out: IP, order_out: IP) raises:
    """The CSR view of `nnz` edges over `n` nodes with rows `rows_h` and
    columns `cols_h` (host int32, each in [0, n)): `csr_out` gets
    `[rowptr (n + 1) | col (nnz) | row (nnz)]` in ascending (row, col) order
    with ties in edge order, `order_out` the edge ids in that order."""
    var ctx = cnn_ctx()
    var m = max(1, nnz)
    var rows_d = ctx.enqueue_create_buffer[DType.int32](m)
    var cols_d = ctx.enqueue_create_buffer[DType.int32](m)
    var keys = ctx.enqueue_create_buffer[DType.uint32](m)
    var ids = ctx.enqueue_create_buffer[DType.uint32](m)
    var tkeys = ctx.enqueue_create_buffer[DType.uint32](m)
    var tids = ctx.enqueue_create_buffer[DType.uint32](m)
    var counts = ctx.enqueue_create_buffer[DType.int32](max(1, frs_counts_len(m)))
    var csr_d = ctx.enqueue_create_buffer[DType.int32](n + 1 + 2 * nnz)
    var order_d = ctx.enqueue_create_buffer[DType.int32](m)
    var grid = (m + TPB - 1) // TPB
    if nnz > 0:
        ctx.enqueue_copy(dst_buf=rows_d, src_ptr=rows_h)
        ctx.enqueue_copy(dst_buf=cols_d, src_ptr=cols_h)
        ctx.enqueue_function[_csr_key_init_kernel](
            keys.unsafe_ptr(), ids.unsafe_ptr(), cols_d.unsafe_ptr(), Int32(nnz),
            grid_dim=grid, block_dim=TPB,
        )
        fast_radix_sort_pairs_u32(ctx, nnz, keys, ids, tkeys, tids, counts)
        ctx.enqueue_function[_csr_key_rows_kernel](
            keys.unsafe_ptr(), ids.unsafe_ptr(), rows_d.unsafe_ptr(), Int32(nnz),
            grid_dim=grid, block_dim=TPB,
        )
        fast_radix_sort_pairs_u32(ctx, nnz, keys, ids, tkeys, tids, counts)
        ctx.enqueue_function[_csr_gather_kernel](
            csr_d.unsafe_ptr(), order_d.unsafe_ptr(), ids.unsafe_ptr(), rows_d.unsafe_ptr(),
            cols_d.unsafe_ptr(), Int32(n), Int32(nnz),
            grid_dim=grid, block_dim=TPB,
        )
    ctx.enqueue_function[_csr_rowptr_kernel](
        csr_d.unsafe_ptr(), keys.unsafe_ptr(), Int32(n), Int32(nnz),
        grid_dim=(n + 1 + TPB - 1) // TPB, block_dim=TPB,
    )
    ctx.enqueue_copy(dst_ptr=csr_out, src_buf=csr_d)
    if nnz > 0:
        ctx.enqueue_copy(
            dst_ptr=order_out, src_buf=order_d.create_sub_buffer[DType.int32](0, nnz)
        )
    ctx.synchronize()
    _ = rows_d^
    _ = cols_d^
    _ = keys^
    _ = ids^
    _ = tkeys^
    _ = tids^
    _ = counts^
    _ = csr_d^
    _ = order_d^
    _ = ctx^


# ---------------------------------------------------------------------------
# lane fix-n1-lm-neural (2026-10-04), IDN_GCN_LOOPS_DEV (x_cnn/ops.mojo):
# GCNConv's add_remaining_self_loops on the device. Every edge gets the key
# 0 (not a loop) or 1 + node (a loop); one stable radix sort puts the kept
# edges first in edge order and each node's loops together in edge order.
# The output is the kept edges, then one loop per node i carrying the
# weight of node i's LAST loop in edge order (NumPy's `loop_w[src[loop]] =
# w[loop]`), else `fill`. Copies only: the same words on every column.
# ---------------------------------------------------------------------------


def _gcn_loop_key_kernel(keys: UP, ids: UP, src: IP, dst: IP, nnz: Int32):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(nnz):
        return
    var s = src[e]
    if s == dst[e]:
        keys[e] = s.cast[DType.uint32]() + UInt32(1)
    else:
        keys[e] = UInt32(0)
    ids[e] = UInt32(e)


@always_inline
def _gcn_lower_bound(keys: UP, nnz: Int, v: UInt32) -> Int:
    """The first sorted position whose key is >= v."""
    var lo = 0
    var hi = nnz
    while lo < hi:
        var mid = (lo + hi) // 2
        if keys[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _gcn_loop_kept_kernel(keys: UP, ids: UP, src: IP, dst: IP, w: FP, so: IP, dso: IP, wo: FP, nnz: Int32):
    """Sorted position p < K (key 0) copies kept edge ids[p] to slot p."""
    var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if p >= Int(nnz):
        return
    if keys[p] != UInt32(0):
        return
    var e = Int(ids[p])
    so[p] = src[e]
    dso[p] = dst[e]
    wo[p] = w[e]


def _gcn_loop_nodes_kernel(
    keys: UP, ids: UP, w: FP, so: IP, dso: IP, wo: FP, kout: IP, n: Int32, nnz: Int32, fill: Float32
):
    """Node i writes its loop at slot K + i (K = the kept count, found by a
    binary search of the sorted keys); node 0 also writes K."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    var m = Int(nnz)
    var k = _gcn_lower_bound(keys, m, UInt32(1))
    var lo = _gcn_lower_bound(keys, m, UInt32(i) + UInt32(1))
    var hi = _gcn_lower_bound(keys, m, UInt32(i) + UInt32(2))
    var wi = fill
    if hi > lo:
        wi = w[Int(ids[hi - 1])]
    so[k + i] = Int32(i)
    dso[k + i] = Int32(i)
    wo[k + i] = wi
    if i == 0:
        kout[0] = Int32(k)


def gcn_loops_device(
    src_h: IP, dst_h: IP, w_h: FP, nnz: Int, n: Int, fill: Float32, src_out: IP, dst_out: IP, w_out: FP
) raises -> Int:
    """The edge list with GCN's remaining self loops (host arrays in; the
    outputs hold nnz + n slots, the first K + n written). Returns K, the
    number of kept (non-loop) edges."""
    var ctx = cnn_ctx()
    var m = max(1, nnz)
    var t = nnz + n
    var src_d = ctx.enqueue_create_buffer[DType.int32](m)
    var dst_d = ctx.enqueue_create_buffer[DType.int32](m)
    var w_d = ctx.enqueue_create_buffer[DType.float32](m)
    var keys = ctx.enqueue_create_buffer[DType.uint32](m)
    var ids = ctx.enqueue_create_buffer[DType.uint32](m)
    var tkeys = ctx.enqueue_create_buffer[DType.uint32](m)
    var tids = ctx.enqueue_create_buffer[DType.uint32](m)
    var counts = ctx.enqueue_create_buffer[DType.int32](max(1, frs_counts_len(m)))
    var so_d = ctx.enqueue_create_buffer[DType.int32](t)
    var do_d = ctx.enqueue_create_buffer[DType.int32](t)
    var wo_d = ctx.enqueue_create_buffer[DType.float32](t)
    var k_d = ctx.enqueue_create_buffer[DType.int32](1)
    var grid = (m + TPB - 1) // TPB
    if nnz > 0:
        ctx.enqueue_copy(dst_buf=src_d, src_ptr=src_h)
        ctx.enqueue_copy(dst_buf=dst_d, src_ptr=dst_h)
        ctx.enqueue_copy(dst_buf=w_d, src_ptr=w_h)
        ctx.enqueue_function[_gcn_loop_key_kernel](
            keys.unsafe_ptr(), ids.unsafe_ptr(), src_d.unsafe_ptr(), dst_d.unsafe_ptr(), Int32(nnz),
            grid_dim=grid, block_dim=TPB,
        )
        fast_radix_sort_pairs_u32(ctx, nnz, keys, ids, tkeys, tids, counts)
        ctx.enqueue_function[_gcn_loop_kept_kernel](
            keys.unsafe_ptr(), ids.unsafe_ptr(), src_d.unsafe_ptr(), dst_d.unsafe_ptr(), w_d.unsafe_ptr(),
            so_d.unsafe_ptr(), do_d.unsafe_ptr(), wo_d.unsafe_ptr(), Int32(nnz),
            grid_dim=grid, block_dim=TPB,
        )
    ctx.enqueue_function[_gcn_loop_nodes_kernel](
        keys.unsafe_ptr(), ids.unsafe_ptr(), w_d.unsafe_ptr(), so_d.unsafe_ptr(), do_d.unsafe_ptr(),
        wo_d.unsafe_ptr(), k_d.unsafe_ptr(), Int32(n), Int32(nnz), fill,
        grid_dim=(n + TPB - 1) // TPB, block_dim=TPB,
    )
    ctx.enqueue_copy(dst_ptr=src_out, src_buf=so_d)
    ctx.enqueue_copy(dst_ptr=dst_out, src_buf=do_d)
    ctx.enqueue_copy(dst_ptr=w_out, src_buf=wo_d)
    var kh = download_i32(ctx, k_d, 1)
    ctx.synchronize()
    _ = src_d^
    _ = dst_d^
    _ = w_d^
    _ = keys^
    _ = ids^
    _ = tkeys^
    _ = tids^
    _ = counts^
    _ = so_d^
    _ = do_d^
    _ = wo_d^
    _ = k_d^
    _ = ctx^
    return Int(kh[0])


# ---------------------------------------------------------------------------
# lane migrate-neural-2: the graph layers' per-entry value moves on the device
# (GCNConv / SAGEConv forward; they were NumPy fancy indexing on the host).
# Copies only: the same words land in the same places.

def _perm_gather_kernel(out_buf: FP, src: FP, idx: IP, n: Int32):
    """out[i] = src[idx[i]]."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    out_buf[i] = src[Int(idx[i])]


def _perm_inverse_kernel(inv: IP, order: IP, n: Int32):
    """inv[order[i]] = i (order is a permutation of [0, n))."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    inv[Int(order[i])] = Int32(i)


def _vals_t_kernel(out_buf: FP, vals_f: FP, inv_f: IP, order_t: IP, n: Int32):
    """out[j] = vals_f[inv_f[order_t[j]]]: the forward view's value of the
    edge at transposed position j."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j >= Int(n):
        return
    out_buf[j] = vals_f[Int(inv_f[Int(order_t[j])])]


def perm_gather_device(src_h: FP, idx_h: IP, out_h: FP, n_src: Int, n: Int) raises:
    """out[i] = src[idx[i]] for i < n (`w[g.order_f]`); host pointers."""
    if n <= 0:
        return
    var ctx = cnn_ctx()
    var src = ctx.enqueue_create_buffer[DType.float32](max(1, n_src))
    var idx = ctx.enqueue_create_buffer[DType.int32](n)
    var out = ctx.enqueue_create_buffer[DType.float32](n)
    if n_src > 0:
        ctx.enqueue_copy(dst_buf=src, src_ptr=src_h)
    ctx.enqueue_copy(dst_buf=idx, src_ptr=idx_h)
    ctx.enqueue_function[_perm_gather_kernel](
        out.unsafe_ptr(), src.unsafe_ptr(), idx.unsafe_ptr(), Int32(n),
        grid_dim=(n + TPB - 1) // TPB, block_dim=TPB,
    )
    ctx.enqueue_copy(dst_ptr=out_h, src_buf=out)
    ctx.synchronize()
    _ = src^
    _ = idx^
    _ = out^
    _ = ctx^


def vals_t_device(vals_f_h: FP, order_f_h: IP, order_t_h: IP, out_h: FP, nnz: Int) raises:
    """`_Graph.vals_t(vals_f)`: by_edge[order_f] = vals_f, then
    out = by_edge[order_t]; host pointers."""
    if nnz <= 0:
        return
    var ctx = cnn_ctx()
    var vals = ctx.enqueue_create_buffer[DType.float32](nnz)
    var of = ctx.enqueue_create_buffer[DType.int32](nnz)
    var ot = ctx.enqueue_create_buffer[DType.int32](nnz)
    var inv = ctx.enqueue_create_buffer[DType.int32](nnz)
    var out = ctx.enqueue_create_buffer[DType.float32](nnz)
    ctx.enqueue_copy(dst_buf=vals, src_ptr=vals_f_h)
    ctx.enqueue_copy(dst_buf=of, src_ptr=order_f_h)
    ctx.enqueue_copy(dst_buf=ot, src_ptr=order_t_h)
    var grid = (nnz + TPB - 1) // TPB
    ctx.enqueue_function[_perm_inverse_kernel](inv.unsafe_ptr(), of.unsafe_ptr(), Int32(nnz), grid_dim=grid, block_dim=TPB)
    ctx.enqueue_function[_vals_t_kernel](
        out.unsafe_ptr(), vals.unsafe_ptr(), inv.unsafe_ptr(), ot.unsafe_ptr(), Int32(nnz),
        grid_dim=grid, block_dim=TPB,
    )
    ctx.enqueue_copy(dst_ptr=out_h, src_buf=out)
    ctx.synchronize()
    _ = vals^
    _ = of^
    _ = ot^
    _ = inv^
    _ = out^
    _ = ctx^
