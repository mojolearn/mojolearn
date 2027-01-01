# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Recurrent trainer on the tape (rnn_fit's only backward since 2026-10-19).
#
# The hand-written recurrence kernels stay: OP_CELL_FWD_H / OP_CELL_BWD_H
# (sequence/ops.mojo) and the scan OP_CELL_FWD_SCAN / OP_CELL_BWD_SCAN
# (sequence/recurrent_scan.mojo). What moves to the tape is the model-level
# assembly of sequence/recurrent.mojo::backward: the head GEMM and column sum,
# the zero-padded h_T delta, the per-layer input-projection deltas and the
# hand-chained layer order. Three custom rules carry the existing launches:
#
#   RNN_LINEAR     Y = X W^T (+ b), W in the PyTorch [out, in] layout. The
#                  backward is the existing dW / db / dX launches, including
#                  the SEQ_WGRAD_BLOCKED order for the input projections.
#   RNN_LAYER      one scanned layer: gx [T B, G H] -> h_1..h_T [T B, H] with
#                  W_hh, b_hh. The backward is the existing cell (or scan)
#                  backward plus the dW_hh / db_hh launches.
#   RNN_LAST_STEP  the view h_T of a layer's output; its backward places the
#                  upstream rows at step T - 1 of a zeroed sequence gradient.
#                  (The trainer does not use it: its head is an RNN_LINEAR
#                  over the last B rows of the top layer's sequence, see
#                  rnn_head, which writes dh_T in place like the hand path.)
#   RNN_CELL_LAST  (lane w642b, PyTorch alignment N5 defect 9: Session.lstm's return_state=True in a recording
#                  session) the LSTM's final cell state c_n, a node over the layer's output y; its backward copies
#                  dL/dc_n into the layer's dc buffer, where RNN_LAYER's backward starts its cell adjoint (it was
#                  a constant). It adds nothing to y's gradient (writes_total, written by the join that owns it).
#
# Every launch, argument and fold order is the hand path's. No tensor is
# used twice, so every gradient is a first contribution written in place
# and no ACCUMULATE runs; parameter gradients land in Gr (variable_into),
# the loss derivative w.dy is the head's gradient storage (custom_into),
# and a rule's destination is zero-filled only where the hand path fills
# (zeroed_destination). The gradients in Gr carried the same bits as the
# deleted hand step (HandStep) on Apple, NVIDIA and AMD.
# Scratch comes from the trainer's Work buffers, not tape.reserve, so the
# tape allocates only node gradients and contributions.

from autograd.tape import Tape, Tensor, BackwardRules
from sequence.exec_trait import Exec
from sequence.ops import (
    FP,
    Args,
    CELL_LSTM,
    OP_ACT,
    OP_CELL_BWD,
    OP_CELL_BWD_H,
    OP_CELL_BWD_H_MASK,
    OP_CELL_FWD,
    OP_CELL_FWD_H,
    OP_COPY,
    OP_GEMM,
    OP_GEMM_EPI,
    OP_SEQ_IOTA,
    OP_SEQ_OUT,
    OP_SOFTMAX,
    dummy_ptr,
    gates_of,
)
from sequence.recurrent_scan import OP_CELL_BWD_SCAN, OP_CELL_FWD_SCAN, SEQ_LSTM_SCAN, scan_routes
from sequence.recurrent import (
    Net, Work, RnnStep, RnnOptions, RnnFitSetup, SEQ_WGRAD_BLOCKED, TASK_CE, TASK_LABELS, TASK_LABELS_LESS_HALF, TASK_MSE,
    WGRAD_IDN_SCRATCH, bias_rows, fill, gather_rows, gather_seq, gemm,
)
from core.fold_x_word import LEAVE_CANON  # lane w1152: a prediction left in a hand-off slot
from autograd.rankn_layout import rankn_concat, rankn_narrow, RankNLayoutRules
from autograd.rankn_layout_ops import RN_CONCAT, RN_NARROW
from autograd.loss_ops import LS_BCE_LOGITS, LS_MSE
from autograd.per_step_ops import weighted_reduce
from autograd.losses import REDUCTION_MEAN, REDUCTION_SUM
from autograd.kernels.recurrent import colsum, wgrad_block, wgrad_blocked
from sequence.mlp import EPI_BIAS_ACT
from sequence.act_values import ACT_LOGISTIC
from sequence.gemm_split import gemm_ask_chain, gemm_split_block, gemm_split_shape
from std.sys import is_defined
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

# The recurrent trainer's backward runs on the tape (promoted 2026-10-19). One run per arm, HIGGS
# 1M rows, 16-step sequences, hidden 64, b512, 1 epoch, identical: NVIDIA L40S lstm 0.1419 -> 0.1397 s, gru 0.1256 ->
# 0.1129, rnn 0.0689 -> 0.0645; AMD MI325X lstm 0.1234 -> 0.1236, gru 0.1053 -> 0.1054, rnn 0.0709 -> 0.0718. Bits equal
# to the hand step on Apple, NVIDIA and AMD (same launches, same arguments).
# TOMBSTONE: MOJOLEARN_AUTOGRAD_RNN_OFF (hand glue, superseded by the tape) deleted 2026-10-19 by e88ae4e38; code recoverable at e88ae4e38^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_RNN_OFF.patch
# MOJOLEARN_AUTOGRAD_RNN_OFF (the hand step) and the old opt-in spelling MOJOLEARN_AUTOGRAD_RNN are refused in
# core/six_lane_experiment_guards.mojo.

# Tags in a range of their own, clear of autograd/layers.mojo (LAYER_NORM = 1),
# so one NeuralRules can later dispatch both families.
comptime RNN_LINEAR = 16
comptime RNN_LAYER = 17
comptime RNN_LAST_STEP = 18
comptime RNN_CELL_LAST = 19

# The input projection adds b_ih to GX in its own launch unless the per-step
# kernel adds it (NN42 fused, per-step path only); the deleted hand forward
# (sequence/recurrent.mojo::forward, lane X3) used the same rule.
# (Sweep 2026-11-15: NN42_INPUT_BIAS_FUSED is gone, so the input bias is always in GX; the name stays for
# sequence/checks/seams_check.mojo.)
comptime RNN_INPUT_BIAS_IN_GX = True

# Lane fx-rnn-cnn-fit (2026-11-19), default path, same bits: a projection's bias is the GEMM launch's own epilogue
# (OP_GEMM_EPI with EPI_BIAS_ACT and no activation: op_gemm for the cell, then op_bias on the word it stored,
# sequence/mlp.mojo op_gemm_epi; the launch the hand MLP has used for every layer since 2026-09-28) where it was a
# GEMM launch and then an OP_BIAS launch over the same R x out words. The product takes the route and the fold order
# OP_GEMM took: DeviceExec and HostExec ask the same split-K rule and the same tile route for both opcodes; only the
# few-cells-over-a-long-K cooperative kernel is OP_GEMM's alone, so that shape keeps the two launches (_coop_shape).
# One launch and one pass over R x out words fewer per projection per step (the input projection of every layer and
# the head). IDENTICAL only: FAST's `gemm` has its own split for some shapes (sequence/recurrent.mojo gemm).
comptime RNN_BIAS_EPI = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL

# THE RECURRENT PRODUCTS ON THE LANE'S OWN GEMM (lane fx-rnn-cnn-fit, 2026-11-19), decided per site by A/B round 2
# (lane fx-verdicts4, 2026-11-19): the forward step is the default, the backward step and the weight gradients are a
# narrowed opt-in arm.
#
# The old form: the per-step chain (cells of more gates than the scan takes) runs each time step as ONE launch of one
# thread per (row, unit): the thread folds its own G gate dots of K = H terms straight from device memory, then the
# cell (OP_CELL_FWD_H; the backward one dot of K = G H, OP_CELL_BWD_H), a fusion made for Apple's launch cost
# (2026-09-28); and the two weight gradients of a layer are the blocked order of nr-small D3 (wgrad_blocked: two
# launches each, sqrt(K) blocks, one thread a partial).
#
# 1. FORWARD STEP, the IDENTICAL default on every column (RNN_STEP_GEMM; confirmed twice, its _OFF switch deleted
#    2026-11-20, round 3 below; the names MOJOLEARN_SEQ_FAST_RNN_STEP_GEMM and _OFF are refused,
#    core/experiment_guards_neural.mojo):
#      GH_s = h_{s-1} W_hh^T + b_hh   [B, G H] over K = H   (OP_GEMM_EPI, bias epilogue, on the route and in the fold
#      the lane's launch rule gives the shape: sequence/gemm_split.mojo, sequence/gemm_tiled.mojo), then the
#      elementwise cell OP_CELL_FWD.
#    Rule (rnn_step_gemm): at least RNN_STEP_GEMM_MIN_FMA multiply-adds a step. Cost reasoning, not a shape: the second
#    launch costs one launch floor (3-8 us on the L40S), which the fused fold spends on about 1 M multiply-adds; below
#    that the fused launch is the cheaper form on any hardware with a launch floor.
#    BITS against the fused launch: a step that is not a split-K shape (K = H <= 64, or enough tiles) SAME (gemm_dot's
#    chain, the fused body's); a split-K shape (K = H > 64 with few cells or tiles) CHANGE, to
#      R = gemm_split_block(K); p_s = +0.0; p_s = fma(A(m, k), B(k, n), p_s) over k = s R .. min(K, (s + 1) R) - 1;
#      acc = +0.0; acc = acc + p_s, s ascending; then + b_hh[n]
#    on every column together: the host column takes the same rule for the same opcodes (HostExec.launch), and fit and
#    predict share this forward, so they agree. The seams check runs device against host at such shapes (5504
#    step_gemm).
#    EVIDENCE, A/B round 2: NVIDIA L40S (host bd9c355c19c0), wheel 0c68d6cd27 and its B set, base and arm in ONE pod
#    job (tag nvc-ab-20261119T154232Z-0642a5), pairs whose two cells ran on one NUMA node only. Predict is the forward
#    alone (chunks of 4096 rows, T 24, H 64), base -> arm ms: gru-clf taxi 38.98 -> 14.81 (0.38), gru-reg 19.53 -> 6.89
#    and 19.52 -> 6.83 (0.35, 0.35), lstm-clf 50.97 -> 18.74 and 50.69 -> 18.80 (0.37, 0.37), lstm-reg 25.35 -> 9.10
#    and 25.44 -> 9.14 (0.36, 0.36); quality equal to 1e-8 (the arm as timed also changed the backward's bits). rnn
#    rows take the scan, not this chain: predict 1.01-1.04 (their pairs were on different nodes).
#    NOT TIMED ALONE: the forward step inside a fit (B 256), which the arm timed only together with sites 2 and 3
#    below. By subtraction on the board rows (the rnn rows change in site 3 alone: +0.38 ms a step for 64 x 64 cells;
#    gru 3 times the cells and +1.15 ms; lstm 4 times and +1.38 ms) sites 1 and 2 together are 0 to -0.14 ms of a
#    2 ms step. OWED: the _OFF arm on the fit and predict rows (owed-pre0867.json rnn-step-gemm-off).
#
# 2 and 3. BACKWARD STEP AND WEIGHT GRADIENTS, the former arm MOJOLEARN_SEQ_FAST_RNN_BPTT_GEMM (decided by A/B
#    round 3, below: site 2 is the default for the LSTM cell, the rest is deleted). As the arm had them:
#      backward step s   dh += dGH_{s+1} W_hh   [B, H] over K = G H   (OP_GEMM, accumulate), then the elementwise
#                        cell derivative OP_CELL_BWD (step T - 1 has no product: the fused launch); rule
#                        rnn_bptt_gemm, the forward step's cost rule
#      dW_hh, dW_ih      [G H, H] and [G H, D_in] over K = T B as ONE OP_GEMM over the stacked steps, ONLY for a
#                        product the launch rule does not split (not gemm_split_shape: the tile, with operand reuse);
#                        a split-K product keeps the blocked order (_wgrad)
#    WHY NARROWED. The arm as first written (lane fx-rnn-cnn-fit) took the GEMM for both weight gradients at every
#    shape and lost on every fit whose weight gradient is a split-K shape: fit, base -> arm ms, same-node pairs:
#    gru-clf taxi 467.2 -> 1115.7 (2.39), gru-reg 463.7 -> 1111.1 and 463.2 -> 1111.9 (2.40), lstm-clf 572.7 -> 1352.1
#    (2.36), lstm-reg 566.7 -> 1340.4 (2.37); neural gru-fit 120.0 -> 384.6 (3.2), lstm-fit 146.1 -> 490.0 (3.4),
#    rnn-fit 55.7 -> 154.3 (2.8); driver lstm T 48 H 64 879 -> 2575 (2.93), rnn H 64 137 -> 318 (2.32; the scan cell:
#    its ONLY change is the two weight gradients, so the loss is theirs). Cause: at H 64 the output [G H, H] is under 8
#    tiles of 64 x 64, the launch rule splits K = T B = 6144 into 96 blocks and gives every cell 128 threads of a
#    256-thread block (two cells a block; one at T 48), 66 GFLOP/s where the blocked order's sqrt(K) partials fill the
#    device. Where the gradient is NOT a split shape the same arm won: driver fit lstm H 128 1167 -> 720 (0.62), gru H
#    128 911 -> 594 (0.65), 2-layer gru H 96 on 12 features 1871 -> 1622 (0.87); and lstm H 16 at batch 64 (below the
#    step rule: weight gradients only, split) 254.5 -> 236.2 (0.93, one call).
#    The narrowed composition (forward and backward steps on the GEMM, tile-routed weight gradients on the GEMM,
#    split-K gradients blocked) was never timed as such: that is the owed arm, on the fit rows and the driver shapes.
#    BITS under the define: backward step, not a split-K shape SAME, split-K shape CHANGE (the fold above with c0 =
#    the stored dh); dW with T B <= 512 rows SAME (the default is already this GEMM); dW with T B > 512 rows and not
#    a split shape CHANGE (blocks of wgrad_block(T B) rows -> one fold, k ascending); split shapes SAME as the
#    default. The oracle follows under the same define (sequence/checks/oracle.mojo _o_bptt_block).
# TOMBSTONE: MOJOLEARN_SEQ_FAST_RNN_STEP_GEMM, its weight-gradient GEMM at split-K shapes (LOSS, numbers above) deleted
# 2026-11-19 by lane/fx-verdicts4; code recoverable at 8f3f639b13.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_RNN_STEP_GEMM.patch; record in docs/TOMBSTONES.md.
#
# A/B ROUND 3, 2026-11-20 (lane fx-verdicts5; NVIDIA L40S host 2ef132a6de04, wheel 28a780604c and its B sets, base and
# arm back to back in one pod job, tag nvc-ab-20261120T063324Z-c630ad, every algos worker on the GPU's NUMA node 0;
# the row's two bases in the job agree to 0.6 % on every fit). Base -> arm ms.
# rnn-step-gemm-off (B = the fused forward launch at every shape), digests and quality equal (H 64: the same-bits
#   class): fit gru-clf 391.7 -> 466.0 and 392.4 -> 466.1 (1.19), gru-reg 388.4 -> 462.5 and 388.3 -> 462.7 (1.19),
#   lstm-clf 446.8 -> 573.5 and 446.7 -> 570.9 (1.28), lstm-reg 442.2 -> 566.6 and 442.3 -> 566.9 (1.28), neural
#   gru-fit 91.32 -> 118.56 (1.30), lstm-fit 109.96 -> 145.12 (1.32); predict gru 3.37-4.39, lstm 3.69-4.54; rnn rows
#   (the scan) 0.99-1.02. Driver fit: lstm T 48 H 64 672.0 -> 876.5 (1.30), lstm H 128 728.6 -> 1163.4 (1.60), gru
#   H 128 570.1 -> 906.5 (1.59), 2-layer gru H 96 1451.0 -> 1829.8 (1.26); controls rnn H 64 and lstm H 16 1.00.
#   CONFIRMED a second time (round 2 was the predict rows; this round also times the forward step inside a fit):
#   the forward step's GEMM stands and its switch is deleted.
# TOMBSTONE: MOJOLEARN_SEQ_FAST_RNN_STEP_GEMM_OFF (old path's switch; the promotion confirmed by A/B rounds 2 and 3, numbers above) deleted 2026-11-20 by lane/fx-verdicts5; code recoverable at e25e35dab8.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_RNN_STEP_GEMM_OFF.patch; record in docs/TOMBSTONES.md.
#   What stays of the old path: OP_CELL_FWD_H itself, for a step below the rule's floor and for fast mode.
# rnn-bptt-gemm (B = sites 2 and 3 above), a bit version, quality equal to 1e-8 on every cell: fit lstm-clf 446.4 ->
#   428.9 and 446.6 -> 426.8 (0.961, 0.956), lstm-reg 441.6 -> 420.6 and 441.7 -> 422.1 (0.952, 0.956); gru-clf
#   393.7 -> 415.8 and 391.5 -> 417.8 (1.056, 1.067), gru-reg 387.9 -> 406.9 and 390.8 -> 409.5 (1.049, 1.048); rnn
#   rows 1.000-1.004; neural gru-fit 0.985, lstm-fit 1.002, rnn-fit 0.991; predicts 1.00 (two single-call outliers,
#   1.11 and 0.71, on rows whose bases differ as much). Driver fit: lstm T 48 H 64 672.0 -> 637.5 (0.949), lstm H 128
#   728.6 -> 714.8 (0.981), gru H 128 570.1 -> 592.5 (1.039), 2-layer gru H 96 1451.0 -> 1509.5 (1.040); controls
#   1.00. At H 64 both weight gradients are split shapes, so the board rows time SITE 2 ALONE: the backward step's
#   GEMM is faster for the LSTM cell at every LSTM shape timed and slower for the GRU cell at every GRU shape timed
#   (K = G H of 192, 288, 384 lose where the LSTM's 256 and 512 win, so it is the cell and not K; the fused GRU
#   backward's own work a thread was not profiled). The arm's rule (no gru / lstm fit slower) is not met as written.
#   DECIDED BY SITE AND CELL: site 2 is the default for the LSTM cell (RNN_BPTT_LSTM_GEMM below; its effect on the
#   LSTM rows is what this A/B timed, the GRU and tanh cells keep the fused launch and are untouched); site 3 (a
#   non-split weight gradient as one OP_GEMM) has no cell of its own in either round (active only at the two H 128 /
#   H 96 driver cases, 0.981 and 1.04 together with site 2) and is deleted with the arm's name.
#   BITS CHANGE, every column and the host column together (the same launches): an LSTM backward step that is a
#   split-K shape (the fold of site 1 with c0 = the stored dh), from the floor up. Weight gradients: unchanged.
# TOMBSTONE: MOJOLEARN_SEQ_FAST_RNN_BPTT_GEMM (SPLIT, A/B round 3 NVIDIA L40S, wheel 28a780604c, job nvc-ab-20261120T063324Z-c630ad: lstm fits 0.95-0.96, gru fits 1.05-1.07; the LSTM backward step promoted, the GRU backward step and the non-split weight-gradient GEMM deleted) deleted 2026-11-20 by lane/fx-verdicts5; code recoverable at e25e35dab8.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_RNN_BPTT_GEMM.patch; record in docs/TOMBSTONES.md.
comptime RNN_STEP_GEMM = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
#: The LSTM backward step on the lane's GEMM (site 2 above; default since 2026-11-20), in `identical` mode.
# TOMBSTONE: MOJOLEARN_SEQ_FAST_RNN_BPTT_LSTM_GEMM_OFF (removed: decided A/B round 3 NVIDIA L40S 2ef132a6de04, lstm fits
# 0.95-0.96, driver 0.949 / 0.981, quality equal; its old form, the fused backward launch for the LSTM cell too) deleted
# 2026-11-23 by lane/ab-prep-neural; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SEQ_FAST_RNN_BPTT_LSTM_GEMM_OFF.patch; record in docs/TOMBSTONES.md.
comptime RNN_BPTT_LSTM_GEMM = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
comptime RNN_STEP_GEMM_MIN_FMA = 1 << 20


@always_inline
def _coop_shape(M: Int, N: Int, K: Int) -> Bool:
    """The shape DeviceExec._launch gives OP_GEMM's cooperative kernel (few
    cells over a long K); the epilogue opcodes never take it."""
    return M * N <= 1024 and K >= 32768


@always_inline
def rnn_step_gemm(M: Int, N: Int, K: Int) -> Bool:
    """Whether a time step's M x N x K hidden projection of the forward
    runs as its own GEMM launch (RNN_STEP_GEMM, the rule above)."""
    comptime if not RNN_STEP_GEMM:
        return False
    return M * N * K >= RNN_STEP_GEMM_MIN_FMA


@always_inline
def rnn_bptt_gemm(cell: Int, M: Int, N: Int, K: Int) -> Bool:
    """Whether a backward time step's M x N x K product runs as its own GEMM
    launch: the LSTM cell, at the forward step's cost rule
    (RNN_BPTT_LSTM_GEMM, the round 3 note above)."""
    comptime if not RNN_BPTT_LSTM_GEMM:
        return False
    return cell == CELL_LSTM and M * N * K >= RNN_STEP_GEMM_MIN_FMA


@always_inline
def scan_fwd_split(B: Int, GH: Int, H: Int) -> Int:
    """The fold of the forward step projection [B, G H] over K = H as the per-step chain below takes it, for the
    scan (its i6, lane rnn-scan): the split-K block gemm_split_block(H) where the chain runs the step as its own
    GEMM launch (rnn_step_gemm) and the launch rule splits that product (gemm_split_shape, the rule DeviceExec and
    HostExec both ask for OP_GEMM_EPI over a dense C); else 0, gemm_dot's chain (the fused step's and the unsplit
    GEMM's). So the scan's GH words are the chain's at every shape, on every column."""
    if rnn_step_gemm(B, GH, H) and gemm_split_shape(B, GH, H):
        return gemm_split_block(H)
    return 0


@always_inline
def scan_bwd_split(cell: Int, B: Int, H: Int, GH: Int) -> Int:
    """The fold of a backward step's dh += dGH_{s+1} W_hh [B, H] over K = G H as the per-step chain takes it, for
    the scan (its i6, lane rnn-scan): gemm_split_block(G H) where the chain runs it as its own OP_GEMM launch
    (rnn_bptt_gemm: the LSTM cell above the step floor) and the launch rule splits it; else 0, gemm_dot's chain
    from the stored direct part (the fused step's and the unsplit GEMM's accumulate)."""
    if rnn_bptt_gemm(cell, B, H, GH) and gemm_split_shape(B, H, GH):
        return gemm_split_block(GH)
    return 0


def _gemm_bias[E: Exec](
    mut ex: E, A: FP, Bm: FP, bias: FP, C: FP, M: Int, N: Int, K: Int,
    sam: Int, sak: Int, sbk: Int, sbn: Int, chain: Bool,
) raises:
    """C [M, N] dense = A B + bias[n] in one launch: `gemm` (no accumulate)
    with op_bias as its epilogue (sequence/mlp_fit.mojo gemm_epi's layout).
    `chain`: the fold is gemm_dot's one chain at every M (sequence/gemm_split.mojo
    gemm_ask_chain); else the launch rule's split order where it selects it."""
    var a = Args()
    if chain:
        gemm_ask_chain(a)
    a.p0 = A
    a.p1 = Bm
    a.p2 = C
    a.p3 = bias
    a.i0 = M
    a.i1 = N
    a.i2 = K
    a.i3 = sam
    a.i4 = sak
    a.i5 = sbk
    a.i6 = sbn
    a.i8 = N
    a.i9 = EPI_BIAS_ACT
    a.i10 = 0
    ex.launch[OP_GEMM_EPI](a, M * N)


def _copy[E: Exec](mut ex: E, dst: FP, src: FP, n: Int) raises:
    var a = Args()
    a.p0 = src
    a.p1 = dst
    ex.launch[OP_COPY](a, n)


# ------------------------------------------------------------------ forward records
# Lane rnn-step-bits (Andrew 2026-11-25: a live system scoring minute by minute gets the same bits from `step` as from
# the whole-sequence pass, on every vendor and the host column, at every width). Cause: every projection of this
# family (each layer's input projection, the every-step head, the final-state head) is one GEMM over the call's rows,
# T B for a T-step call and B for a one-step call, and the launch rule's split-K order (sequence/gemm_split.mojo
# gemm_split_shape) keys on that row count once K > 64: at 4 sequences, LSTM hidden 32, 65 or 300 inputs, a 64-step
# call (256 x 128: eight 64 x 64 tiles) folded each cell in one chain while a one-step call (4 x 128, a thin product)
# folded it in blocks of 64. Fix: these launches ask for gemm_dot's one chain at every row count (gemm_ask_chain), so
# the order is a function of K alone and the rows pick only the schedule (the tile, micro-tile, packed body, thin
# tile, cell and coop routes all fold that chain; the host column's too). BITS CHANGE, IDENTICAL, every column
# together (host, NVIDIA, AMD, Apple): the recurrent projections whose shape the split rule selected (K > 64 and few
# cells or tiles: a small batch's head over hidden > 64, the input projection of a few short sequences of > 64
# inputs, every one-step call at > 64 inputs) now fold one chain; every other projection keeps its words. Parallel:
# one thread (or tile cell) a cell as before; the split's extra lanes a cell are what goes, on those shapes only, and
# they are small products (the split rule selects only products that leave the device idle). Weight gradients keep
# their blocked order (a function of the row count by design; not part of a forward). FAST is unchanged.
# The fault arms coverage-sequence-rnn_step_bits_* (patches) give back the row-keyed split order on ONE side.


@always_inline
def rnn_linear_chain[E: Exec]() -> Bool:
    """Whether the family's projections ask for the one chain (IDENTICAL; the rule above), on executor E."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        return False
    return True


def _gemm_chain[E: Exec](mut ex: E, A: FP, Bm: FP, C: FP, M: Int, N: Int, K: Int) raises:
    """C [M, N] dense = A [M, K] Bm[N, K]^T as OP_GEMM (no accumulate), gemm_dot's one chain at every M (the
    `gemm` helper's IDENTICAL launch with the chain asked)."""
    var a = Args()
    a.p0 = A
    a.p1 = Bm
    a.p2 = C
    a.i0 = M
    a.i1 = N
    a.i2 = K
    a.i3 = K
    a.i4 = 1
    a.i5 = 1
    a.i6 = K
    a.i7 = 0
    a.i8 = N
    gemm_ask_chain(a)
    ex.launch[OP_GEMM](a, M * N)


def rnn_linear[E: Exec](
    mut tape: Tape, mut ex: E, x: Tensor, weight: Tensor, bias: Tensor, output: FP,
    add_bias: Bool, blocked_wgrad: Bool, need_dx: Bool, w: Work,
) raises -> Tensor:
    """Y [R, out] = X [R, in] W^T + b into `output`, recorded as RNN_LINEAR.
    add_bias=False leaves b out of Y (a later kernel adds it) while db is
    still the column sum of dY. need_dx=False skips dX (X needs no gradient)."""
    var R = tape.rows(x)
    var saved = _linear_record(tape, ex, x, weight, bias, output, 0, R, add_bias, blocked_wgrad, need_dx, w)
    return tape.custom(ex, [x, weight, bias], output, R, tape.rows(weight), RNN_LINEAR, saved)


def _linear_record[E: Exec](
    mut tape: Tape, mut ex: E, x: Tensor, weight: Tensor, bias: Tensor, output: FP,
    first_row: Int, R: Int, add_bias: Bool, blocked_wgrad: Bool, need_dx: Bool, w: Work,
) raises -> Args:
    # Y = X[first_row : first_row + R] W^T (+ b); returns the rule's Args.
    var din = tape.cols(x)
    var dout = tape.rows(weight)
    if tape.cols(weight) != din or tape.rows(bias) != 1 or tape.cols(bias) != dout:
        raise Error("recurrent linear: weight must be (out, in) and bias (1, out)")
    if first_row < 0 or R <= 0 or first_row + R > tape.rows(x):
        raise Error("recurrent linear: rows out of range")
    if not need_dx and tape.requires_grad(x):
        # the rule leaves dX unwritten (and unzeroed): only for an input
        # that needs no gradient
        raise Error("recurrent linear: need_dx=False needs an input without a gradient")
    var with_bias = False
    var chain = rnn_linear_chain[E]()
    comptime if RNN_BIAS_EPI:
        if add_bias and not _coop_shape(R, dout, din):
            _gemm_bias(ex, tape.value(x).unsafe_offset(first_row * din), tape.value(weight), tape.value(bias), output,
                       R, dout, din, din, 1, 1, din, chain)
            with_bias = True
    if not with_bias:
        if chain:
            _gemm_chain(ex, tape.value(x).unsafe_offset(first_row * din), tape.value(weight), output, R, dout, din)
        else:
            gemm(ex, tape.value(x).unsafe_offset(first_row * din), tape.value(weight), output, R, dout, din, din, 1, 1, din, False,
                 dout)
        if add_bias:
            bias_rows(ex, output, tape.value(bias), output, R, dout)
    return linear_saved(w, first_row, R, tape.rows(x), blocked_wgrad, need_dx)


@always_inline
def linear_saved(w: Work, first_row: Int, R: Int, x_rows: Int, blocked_wgrad: Bool, need_dx: Bool) -> Args:
    """What RNN_LINEAR's backward reads beside its tensors (rows [first_row, first_row + R) of the x_rows of x)."""
    var saved = Args()
    saved.p0 = w.wsplit
    saved.p1 = w.one
    saved.i0 = 1 if need_dx else 0
    saved.i1 = 1 if blocked_wgrad else 0
    saved.i2 = first_row
    saved.i3 = R
    # dX covers only rows [first_row, first_row + R) of x: the other rows
    # of x's gradient are zero, so that destination is zero-filled first.
    saved.i4 = 1 if need_dx and (first_row != 0 or R != x_rows) else 0
    return saved


def rnn_head[E: Exec](
    mut tape: Tape, mut ex: E, seq: Tensor, weight: Tensor, bias: Tensor, B: Int,
    output: FP, grad_destination: FP, w: Work,
) raises -> Tensor:
    """Y [B, out] = h_T W^T + b into `output`, h_T the last B rows of the
    time-major sequence `seq` [T B, H], recorded as RNN_LINEAR on `seq`
    itself; Y's gradient is `grad_destination` (the loss derivative, used
    as the backward seed in place). The backward zero-fills seq's gradient
    and writes dh_T into its last B rows (recurrent.backward's fill + GEMM),
    so no h_T view, gradient copy or seed copy runs."""
    var rows = tape.rows(seq)
    if B <= 0 or rows % B != 0:
        raise Error("recurrent head: rows must be a multiple of the batch")
    var saved = _linear_record(tape, ex, seq, weight, bias, output, rows - B, B, True, False, True, w)
    return tape.custom_into(ex, [seq, weight, bias], output, grad_destination, B, tape.rows(weight),
                            RNN_LINEAR, saved)


@always_inline
def _initial_state[E: Exec](
    mut ex: E, hall: FP, call: FP, T: Int, B: Int, H: Int, reverse: Bool, h0: Optional[FP], c0: Optional[FP],
) raises:
    """Lane rnn-parity: the given initial state (PyTorch's h_0 / c_0, B x H rows of this batch on the executor)
    copied into the state rows the layer reads first: rows [0, B) of hall / call, or rows [T B, (T + 1) B) in
    the reverse direction. c_0 absent (a GRU or tanh RNN, or an LSTM given h_0 alone) is zeros, as in PyTorch.
    The caller passes h0 only when it is given: without it nothing here runs."""
    var at = (T if reverse else 0) * B * H
    _copy(ex, hall.unsafe_offset(at), h0.value(), B * H)
    if c0:
        _copy(ex, call.unsafe_offset(at), c0.value(), B * H)
    else:
        fill(ex, call.unsafe_offset(at), B * H, Float32(0.0))


def layer_fwd_scan[E: Exec](
    mut ex: E, cell: Int, T: Int, B: Int, H: Int, gxp: FP, gh: FP, act: FP, hall: FP, call: FP,
    whh: FP, bhh: FP, b_ih: FP, lens: FP, masked: Bool, reverse: Bool,
    h0: Optional[FP] = None, c0: Optional[FP] = None,
) raises:
    """A layer's forward recurrence as ONE launch (OP_CELL_FWD_SCAN, one block a batch row): gx [T B, G H] -> the
    states in hall / call (h_0 = 0 first; reverse: after the states), GH in gh, the gate activations in act. i6 is
    the chain's fold of the step projection at this shape (scan_fwd_split), so the words are layer_fwd_chain's.
    `h0` / `c0` (lane rnn-parity): the batch's initial state, copied into the first state rows before the launch;
    the scan's i7 = 1 then leaves those rows as they are instead of storing zeros there."""
    var GH = gates_of(cell) * H
    var sa = Args()
    if h0:
        _initial_state(ex, hall, call, T, B, H, reverse, h0, c0)
        sa.i7 = 1
    # step 0's pointers: time 0 (forward), or time T - 1 (reverse: h_prev the zero rows after the states)
    var t0 = T - 1 if reverse else 0
    sa.p0 = gxp.unsafe_offset(t0 * B * GH)
    sa.p1 = gh.unsafe_offset(t0 * B * GH)
    sa.p2 = act.unsafe_offset(t0 * B * GH)
    sa.p3 = hall.unsafe_offset((T if reverse else 0) * B * H)
    sa.p4 = call.unsafe_offset((T if reverse else 0) * B * H)
    sa.p5 = hall.unsafe_offset((T - 1 if reverse else 1) * B * H)
    sa.p6 = call.unsafe_offset((T - 1 if reverse else 1) * B * H)
    sa.p7 = whh
    sa.p8 = bhh
    # never read on this route (b_ih is in gx); bound to live
    # storage, not dummy_ptr (the Metal rule)
    sa.p9 = b_ih
    sa.p10 = lens if masked else gxp
    sa.p11 = whh
    sa.i0 = cell
    sa.i1 = B
    sa.i2 = H
    sa.i3 = T
    sa.i4 = 1 if reverse else 0
    sa.i5 = 1 if masked else 0
    # the chain's fold of the step projection at this shape (lane rnn-scan): the same GH words either route
    sa.i6 = scan_fwd_split(B, GH, H)
    ex.launch[OP_CELL_FWD_SCAN](sa, B)


def layer_fwd_chain[E: Exec](
    mut ex: E, cell: Int, T: Int, B: Int, H: Int, gxp: FP, gh: FP, act: FP, hall: FP, call: FP,
    whh: FP, bhh: FP, b_ih: FP, lens: FP, masked: Bool, reverse: Bool, h0_clean: Bool,
    h0: Optional[FP] = None, c0: Optional[FP] = None,
) raises:
    """The same forward as the per-step chain: per time step the projection (its own GEMM launch above the step
    rule, RNN_STEP_GEMM, else fused into the cell) and the cell. The buffers as layer_fwd_scan's. `h0` / `c0`
    (lane rnn-parity): the batch's initial state replaces the zero fills (layer_fwd_scan's)."""
    var GH = gates_of(cell) * H
    # Lane fx-rnn-cnn-fit (2026-11-19): h_0 and c_0 are rows [0, B) of the two buffers, which nothing but
    # this fill (or the scan's own zero stores) writes while the batch size stays B: step s stores rows
    # [(s + 1) B, (s + 2) B). Only a forward of FEWER rows writes below B H, so the caller passes h0_clean when
    # the previous forward on this Work had at least B rows (AutogradRnnStep, rnn_predict): the two fills then
    # run once after an epoch's short last batch, not every step. The same zeros, so the same bits.
    if h0:
        _initial_state(ex, hall, call, T, B, H, reverse, h0, c0)
    elif h0_clean:
        pass
    elif reverse:
        # the reverse direction's zero state is rows [T B, (T + 1) B) (lane nn-recurrent): clean after a forward of the
        # same T and B alone, for the rows' place moves with B (rnn_forward_options)
        fill(ex, hall.unsafe_offset(T * B * H), B * H, Float32(0.0))
        fill(ex, call.unsafe_offset(T * B * H), B * H, Float32(0.0))
    else:
        fill(ex, hall, B * H, Float32(0.0))
        fill(ex, call, B * H, Float32(0.0))
    var step_gemm = False
    comptime if RNN_STEP_GEMM:
        step_gemm = rnn_step_gemm(B, GH, H)
    for s in range(T):  # driver-loop: over time steps (two launches per step: RNN_STEP_GEMM; one below its rule)
        # the time of step s, and the rows of its previous and its own state (reverse: lane nn-recurrent)
        var tm = T - 1 - s if reverse else s
        var prev = tm + 1 if reverse else s
        var own = tm if reverse else s + 1
        var a = Args()
        a.p0 = gxp.unsafe_offset(tm * B * GH)
        a.p1 = gh.unsafe_offset(tm * B * GH)
        a.p2 = act.unsafe_offset(tm * B * GH)
        a.p3 = hall.unsafe_offset(prev * B * H)
        a.p4 = call.unsafe_offset(prev * B * H)
        a.p5 = hall.unsafe_offset(own * B * H)
        a.p6 = call.unsafe_offset(own * B * H)
        a.p7 = whh
        a.p8 = bhh
        a.p9 = b_ih
        a.i5 = 0
        a.i0 = cell
        a.i1 = B
        a.i2 = H
        if masked:
            # a row past its length copies its state forward (op_cell_fwd)
            a.p10 = lens
            a.i8 = tm
            a.i9 = 1
        if step_gemm:
            # GH_s = h_{s-1} W_hh^T + b_hh where the fused body stores it, then the cell alone
            _gemm_bias(ex, a.p3, whh, bhh, a.p1, B, GH, H, H, 1, 1, H, False)
            ex.launch[OP_CELL_FWD](a, B * H)
        else:
            ex.launch[OP_CELL_FWD_H](a, B * H)


@always_inline
def layer_saved(w: Work, l: Int, cell: Int, T: Int, B: Int, reverse: Bool) -> Args:
    """What RNN_LAYER's backward reads beside its tensors: layer l's stored states and the backward's scratch."""
    var saved = Args()
    saved.p0 = w.act[l]
    saved.p1 = w.gh[l]
    saved.p2 = w.hall[l]
    saved.p3 = w.call[l]
    saved.p4 = w.dgh
    saved.p5 = w.dh
    saved.p6 = w.dhn
    saved.p7 = w.dc
    saved.p8 = w.wsplit
    saved.p9 = w.one
    saved.i0 = cell
    saved.i1 = B
    saved.i2 = T
    saved.p10 = w.lens
    saved.i3 = 1 if w.has_lens else 0
    saved.i4 = 1 if reverse else 0
    return saved


def rnn_layer[E: Exec](
    mut tape: Tape, mut ex: E, gx: Tensor, w_hh: Tensor, b_hh: Tensor, b_ih: FP,
    cell: Int, T: Int, B: Int, w: Work, l: Int, h0_clean: Bool = False, reverse: Bool = False,
    h0: Optional[FP] = None, c0: Optional[FP] = None,
    h0_grad: Optional[Tensor] = None, c0_grad: Optional[Tensor] = None, seed_dc: Bool = False,
) raises -> Tensor:
    """Layer l's recurrence over gx [T B, G H]; returns h_1..h_T [T B, H]
    (w.hall[l] holds h_0 = 0 first). The launches are recurrent.forward's.

    `reverse` (lane nn-recurrent: Sequential's bidirectional layers): the same
    launches walking time from T - 1 down to 0 (every step pointer moves back
    one row block a step; the scan's i4 = 1). The states are stored in time
    order with the zero state AFTER them: w.hall[l] rows [t B, (t + 1) B) hold
    the state at time t and rows [T B, (T + 1) B) h_0 = 0, so the output is
    rows [0, T B), in time order, with no permutation. With lengths the mask
    position is the time, so a row's padded times (now first) hold its zero
    state and its own steps run from its last valid step down to 0.
    `h0_clean`: the caller knows rows [0, B) of w.hall[l] and w.call[l] (with
    `reverse`, rows [T B, (T + 1) B)) already hold zeros, so the per-step
    chain does not fill them again.
    `h0` / `c0` (lane rnn-parity: PyTorch's initial state): B x H rows on the
    executor copied into the first state rows (the reverse direction's rows
    after the states) in place of the zeros; c0 absent is zeros. The backward
    reads the stored rows as step 0's previous state, as it reads the zeros.
    `h0_grad` / `c0_grad` (lane w642b, PyTorch alignment N5 defect 9): the
    tensors whose values h0 / c0 are, given only when they require a
    gradient: they become edges 3 (and 4) of the node and its backward writes
    dL/dh_0 and dL/dc_0 there (_initial_state_grad). `seed_dc`: w.dc holds
    dL/dc_n when the backward starts (RNN_CELL_LAST writes it; the caller
    zero-fills it at the forward), so the cell adjoint starts from it, not
    from zero. Without them the node and its backward are the ones of before.
    `l` indexes the Work's buffers: the trainer's layer and direction slot."""
    var H = tape.cols(w_hh)
    var GH = tape.rows(w_hh)
    if GH != gates_of(cell) * H or tape.cols(gx) != GH or tape.rows(gx) != T * B:
        raise Error("recurrent layer: gx must be (T B, G H) and W_hh (G H, H)")
    if tape.rows(b_hh) != 1 or tape.cols(b_hh) != GH:
        raise Error("recurrent layer: b_hh must be (1, G H)")
    var gxp = tape.value(gx)
    var whh = tape.value(w_hh)
    var bhh = tape.value(b_hh)
    # The IDENTICAL default. Training and prediction (rnn_predict, the same
    # forward in inference mode) take this one route.
    # Sequence lengths (lane seq-blocks-2) mask every step (op_cell_fwd). Lane seq-blocks-3: the scan takes the
    # mask too (i5 = 1, p10 the lengths; sequence/recurrent_scan.mojo fwd_step), so with or without lengths a layer
    # takes the same route and the same launch count: the scan where scan_routes says so, else the chain.
    # Lane rnn-scan: the two routes are layer_fwd_scan / layer_fwd_chain, which give the same words at every shape
    # (checks/native_tests/rnn_scan.mojo runs both).
    var masked = w.has_lens
    var scanned = False
    comptime if SEQ_LSTM_SCAN:
        if scan_routes(H, gates_of(cell)):
            layer_fwd_scan(ex, cell, T, B, H, gxp, w.gh[l], w.act[l], w.hall[l], w.call[l], whh, bhh, b_ih, w.lens,
                           masked, reverse, h0, c0)
            scanned = True
    if not scanned:
        layer_fwd_chain(ex, cell, T, B, H, gxp, w.gh[l], w.act[l], w.hall[l], w.call[l], whh, bhh, b_ih, w.lens,
                        masked, reverse, h0_clean, h0, c0)
    var saved = layer_saved(w, l, cell, T, B, reverse)
    var ins: List[Tensor] = [gx, w_hh, b_hh]
    # lane w642b (N5 defect 9): the initial state's edges, and whether the cell adjoint starts from dL/dc_n; i5 / i6
    # are the edges of h_0 / c_0 (0: no such edge), i7 the seed. Args() leaves them 0: a call without them records
    # the node of before (three edges), read once per backward (_layer_bwd).
    if h0_grad:
        saved.i5 = len(ins)
        ins.append(h0_grad.value())
    if c0_grad:
        saved.i6 = len(ins)
        ins.append(c0_grad.value())
    if seed_dc:
        saved.i7 = 1
    return tape.custom(ex, ins, w.hall[l].unsafe_offset(0 if reverse else B * H), T * B, H, RNN_LAYER, saved)


# ------------------------------------------------------------------ backward rules
def _linear_bwd[E: Exec](
    mut ex: E, saved: Args, up: FP, inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
) raises:
    # recurrent.backward: dW = dY^T X (one GEMM over the R rows, or the
    # blocked order), db = column sums, dX = dY W. X is rows
    # [saved.i2, saved.i2 + R) of input 0 (all of it but for the head).
    var R = saved.i3
    var din = cols[0]
    var dout = rows[1]
    var xin = inputs[0].unsafe_offset(saved.i2 * din)
    var done = False
    comptime if SEQ_WGRAD_BLOCKED:
        if saved.i1 != 0:
            wgrad_blocked(ex, up, xin, gradients[1], dout, din, R, 1, dout, din, 1, din, saved.p0)
            if wgrad_block(R) < R:
                wgrad_blocked(ex, saved.p1, up, gradients[2], 1, dout, R, 0, 0, dout, 1, dout, saved.p0)
            else:
                colsum(ex, up, gradients[2], R, dout)
            done = True
    if not done:
        gemm(ex, up, xin, gradients[1], dout, din, R, 1, dout, din, 1, False, din)
        colsum(ex, up, gradients[2], R, dout)
    if saved.i0 != 0:
        gemm(ex, up, inputs[1], gradients[0].unsafe_offset(saved.i2 * din), R, din, dout, dout, 1, din, 1, False, din)


def layer_bwd_scan[E: Exec](
    mut ex: E, cell: Int, T: Int, B: Int, H: Int, act: FP, gh: FP, hall: FP, call: FP, dgh: FP, dh_in: FP,
    dhn_in: FP, dc: FP, dgx: FP, whh: FP, up: FP, lens: FP, masked: Bool, reverse: Bool,
) raises:
    """A layer's backward through time as ONE launch (OP_CELL_BWD_SCAN, one block a batch row): dGX into dgx and
    dGH into dgh for every step, from the upstream state gradient `up`, with dh / dhn / dc as the scratch. i6 is
    the chain's fold of the recurrent product at this shape (scan_bwd_split), so the words are layer_bwd_chain's.
    The checkpoints are the forward's own stored states and gate activations (hall, call, act, gh): nothing is
    recomputed."""
    var GH = gates_of(cell) * H
    var sa = Args()
    # step 0's pointers (reverse: time T - 1, its previous state the zero rows after the states)
    var t0 = T - 1 if reverse else 0
    sa.p0 = act.unsafe_offset(t0 * B * GH)
    sa.p1 = gh.unsafe_offset(t0 * B * GH)
    sa.p2 = hall.unsafe_offset((T if reverse else 0) * B * H)
    sa.p3 = call.unsafe_offset((T if reverse else 0) * B * H)
    # c_t's base (call + B H), or with lengths the rows' lengths: the scan derives c_t from p3
    # (autograd/kernels/recurrent_scan.mojo bwd_step) and reads the lengths from here
    sa.p4 = lens if masked else sa.p3.unsafe_offset(-B * H if reverse else B * H)
    sa.p5 = dh_in
    sa.p6 = up.unsafe_offset(t0 * B * H)
    sa.p7 = dc
    sa.p8 = dgx.unsafe_offset(t0 * B * GH)
    sa.p9 = dgh.unsafe_offset(t0 * B * GH)
    sa.p10 = dhn_in
    sa.p11 = whh
    sa.i0 = cell
    sa.i1 = B
    sa.i2 = H
    sa.i3 = T
    sa.i4 = -B * GH if reverse else B * GH
    sa.i5 = 1 if masked else 0
    # the chain's fold of the recurrent product at this shape (lane rnn-scan): the same dh words either route
    sa.i6 = scan_bwd_split(cell, B, H, GH)
    ex.launch[OP_CELL_BWD_SCAN](sa, B)


def layer_bwd_chain[E: Exec](
    mut ex: E, cell: Int, T: Int, B: Int, H: Int, act: FP, gh: FP, hall: FP, call: FP, dgh: FP, dh_in: FP,
    dhn_in: FP, dc: FP, dgx: FP, whh: FP, up: FP, lens: FP, masked: Bool, reverse: Bool, seed_dc: Bool = False,
) raises:
    """The same backward as the per-step chain: per time step, T - 1 down, the recurrent product (its own GEMM
    launch for the LSTM cell above the step rule, RNN_BPTT_LSTM_GEMM, else fused into the cell) and the cell.
    The buffers as layer_bwd_scan's. `seed_dc` (lane w642b, N5 defect 9: a loss through Session.lstm's c_n): dc
    already holds dL/dc_n, so the first step (s = T - 1) is the fill of dh's zeros and the plain cell launch
    (OP_CELL_BWD, the body OP_CELL_BWD_H runs after its zero stores of dh and dc), peeled before the loop; the
    loop then runs from s = T - 2 unchanged. Without it nothing below changes."""
    var GH = gates_of(cell) * H
    var dh = dh_in
    var dhn = dhn_in
    # Lane fx-rnn-cnn-fit (2026-11-19): on the device the first backward step's kernel (s = T - 1, i3 = 0)
    # stores its own dh and dc zeros (sequence/ops.mojo op_cell_bwd_h), so the two fill launches are the
    # host's alone: HostExec runs OP_CELL_BWD_H as its GEMM and then op_cell_bwd, not that body
    # (sequence/exec.mojo). The same zeros in the same words on every column.
    # With lengths the fused step is OP_CELL_BWD_H_MASK (lane seq-blocks-3), which stores the same zeros at
    # its first step on the device; the GEMM-split step (RNN_BPTT_LSTM_GEMM's) fills them, as without lengths.
    var fills = False
    comptime if not E.IS_DEVICE:
        fills = True
    if fills or seed_dc:
        fill(ex, dh, B * H, Float32(0.0))
        if not seed_dc:
            fill(ex, dc, B * H, Float32(0.0))
    var step_gemm = False
    comptime if RNN_BPTT_LSTM_GEMM:
        step_gemm = rnn_bptt_gemm(cell, B, H, GH)
    var s = T - 1
    if seed_dc:
        # lane w642b: step T - 1 from the seeded dc (no later step, so no recurrent product): the loop's
        # arguments for s = T - 1, then the cell alone, with the length mask as the GEMM-split route gives it
        var tm0 = 0 if reverse else T - 1
        var a0 = Args()
        a0.p0 = act.unsafe_offset(tm0 * B * GH)
        a0.p1 = gh.unsafe_offset(tm0 * B * GH)
        a0.p2 = hall.unsafe_offset((tm0 + 1 if reverse else tm0) * B * H)
        a0.p3 = call.unsafe_offset((tm0 + 1 if reverse else tm0) * B * H)
        a0.p4 = call.unsafe_offset((tm0 if reverse else T) * B * H)
        a0.p5 = dh
        a0.p6 = up.unsafe_offset(tm0 * B * H)
        a0.p7 = dc
        a0.p8 = dgx.unsafe_offset(tm0 * B * GH)
        a0.p9 = dgh.unsafe_offset(tm0 * B * GH)
        a0.p10 = dhn
        a0.p11 = whh
        a0.i0 = cell
        a0.i1 = B
        a0.i2 = H
        a0.i3 = 0
        a0.i4 = -B * GH if reverse else B * GH
        if masked:
            a0.p11 = lens
            a0.i8 = tm0
            a0.i9 = 1
        ex.launch[OP_CELL_BWD](a0, B * H)
        var t0 = dh
        dh = dhn
        dhn = t0
        s -= 1
    while s >= 0:  # driver-loop: over time steps, T - 1 down (one launch per step)
        # the time of step s and the rows of its previous and its own state (reverse: lane nn-recurrent)
        var tm = T - 1 - s if reverse else s
        var prev = tm + 1 if reverse else s
        var own = tm if reverse else s + 1
        var a = Args()
        a.p0 = act.unsafe_offset(tm * B * GH)
        a.p1 = gh.unsafe_offset(tm * B * GH)
        a.p2 = hall.unsafe_offset(prev * B * H)
        a.p3 = call.unsafe_offset(prev * B * H)
        a.p4 = call.unsafe_offset(own * B * H)
        a.p5 = dh
        a.p6 = up.unsafe_offset(tm * B * H)
        a.p7 = dc
        a.p8 = dgx.unsafe_offset(tm * B * GH)
        a.p9 = dgh.unsafe_offset(tm * B * GH)
        a.p10 = dhn
        a.p11 = whh
        a.i0 = cell
        a.i1 = B
        a.i2 = H
        a.i3 = 1 if s < T - 1 else 0
        a.i4 = -B * GH if reverse else B * GH
        if masked and not (step_gemm and s < T - 1):
            # lane seq-blocks-3: the fused step with the length mask, one launch (sequence/ops.mojo
            # op_cell_bwd_h_mask; p4 carries the lengths, c_t is p3 + B H; its first step stores the dh / dc zeros
            # as OP_CELL_BWD_H's): a step past a row's end passes dh and dc through and adds no gradient. It was
            # OP_GEMM + OP_CELL_BWD, the same words.
            a.p4 = lens
            a.i8 = tm
            # c_t = p3 + i5, set here (lane diverge-metal-1: the kernel selected it, and Metal's gradients differed)
            a.i5 = -B * H if reverse else B * H
            ex.launch[OP_CELL_BWD_H_MASK](a, B * H)
        elif masked:
            # the GEMM-split route (RNN_BPTT_LSTM_GEMM) with the length mask: the product, then the masked cell
            var g = Args()
            g.p0 = a.p9.unsafe_offset(a.i4)
            g.p1 = whh
            g.p2 = dh
            g.i0 = B
            g.i1 = H
            g.i2 = GH
            g.i3 = GH
            g.i4 = 1
            g.i5 = H
            g.i6 = 1
            g.i7 = 1
            g.i8 = H
            ex.launch[OP_GEMM](g, B * H)
            a.p11 = lens
            a.i8 = tm
            a.i9 = 1
            ex.launch[OP_CELL_BWD](a, B * H)
        elif step_gemm and s < T - 1:
            # dh += dGH_{s+1} W_hh as the lane's GEMM (accumulate onto the direct part the later step stored),
            # then the cell alone. Step T - 1 has no product and keeps the fused launch (its dh / dc zeros).
            var g = Args()
            g.p0 = a.p9.unsafe_offset(a.i4)
            g.p1 = whh
            g.p2 = dh
            g.i0 = B
            g.i1 = H
            g.i2 = GH
            g.i3 = GH
            g.i4 = 1
            g.i5 = H
            g.i6 = 1
            g.i7 = 1
            g.i8 = H
            ex.launch[OP_GEMM](g, B * H)
            ex.launch[OP_CELL_BWD](a, B * H)
        else:
            ex.launch[OP_CELL_BWD_H](a, B * H)
        var t = dh
        dh = dhn
        dhn = t
        s -= 1


def _initial_state_grad[E: Exec](
    mut ex: E, cell: Int, T: Int, B: Int, H: Int, dgh: FP, dh_in: FP, dhn_in: FP, dc: FP, whh: FP,
    reverse: Bool, seeded: Bool, dh0: FP, want_h0: Bool, dc0: FP, want_c0: Bool,
) raises:
    """Lane w642b (PyTorch alignment N5, defect 9): the gradients of the initial state, which the backward recursion
    above computes and left in its scratch. The step that read h_0 (time 0; time T - 1 in reverse) stored its
    direct part (a GRU's dh z; zero for the LSTM and tanh / relu cells; the whole dh where a row's step was past its
    length) in the dh buffer that step wrote: dhn_in when T is odd, else dh_in (the chain swaps the two after every
    step; the scan's bwd_step takes the same parity), and its dGH in dgh's row block of that time. So
    dL/dh_0 = direct + dGH_first W_hh: OP_GEMM with accumulate from the copied direct part, k ascending (the fold
    of op_cell_bwd_h's recurrent product for one more step), the same launch on every column. dL/dc_0 is dc after
    the last step (dc f), copied. `seeded`: dc is zero-filled again, so a later backward over the same graph that
    does not reach c_n starts from zero, as the forward left it. Runs once per backward of a layer whose caller
    asked for one of the three; nothing else calls it."""
    var GH = gates_of(cell) * H
    if want_h0:
        var direct = dhn_in if T % 2 == 1 else dh_in
        _copy(ex, dh0, direct, B * H)
        var g = Args()
        g.p0 = dgh.unsafe_offset((T - 1 if reverse else 0) * B * GH)
        g.p1 = whh
        g.p2 = dh0
        g.i0 = B
        g.i1 = H
        g.i2 = GH
        g.i3 = GH
        g.i4 = 1
        g.i5 = H
        g.i6 = 1
        g.i7 = 1
        g.i8 = H
        ex.launch[OP_GEMM](g, B * H)
    if want_c0:
        _copy(ex, dc0, dc, B * H)
    if seeded:
        fill(ex, dc, B * H, Float32(0.0))


def _layer_bwd[E: Exec](
    mut ex: E, saved: Args, up: FP, inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
) raises:
    # recurrent.backward's per-layer body with cur = up (dH_out, read only)
    # and dgx = gradients[0]; dW_hh, db_hh into gradients[1], gradients[2].
    var cell = saved.i0
    var B = saved.i1
    var T = saved.i2
    var H = cols[1]
    var GH = rows[1]
    var act = saved.p0
    var gh = saved.p1
    var hall = saved.p2
    var call = saved.p3
    var dgh = saved.p4
    var dh = saved.p5
    var dhn = saved.p6
    var dc = saved.p7
    var dgx = gradients[0]
    var whh = inputs[1]
    var masked = saved.i3 != 0
    # the reverse direction (lane nn-recurrent, rnn_layer's `reverse`): step s is time T - 1 - s
    var reverse = saved.i4 != 0
    # lane w642b (N5 defect 9): the edges of h_0 / c_0 (0: none) and whether dc holds dL/dc_n (rnn_layer)
    var h0_edge = saved.i5
    var c0_edge = saved.i6
    var seeded = saved.i7 != 0
    # Lane rnn-scan: the two routes are layer_bwd_scan / layer_bwd_chain, which give the same words at every shape
    # (checks/native_tests/rnn_scan.mojo runs both). A seeded cell adjoint takes the chain (the scan stores its own
    # dc zeros first): the same words, paid only by a loss through c_n.
    var scanned = False
    comptime if SEQ_LSTM_SCAN:
        if not seeded and scan_routes(H, gates_of(cell)):
            layer_bwd_scan(ex, cell, T, B, H, act, gh, hall, call, dgh, dh, dhn, dc, dgx, whh, up, saved.p10, masked,
                           reverse)
            scanned = True
    if not scanned:
        layer_bwd_chain(ex, cell, T, B, H, act, gh, hall, call, dgh, dh, dhn, dc, dgx, whh, up, saved.p10, masked,
                        reverse, seeded)
    if h0_edge != 0 or c0_edge != 0 or seeded:
        _initial_state_grad(ex, cell, T, B, H, dgh, dh, dhn, dc, whh, reverse, seeded,
                            gradients[h0_edge] if h0_edge != 0 else dummy_ptr(), h0_edge != 0,
                            gradients[c0_edge] if c0_edge != 0 else dummy_ptr(), c0_edge != 0)
    var done = False
    # every step's previous state, in time order: rows [0, T B) forward, rows [B, (T + 1) B) reverse
    var hprev = hall.unsafe_offset(B * H if reverse else 0)
    comptime if SEQ_WGRAD_BLOCKED:
        wgrad_blocked(ex, dgh, hprev, gradients[1], GH, H, T * B, 1, GH, H, 1, H, saved.p8)
        if wgrad_block(T * B) < T * B:
            wgrad_blocked(ex, saved.p9, dgh, gradients[2], 1, GH, T * B, 0, 0, GH, 1, GH, saved.p8)
        else:
            colsum(ex, dgh, gradients[2], T * B, GH)
        done = True
    if not done:
        gemm(ex, dgh, hprev, gradients[1], GH, H, T * B, 1, GH, H, 1, False, H)
        colsum(ex, dgh, gradients[2], T * B, GH)


@fieldwise_init
struct RecurrentRules(BackwardRules):
    """Native backward adapters for the recurrent trainer's custom ops."""

    def supports(self, tag: Int) -> Bool:
        # rnn-parity's options forward joins directions and takes the final states with the rank-N layout ops
        # (rankn_concat / rankn_narrow, autograd/rankn_layout.mojo): their rules are answered here too
        # (w3-integrate-10: a bidirectional or option fit refused "custom backward rule not registered")
        # lane w642b: the four recurrent tags 16..19 (RNN_CELL_LAST added) as one range test, two compares where
        # the three equalities were (no tag answers differently)
        return (tag >= RNN_LINEAR and tag <= RNN_CELL_LAST) or tag == RN_CONCAT or tag == RN_NARROW

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        # lane w642b: RNN_CELL_LAST adds nothing to the layer output's gradient: the concatenation that joins the
        # output and c_n (ops_api.mojo _rnn_scan_options) is recorded after it, so it has written that gradient
        # already (decreasing consumer order); no scratch, no fill, no accumulate
        return tag == RNN_CELL_LAST

    def reads(self, tag: Int, saved: Args, edge: Int, k: Int) -> Bool:
        # `BackwardRules.reads` (the version counter; audit of lane w1009), from `apply` below. The layout tags this
        # set answers are the layout rules' (a concat and a narrow move the upstream: no value); before, this set
        # answered every value for them, so a session, whose rules ask this set first, refused a backward through a
        # slice or a concatenation of a written tensor that needs none of its values. The last step and the cell's
        # last state copy the upstream: no value.
        # Lane w1040, from _linear_bwd and _layer_bwd. The recurrent linear: dX = dY W reads the weight, dW = dY^T X
        # reads x, db reads neither. The layer's scan: its output IS the stored states (rows of hall), which every
        # step's cell backward and dW_hh read, and the recurrence of the adjoint reads W_hh, for every edge; gx, b_hh
        # and the initial state are read by nothing (the gates and the initial rows are the node's own copies)
        if tag == RN_CONCAT or tag == RN_NARROW:
            return RankNLayoutRules().reads(tag, saved, edge, k)
        if tag == RNN_LAST_STEP or tag == RNN_CELL_LAST:
            return False
        if tag == RNN_LINEAR:
            return edge < 2 and k == 1 - edge
        return k < 0 or k == 1

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        # Fill only where recurrent.backward fills. RNN_LINEAR: dW (GEMM or
        # blocked wgrad) and db (column sum) overwrite every element; dX is
        # a full overwrite, or skipped for an input without a gradient
        # (_linear_record refuses otherwise), except the head's dh_T rows,
        # whose zeroed sequence gradient is the hand path's fill of cur.
        # RNN_LAYER: the cell (or scan) backward writes every step's dGX
        # rows, and dW_hh / db_hh overwrite; the hand path never zeroes
        # w.dgx or Gr either. RNN_LAST_STEP writes only step T - 1.
        if tag == RNN_LINEAR:
            return edge == 0 and saved.i4 != 0
        if tag == RNN_LAYER:
            return False
        if tag == RN_CONCAT or tag == RN_NARROW:
            return RankNLayoutRules().zeroed_destination(tag, saved, edge)
        return True

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag == RNN_LINEAR:
            _linear_bwd(ex, saved, upstream, inputs, gradients, rows, cols)
        elif tag == RNN_LAYER:
            _layer_bwd(ex, saved, upstream, inputs, gradients, rows, cols)
        elif tag == RNN_LAST_STEP:
            # The tape zeroed the destination; only step T - 1 receives rows.
            _copy(ex, gradients[0].unsafe_offset(saved.i0), upstream, saved.i1)
        elif tag == RNN_CELL_LAST:
            # dL/dc_n into the layer's dc buffer (saved.p0, saved.i0 = B H words), where RNN_LAYER's backward, which
            # runs after this node's (it was recorded first), starts the cell adjoint (rnn_layer's seed_dc)
            _copy(ex, saved.p0, upstream, saved.i0)
        elif tag == RN_CONCAT or tag == RN_NARROW:
            RankNLayoutRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
        else:
            raise Error("unknown recurrent backward rule")


# ------------------------------------------------------------------ the session op
#: Session operation code of one recurrent layer over a whole sequence (lane
#: fx-ops-session-blocks, 2026-11-19; autograd/ops_api.mojo `_rnn_scan`,
#: public `Session.lstm` / `Session.gru` / `Session.rnn`).
comptime OPS_RNN_SCAN = 94


def rnn_scan_op[E: Exec](
    mut tape: Tape, mut ex: E, x: Tensor, w_ih: Tensor, w_hh: Tensor, b_ih: Tensor, b_hh: Tensor,
    cell: Int, T: Int, B: Int, lengths: Optional[FP] = None, reverse: Bool = False,
    h0: Optional[FP] = None, c0: Optional[FP] = None, c_last: Optional[FP] = None,
    h0_grad: Optional[Tensor] = None, c0_grad: Optional[Tensor] = None, dc_seed: Optional[FP] = None,
) raises -> Tensor:
    """One recurrent layer (cell CELL_LSTM, CELL_GRU or the tanh RNN) over a
    time-major sequence x [T B, D] from h_0 = c_0 = 0: returns h_1..h_T
    [T B, H]. PyTorch's layouts and gate order: w_ih (G H, D), w_hh
    (G H, H), b_ih and b_hh (1, G H).

    `lengths` (lane seq-blocks-3: Sequential's recurrent layers): B float32
    row lengths on the executor, each in [1, T]. A row's steps at or past its
    length copy its state forward (the cell's length mask, the estimators'
    packed semantics), so h_T is the state at its own last valid step and
    those steps add nothing to any gradient. The caller zeroes the padded
    inputs (x's rows of those steps), so their values never reach a product.

    It is the trainer's own layer, launch for launch: `rnn_linear` (the
    input projection with b_ih folded into gx, the blocked weight-gradient
    order) then `rnn_layer` (the scan route or the per-step chain), exactly
    as `rnn_forward_autograd` records layer 0, so the output words and, in
    a recording session, the gradients (RecurrentRules: RNN_LINEAR,
    RNN_LAYER) are the recurrent estimators' for the same weights. The only
    difference: dX is computed when x takes a gradient (the trainer's first
    layer reads data). The work buffers are tape storage, released at the
    tape's reset, of the sizes `Work` allocates for one layer.

    `h0_grad` / `c0_grad` (lane w642b, N5 defect 9): the tensors of h0 / c0,
    given when they require a gradient (rnn_layer's edges). `dc_seed`: B x H
    executor words the caller keeps for rnn_cell_last (a recording session's
    differentiable c_n): the layer's dc scratch, zero-filled here once.

    Serial by nature over time (h_t reads h_{t-1}); the rows of the batch
    are the scan launch's threads."""
    var H = tape.cols(w_hh)
    var GH = tape.rows(w_hh)
    var D = tape.cols(x)
    if T < 1 or B < 1:
        raise Error("ValueError: ops: a recurrent layer needs at least one step and one sequence")
    if GH != gates_of(cell) * H:
        raise Error("ValueError: ops: weight_hh must be (gates * hidden, hidden)")
    if tape.rows(x) != T * B:
        raise Error("ValueError: ops: x must hold steps * batch rows of input features")
    if tape.rows(w_ih) != GH or tape.cols(w_ih) != D:
        raise Error("ValueError: ops: weight_ih must be (gates * hidden, inputs)")
    if tape.rows(b_ih) != 1 or tape.cols(b_ih) != GH or tape.rows(b_hh) != 1 or tape.cols(b_hh) != GH:
        raise Error("ValueError: ops: bias_ih and bias_hh must each hold gates * hidden values")
    var train = tape.is_recording()
    var tb = T * B if train else 1
    var gxb = tape.reserve(ex, T * B * GH)
    var gh = tape.reserve(ex, T * B * GH)
    var act = tape.reserve(ex, T * B * GH)
    var hall = tape.reserve(ex, (T + 1) * B * H)
    var call = tape.reserve(ex, (T + 1) * B * H)
    var dgh = tape.reserve(ex, tb * GH)
    var dh = tape.reserve(ex, B * H if train else 1)
    var dhn = tape.reserve(ex, B * H if train else 1)
    var dc: FP
    var seeded = False
    if dc_seed and train:
        # lane w642b: the caller's buffer is the layer's dc, zeros until RNN_CELL_LAST writes dL/dc_n there
        dc = dc_seed.value()
        fill(ex, dc, B * H, Float32(0.0))
        seeded = True
    else:
        dc = tape.reserve(ex, B * H if train else 1)
    var one = tape.reserve(ex, 1)
    fill(ex, one, 1, Float32(1.0))
    var wsplit = one
    comptime if SEQ_WGRAD_BLOCKED:
        wsplit = tape.reserve(ex, WGRAD_IDN_SCRATCH if train else 1)
    var w = Work(gxb, gh, act, hall, call, dgh, dh, dhn, dc, one, wsplit)
    if lengths:
        w.lens = lengths.value()
        w.has_lens = True
    var gx = rnn_linear(tape, ex, x, w_ih, b_ih, gxb, RNN_INPUT_BIAS_IN_GX, True, tape.requires_grad(x), w)
    # `reverse` (lane nn-recurrent): time T - 1 down to 0, the same launches (rnn_layer); the output stays in
    # time order. `h0` / `c0` (lane rnn-parity): B x H executor words, the initial state (rnn_layer); their
    # gradients (lane w642b) through h0_grad / c0_grad, and the cell adjoint from dL/dc_n when seeded.
    var y = rnn_layer(tape, ex, gx, w_hh, b_hh, tape.value(b_ih), cell, T, B, w, 0, False, reverse, h0, c0,
                      h0_grad, c0_grad, seeded)
    if c_last:
        # Lane rnn-parity-B (`Session.lstm(..., return_state=True)`): the LSTM's final cell state, B x H words
        # copied out of the state rows the layer wrote last: rows [T B, (T + 1) B) forward, rows [0, B)
        # reverse (layer_fwd_scan's layout; a row past its length carries its state forward, so these hold
        # each row's state at its own last valid step). A copy; its gradient (lane w642b) through rnn_cell_last
        # when the caller gave dc_seed. Without c_last nothing runs.
        _copy(ex, c_last.value(), call.unsafe_offset((0 if reverse else T) * B * H), B * H)
    _ = call
    return y


def rnn_cell_last[E: Exec](
    mut tape: Tape, mut ex: E, y: Tensor, c_last: FP, dc_seed: FP, B: Int, H: Int,
) raises -> Tensor:
    """Lane w642b (PyTorch alignment N5, defect 9): the LSTM's final cell state c_n (the B x H words rnn_scan_op
    copied into `c_last`) as a differentiable node over the layer's output `y` (RNN_CELL_LAST), recorded after the
    layer, so its backward runs first and copies dL/dc_n into `dc_seed` (the buffer given to rnn_scan_op), where
    the layer's backward starts its cell adjoint. In a session that does not record, a constant as before."""
    if not tape.is_recording() or not tape.requires_grad(y):
        return tape.variable(ex, c_last, B, H, False)
    var saved = Args()
    saved.p0 = dc_seed
    saved.i0 = B * H
    return tape.custom(ex, [y], c_last, B, H, RNN_CELL_LAST, saved)


# ------------------------------------------------------------------ trainer step
def rnn_forward_autograd[E: Exec](
    mut tape: Tape, mut ex: E, net: Net, P: FP, Gr: FP, x: FP, T: Int, B: Int, w: Work, yhat: FP,
    h0_clean: Bool = False,
) raises -> Tensor:
    """Record input projections, layers and the head on the tape; the
    head's output lands in `yhat` (B x O; the trainer passes w.yhat) and its
    gradient is w.dy. Every parameter leaf's gradient is its slice of Gr
    (the `Net` layout). In inference mode (tape.no_grad(), rnn_predict) the
    same launches run and nothing is recorded. `h0_clean`: the previous
    forward on `w` had at least B rows (rnn_layer)."""
    tape.reset()
    var H = net.H
    var GH = net.G() * H
    var inp = tape.variable(ex, x, T * B, net.D, False)
    for l in range(net.L):  # driver-loop: over layers
        var din = net.din(l)
        var w_ih = tape.variable_into(ex, P.unsafe_offset(net.w_ih(l)), Gr.unsafe_offset(net.w_ih(l)), GH, din)
        var w_hh = tape.variable_into(ex, P.unsafe_offset(net.w_hh(l)), Gr.unsafe_offset(net.w_hh(l)), GH, H)
        var b_ih = tape.variable_into(ex, P.unsafe_offset(net.b_ih(l)), Gr.unsafe_offset(net.b_ih(l)), 1, GH)
        var b_hh = tape.variable_into(ex, P.unsafe_offset(net.b_hh(l)), Gr.unsafe_offset(net.b_hh(l)), 1, GH)
        var gx = rnn_linear(tape, ex, inp, w_ih, b_ih, w.gx[l], RNN_INPUT_BIAS_IN_GX, True, l > 0, w)
        inp = rnn_layer(tape, ex, gx, w_hh, b_hh, P.unsafe_offset(net.b_ih(l)), net.cell, T, B, w, l, h0_clean)
    var w_o = tape.variable_into(ex, P.unsafe_offset(net.head()), Gr.unsafe_offset(net.head()), net.O, H)
    var b_o = tape.variable_into(ex, P.unsafe_offset(net.head()).unsafe_offset(net.O * H), Gr.unsafe_offset(net.head()).unsafe_offset(net.O * H), 1, net.O)
    return rnn_head(tape, ex, inp, w_o, b_o, B, yhat, w.dy, w)


def rnn_forward_options[E: Exec](
    mut tape: Tape, mut ex: E, net: Net, opts: RnnOptions, P: FP, Gr: FP, x: FP, T: Int, B: Int, w: Work,
    yhat: FP, h0_rows: Int, train: Bool, seed: UInt64, step: Int,
) raises -> Tuple[Tensor, Tensor]:
    """Lane rnn-parity (Andrew 2026-11-25): rnn_forward_autograd with RnnOptions; returns (the head's output,
    the top layer's output [T B, dirs H], time order). Per layer, per direction (net.dirs 2: the reverse one walks
    time T - 1 down to 0, rnn_layer's `reverse`) the input projection and the recurrence, each in its own Work
    slot l dirs + d with the batch's initial state of that slot when given (w.h0b, w.c0b); two directions are
    concatenated on the features, forward first (PyTorch's output layout); in training (`train`) dropout with
    probability opts.dropout between stacked layers, its mask a function of (seed, step L + l) alone. The head:
    output="sequence" every one of the T B rows (time-major) into `yhat` [T B, O]; else the final state, PyTorch's
    h_n: the forward direction's state at time T - 1 (each row's last valid state: the length mask copies it
    forward) and the reverse direction's at time 0, concatenated. The head's gradient storage is w.dy. Every
    launch is one the plain forward runs (projections, scan or chain, the head's GEMM) or a tape layout op
    (concat, narrow, dropout), the same order on the host and every vendor.
    `h0_rows`: the rows of the previous forward of these T steps on `w` from zero states (0: none): the forward
    direction's zero rows stand for as many rows or fewer, the reverse one's, whose place moves with B, for as many."""
    tape.reset()
    var H = net.H
    var GH = net.G() * H
    var inp = tape.variable(ex, x, T * B, net.D, False)
    var top_f = inp
    var top_r = inp
    for l in range(net.L):  # driver-loop: over layers
        var din = net.din(l)
        var outs = List[Tensor]()
        for d in range(net.dirs):  # driver-loop: over directions
            var k = l * net.dirs + d
            var w_ih = tape.variable_into(ex, P.unsafe_offset(net.w_ih(l, d)), Gr.unsafe_offset(net.w_ih(l, d)), GH, din)
            var w_hh = tape.variable_into(ex, P.unsafe_offset(net.w_hh(l, d)), Gr.unsafe_offset(net.w_hh(l, d)), GH, H)
            var b_ih = tape.variable_into(ex, P.unsafe_offset(net.b_ih(l, d)), Gr.unsafe_offset(net.b_ih(l, d)), 1, GH)
            var b_hh = tape.variable_into(ex, P.unsafe_offset(net.b_hh(l, d)), Gr.unsafe_offset(net.b_hh(l, d)), 1, GH)
            var gx = rnn_linear(tape, ex, inp, w_ih, b_ih, w.gx[k], RNN_INPUT_BIAS_IN_GX, True, l > 0, w)
            var h0 = Optional[FP](None)
            var c0 = Optional[FP](None)
            if w.has_h0:
                h0 = Optional[FP](w.h0b.unsafe_offset(k * B * H))
                if w.has_c0:
                    c0 = Optional[FP](w.c0b.unsafe_offset(k * B * H))
            outs.append(rnn_layer(tape, ex, gx, w_hh, b_hh, P.unsafe_offset(net.b_ih(l, d)), net.cell, T, B, w, k,
                                  (B == h0_rows if d == 1 else B <= h0_rows) and not w.has_h0, d == 1, h0, c0))
        if net.dirs == 1:
            inp = outs[0]
        else:
            inp = rankn_concat(tape, ex, outs, 1)
            tape.materialize(ex, inp)
        if l == net.L - 1:
            top_f = outs[0]
            top_r = outs[net.dirs - 1]
        elif train and opts.dropout > Float32(0.0):
            inp = tape.dropout(ex, inp, opts.dropout, seed, step * net.L + l)
    var hw = net.head_in()
    var w_o = tape.variable_into(ex, P.unsafe_offset(net.head()), Gr.unsafe_offset(net.head()), net.O, hw)
    var b_o = tape.variable_into(ex, P.unsafe_offset(net.head()).unsafe_offset(net.O * hw), Gr.unsafe_offset(net.head()).unsafe_offset(net.O * hw), 1, net.O)
    if opts.seq_out:
        # every step's state into the head: one GEMM over the T B rows, its weight gradient the blocked order
        var saved = _linear_record(tape, ex, inp, w_o, b_o, yhat, 0, T * B, True, True, True, w)
        var logits = tape.custom_into(ex, [inp, w_o, b_o], yhat, w.dy, T * B, net.O, RNN_LINEAR, saved)
        return (logits, inp)
    if net.dirs == 1:
        return (rnn_head(tape, ex, inp, w_o, b_o, B, yhat, w.dy, w), inp)
    var ends = List[Tensor]()
    ends.append(rankn_narrow(tape, ex, top_f, 0, (T - 1) * B, B))
    ends.append(rankn_narrow(tape, ex, top_r, 0, 0, B))
    var fin = rankn_concat(tape, ex, ends, 1)
    tape.materialize(ex, fin)
    var saved = _linear_record(tape, ex, fin, w_o, b_o, yhat, 0, B, True, False, True, w)
    var logits = tape.custom_into(ex, [fin, w_o, b_o], yhat, w.dy, B, net.O, RNN_LINEAR, saved)
    return (logits, inp)


@always_inline
def _row_losses[E: Exec](
    mut tape: Tape, mut ex: E, net: Net, task: Int, logits: Tensor, R: Int, w: Work,
) raises -> Tensor:
    """Each head row's loss: the mean squared error over the O outputs, the softmax cross-entropy against a code, or
    (TASK_LABELS, lane w1065) the binary log losses of the O labels added up, from the logits."""
    if task == TASK_CE:
        var codes = tape.variable(ex, w.yb, R, 1, False)
        return tape.cross_entropy_rows(ex, logits, codes)
    var target = tape.variable(ex, w.yb, R, net.O, False)
    if task == TASK_LABELS:
        return tape.sum(ex, tape.loss_terms(ex, logits, target, LS_BCE_LOGITS), 1)
    return tape.mean(ex, tape.loss_terms(ex, logits, target, LS_MSE), 1)


@always_inline
def _rnn_probabilities[E: Exec](mut ex: E, task: Int, scores: FP, R: Int, O: Int) raises:
    """A classifier's head rows as probabilities, in place: the softmax over the classes, or (TASK_LABELS) each label's
    logistic; a regressor's stay as they are."""
    if task == TASK_MSE:
        return
    var a = Args()
    a.p0 = scores
    if task == TASK_LABELS or task == TASK_LABELS_LESS_HALF:
        a.i0 = ACT_LOGISTIC
        ex.launch[OP_ACT](a, R * O)
        return
    a.p1 = scores
    a.i1 = O
    ex.launch[OP_SOFTMAX](a, R)


@always_inline
def _rnn_given[E: Exec](mut ex: E, dst: FP, src: FP, n: Int) raises:
    """`n` words of this executor's buffer `src` to the caller, once a call and output: for the host words at `dst` a
    download queued for the caller's one `sync` at its end (lane w1359: each output waited), or, an address below 0, which
    is THE FOLD X WORD of a hand-off slot (lane w1152), left there with no word on the host, a NaN as the one canonical
    word (that waits)."""
    if Int(dst) >= 0:
        ex.download_async(dst, src, n)
    else:
        ex.leave(Int(dst), src, n, LEAVE_CANON)


def _rnn_answered[E: Exec](mut ex: E, task: Int, dst: FP, dout: FP, R: Int, O: Int) raises:
    """A prediction's R x O answers of this executor's buffer `dout` to the caller (`_rnn_given`), after every chunk wrote
    its rows. A multilabel model's in a slot, whose 0 / 1 words are read off them there, less 1/2 first
    (TASK_LABELS_LESS_HALF)."""
    if task == TASK_LABELS_LESS_HALF:
        var half = ex.alloc_unfilled(O)
        fill(ex, half, O, Float32(-0.5))
        bias_rows(ex, dout, half, dout, R, O)
    _rnn_given(ex, dst, dout, R * O)


def rnn_weighted_sums[E: Exec](
    mut tape: Tape, mut ex: E, net: Net, task: Int, logits: Tensor, R: Int, w: Work,
) raises -> Tuple[Tensor, Tensor]:
    """Lane rnn-parity: (sum_r w_r l_r, sum_r w_r) over the R rows of `logits`, through the generic masked and
    weighted loss block (autograd/per_step_ops.mojo weighted_reduce, the block `Session` losses' `weight=` use:
    one implementation). l_r is the row's mean squared error over the O outputs against w.yb, or its softmax
    cross-entropy against the code in w.yb; w_r = w.wrow[r] (the mask: 0 at a padded step) takes no gradient.
    Gradient accumulation and validation chunks combine these sums, never their means."""
    var wt = tape.variable(ex, w.wrow, R, 1, False)
    var terms = _row_losses(tape, ex, net, task, logits, R, w)
    return (weighted_reduce(tape, ex, terms, wt, REDUCTION_SUM), tape.sum(ex, wt))


def rnn_weighted_loss[E: Exec](
    mut tape: Tape, mut ex: E, net: Net, task: Int, logits: Tensor, R: Int, w: Work,
) raises -> Tensor:
    """Lane rnn-parity: the weighted mean sum_r w_r l_r / (sum_r w_r + 2^-126) of the generic block
    (weighted_reduce, mean). A zero total weight gives 0, never NaN."""
    var wt = tape.variable(ex, w.wrow, R, 1, False)
    var terms = _row_losses(tape, ex, net, task, logits, R, w)
    return weighted_reduce(tape, ex, terms, wt, REDUCTION_MEAN)


def rnn_backward_autograd[E: Exec](mut tape: Tape, mut ex: E, net: Net, logits: Tensor, dy: FP, B: Int) raises:
    """Seed the existing loss derivative dy [B, O] (the head's gradient
    storage, so no seed copy) at the head output; parameter gradients land
    in Gr directly."""
    var seed = tape.variable(ex, dy, B, net.O, False)
    tape.backward_with_rules(ex, logits, seed, RecurrentRules())


struct AutogradRnnStep(RnnStep):
    """rnn_fit's step with the backward assembled by the tape."""

    # Launches per optimizer step, backward only (the forward launches were
    # recurrent.forward + head on both paths). L layers, T steps, per-step
    # cell path; W = one weight-gradient group (a GEMM, or wgrad_blocked's
    # launches), S = one bias sum (colsum or its blocked twin).
    #   HandStep (deleted 2026-10-19), for the record:
    #              head W + S + fill(dh_out) + GEMM(dh_T)                  4
    #              per layer: fill(dh) + fill(dc) + T cells + 2 W + 2 S
    #              (+ GEMM dX for l > 0)                    L (T + 6) + L - 1
    #   tape, before lane ag-rnn-fix: the same, plus a seed copy, three
    #              zero fills per custom node (6 L + 4), the h_T copy and
    #              4 L + 2 parameter-gradient copies into Gr:   10 L + 7 more
    #   tape now:  exactly the hand launches, same arguments; the only
    #              difference is order inside a layer (dW_hh, db_hh before
    #              dW_ih, db_ih, and the head fill before its dW), each
    #              writing its own buffer, so the bits are unchanged.
    var tape: Tape
    var logits: Tensor
    #: rows of the last forward this step ran on its trainer's one Work (0: none yet). A forward of B rows
    #: leaves rows [0, B) of every layer's h and c buffers zero and writes above them, so the next forward
    #: of at most that many rows needs no h_0 / c_0 fill (rnn_layer's h0_clean). rnn_fit hands one Work to
    #: one step for a whole fit; a step given a second Work must be a new step.
    var h0_rows: Int

    def __init__(out self):
        self.tape = Tape()
        self.logits = Tensor(0, 0, -1)
        self.h0_rows = 0

    def forward_head[E: Exec](
        mut self, mut ex: E, net: Net, P: FP, Gr: FP, x: FP, T: Int, B: Int, w: Work,
    ) raises:
        self.logits = rnn_forward_autograd(self.tape, ex, net, P, Gr, x, T, B, w, w.yhat, B <= self.h0_rows)
        self.h0_rows = B

    def backward[E: Exec](mut self, mut ex: E, net: Net, P: FP, Gr: FP, x: FP, T: Int, B: Int, w: Work) raises:
        rnn_backward_autograd(self.tape, ex, net, self.logits, w.dy, B)

    def forward_options[E: Exec](
        mut self, mut ex: E, net: Net, opts: RnnOptions, P: FP, Gr: FP, x: FP, T: Int, B: Int, w: Work,
        seed: UInt64, step: Int,
    ) raises:
        var out = rnn_forward_options(self.tape, ex, net, opts, P, Gr, x, T, B, w, w.yhat,
                                      self.h0_rows, True, seed, step)
        self.logits = out[0]
        # a forward from given initial states leaves them in rows [0, B): the next one fills (or copies) again
        self.h0_rows = 0 if w.has_h0 else B

    def validation_loss[E: Exec](
        mut self, mut ex: E, net: Net, task: Int, opts: RnnOptions, P: FP, T: Int, w: Work, setup: RnnFitSetup,
        dst: FP,
    ) raises:
        var nv = opts.nv
        var S = T if opts.seq_out else 1
        var bmax = setup.vchunk
        var nmax = (nv + bmax - 1) // bmax
        var ycols = 1 if task == TASK_CE else net.O
        var lens = Optional[FP](None)
        if opts.has_vl:
            lens = Optional[FP](setup.vl)
        var vt = Tape()
        vt.no_grad()
        var nc = 0
        var b0 = 0
        while b0 < nv:  # driver-loop: over validation chunks
            var B = min(bmax, nv - b0)
            gather_seq(ex, setup.vx, setup.vidx, w.xb, T, B, net.D, b0, lens)
            if opts.has_vl:
                gather_rows(ex, setup.vl, setup.vidx, w.lens, B, 1, b0)
            var out = rnn_forward_options(vt, ex, net, opts, P, dummy_ptr(), w.xb, T, B, w, w.yhat, 0, False,
                                          UInt64(0), 0)
            if opts.seq_out:
                gather_seq(ex, setup.vy, setup.vidx, w.yb, T, B, ycols, b0)
                gather_seq(ex, setup.vones, setup.vidx, w.wrow, T, B, 1, b0, lens)
            else:
                gather_rows(ex, setup.vy, setup.vidx, w.yb, B, ycols, b0)
                gather_rows(ex, setup.vones, setup.vidx, w.wrow, B, 1, b0)
            var sums = rnn_weighted_sums(vt, ex, net, task, out[0], B * S, w)
            _copy(ex, setup.vparts.unsafe_offset(nc), vt.value(sums[0]), 1)
            _copy(ex, setup.vparts.unsafe_offset(nmax).unsafe_offset(nc), vt.value(sums[1]), 1)
            nc += 1
            b0 += B
        vt.reset()
        var num = vt.sum(ex, vt.variable(ex, setup.vparts, 1, nc, False))
        var den = vt.add(ex, vt.sum(ex, vt.variable(ex, setup.vparts.unsafe_offset(nmax), 1, nc, False)),
                         vt.variable(ex, w.tiny, 1, 1, False))
        _copy(ex, dst, vt.value(vt.divide(ex, num, den)), 1)
        vt.release(ex)
        # this pass wrote the shared state buffers: the next training forward fills its zero state again
        self.h0_rows = 0

    def weighted_backward[E: Exec](mut self, mut ex: E, net: Net, task: Int, R: Int, w: Work, loss_dst: FP) raises:
        var loss = rnn_weighted_loss(self.tape, ex, net, task, self.logits, R, w)
        _copy(ex, loss_dst, self.tape.value(loss), 1)
        self.tape.backward_scalar_with_rules(ex, loss, RecurrentRules())


# ------------------------------------------------------------------ predict
# Lane x3-mlp-rnn-predict-on-tape (plan EXECUTOR_CONSOLIDATION_AND_CLEANUP (git history) X3): prediction runs the
# trainer's recorded forward (rnn_forward_autograd) on a tape in inference mode.
# TOMBSTONE: MOJOLEARN_AUTOGRAD_PREDICT (folded in: the tape forward is the one predict path) deleted 2026-11-08 by 9a9a8e3148; code recoverable at c3b7dc42e6^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_PREDICT.patch
# rnn_predict moved here from sequence/recurrent.mojo (which this module imports) with the hand forward and head
# it ran deleted. The launches are the hand chain's, argument for argument: the input projection GEMM (+ b_ih in
# its own launch exactly when recurrent.forward added it, RNN_INPUT_BIAS_IN_GX), the scan or the per-step
# OP_CELL_FWD_H chain with the same i5, then the head GEMM over h_T and its bias rows. Same bits by construction.
def rnn_predict[E: Exec](
    mut ex: E, net: Net, task: Int, X: FP, N: Int, T: Int, Pin: FP,
    dst: FP, seq: FP, want_seq: Bool, chunk: Int, resident: Bool = False, lengths: Optional[FP] = None,
    x_device: Bool = False,
) raises:
    """dst [N, O]: the head's output (task MSE) or its softmax (task CE);
    with want_seq, seq [N, T, H] is the top layer's h_1..h_T batch-first.
    Each chunk of `chunk` rows runs rnn_forward_autograd on a tape in
    inference mode (no graph, no gradient storage), the training forward's
    kernels in the training forward's order. `resident` (perf3-seq-neural):
    `Pin` is already this executor's memory (the model's resident fitted
    block, sequence/perf3_seq_resident.mojo), read in place: no per-call
    allocation and upload of the parameters.
    `lengths` (lane seq-blocks-2): N row lengths in [1, T] (float32 words,
    admitted by the caller); each row's output is read at its own last valid
    step and its padded steps never enter its state (rnn_fit's semantics).
    With want_seq, a row's steps past its length repeat its last state."""
    var np_ = net.n_params()
    var H = net.H
    var has_lens = Bool(lengths)
    var dL = ex.alloc(N if has_lens else 1)
    var dL_opt = Optional[FP](None)
    if has_lens:
        ex.take(dL, lengths.value(), N)  # (lane w1183: host words, or the slot a word below 0 names)
        dL_opt = Optional[FP](dL)
    var bmax = chunk if chunk < N else N
    # Lane vdf-scope-neural: `x_device`, X is already this executor's memory
    # (a fold the member store took on the device), read in place: the same
    # words, no upload; read only (the chunks gather from it), never freed here.
    var dX: FP
    if x_device:
        dX = X
    else:
        dX = ex.alloc_unfilled(N * T * net.D)
        ex.upload(dX, X, N * T * net.D)
    # perf3-seq-neural: the identity row order is built on the executor
    # (OP_SEQ_IOTA, the fit's unshuffled order: p0[t] = t, exact below 2^24,
    # N < 2^24 is admitted by rnn_predict_impl), not by a host loop over the
    # rows and an upload. The same float32 words.
    var didx = ex.alloc(N)
    var ia = Args()
    ia.p0 = didx
    ex.launch[OP_SEQ_IOTA](ia, N)
    var P: FP
    if resident:
        P = Pin
    else:
        P = ex.alloc_unfilled(np_)
        ex.upload(P, Pin, np_)
    var dout = ex.alloc_unfilled(N * net.O)
    var dseq = ex.alloc_unfilled(N * T * H if want_seq else 1)
    var w = Work(ex, net, T, bmax, False, has_lens)
    var tape = Tape()
    tape.no_grad()
    # rows of the previous chunk's forward on w (rnn_layer's h0_clean: every chunk but a longer one skips the fills)
    var h0_rows = 0
    var b0 = 0
    while b0 < N:  # driver-loop: over prediction chunks
        var B = bmax if b0 + bmax <= N else N - b0
        gather_seq(ex, dX, didx, w.xb, T, B, net.D, b0, dL_opt)
        if has_lens:
            gather_rows(ex, dL, didx, w.lens, B, 1, b0)
        # Inference mode keeps no gradient pointer, so the gradient vector is
        # a placeholder; rnn_forward_autograd resets the tape, so every chunk
        # reuses the first chunk's storage. The head writes this chunk's rows
        # of dout directly.
        _ = rnn_forward_autograd(tape, ex, net, P, dummy_ptr(), w.xb, T, B, w, dout.unsafe_offset(b0 * net.O), B <= h0_rows)
        h0_rows = B
        _rnn_probabilities(ex, task, dout.unsafe_offset(b0 * net.O), B, net.O)
        if want_seq:
            var a = Args()
            a.p0 = w.hall[net.L - 1].unsafe_offset(B * H)
            a.p1 = dseq
            a.i0 = T
            a.i1 = B
            a.i2 = H
            a.i3 = b0
            ex.launch[OP_SEQ_OUT](a, B * T * H)
        b0 += B
    tape.release(ex)
    _rnn_answered(ex, task, dst, dout, N, net.O)
    if want_seq:
        _rnn_given(ex, seq, dseq, N * T * H)
    if Int(dst) >= 0 or (want_seq and Int(seq) >= 0):
        ex.sync()  # the one wait: the queued answers land


def rnn_predict_options[E: Exec](
    mut ex: E, net: Net, task: Int, opts: RnnOptions, X: FP, N: Int, T: Int, Pin: FP,
    dst: FP, seq: FP, want_seq: Bool, chunk: Int, resident: Bool, lengths: Optional[FP], x_device: Bool,
    state_h: FP, state_c: FP, want_state: Bool,
) raises:
    """Lane rnn-parity: rnn_predict with RnnOptions (rnn_forward_options in inference mode: no dropout).
    dst: [N, O] (the final state's head; softmax for task CE), or with output="sequence" [N, T, O] batch-first,
    every step's head (a step past a row's length repeats its last valid step's state in the forward direction).
    seq (want_seq): [N, T, dirs H], the top layer's output. Initial states (opts.has_h0): opts.h0 / opts.c0, L dirs
    N H host words. `want_state` (streaming, `step`): state_h [L dirs, N, H] receives every layer-direction's
    final state (PyTorch's h_n: forward at time T - 1, i.e. each row's last valid step; reverse at time 0) and
    state_c the LSTM's c_n likewise: fed back as h_0 / c_0 of the next call, the next steps run from exactly the
    words the whole-sequence pass holds there (the same cell body and stored state words, and every projection's
    fold one chain at every row count: rnn_linear_chain), at every input and hidden width. With two directions the
    final states are PyTorch's h_n of this call's steps; the estimator's `step` refuses a bidirectional model
    (sequence/xseq_neural_run.mojo xseq_run_rnn_predict_options)."""
    var np_ = net.n_params()
    var H = net.H
    var HW = net.head_in()
    var S = T if opts.seq_out else 1
    var has_lens = Bool(lengths)
    var dL = ex.alloc(N if has_lens else 1)
    var dL_opt = Optional[FP](None)
    if has_lens:
        ex.take(dL, lengths.value(), N)  # (lane w1183: host words, or the slot a word below 0 names)
        dL_opt = Optional[FP](dL)
    var bmax = chunk if chunk < N else N
    var dX: FP
    if x_device:
        dX = X
    else:
        dX = ex.alloc_unfilled(N * T * net.D)
        ex.upload(dX, X, N * T * net.D)
    var didx = ex.alloc(N)
    var ia = Args()
    ia.p0 = didx
    ex.launch[OP_SEQ_IOTA](ia, N)
    var P: FP
    if resident:
        P = Pin
    else:
        P = ex.alloc_unfilled(np_)
        ex.upload(P, Pin, np_)
    var dout = ex.alloc_unfilled(N * S * net.O)
    var dseq = ex.alloc_unfilled(N * T * HW if want_seq else 1)
    var nh = net.slots() * N * H
    var dH0 = didx
    var dC0 = didx
    if opts.has_h0:
        dH0 = ex.alloc(nh)
        ex.take(dH0, opts.h0, nh)
        if opts.has_c0:
            dC0 = ex.alloc(nh)
            ex.take(dC0, opts.c0, nh)
    var dHn = ex.alloc_unfilled(nh if want_state else 1)
    var dCn = ex.alloc_unfilled(nh if want_state and net.cell == CELL_LSTM else 1)
    var w = Work(ex, net, T, bmax, False, has_lens, opts)
    var tape = Tape()
    tape.no_grad()
    var h0_rows = 0
    var b0 = 0
    while b0 < N:  # driver-loop: over prediction chunks
        var B = bmax if b0 + bmax <= N else N - b0
        gather_seq(ex, dX, didx, w.xb, T, B, net.D, b0, dL_opt)
        if has_lens:
            gather_rows(ex, dL, didx, w.lens, B, 1, b0)
        if opts.has_h0:
            for k in range(net.slots()):  # driver-loop: over layer-direction slots
                gather_rows(ex, dH0.unsafe_offset(k * N * H), didx, w.h0b.unsafe_offset(k * B * H), B, H, b0)
                if opts.has_c0:
                    gather_rows(ex, dC0.unsafe_offset(k * N * H), didx, w.c0b.unsafe_offset(k * B * H), B, H, b0)
        # the head writes this chunk's rows: [B, O] straight into dout, or [T B, O] time-major into w.yhat
        var head_dst = w.yhat if opts.seq_out else dout.unsafe_offset(b0 * net.O)
        var out = rnn_forward_options(tape, ex, net, opts, P, dummy_ptr(), w.xb, T, B, w, head_dst,
                                      h0_rows, False, UInt64(0), 0)
        h0_rows = 0 if opts.has_h0 else B
        var R = B * S
        _rnn_probabilities(ex, task, head_dst, R, net.O)
        if opts.seq_out:
            # time-major [T, B, O] to batch-first rows b0 .. b0 + B of [N, T, O]
            var a = Args()
            a.p0 = w.yhat
            a.p1 = dout
            a.i0 = T
            a.i1 = B
            a.i2 = net.O
            a.i3 = b0
            ex.launch[OP_SEQ_OUT](a, B * T * net.O)
        if want_seq:
            var a = Args()
            a.p0 = tape.value(out[1])
            a.p1 = dseq
            a.i0 = T
            a.i1 = B
            a.i2 = HW
            a.i3 = b0
            ex.launch[OP_SEQ_OUT](a, B * T * HW)
        if want_state:
            for l in range(net.L):  # driver-loop: over layers
                for d in range(net.dirs):  # driver-loop: over directions
                    var k = l * net.dirs + d
                    # forward: rows [T B, (T + 1) B) hold the state after time T - 1; reverse: rows [0, B) time 0
                    var at = 0 if d == 1 else T * B * H
                    _copy(ex, dHn.unsafe_offset(k * N * H).unsafe_offset(b0 * H), w.hall[k].unsafe_offset(at), B * H)
                    if net.cell == CELL_LSTM:
                        _copy(ex, dCn.unsafe_offset(k * N * H).unsafe_offset(b0 * H), w.call[k].unsafe_offset(at), B * H)
        b0 += B
    tape.release(ex)
    _rnn_answered(ex, task, dst, dout, N * S, net.O)
    if want_seq:
        _rnn_given(ex, seq, dseq, N * T * HW)
    if want_state:
        _rnn_given(ex, state_h, dHn, nh)
        if net.cell == CELL_LSTM:
            _rnn_given(ex, state_c, dCn, nh)
    if Int(dst) >= 0 or (want_seq and Int(seq) >= 0) or (
            want_state and (Int(state_h) >= 0 or (net.cell == CELL_LSTM and Int(state_c) >= 0))):
        ex.sync()  # the one wait: the queued answers land
