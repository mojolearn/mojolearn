# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RECURRENT NETWORKS: RNN (tanh, relu), LSTM and GRU layers under a linear
head, trained by backpropagation through time with one of the lane's
optimizers, written once against `sequence/exec.mojo::Exec`.

References: PyTorch `torch/nn/modules/rnn.py` (`nn.RNN`, `nn.LSTM`, `nn.GRU`:
the parameter layout `weight_ih_l{k}` [G*H, D_in], `weight_hh_l{k}` [G*H, H],
`bias_ih_l{k}`, `bias_hh_l{k}`, the gate orders i,f,g,o and r,z,n, and the GRU
update h' = n + z (h - n) of `aten/src/ATen/native/cuda/RNN.cu`).
`sequence/NOT_IMPLEMENTED.tsv` names what is not carried.

The arithmetic order is ours and fixed: the input projection of every step is
one GEMM over the whole sequence plus b_ih; each step adds h @ W_hh^T + b_hh
(GH) to it as GX + GH; every weight gradient is ONE GEMM whose reduction runs
over (time, batch) rows in ascending order; bias gradients are column sums in
the same row order.
"""
from sequence.exec_trait import Exec
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from sequence.fit_loop_words import fit_loop_publish
from sequence.ops import (
    FP,
    Args,
    OP_BIAS,
    OP_CE,
    OP_CELL_BWD,
    OP_CELL_FWD,
    OP_CELL_BWD_H,
    OP_COLSUM,
    OP_COPY,
    OP_SEQ_IOTA,
    OP_FILL,
    OP_GATHER_ROWS,
    OP_GATHER_SEQ,
    OP_GEMM,
    OP_GEMM_SPLITK,
    OP_MSE,
    OP_OPT,
    OP_OPT_NEG,
    OPT_ADAGRAD,
    OPT_ADAM,
    OPT_ADAM_AMSGRAD,  # lane w1065
    OPT_ADAMW,
    OPT_ADAMW_AMSGRAD,
    OPT_ADAMAX,
    OPT_NADAM,
    dummy_ptr,
    gates_of,
)
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, identical_div, identical_mul, ftz
from sequence.opt_torch_body import torch_adam_scalars, torch_beta_power  # lane w995: the one bias-correction rule
from sequence.opt_torch_scalars64 import torch_nadam_scalars


# TOMBSTONE: MOJOLEARN_AUTOGRAD_OPTIM (promoted: the executor optimizer is the trainers' one update; the hand arm deleted) deleted 2026-11-08 by 75825f479c; code recoverable at c3b7dc42e6^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPTIM.patch
# Lane x3-mlp-rnn-predict-on-tape (plan EXECUTOR_CONSOLIDATION_AND_CLEANUP 5.6): the opt-in arm ran rnn_fit's
# update through autograd/optim.mojo (OptimizerState + step_lr), the same one OP_OPT launch with the same words
# (optimizer_config_packed maps OptConfig's words to named fields that pack back to the same words,
# optimizer_scalars is opt_scalars word for word). Andrew 2026-11-08 (bits may change; keep the simpler path):
# that shared module is now rnn_fit's only update, the one Sequential and ops.Session already use; rnn_fit's hand
# opt_step call is gone (opt_step stays for its other callers). Same bits by construction. A/B owed (ms per fit).
# Restored 2026-11-09 by lane r2-restore-unmeasured-defaults (AGENTS.md "A measured winner is never deleted on
# reasoning": the promotion had no measurement): rnn_fit's hand opt_step is the default again, as before X3 (the
# define's default at f7d10d2b09 was off).
# TOMBSTONE: MOJOLEARN_AUTOGRAD_OPTIM (the restored opt-in executor-optimizer arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPTIM.expdel2-30-neural.patch
# TOMBSTONE: MOJOLEARN_AUTOGRAD_OPTIM (decided B arm, the executor optimizer step_lr; L40S ba08dac006 gru/lstm/mlp/rnn fit B 0.99-1.01x, same speed) deleted 2026-11-17 by lane/fb12-loser-arms; code recoverable at 2203db7094.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPTIM.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.

# TOMBSTONE: MOJOLEARN_AUTOGRAD_LOSS (rnn_fit: promoted, the blocked fold replaces the serial OP_SUM) deleted 2026-11-08 by dbab55bea7; code recoverable at c3b7dc42e6^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_LOSS.patch
# Lane x3-mlp-rnn-predict-on-tape (plan EXECUTOR_CONSOLIDATION_AND_CLEANUP 5.6; Andrew 2026-11-08: bits may
# change between versions, never keep a serial fold for old bits): each step's reported loss (losses[k]) comes
# from autograd/losses.mojo (loss_value_into: the squared-error terms or op_ce's row losses, term for term, then
# the tape's blocked fold with factor 1 / count) instead of sum_into's one-thread ascending OP_SUM (deleted).
# The gradient seed w.dy still comes from OP_MSE / OP_CE (gradient only: their unread loss stores are deleted). NEW BITS in losses[] only (every column together:
# host, Metal, NVIDIA, AMD run the same fold); parameters unchanged. A/B owed: arm A f7d10d2b09 (OP_SUM), arm B dbab55bea7.
from autograd.losses import LossScratch, loss_scratch, release_loss_scratch, loss_value_into, REDUCTION_MEAN
from autograd.loss_ops import LS_MSE, LS_CROSS_ENTROPY
from sequence.rnn_options_ops import OP_RNO_ROW_WEIGHTS
from autograd.epoch_monitor import EpochMonitor
from autograd.optim import CLIP_CELL_WORDS, ClipPlan, OP_AGH_OPT_SCALED, clip_tensor_table
# lane stream-fits (2026-11-25): the recurrent estimators' fit(source=) / partial_fit(source=)
from autograd.batch_source import (
    BatchSource, BS_FIELD_STEPS, BS_FIELD_LENGTHS, BS_FIELD_TARGETS, BATCH_SOURCE_STAGE_WORDS,
    batch_source_upload, batch_source_upload_ids, batch_source_fit_saved, source_part_store,
    RNN_STREAM_MONITOR_WORDS, RNN_STREAM_POSITION_WORDS,
)

#: nr-small D3 (2026-10-04): under IDENTICAL the recurrent weight and bias
#: gradients (C = A B over the K = T B time x batch rows, M N cells of one
#: K-long chain each, and the bias column sums as ones^T dG, one fma by 1.0
#: per term = the colsum add) are THE BLOCKED ORDER: K is cut into
#: consecutive blocks of wgrad_block(K) rows (a function of K alone), each
#: block folded from +0.0 by `gemm_dot`'s chain (`OP_GEMM_SPLITK` stage 0),
#: then each cell adds its block partials ascending from +0.0 (stage 1).
#: Device and host run the same ops, so the bits move on every column
#: together; the oracle (`sequence/checks/oracle.mojo::o_bptt_dw`) states
#: the same blocks. One block (K <= WGRAD_MIN_BLOCK) is the old chain.
# TOMBSTONE: MOJOLEARN_IDN_SEQ_WGRAD_BLOCKED_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SEQ_WGRAD_BLOCKED_OFF.expdel2-30-neural.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, EXP:2438) read folded here (non-owner) 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-30-neural.patch
comptime SEQ_WGRAD_BLOCKED = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
# NN43 fp32 fixed-leaf-v2: K is partitioned at absolute multiples of 128;
# each leaf starts at +0, uses the incumbent pinned ascending FMA chain,
# then leaves are added ascending from +0. Odd tail has only actual rows.
# No launch/vendor/board shape chooses the graph. New bits across versions
# are permitted. Host Exec and GPU Exec run the same OP_GEMM_SPLITK body.
# Unmeasured, disabled; no quality/identity evidence is claimed.
# L11 (2026-10-07): NN43 and NI51's leaf arm were arms 2 and 1 of
# -D MOJOLEARN_IDN_SEQ_WGRAD; arm 0 (sqrt(K) blocks from 512 rows) is the one form.
# TOMBSTONE: MOJOLEARN_IDN_SEQ_WGRAD (opt-in arms 1 and 2, no A/B recorded) deleted 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SEQ_WGRAD.expdel2-30-neural.patch
# (Sweep 2026-11-15: NN43_WGRAD_FIXED128 = False removed with its reader's dead arm in autograd/kernels/recurrent.mojo.)

# NI51 V subarm: a smaller minimum leaf trades more independent gradient
# work for partial storage. Above that minimum the existing sqrt(K) growth
# bounds partial count; no dataset or benchmark dimension selects this graph.
# The generic executor makes host and all GPU columns share the new bits.
# Default OFF; multi-step recurrent quality and identity are unmeasured.
comptime WGRAD_MIN_BLOCK = 512
#: partial floats one launch pair may hold (rows of cells are chunked to
#: fit; chunking moves no bit, every cell's blocks are the same)
comptime WGRAD_IDN_SCRATCH = 1 << 22


comptime TASK_MSE = 0
comptime TASK_CE = 1
# lane w1065: one logistic output a label (scikit-learn's MLPClassifier of a label indicator): the targets are O words of
# 0 / 1 a row, a row's loss the binary log losses of its labels added up; predictions are the logistic probabilities
comptime TASK_LABELS = 2
# lane w1152: a PREDICTION's alone: each label's logistic probability less 1/2, above 0 exactly where the probability is
# above 1/2 (the difference of a float32 in [0, 1] and 1/2 is 0 or at least 2^-25), so that the device's one reader of
# scores (core/largest_code.mojo) says a multilabel model's 0 / 1 words of them where they lie
comptime TASK_LABELS_LESS_HALF = 3


# `Net`: moved unchanged to the leaf sequence/rnn_net.mojo (sub-lane split-stack-nn: the estimators' admission reads it
# without compiling these kernels)
from sequence.rnn_net import Net


#: Lane rnn-parity (Andrew, 2026-11-25): the options of the estimators' recurrent fit and predict beyond the
#: last-step, unweighted, zero-state model. `RnnOptions()` is that model: rnn_fit and rnn_predict then run their
#: launches of before, one for one (`plain`). Host words only; resolved once by the caller (sequence/ops_impl.mojo).
struct RnnOptions(ImplicitlyCopyable, Movable):
    #: output="sequence": the head reads every step's state and the loss covers every valid step (time-major rows
    #: t B + b); else the head reads the final state (PyTorch's h_n: the forward direction at each row's last valid
    #: step, the reverse direction at time 0)
    var seq_out: Bool
    #: bias=False: the recurrent layers' biases stay 0 (their gradient is zeroed before every update); the head
    #: keeps its bias (nn.Linear)
    var no_bias: Bool
    #: dropout between stacked layers (nn.GRU's `dropout`), fit only; 0 is none
    var dropout: Float32
    #: clip_grad_norm: the total 2-norm of all gradients is scaled to at most this before every update
    #: (torch.nn.utils.clip_grad_norm_); 0 is none
    var clip: Float32
    #: sample weights: `sw` holds N (sw_steps False) or N T (True, output="sequence" only) host float32 words
    var has_sw: Bool
    var sw_steps: Bool
    var sw: FP
    #: class weights: `cw` holds O host float32 words, one per class code (classifiers only)
    var has_cw: Bool
    var cw: FP
    #: initial state: `h0` holds L dirs N H host float32 words (PyTorch's h_0 with the batch axis over all N
    #: sequences), `c0` the LSTM's c_0 likewise (absent: zeros)
    var has_h0: Bool
    var h0: FP
    var has_c0: Bool
    var c0: FP
    #: per-epoch validation (the generic EpochMonitor, autograd/epoch_monitor.mojo): `nv` sequences (0: none) in
    #: `vx` [nv, T, D], their targets `vy` (as Y), their lengths `vl` when `has_vl`; `patience` n_iter_no_change
    #: (0: every epoch), `tol`, `restore` (the best epoch's parameters and optimizer state at the end). `vcurve`
    #: receives epochs + 2 host words: each epoch's validation loss, then the epochs run and the best epoch.
    var nv: Int
    var vx: FP
    var vy: FP
    #: (lane w1121a) the validation rows ALREADY LIE ON THE DEVICE: `vx` / `vy` are addresses in the image's member
    #: store (sequence/seq_x_slot.mojo resolved a slot word), so this fit reads them where they are instead of
    #: allocating and uploading them. The member gathers the hold-out's rows into those slots on the device
    #: (sequence/sequence_member.mojo `_fit_c_views`), so no held-out row visits the host.
    var vx_device: Bool
    var vy_device: Bool
    var has_vl: Bool
    var vl: FP
    var patience: Int
    var tol: Float32
    var restore: Bool
    var vcurve: FP
    #: resume (warm start of the optimizer, partial_fit): `state` holds 3 n_params + 6 host words in and out (the
    #: optimizer's three state buffers, beta1^t, beta2^t, NAdam's mu product, and the steps taken before, `t0`, in
    #: three words: sequence/rnn_state_words.mojo)
    var has_state: Bool
    var state: FP
    #: the fit's epochs (the vcurve's length less its two result words)
    var epochs: Int
    #: TASK_LABELS (lane w1065): the loss is the weighted one, every weight 1 when none is given (the tape's own loss
    #: block has the row sum of binary log losses; the plain path's two losses are kernels of their own)
    var labels: Bool

    def vcurve_words(self) -> Int:
        return self.epochs if self.nv > 0 else 0

    def __init__(out self):
        self.seq_out = False
        self.no_bias = False
        self.dropout = Float32(0.0)
        self.clip = Float32(0.0)
        self.has_sw = False
        self.sw_steps = False
        self.sw = dummy_ptr()
        self.has_cw = False
        self.cw = dummy_ptr()
        self.has_h0 = False
        self.h0 = dummy_ptr()
        self.has_c0 = False
        self.c0 = dummy_ptr()
        self.nv = 0
        self.vx = dummy_ptr()
        self.vy = dummy_ptr()
        self.vx_device = False
        self.vy_device = False
        self.has_vl = False
        self.vl = dummy_ptr()
        self.patience = 0
        self.tol = Float32(0.0)
        self.restore = False
        self.vcurve = dummy_ptr()
        self.has_state = False
        self.state = dummy_ptr()
        self.epochs = 0
        self.labels = False

    def plain(self, net: Net) -> Bool:
        """No option on: the launches of the last-step model of before."""
        return (net.dirs == 1 and not self.seq_out and not self.no_bias and self.dropout == Float32(0.0)
                and self.clip == Float32(0.0) and not self.has_sw and not self.has_cw and not self.has_h0
                and self.nv == 0 and not self.has_state and not self.labels)

    def weighted(self, has_lens: Bool) -> Bool:
        """The loss is a weighted mean (sum w l / sum w): sample or class weights, or every step's loss masked by
        the lengths."""
        return self.has_sw or self.has_cw or (self.seq_out and has_lens) or self.labels


# ------------------------------------------------------------------ launch helpers
def gemm[E: Exec](
    mut ex: E, A: FP, B: FP, C: FP, M: Int, N: Int, K: Int,
    sam: Int, sak: Int, sbk: Int, sbn: Int, accumulate: Bool, ldc: Int,
) raises:
    var a = Args()
    a.p0 = A
    a.p1 = B
    a.p2 = C
    a.i0 = M
    a.i1 = N
    a.i2 = K
    a.i3 = sam
    a.i4 = sak
    a.i5 = sbk
    a.i6 = sbn
    a.i7 = 1 if accumulate else 0
    a.i8 = ldc
    # FAST (apple2): a product of few cells over a long K (VAR's Z^T Z) ran
    # on M N threads, each one K-long chain; split K so about 8192 threads
    # fold blocks of >= 4096, then one ordered sum per cell. IDENTICAL keeps
    # the one chain (its bits); so does every product outside that shape.
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        var MN = M * N
        if MN <= 1024 and K >= 32768:
            var S = min(8192 // MN, K // 4096)
            if S > 1:
                var KS = (K + S - 1) // S
                S = (K + KS - 1) // KS
                a.p3 = ex.alloc(S * MN)
                a.i9 = S
                a.i10 = KS
                a.i11 = 0
                ex.launch[OP_GEMM_SPLITK](a, S * MN)
                a.i11 = 1
                ex.launch[OP_GEMM_SPLITK](a, MN)
                return
    ex.launch[OP_GEMM](a, M * N)


# TOMBSTONE: MOJOLEARN_SEQ_FAST_LSTM_WGRAD (DROPPED-quality with the SCAN bundle, 2026-10-04: lstm-clf accuracy 0.9608 ->
# 0.5002, lstm-reg r2 0.9804 -> -0.1043; never A/B-ed alone) deleted 2026-10-09 on lane/owed-deletions-D2: the FAST split-K
# weight-gradient folds (wgrad_gemm, WGRAD_SCRATCH); code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_LSTM_WGRAD.patch


def bias_rows[E: Exec](mut ex: E, X: FP, b: FP, Y: FP, R: Int, C: Int) raises:
    var a = Args()
    a.p0 = X
    a.p1 = b
    a.p2 = Y
    a.i0 = R
    a.i1 = C
    a.i2 = C
    a.i3 = C
    ex.launch[OP_BIAS](a, R * C)


def fill[E: Exec](mut ex: E, p: FP, n: Int, v: Float32) raises:
    var a = Args()
    a.p0 = p
    a.f0 = v
    ex.launch[OP_FILL](a, n)


def gather_seq[E: Exec](
    mut ex: E, X: FP, idx: FP, dst: FP, T: Int, B: Int, D: Int, off: Int, lengths: Optional[FP] = None,
) raises:
    """With `lengths` (every row's length, the rows' own order) the steps at
    or past a row's length are stored as +0.0 (op_gather_seq)."""
    var a = Args()
    a.p0 = X
    a.p1 = idx
    a.p2 = dst
    a.i0 = T
    a.i1 = B
    a.i2 = D
    a.i3 = off
    if lengths:
        a.p3 = lengths.value()
        a.i4 = 1
    ex.launch[OP_GATHER_SEQ](a, T * B * D)


def gather_rows[E: Exec](mut ex: E, Y: FP, idx: FP, dst: FP, B: Int, O: Int, off: Int) raises:
    var a = Args()
    a.p0 = Y
    a.p1 = idx
    a.p2 = dst
    a.i0 = B
    a.i1 = O
    a.i2 = off
    ex.launch[OP_GATHER_ROWS](a, B * O)


# TOMBSTONE: MOJOLEARN_AUTOGRAD_LOSS (rnn_fit: promoted, the blocked fold replaces the serial OP_SUM) deleted 2026-11-08 by dbab55bea7; code recoverable at c3b7dc42e6^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_LOSS.patch
# sum_into (dst[at] = scale * the n values of X added ascending by ONE thread, OP_SUM) was rnn_fit's reported
# loss; loss_value_into's blocked fold replaces it.


# ------------------------------------------------------------------ work buffers
struct Work(Movable):
    var gx: List[FP]
    var gh: List[FP]
    var act: List[FP]
    var hall: List[FP]
    var call: List[FP]
    var dgh: FP
    var dh: FP
    var dhn: FP
    var dc: FP
    var xb: FP
    var yb: FP
    var yhat: FP
    var dy: FP
    var one: FP
    var wsplit: FP
    #: sequence lengths (lane seq-blocks-2): `lens` holds the current batch's
    #: row lengths (float32, B words) when `has_lens`; the layers then run the
    #: per-step chain with the length mask (sequence/ops.mojo op_cell_fwd /
    #: op_cell_bwd). Without lengths `lens` is a placeholder nothing reads.
    var lens: FP
    var has_lens: Bool
    #: lane rnn-parity (RnnOptions): `wrow` the batch's loss weights (R words, R = B or T B with output="sequence")
    #: and `tiny` the weighted mean's denominator guard (2^-126), when the loss is weighted; `h0b` / `c0b` the
    #: batch's initial states (one B H block per layer-direction slot), when given. Placeholders (`one`) else.
    var wrow: FP
    var tiny: FP
    var h0b: FP
    var c0b: FP
    var has_h0: Bool
    var has_c0: Bool

    def __init__(out self, gx: FP, gh: FP, act: FP, hall: FP, call: FP, dgh: FP, dh: FP, dhn: FP, dc: FP,
                 one: FP, wsplit: FP):
        """ONE layer's buffers on storage the caller owns (lane
        fx-ops-session-blocks, 2026-11-19: the session's recurrent scan op,
        autograd/rules_recurrent.mojo `rnn_scan_op`, hands tape storage of
        the sizes the constructor below allocates for T, B and one layer).
        `one` holds 1.0. The batch, target and head buffers are placeholders
        nothing on that path reads."""
        self.gx = List[FP]()
        self.gh = List[FP]()
        self.act = List[FP]()
        self.hall = List[FP]()
        self.call = List[FP]()
        self.gx.append(gx)
        self.gh.append(gh)
        self.act.append(act)
        self.hall.append(hall)
        self.call.append(call)
        self.dgh = dgh
        self.dh = dh
        self.dhn = dhn
        self.dc = dc
        self.xb = one
        self.yb = one
        self.yhat = one
        self.dy = one
        self.one = one
        self.wsplit = wsplit
        self.lens = one
        self.has_lens = False
        self.wrow = one
        self.tiny = one
        self.h0b = one
        self.c0b = one
        self.has_h0 = False
        self.has_c0 = False

    def __init__[E: Exec](
        out self, mut ex: E, net: Net, T: Int, B: Int, train: Bool, has_lens: Bool = False,
    ) raises:
        self = Self(ex, net, T, B, train, has_lens, RnnOptions())

    def __init__[E: Exec](
        out self, mut ex: E, net: Net, T: Int, B: Int, train: Bool, has_lens: Bool, opts: RnnOptions,
    ) raises:
        """The trainer's and the predictor's buffers for batches of up to B rows. With RnnOptions() (the plain
        model) the allocations of before, one for one; lane rnn-parity: one buffer slot per layer and direction,
        the head's rows R = T B with output="sequence", and the weight / initial-state buffers when used."""
        var GH = net.G() * net.H
        var H = net.H
        var S = T if opts.seq_out else 1
        self.gx = List[FP]()
        self.gh = List[FP]()
        self.act = List[FP]()
        self.hall = List[FP]()
        self.call = List[FP]()
        for _ in range(net.slots()):
            self.gx.append(ex.alloc(T * B * GH))
            self.gh.append(ex.alloc(T * B * GH))
            self.act.append(ex.alloc(T * B * GH))
            self.hall.append(ex.alloc((T + 1) * B * H))
            self.call.append(ex.alloc((T + 1) * B * H))
        var tb = T * B if train else 1
        # TOMBSTONE: MOJOLEARN_AUTOGRAD_RNN_OFF (hand glue, superseded by the tape) deleted 2026-10-19 by e88ae4e38; code recoverable at e88ae4e38^.
        # Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_RNN_OFF.patch
        # w.dgx, w.dhout0 and w.dhout1 were the hand backward's dGX and dH_out buffers; the tape owns those gradients.
        self.dgh = ex.alloc(tb * GH)
        self.dh = ex.alloc(B * H if train else 1)
        self.dhn = ex.alloc(B * H if train else 1)
        self.dc = ex.alloc(B * H if train else 1)
        self.xb = ex.alloc(T * B * net.D)
        self.yb = ex.alloc(S * B * net.O)
        self.yhat = ex.alloc(S * B * net.O)
        self.dy = ex.alloc(S * B * net.O)
        # TOMBSTONE: w.sq (the squared-error / row-loss words OP_MSE and OP_CE stored and nothing read; the reported loss is
        # loss_value_into's) deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
        # Restore: git apply experiments/removed/SEQ_LOSS_SEED_UNREAD_STORES.patch
        comptime if SEQ_WGRAD_BLOCKED:
            # the bias sums as ones^T dG (one fma by 1.0 per term, exact)
            self.one = ex.alloc(1)
            fill(ex, self.one, 1, Float32(1.0))
            self.wsplit = ex.alloc(WGRAD_IDN_SCRATCH if train else 1)
        else:
            # unread placeholders (the unblocked weight gradient takes no ones or split scratch)
            self.one = ex.alloc(1)
            self.wsplit = self.one
        self.has_lens = has_lens
        self.lens = ex.alloc(B) if has_lens else self.one
        self.wrow = self.one
        self.tiny = self.one
        if train and (opts.weighted(has_lens) or opts.nv > 0):
            self.wrow = ex.alloc(S * B)
            self.tiny = ex.alloc(1)
            # the smallest normal float32: sum w + 2^-126 is sum w for any sum above 2^-100, and 0 / 2^-126 is 0
            fill(ex, self.tiny, 1, Float32(1.1754943508222875e-38))
        self.has_h0 = opts.has_h0
        self.has_c0 = opts.has_c0
        self.h0b = ex.alloc(net.slots() * B * H) if opts.has_h0 else self.one
        self.c0b = ex.alloc(net.slots() * B * H) if opts.has_c0 else self.one


# TOMBSTONE: MOJOLEARN_AUTOGRAD_PREDICT (folded in: the tape forward is the one predict path) deleted 2026-11-08 by 9a9a8e3148; code recoverable at c3b7dc42e6^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_PREDICT.patch
# The hand forward (every layer over the time-major input: input projection, scan or per-step OP_CELL_FWD_H
# chain) and head (h_T @ W_o^T + b_o) are gone with their one caller, the hand rnn_predict: prediction records
# the trainer's forward (autograd/rules_recurrent.mojo rnn_forward_autograd) in inference mode, the same launches.


# TOMBSTONE: MOJOLEARN_AUTOGRAD_RNN_OFF (hand glue, superseded by the tape) deleted 2026-10-19 by e88ae4e38; code recoverable at e88ae4e38^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_RNN_OFF.patch
# The hand-chained backward (`backward`: head dW/db, the zeroed h_T delta, per layer the cell or scan
# backward, dW/db of both projections and the input-projection delta) is gone: rnn_fit's backward is the tape's
# (autograd/rules_recurrent.mojo AutogradRnnStep, RecurrentRules), which runs the same launches with the same
# arguments. The cell, scan and weight-gradient kernels it called stay. This function also carried the
# MOJOLEARN_SEQ_FAST_LSTM_WGRAD tombstone (deleted 2026-10-09, lane/owed-deletions-D2, recoverable at b639a2bd2).


# ------------------------------------------------------------------ optimizer
@fieldwise_init
struct OptConfig(ImplicitlyCopyable, Movable):
    """kind (sequence/ops.mojo OPT_*), flags, beta1 / momentum / lr_decay,
    beta2 / alpha, eps, weight_decay, f7 (dampening / RMSprop momentum)."""

    var kind: Int
    var flags: Int
    var f1: Float32
    var f2: Float32
    var eps: Float32
    var wd: Float32
    var f7: Float32


struct OptState(Movable):
    """The host scalars' state: beta1^t and beta2^t of the last step taken
    (written by opt_scalars from t alone, torch_beta_power; kept because the
    checkpoints and the GradScaler's cell store them) and NAdam's mu product,
    the one word that runs from step to step."""

    var pw1: Float32
    var pw2: Float32
    var mu_prod: Float32

    def __init__(out self):
        self.pw1 = Float32(1.0)
        self.pw2 = Float32(1.0)
        self.mu_prod = Float32(1.0)


def opt_scalars(cfg: OptConfig, mut st: OptState, t: Int, lr: Float32) -> Tuple[Float32, Float32, Float32]:
    """(f5, f6, f7) of step t (one-based). beta1^t and beta2^t are left in the
    state (the words a checkpoint and the GradScaler's cell carry) but never
    read from it: lane w995 (2026-12-28), THE ONE BIAS-CORRECTION RULE,
    sequence/opt_torch_body.mojo torch_beta_power (powers by squaring, a
    function of t alone), where this was a running product (one product a
    step). Adam and AdamW's two scalars are torch_adam_scalars', the standalone
    optimizers' step_scalars word for word, so the compiled fit, a bound
    optimizer's step and the optimizers over arrays hold the same scalars as
    the contract's at every step. BITS CHANGE from step 4 (Adam, AdamW,
    Adamax, NAdam), on every column together. Per step, on the host: about 2
    log2(t) products where there were two; nothing per element. NAdam's mu
    product is torch's own running state and stays one."""
    # the power of t is the optimizer's identity contract (training/IDENTICAL_OPTIMIZER_CONTRACT.md 5.1: a step's correction depends on t alone, so a fit, a hand-stepped optimizer and a resumed checkpoint give the same words); its cost is host scalar products only (about 2 log2 t a step), no launch, read or allocation
    var f5 = Float32(0.0)
    var f6 = Float32(0.0)
    var f7 = cfg.f7
    if cfg.kind == OPT_ADAM or cfg.kind == OPT_ADAMW:
        var adam = torch_adam_scalars(lr, cfg.f1, cfg.f2, t)
        st.pw1 = adam[0]
        st.pw2 = adam[1]
        f5 = adam[4]
        f6 = adam[5]
    elif cfg.kind == OPT_ADAMAX:
        st.pw1 = torch_beta_power(cfg.f1, t)
        st.pw2 = torch_beta_power(cfg.f2, t)
        f5 = ftz(identical_div(lr, Float32(1.0) - st.pw1))
    elif cfg.kind == OPT_NADAM:
        # torch _single_tensor_nadam's float64 scalars: the one body of the host and of the GradScaler's device thread
        # (sequence/opt_torch_scalars64.mojo; every product pinned, as the contraction census of 2026-12-14 asked)
        var nadam = torch_nadam_scalars(lr, cfg.f1, cfg.f2, cfg.f7, t, st.mu_prod)
        f5 = nadam[0]
        f6 = nadam[1]
        f7 = nadam[2]
        st.mu_prod = nadam[3]
        st.pw1 = nadam[4]
        st.pw2 = nadam[5]
    elif cfg.kind == OPT_ADAGRAD:
        f5 = ftz(identical_div(lr, Float32(1.0) + ftz(identical_mul(Float32(t - 1), cfg.f1))))
    elif cfg.kind == OPT_ADAM_AMSGRAD or cfg.kind == OPT_ADAMW_AMSGRAD:
        # lane w1065: Adam's scalars (torch's amsgrad changes the denominator's state alone)
        var ams = torch_adam_scalars(lr, cfg.f1, cfg.f2, t)
        st.pw1 = ams[0]
        st.pw2 = ams[1]
        f5 = ams[4]
        f6 = ams[5]
    return (f5, f6, f7)


def opt_scalars_reach(cfg: OptConfig, mut st: OptState, first: Int, t: Int):
    """The state as steps first .. t - 1 leave it, for a caller about to take step t whose carried words stop before
    step `first` (a resume, a rewound count; first = t for a run of steps: nothing). Only NAdam's mu product runs from
    step to step and is walked; every other word is a function of the step count, which opt_scalars takes itself, so
    the walk every optimizer made is gone. The rate enters no carried word."""
    if cfg.kind != OPT_NADAM:
        return
    for k in range(first, t):  # driver-loop: over the steps the carried word missed (host scalars, a resume only)
        _ = opt_scalars(cfg, st, k, Float32(0.0))


def opt_step[E: Exec, NEG: Bool = False](
    mut ex: E, cfg: OptConfig, mut st: OptState, t: Int, lr: Float32,
    P: FP, Gr: FP, s1: FP, s2: FP, s3: FP, n: Int,
) raises:
    """One op_opt launch over n values. NEG (lane w661, task O item 1): torch's `maximize=True`, the compile-time
    variant OP_OPT_NEG (the gradient negated in the register); the default launches OP_OPT as before."""
    var a = Args()
    a.p0 = P
    a.p1 = Gr
    a.p2 = s1
    a.p3 = s2
    a.p4 = s3
    a.i0 = cfg.kind
    a.i1 = t
    a.i2 = cfg.flags
    a.f0 = lr
    a.f1 = cfg.f1
    a.f2 = cfg.f2
    a.f3 = cfg.eps
    a.f4 = cfg.wd
    var sc = opt_scalars(cfg, st, t, lr)
    a.f5 = sc[0]
    a.f6 = sc[1]
    a.f7 = sc[2]
    comptime if NEG:
        ex.launch[OP_OPT_NEG](a, n)
    else:
        ex.launch[OP_OPT](a, n)


def opt_step_clipped[E: Exec](
    mut ex: E, cfg: OptConfig, mut st: OptState, t: Int, lr: Float32,
    P: FP, Gr: FP, s1: FP, s2: FP, s3: FP, n: Int, cell: FP,
) raises:
    """Lane rnn-parity: opt_step with the gradient scaled by the clip coefficient in cell[1] first, as ONE
    launch of the generic training loop's clipped update (autograd/optim.mojo op_agh_opt_scaled: the scale,
    then op_opt on the stored word). op_opt's arguments are opt_step's, word for word."""
    var a = Args()
    a.p0 = P
    a.p1 = Gr
    a.p2 = s1
    a.p3 = s2
    a.p4 = s3
    a.i0 = cfg.kind
    a.i1 = t
    a.i2 = cfg.flags
    a.f0 = lr
    a.f1 = cfg.f1
    a.f2 = cfg.f2
    a.f3 = cfg.eps
    a.f4 = cfg.wd
    var sc = opt_scalars(cfg, st, t, lr)
    a.f5 = sc[0]
    a.f6 = sc[1]
    a.f7 = sc[2]
    a.p6 = cell
    a.i3 = 1
    ex.launch[OP_AGH_OPT_SCALED](a, n)


# TOMBSTONE: MOJOLEARN_AUTOGRAD_DATA (promoted: autograd/data.mojo epoch_order is the one epoch order; the hand launches deleted) deleted 2026-11-08 by 75825f479c; code recoverable at c3b7dc42e6^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_DATA.patch
# The opt-in arm built rnn_fit's epoch order through autograd/data.mojo (epoch_order), the same OP_MLP_PERM /
# OP_SEQ_IOTA launches with the same key (same bits by construction). It is now the only path (the data layer
# distributed_program and partition_runtime already use); rnn_fit's inline launches are gone. A/B owed.
from autograd.data import epoch_order as ag_epoch_order


# ------------------------------------------------------------------ training step seam
trait RnnStep(Defaultable & Movable & Deinitable):
    """One optimizer step's differentiation: forward_head leaves the head's
    output in w.yhat; backward reads dy [B, O] from w.dy and writes every
    parameter gradient into Gr (the `Net` layout). rnn_fit keeps the loss,
    shuffle, batching and optimizer. AutogradRnnStep
    (autograd/rules_recurrent.mojo) is the one step; the trait stays because
    that module imports this one.
    forward_head also receives Gr so a step can name it as the gradient
    destination when it records the forward (the tape step does)."""

    def forward_head[E: Exec](
        mut self, mut ex: E, net: Net, P: FP, Gr: FP, x: FP, T: Int, B: Int, w: Work,
    ) raises:
        ...

    def backward[E: Exec](mut self, mut ex: E, net: Net, P: FP, Gr: FP, x: FP, T: Int, B: Int, w: Work) raises:
        ...

    def forward_options[E: Exec](
        mut self, mut ex: E, net: Net, opts: RnnOptions, P: FP, Gr: FP, x: FP, T: Int, B: Int, w: Work,
        seed: UInt64, step: Int,
    ) raises:
        """Lane rnn-parity: forward_head with RnnOptions (directions, dropout between layers with the mask of
        (seed, step), the per-step head, the initial states of w.h0b / w.c0b). The head's output is w.yhat:
        [B, O], or [T B, O] time-major with output="sequence"; its gradient storage is w.dy."""
        ...

    def weighted_backward[E: Exec](mut self, mut ex: E, net: Net, task: Int, R: Int, w: Work, loss_dst: FP) raises:
        """Lane rnn-parity: the weighted mean loss sum_r w_r l_r / (sum_r w_r + 2^-126) of the R head rows of
        the last forward_options (l_r the row's mean squared error over the O outputs, or its softmax
        cross-entropy against the code in w.yb; w_r = w.wrow[r]) recorded on the step's tape, its value stored
        at loss_dst[0], and every parameter gradient into Gr through it."""
        ...

    def validation_loss[E: Exec](
        mut self, mut ex: E, net: Net, task: Int, opts: RnnOptions, P: FP, T: Int, w: Work, setup: RnnFitSetup,
        dst: FP,
    ) raises:
        """Lane rnn-parity: the loss of the parameters P on the opts.nv validation sequences into dst[0] (an
        executor word): the forward in inference mode in chunks of the Work's rows, each row (each valid step
        with output="sequence") weighted 1, the plain mean over all of them (sum l / count, the chunks' sums
        folded in order). Sample and class weights do not enter it."""
        ...


# TOMBSTONE: MOJOLEARN_AUTOGRAD_RNN_OFF (hand glue, superseded by the tape) deleted 2026-10-19 by e88ae4e38; code recoverable at e88ae4e38^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_RNN_OFF.patch
# HandStep (the hand-assembled step over forward, head and backward) is gone: AutogradRnnStep is the only step.


# lane untangle-nn (2026-12-09): the fit loops (rnn_fit, rnn_fit_stream, _stream_weights, RnnBest, _copy_words
# and _rnn_options_step) moved UNCHANGED to sequence/rnn_fit.mojo; this module keeps
# the cell launches, Work, the optimizer step, RnnStep and RnnFitSetup the autograd stack calls per step.


struct RnnFitSetup(Movable):
    """Lane rnn-parity: the executor buffers of rnn_fit's options, made once before the loop. `wt` the fit's
    N S loss weights (OP_RNO_ROW_WEIGHTS: sample weight times class weight), when weighted; `h0` / `c0` the
    uploaded initial states (L dirs N H words); `clip`, `clip_tab`, `nodes` and `cell` the gradient clip's plan over
    the net's parameter tensors, its table, scratch and [total norm, coefficient] words (autograd/optim.mojo, "clip_grad_norm_,
    ONE ORDER"). Placeholders (w.one) for what is unused, so a plain fit allocates nothing here."""

    var weighted: Bool
    var wt: FP
    var h0: FP
    var c0: FP
    var clip: ClipPlan
    var clip_words: List[Float32]  # the table's host words: held while the upload queued below may read them
    var clip_tab: FP
    var nodes: FP
    var cell: FP
    #: validation (opts.nv > 0): the sequences, targets and lengths on the executor, their identity order, a
    #: weight of 1.0 per row (or step), and two words per chunk (the chunk's loss sum and its row count)
    var vx: FP
    var vy: FP
    var vl: FP
    var vidx: FP
    var vones: FP
    var vparts: FP
    var vchunk: Int
    #: a streamed fit (`stream_rows` > 0, the source's record count; lane fable-finalize, stream-fits-2): the class
    #: weights (`cw_dev`, O words) and the per-record sample weights (`sw_dev`, stream_rows or stream_rows T words,
    #: record order) stay on the executor; each batch's loss weights are made from its own labels and record ids
    #: (`stream_weights`) into `wt`, through `swb` (the batch's sample weights, gathered by record id). An array
    #: fit weighs all N rows once here and frees them.
    var cw_dev: FP
    var sw_dev: FP
    var swb: FP
    #: the rows of the initial states h0 / c0 (N for an array fit, the source's records for a streamed one)
    var state_rows: Int

    def __init__[E: Exec](
        out self, mut ex: E, net: Net, task: Int, opts: RnnOptions, N: Int, St: Int, np_: Int, P: FP, dY: FP,
        has_lens: Bool, w: Work, T: Int, ycols: Int, bmax: Int, stream_rows: Int = 0,
    ) raises:
        self.cw_dev = w.one
        self.sw_dev = w.one
        self.swb = w.one
        self.state_rows = stream_rows if stream_rows > 0 else N
        self.weighted = opts.weighted(has_lens)
        self.wt = w.one
        self.h0 = w.one
        self.c0 = w.one
        self.clip = ClipPlan(0, 0, 1, 0)
        self.clip_words = List[Float32]()
        self.clip_tab = w.one
        self.nodes = w.one
        self.cell = w.one
        self.vx = w.one
        self.vy = w.one
        self.vl = w.one
        self.vidx = w.one
        self.vones = w.one
        self.vparts = w.one
        self.vchunk = bmax
        if opts.nv > 0:
            var nv = opts.nv
            # (lane w1121a) the hold-out's rows where they lie: a slot of the image's member store this fit does not
            # own and does not free, as `rnn_fit` reads a device-store X in place. One compare a fit, outside every loop
            if opts.vx_device:
                self.vx = opts.vx
            else:
                self.vx = ex.alloc(nv * T * net.D)
                ex.upload(self.vx, opts.vx, nv * T * net.D)
            if opts.vy_device:
                self.vy = opts.vy
            else:
                self.vy = ex.alloc(nv * St * ycols)
                ex.upload(self.vy, opts.vy, nv * St * ycols)
            if opts.has_vl:
                self.vl = ex.alloc(nv)
                ex.upload(self.vl, opts.vl, nv)
            self.vidx = ex.alloc(nv)
            var ia = Args()
            ia.p0 = self.vidx
            ex.launch[OP_SEQ_IOTA](ia, nv)
            self.vones = ex.alloc(nv * St)
            fill(ex, self.vones, nv * St, Float32(1.0))
            self.vparts = ex.alloc(2 * ((nv + bmax - 1) // bmax))
        if self.weighted:
            self.wt = ex.alloc(N * St)
            if opts.has_cw and task != TASK_CE:
                raise Error("rnn_fit: class weights need the cross-entropy task")
            if stream_rows > 0 and (opts.has_sw or opts.has_cw):
                # a streamed fit: no batch is on the executor yet; the weights stay for `stream_weights`
                if opts.has_sw:
                    var n_sw = stream_rows * St if opts.sw_steps else stream_rows
                    self.sw_dev = ex.alloc(n_sw)
                    ex.upload(self.sw_dev, opts.sw, n_sw)
                    self.swb = ex.alloc(N * St if opts.sw_steps else N)
                if opts.has_cw:
                    self.cw_dev = ex.alloc(net.O)
                    ex.upload(self.cw_dev, opts.cw, net.O)
            else:
                var a = Args()
                a.p0 = w.one
                a.p1 = dY
                a.p2 = w.one
                a.p3 = self.wt
                a.i0 = St
                if opts.has_sw:
                    var n_sw = N * St if opts.sw_steps else N
                    a.p0 = ex.alloc(n_sw)
                    ex.upload(a.p0, opts.sw, n_sw)
                    a.i1 = 1
                    a.i2 = 1 if opts.sw_steps else 0
                if opts.has_cw:
                    a.p2 = ex.alloc(net.O)
                    ex.upload(a.p2, opts.cw, net.O)
                    a.i3 = 1
                ex.launch[OP_RNO_ROW_WEIGHTS](a, N * St)
                # the uploaded weights are read by the launch above only; freed after it
                ex.sync()
                if opts.has_sw:
                    ex.free(a.p0)
                if opts.has_cw:
                    ex.free(a.p2)
        var nh = net.slots() * self.state_rows * net.H
        if opts.has_h0:
            self.h0 = ex.alloc(nh)
            ex.upload(self.h0, opts.h0, nh)
            if opts.has_c0:
                self.c0 = ex.alloc(nh)
                ex.upload(self.c0, opts.c0, nh)
        if opts.no_bias:
            # bias=False: the recurrent layers' biases start (and stay) at 0; b_ih and b_hh are adjacent
            var GH = net.G() * net.H
            for l in range(net.L):  # driver-loop: over recurrent layers
                for d in range(net.dirs):  # driver-loop: over directions
                    fill(ex, P.unsafe_offset(net.b_ih(l, d)), 2 * GH, Float32(0.0))
        if opts.clip > Float32(0.0):
            # clip_grad_norm_ over the net's parameter tensors, as every clip of the library (once a fit; the callers'
            # sync before the loop lands the upload)
            self.clip = clip_tensor_table(net.tensor_offsets(), self.clip_words)
            self.clip_tab = ex.alloc(len(self.clip_words))
            ex.upload(self.clip_tab, self.clip_words.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                      len(self.clip_words))
            self.nodes = ex.alloc(self.clip.leaves)
            self.cell = ex.alloc(CLIP_CELL_WORDS)




# TOMBSTONE: MOJOLEARN_AUTOGRAD_PREDICT (folded in: the tape forward is the one predict path) deleted 2026-11-08 by 9a9a8e3148; code recoverable at c3b7dc42e6^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_PREDICT.patch
# rnn_predict moved to autograd/rules_recurrent.mojo (it runs the tape forward, and that module imports this one).
