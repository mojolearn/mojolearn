# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The multi-layer perceptron's epoch loop and prediction over `Exec`
(`sequence/mlp.mojo` holds the element bodies and the reference citations)."""
from std.memory import unsafe_memcpy
from sequence.exec_trait import Exec
from sequence.mlp_progress import MLPProgress
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from sequence.fit_loop_words import fit_loop_publish
from sequence.mlp import (
    ACT_EXP,
    ACT_LOGISTIC,
    ACT_SOFTMAX,
    LOSS_POISSON,
    EPI_ACT_BWD,
    EPI_BIAS_ACT,
    EPI_L2GRAD,
    MLP_EPOCH_DEV,
    MLP_L2_BLOCK,
    MLP_LOSSBLOCK,
    MLP_LB_ROWS,
    mlp_lb_block,
    mlp_lb_blocks,
    LOSS_SQUARED,
    MLP_VAL_HITS,
    MLP_VAL_RES,
    MLP_VAL_SUM,
    MLP_VAL_DEV,
    MLP_VAL_SUBSET,
    SplitMix,
    fisher_yates,
    mlp_epoch_key,
    mlp_perm_args,
)
from sequence.ops import (
    FP,
    OP_ONE_HOT,
    OP_PROBA2,
    OP_ACT,
    OP_ACT_BWD,
    OP_COLSUM_DIV,
    OP_COPY,
    OP_GATHER_ROWS,
    OP_GEMM_EPI,
    OP_AF_BLK_SUMSQ,
    OP_MLP_BLOSS,
    OP_MLP_L2FOLD,
    OP_MLP_L2PART,
    OP_MLP_PERM,
    OP_MLP_ROWLOSS,
    OP_MLP_LB_PART,
    OP_MLP_LB_FOLD,
    OP_MLP_LB_EPOCH_PART,
    OP_MLP_LB_EPOCH_FOLD,
    OP_MLP_LB_PART_POISSON,
    OP_MLP_LB_WEIGH,
    OP_MLP_L2_OVER,
    OP_MLP_NONFINITE,
    OP_MLP_VAL_PART,
    OP_MLP_VAL_FOLD,
    OP_MLP_VALW_PART,
    OP_OPT,
    OP_SOFTMAX,
    OP_SUMSQ,
    OPT_SK_ADAM,
    OPT_SK_SGD,
    Args,
    dummy_ptr,
)
from sequence.recurrent import bias_rows, gather_rows, gemm
from autograd.kernels.recurrent import colsum
from checks.numerics import ftz, identical_div, identical_mul, identical_pow64, identical_sqrt
from sequence.opt_torch_body import torch_beta_power
from std.sys.compile import is_defined
from autograd.tape import Tape, Tensor
from autograd.ops import RELU as AG_RELU
from autograd.ops import SIGMOID as AG_SIGMOID
from autograd.ops import SOFTMAX as AG_SOFTMAX
from autograd.ops import TANH as AG_TANH
from autograd.ops import EXP as AG_EXP
from autograd.ops import OP_AG_UNARY_FWD
from autograd.data import AUTOGRAD_GATHER_EPOCH, epoch_order, flush_rows, gather_epoch, gather_epoch_fits
from autograd.fold import fold_partials_bound
from sequence.ops import dummy_ptr
from core.nan_canon import NAN_CANON_ON, nan_canon_f32, nan_f64
from core.fold_x_word import LEAVE_CANON, LEAVE_ROUNDED
from std.math import inf
from x_linear.witness import Witness  # (a leaf the device executor already compiles: sequence/exec_device.mojo)

# The tape-assembled backward is the default (promoted 2026-10-18). A/B
# fad4bec3e, tools/sequence_speed.py case_mlp, HIGGS 1M x 28, (256,) b512
# 1 epoch adam, identical, one run per arm: NVIDIA L40S 0.334 -> 0.388 s
# (1.16x, slower), AMD MI325X 1.107 -> 0.602 s (0.54x); average of the two
# vendors 0.85x (the switch rule; vendor split flagged). Quality on 200k
# held-out rows: acc 0.68186 -> 0.68230, logloss 0.59475 -> 0.59462, AUC
# 0.74755 -> 0.74781. Same digest on NVIDIA and AMD for each arm
# (~/mojolearn-evidence/native-autograd-20261018/AB_MLP_RESULTS_2026-10-18.md).
# TOMBSTONE: MOJOLEARN_AUTOGRAD_MLP_OFF (DELETED-superseded) deleted 2026-10-19 by 6784245b2; code recoverable at 6784245b2^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_MLP_OFF.patch
# It was the hand-assembled backward (arm A above): per layer gemm_epi EPI_L2GRAD
# (dW), OP_COLSUM_DIV (db), gemm_epi EPI_ACT_BWD (dX); the tape trains every MLP
# with the same 48 check digests (autograd/checks/mlp_cases_digests.tsv).
# TOMBSTONE: MOJOLEARN_AUTOGRAD_PREDICT (folded in: the tape forward is the one predict path) deleted 2026-11-08 by c3b7dc42e6; code recoverable at c3b7dc42e6^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_PREDICT.patch
# Lane x3-mlp-rnn-predict-on-tape (plan plan EXECUTOR_CONSOLIDATION_AND_CLEANUP (git history) X3): mlp_predict runs
# mlp_forward_autograd on a tape in inference mode (what -D MOJOLEARN_AUTOGRAD_PREDICT selected); the hand
# mlp_forward (gemm_epi EPI_BIAS_ACT a layer on the one-thread OP_GEMM_EPI, + OP_SOFTMAX) and the hand
# mlp_predict over it are deleted. The fused tape node issues EPI_BIAS_ACT on the tiled GEMM, op_gemm's chain
# term for term, so the expected digest is the hand forward's; the one pre-release identity run is the proof.
# A/B owed: arm A f7d10d2b09 (hand), arm B c3b7dc42e6 (tape), mlp-predict and sequential-predict, NVIDIA and AMD.
# The fused tape node is the tape default (lane ag-pass3-impl, 2026-10-19,
# PASS3_IDEAS idea 1; lane ag-fusion2 wrote it as the opt-in
# MOJOLEARN_AUTOGRAD_MLP_FUSED). Each layer is one tape.linear_into node and
# the backward seeds p - y with backward_from_preactivation. Per layer that is
# the hand path's launches with the hand path's arguments, on the tiled GEMM
# (OP_AGK_GEMM_EPI) where the hand path runs the one-thread OP_GEMM_EPI:
# forward 1 (gemm_epi EPI_BIAS_ACT, + the softmax launch for a softmax
# output), backward dW gemm_epi EPI_L2GRAD with db from the same launch
# (AUTOGRAD_PASS3_DB: the tile's column-sum epilogue, or OP_COLSUM_DIV after
# a GEMM off the tile) and dX gemm_epi EPI_ACT_BWD; no seed copy, no
# L2GRAD/DIVS export.
# BIT VERSION against the composed tape default it replaces (digest
# aee3b17ef66dc060 on the HIGGS recipe: tools/sequence_speed.py case_mlp,
# HIGGS 1M x 28, (256,) b512 1 epoch adam, identical): act' is op_act_bwd's
# body instead of op_ag_unary_vjp's and db is OP_COLSUM_DIV's chain instead
# of the blocked fold. Expected digest: the deleted hand path's (2c2662ecb00cceed,
# -D MOJOLEARN_AUTOGRAD_MLP_OFF) on every column (host, Metal, NVIDIA, AMD),
# since every launch is a hand-path body with the hand path's fold order
# (the tiled GEMM is op_gemm's chain term for term).
# TOMBSTONE: MOJOLEARN_AUTOGRAD_MLP_UNFUSED (opt-in arm, the composed matmul + add + activation graph; no A/B recorded) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at a03ced9b31.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_MLP_UNFUSED.patch
# With it went MLP_COMPOSED_OPT_FUSE (the composed graph's export in the optimizer launch), so this file no longer reads
# autograd/optim.mojo AUTOGRAD_OPT_FUSE.
# TOMBSTONE: MOJOLEARN_AUTOGRAD_OPT_FUSE_OFF (old path) read deleted here 2026-11-15 by lane/expdel2-29-neural; code recoverable at a03ced9b31.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPT_FUSE_OFF.expdel2-29-neural.patch
# TOMBSTONE: MOJOLEARN_AUTOGRAD_MLP_SEED_SCALE (DROPPED-noise) deleted 2026-10-18 on
# feature/native-autograd-20261018; code recoverable at 91ebd1cb4 (never on main, no patch).
# It folded the 1/B into the backward seed (one divide of the B x O seed, then L2GRAD with
# alpha/B and n = 1, no bias divide), saving L - 1 launches a batch. A/B on HIGGS 1M
# (256,) b512: NV 0.388 -> 0.387 s, AMD 0.602 -> 0.599 s, same digest as the default
# (B = 512 is a power of two, so the scaling rounds identically); noise.
# Restore: git checkout 91ebd1cb4 -- sequence/mlp_fit.mojo (then merge by hand).
# TOMBSTONE: MOJOLEARN_AUTOGRAD_LOSS (opt-in arm, no A/B; the default reported-loss folds kept) deleted 2026-11-08 by dbab55bea7; code recoverable at c3b7dc42e6^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_LOSS.patch
# Lane x3-mlp-rnn-predict-on-tape (plan EXECUTOR_CONSOLIDATION_AND_CLEANUP 5.6): the opt-in arm computed each
# batch's reported data term through autograd/losses.mojo (loss_value_into, _mlp_loss_kind) and handed that one sum
# to the loss block / op_mlp_bloss; new bits in the reported loss and possibly n_iter, parameters untouched. No A/B
# ever ran, so today's bits-defining default (the row losses' blocked folds) is the one arm; the A/B is owed.

# TOMBSTONE: MOJOLEARN_AUTOGRAD_OPTIM (promoted: the executor optimizer is the trainers' one update; the hand arm deleted) deleted 2026-11-08 by 75825f479c; code recoverable at c3b7dc42e6^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPTIM.patch
# Lane x3-mlp-rnn-predict-on-tape (plan EXECUTOR_CONSOLIDATION_AND_CLEANUP 5.6; Andrew 2026-11-08: keep the
# simpler path): the parameters update through autograd/optim.mojo (OptimizerState + step_lr, step_lr_finish for
# the composed graph), the optimizer Sequential and ops.Session already use, instead of the hand-built OP_OPT
# launch (its Adam running products pw1 / pw2 and word assembly, a copy of optimizer_scalars) that is deleted.
# Bits: the same. step_lr issues the same one OP_OPT launch over Gr with the same words the body reads (sklearn
# Adam: f1 b1, f2 b2, f3 eps, f5 lr sqrt(1 - b2^t) / (1 - b1^t) from running products advanced by one identical_mul
# a step; sklearn SGD: f0 lr, f1 momentum, i2 Nesterov); the words it sets that the hand path left 0 are not read
# by those bodies. A/B owed (ms per fit, mlp-fit rows).
# Restored 2026-11-09 by lane r2-restore-unmeasured-defaults (AGENTS.md "A measured winner is never deleted on
# reasoning": the promotion had no measurement): the hand-built OP_OPT launch is the default again, as it was before
# X3 (the define's default at f7d10d2b09 was off).
# TOMBSTONE: MOJOLEARN_AUTOGRAD_OPTIM (opt-in arm restored 2026-11-09, no A/B recorded) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at ff6c789744.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPTIM.2026-11-15.patch
# TOMBSTONE: MOJOLEARN_AUTOGRAD_OPTIM (decided B arm, the executor optimizer step_lr; L40S ba08dac006 gru/lstm/mlp/rnn fit B 0.99-1.01x, same speed) deleted 2026-11-17 by lane/fb12-loser-arms; code recoverable at 2203db7094.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPTIM.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.

comptime SOLVER_ADAM = 0
comptime SOLVER_SGD = 1
#: full-batch L-BFGS (sequence/mlp_lbfgs.mojo), never this file's epoch loop
comptime SOLVER_LBFGS = 2
comptime LR_CONSTANT = 0
comptime LR_INVSCALING = 1
comptime LR_ADAPTIVE = 2


struct MLPNet(Copyable, Movable):
    var sizes: List[Int]   # D, h1, ..., O
    var act: Int
    var out_act: Int
    #: where each layer's coefs begin, then the count of all parameters: summed once here, not at every layer of every
    #: launch that asks (`w_off`)
    var offsets: List[Int]

    def __init__(out self, var sizes: List[Int], act: Int, out_act: Int):
        self.offsets = List[Int](capacity=len(sizes))
        var off = 0
        self.offsets.append(off)
        for k in range(len(sizes) - 1):  # driver-loop: over layers
            off += sizes[k] * sizes[k + 1] + sizes[k + 1]
            self.offsets.append(off)
        self.sizes = sizes^
        self.act = act
        self.out_act = out_act

    def n_layers(self) -> Int:
        return len(self.sizes) - 1

    @always_inline
    def w_off(self, i: Int) -> Int:
        """Offset of layer i's coefs (i = 0 .. n_layers - 1); its intercepts
        follow them."""
        return self.offsets[i]

    def b_off(self, i: Int) -> Int:
        return self.w_off(i) + self.sizes[i] * self.sizes[i + 1]

    def n_params(self) -> Int:
        return self.w_off(self.n_layers())


# TOMBSTONE: MOJOLEARN_AUTOGRAD_PREDICT (folded in: the tape forward is the one predict path) deleted 2026-11-08 by c3b7dc42e6; code recoverable at c3b7dc42e6^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_PREDICT.patch
# gemm_epi (one OP_GEMM_EPI launch) and _act_launch (OP_SOFTMAX / OP_ACT in place) had one caller, the hand
# mlp_forward; both went with it. The tape issues the same kernels through linear_into.


# TOMBSTONE: MOJOLEARN_AUTOGRAD_PREDICT (folded in: the tape forward is the one predict path) deleted 2026-11-08 by c3b7dc42e6; code recoverable at c3b7dc42e6^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_PREDICT.patch
# mlp_forward (the hand forward, its one caller the hand mlp_predict) is gone: mlp_forward_autograd below is the
# only MLP forward, for training and for prediction (inference mode).
#
# RESTORED 2026-11-17 (lane fb-neural; AGENTS.md "A measured winner is never deleted on reasoning"): the X3
# fold-in had no measurement ("Numbers: none. RUN OWED"), and the hand predict was 0.8.55's measured default.
# The full board on one L40S (wheel d95f805cce against 0.8.55, ~/mojolearn-evidence/measure-candidate/
# build-d95f805cce/full/extra-vs-0855.tsv) shows the tape predict slower with the same digest on every MLP
# infer row: mlp-clf istella 42.6 -> 130.7 ms (Xq 100000 x 220, (256, 256), 5 classes), mlp-reg istella
# 26.4 -> 64.7, mlp-clf taxi 15.1 -> 25.3, mlp-reg taxi 6.8 -> 10.1. So gemm_epi, _act_launch, mlp_forward and
# the hand mlp_predict come back as the default (code from f7d10d2b09, unchanged), and
# -D MOJOLEARN_AUTOGRAD_PREDICT (default off) took the tape predict (mlp_predict_autograd) for the A/B.
# Same bits on both arms (the tape node is op_gemm's chain term for term; the two wheels' board digests match).
# VERDICT 2026-11-18 (A/B ab1, owed rows autograd-predict-mlp / -mlp-predict, NVIDIA L40S host 37f71a6102af,
# driver 595.112.07, wheel d652a4b0a1, base and arm back to back in one job, one run per arm): the tape predict
# is SLOWER on all four infer cells, mlp-clf istella 148.3 -> 154.7 ms (1.04), mlp-clf taxi 21.48 -> 22.46
# (1.05), mlp-reg taxi 10.49 -> 11.08 (1.06), mlp-reg istella 74.72 -> 79.21 (1.06); fits equal (0.99-1.00),
# neural/mlp-predict 0.96 (0.089 ms, a sub-millisecond cell); digests equal on all 9 cells. LOSER: the arm
# (mlp_predict_autograd and the switch) is deleted; the hand mlp_predict is the one MLP predict. Limits: NVIDIA
# only (AGENTS.md part 8), one run per arm.
# TOMBSTONE: MOJOLEARN_AUTOGRAD_PREDICT (DROPPED-slower: tape predict 1.04-1.06x on the four MLP infer cells, NV L40S 2026-11-18) deleted 2026-11-18 by lane/fb15-ab-verdicts; code recoverable at c989eb9222.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_PREDICT-2026-11-18.patch; record in docs/TOMBSTONES.md.


def gemm_epi[E: Exec](
    mut ex: E, A: FP, Bm: FP, C: FP, M: Int, N: Int, K: Int,
    sam: Int, sak: Int, sbk: Int, sbn: Int, epi: Int, p3: FP, i10: Int, f0: Float32, f1: Float32,
) raises:
    """`gemm` (dense C, no accumulate) with its follower in the same launch
    (mlp.mojo::op_gemm_epi)."""
    var a = Args()
    a.p0 = A
    a.p1 = Bm
    a.p2 = C
    a.p3 = p3
    a.i0 = M
    a.i1 = N
    a.i2 = K
    a.i3 = sam
    a.i4 = sak
    a.i5 = sbk
    a.i6 = sbn
    a.i8 = N
    a.i9 = epi
    a.i10 = i10
    a.f0 = f0
    a.f1 = f1
    ex.launch[OP_GEMM_EPI](a, M * N)


def _act_launch[E: Exec](mut ex: E, z: FP, rows: Int, cols: Int, act: Int) raises:
    var a = Args()
    a.p0 = z
    a.p1 = z
    a.i0 = act
    a.i1 = cols
    if act == ACT_SOFTMAX:
        ex.launch[OP_SOFTMAX](a, rows)
    elif act == ACT_EXP:
        # the output of loss='poisson': the tape's own exponential launch, in place
        a.i0 = AG_EXP
        ex.launch[OP_AG_UNARY_FWD](a, rows * cols)
    elif act != 0:
        ex.launch[OP_ACT](a, rows * cols)


def mlp_forward[E: Exec](mut ex: E, net: MLPNet, P: FP, acts: List[FP], B: Int) raises:
    """acts[0] holds the batch [B, D]; acts[i] <- act(acts[i-1] @ W_i + b_i)."""
    var L = net.n_layers()
    for i in range(L):  # driver-loop: over layers
        var fi = net.sizes[i]
        var fo = net.sizes[i + 1]
        # one launch: the GEMM, its bias and (not softmax or exp, the codes from ACT_SOFTMAX up) its activation
        var act = net.out_act if i == L - 1 else net.act
        gemm_epi(ex, acts[i], P.unsafe_offset(net.w_off(i)), acts[i + 1], B, fo, fi, fi, 1, fo, 1,
                 EPI_BIAS_ACT, P.unsafe_offset(net.b_off(i)), 0 if act >= ACT_SOFTMAX else act, Float32(0.0), Float32(0.0))
        if act >= ACT_SOFTMAX:
            _act_launch(ex, acts[i + 1], B, fo, act)


def _mlp_autograd_unary(act: Int) -> Int:
    """The tape opcode of an MLP activation code, 0 for identity and for ACT_EXP (the Poisson loss's output: the node is
    the pre-activation, and `MLPStep.train_link` runs the exponential after it)."""
    if act == 1:
        return AG_SIGMOID
    if act == 2:
        return AG_TANH
    if act == 3:
        return AG_RELU
    if act == ACT_SOFTMAX:
        return AG_SOFTMAX
    return 0


def mlp_forward_autograd[E: Exec](
    mut tape: Tape, mut ex: E, net: MLPNet, P: FP, Gr: FP, acts: List[FP], B: Int,
    alpha: Float32 = 0,
) raises -> Tensor:
    # The graph is recorded from the forward computation. No reverse-layer
    # loop or manually connected activation gradients remains in this path.
    # Each layer's output is recorded straight into acts[i + 1] (no copy) and
    # each parameter's gradient lands in its slot of Gr (no export copy).
    tape.reset()
    var h = tape.variable(ex, acts[0], B, net.sizes[0], False)
    # One fused node a layer; its weight gradient comes out of the GEMM
    # as (dW + alpha W) / B and its bias gradient as colsum / B, the
    # hand path's EPI_L2GRAD and OP_COLSUM_DIV. Returns the output
    # layer's node; its seed is the pre-activation gradient p - y.
    for i in range(net.n_layers()):  # driver-loop: over layers
        var fw = tape.variable_into(ex, P.unsafe_offset(net.w_off(i)), Gr.unsafe_offset(net.w_off(i)), net.sizes[i], net.sizes[i + 1])
        var fb = tape.variable_into(ex, P.unsafe_offset(net.b_off(i)), Gr.unsafe_offset(net.b_off(i)), 1, net.sizes[i + 1])
        var fact = net.out_act if i == net.n_layers() - 1 else net.act
        h = tape.linear_into(ex, h, fw, Optional[Tensor](fb), _mlp_autograd_unary(fact), acts[i + 1],
                             alpha, Float32(B))
    return h


def mlp_backward_autograd[E: Exec](
    mut tape: Tape, mut ex: E, net: MLPNet, logits: Tensor, delta: FP, P: FP, Gr: FP,
    B: Int, alpha: Float32,
) raises:
    # LAUNCHES PER LAYER, read from the code (lane ag-fusion). Before: the
    # forward recorded matmul, add and activation (3) plus 5 record-time
    # gradient fills (W, b, product, logits, activation) plus the copy into
    # acts = 9; the backward refilled the same 5 gradients, ran each VJP into
    # scratch and copied it into the parent (activation 2, add 2 + 2, matmul
    # 2 + 2, the first layer's matmul 2), then exported with copy + L2GRAD +
    # copy + DIVS (4): 19 for a hidden layer above the first, 17 for the
    # first and last. About 28 a layer; the default trainer runs 4 (1 + 3).
    # After (with lane ag-metal-folds' per-opcode bodies): forward 3 (2 for
    # an identity layer), no fills, no copy; backward activation VJP 1, the
    # product's add VJP 1, the bias's add VJP 3 (elementwise VJP, then the
    # two-launch blocked fold over the batch rows), matmul GEMMs 2 (1 for the
    # first layer), all straight into the parents' gradients and Gr, plus
    # L2GRAD + DIVS 2: 9 above the first layer, 8 for the first and last.
    # Per batch on top: the seed copy into the root gradient (1). (The base
    # tape's bias VJP was one launch with a serial
    # per-column fold; the blocked fold replaces it.)
    # Lane ag-pass5-composed (read from the code; HIGGS (256,), O 1): 25 a
    # batch -> 15 (+1 an epoch): the per-batch gather -> one an epoch
    # (AUTOGRAD_GATHER_EPOCH), the seed copy and the product's add VJP a
    # layer borrowed (AUTOGRAD_GRAD_ALIAS), the output layer's matmul dX + dW
    # one launch (AUTOGRAD_PAIR), and L2GRAD + DIVS (4) inside the optimizer
    # launch (MLP_COMPOSED_OPT_FUSE). Every one keeps the same words.
    #
    # Existing row-loss produces the combined loss/link derivative p-y with
    # respect to LOGITS, not probabilities. Seed that precise graph boundary.
    var O = net.sizes[net.n_layers()]
    var seed = tape.variable(ex, delta, B, O, False)
    # LAUNCHES PER BATCH (lane ag-pass3-impl, read from the code; HIGGS
    # MLP D 28, (256,), O 1, b512, adam, NVIDIA/AMD identical):
    #   tape default before this pass (composed graph, below): 28 =
    #     gather 1, forward 6, loss 5, seed copy 1, backward 11, export 4.
    #   now: 13 = gather 1; forward 2 (gemm_epi EPI_BIAS_ACT a layer);
    #     loss 5 (the trainer's block, unchanged); backward 4: layer 2 dW (N = 1, off
    #     the tile: one-thread gemm_epi + OP_COLSUM_DIV) 2, dH (gemm_epi
    #     EPI_ACT_BWD, tiled) 1, layer 1 dW + db (tiled, column-sum
    #     epilogue) 1, no dX; optimizer 1.
    #   deleted hand path (AUTOGRAD_MLP_OFF): 14 (gather 1, forward 2, loss 5,
    #     backward 5, optimizer 1); the tape now issues one launch fewer
    #     (db rides in the tiled dW1 launch).
    # Per layer: backward 1 on the tile (dW with db) + 1 (dX with the
    # layer below's act'); dX absent for the first layer; +1 OP_COLSUM_DIV
    # when dW falls off the tile (an edge under GT_MIN_EDGE, Apple, the
    # host). No seed copy (the seed is the output node's dZ, read in
    # place) and no export.
    tape.backward_from_preactivation(ex, logits, seed)


# ------------------------------------------------------------------ the step's form (lane w951, 2026-12-26)
# HOW A FIT'S AND A PREDICT'S LAYER PRODUCTS ARE COMPUTED IS A TYPE, chosen once, at compile time, by the entry that
# instantiates the fit: `MLPStepF32` below (this file's float32 forward and backward, the statements `mlp_fit` and
# `mlp_predict` ran before the seam: `mlp_forward_autograd`, `mlp_backward_autograd`, `mlp_forward`), or a reduced operand
# form of sequence/operand_mlp_step.mojo, which this file does not import (the reduced-format model tables instantiate
# `mlp_fit_step` with it in a library unit of their own, capi/split/unit_operandsnn.mojo: an edit of a reduced-format file
# rebuilds no unit that holds this file). The epoch loop, the shuffle, the loss block, the optimizer, the stopping rule,
# early stopping and the checkpoint are the one loop below for every form.
# CARE: static dispatch on the type parameter. The float32 instantiation compiles to the three calls it made before
# (the methods are `@always_inline` forwarders with the old arguments); no branch, lookup or call is added to a batch,
# an epoch or a chunk. Per site: ~/mojolearn-evidence/w951/care_sites.tsv.
#
# THE WORD OF A FIT IS A COMPILE-TIME FACT OF THE FORM TOO (lane w972, 2026-12-27: operand_format='float64'). The
# one loop below is also the binary64 fit: a form says how many float32 words an element of the fit's real blocks takes
# (`WORDS`: 1, or 2 for IEEE binary64: the parameters, the gradient, the moments, the activations, the targets, the loss
# words and the curve) and whether its launches are its own (`WIDE`). In a WIDE form
#   - every real block is `WORDS` float32 words an element (an executor counts float32 words; a block's address is that
#     of its first 64-bit word), and every offset into one is scaled by WORDS;
#   - every launch of the loop goes to the form (`launch_wide`: the same operation word and the same argument slots, the
#     form's own binary64 body: sequence/mlp_d64_ops.mojo), through `_launch`, which is the executor's own launch for
#     every other form;
#   - the host scalars of the optimizer (the rate, the running powers of beta_1 and beta_2, the schedule) are the
#     form's own float64 words (`wide_*`), where the float32 statements keep theirs;
#   - the loop is the `identical` form's in every build (the device permutation, the loss block, the blocked epoch
#     loss): a binary64 fit has no fast-only statement.
# WHAT IS NOT ONE BODY, and why: the layer products and their followers (the form's three methods: a float32 fit's are
# tape nodes on tuned float32 kernels, a binary64 fit's a chain of gemm/f64_cells.mojo's product), the element bodies
# themselves (float32 arithmetic flushes and fuses, the binary64 bodies do neither), and the optimizer's host scalars (a
# float32 word and a float64 word are two types, and the float32 statements must stay the statements they were).
# CARE: for WORDS = 1 and WIDE = False (the float32 form and every reduced operand format) each statement below is the
# one it was: `x * S.WORDS` is `x * 1` at compile time, `_launch` is `ex.launch` inlined, and every `comptime if S.WIDE`
# branch is absent. Per site: ~/mojolearn-evidence/w972/care_sites.tsv.

#: the binary64 form's own launch (no float32 body has this word): p1[t] (binary64) = the float32 word p0[t], exact
comptime MLP_WIDE_WIDEN = 1 << 20


struct HomeReals(Movable):
    """The few real words a fit reads home for a decision, as float64 in either width of the form: storage taken once,
    then one copy a `read` (or an `ask` that shares the caller's wait). The one place of this file's weighted fits and of
    sequence/mlp_lbfgs.mojo where a list's words are lent to a copy."""
    var narrow: List[Float32]
    var values: List[Float64]

    def __init__(out self, count: Int):
        self.narrow = List[Float32](length=count, fill=Float32(0.0))
        self.values = List[Float64](length=count, fill=0.0)

    def ask[E: Exec, //, WIDE: Bool](mut self, mut ex: E, src: FP) raises:
        """The words at `src` (a WIDE form's 64-bit ones) queued home: they are here after the caller's next `sync`, with
        the caller's other copies, and `take` puts them into `values`."""
        comptime if WIDE:
            var dst = self.values.unsafe_ptr().unsafe_bitcast[Float32]().unsafe_origin_cast[MutUntrackedOrigin]()
            ex.download_async(dst, src, 2 * len(self.values))
        else:
            var dst = self.narrow.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
            ex.download_async(dst, src, len(self.narrow))

    def take[WIDE: Bool](mut self):
        """After the `sync` that ended an `ask`: a float32 form's words, widened, into `values`."""
        comptime if not WIDE:
            for k in range(len(self.narrow)):  # small-loop(the words of one decision)
                self.values[k] = Float64(self.narrow[k])

    def read[E: Exec, //, WIDE: Bool](mut self, mut ex: E, src: FP) raises:
        """The words at `src` into `values`: one copy and one wait."""
        self.ask[WIDE](ex, src)
        ex.sync()
        self.take[WIDE]()


trait MLPStep:
    """The form of a multi-layer perceptron's layer products: the training step's forward and backward and the
    inference forward, over the buffers `mlp_fit_step` / `mlp_predict_step` hand a call (no reference is kept). P is one
    block for a step value's life, and only the optimizer's step after a `train_backward` writes it."""

    #: whether the form runs the loop's launches itself, in its own word (`launch_wide`) and keeps the optimizer's host
    #: scalars itself (`wide_*`): the binary64 form. False: the float32 launches of the executor.
    comptime WIDE: Bool
    #: the float32 words of one element of the fit's real blocks: 1 (float32), 2 (binary64)
    comptime WORDS: Int
    #: whether the form's layer products read the words of the rows as they are (a pack, whose scale is the largest word's),
    #: not flushed as they load them: `mlp_fit_step` then flushes the rows a batch reads in place
    comptime RAW_ROWS: Bool

    def launch_wide[E: Exec, //, OP: Int](mut self, mut ex: E, a: Args, n: Int) raises:
        """A WIDE form's launch of the loop's operation OP (sequence/ops.mojo's word, or MLP_WIDE_WIDEN) over n
        elements: the float32 launch's argument slots, the form's own body. Never called for another form."""
        ...

    def wide_reals(mut self, reals: List[Float64]):
        """A WIDE form takes the request's eight float64 words (learning_rate_init, beta_1, beta_2, epsilon, momentum,
        power_t, alpha, tol) unrounded, once a fit, before the loop. Never called for another form."""
        pass

    def wide_resume(mut self, rate: Float64, updates: Int):
        """A WIDE form continues from a checkpoint's rate and its count of updates (Adam's t)."""
        pass

    def wide_rate(self) -> Float64:
        """A WIDE form's learning rate now (the checkpoint's word)."""
        return 0.0

    def wide_invscaling(mut self, samples: Int, power_t: Float64):
        """A WIDE form's rate under learning_rate='invscaling': learning_rate_init / samples^power_t."""
        pass

    def wide_adaptive(mut self) -> Bool:
        """A WIDE form's rate under learning_rate='adaptive' at a stall: divided by 5 and True while it is above 1e-6,
        else False (the fit ends)."""
        return False

    # ---- a weighted batch, the Poisson output and solver='lbfgs' (lane w987): called by those fits only

    def wide_l2(mut self, in_loss: Bool, in_gradient: Bool):
        """Whether a WIDE form's loss block and its `train_backward` hold their L2 terms from here on (both do until
        this is called): a weighted fit adds the gradient's over the batch's weight sum (`_l2_over_sum`), and of a full
        batch run in row blocks one block holds the terms. Another form takes alpha, or 0, as the calls' arguments."""
        pass

    def weights_unchanged(mut self):
        """The parameters are what the last `train_forward` read, although a `train_backward` has run since (the next
        row block of one evaluation): a form that packs them keeps its codes."""
        pass

    def train_link[E: Exec](mut self, mut ex: E, net: MLPNet, acts: List[FP], B: Int) raises:
        """The exponential of the output layer in place after `train_forward`, for the form whose training forward
        leaves the pre-activation there (the float32 tape); a form whose training forward is `forward` has run it."""
        pass

    def wide_lbfgs_start[E: Exec](mut self, mut ex: E, lw: FP, p: Int, tol: Float64, mut marks: List[Witness]) raises:
        """A WIDE form's first direction of solver='lbfgs' at parity 0 of the state `lw` (x_linear/lbfgs_device.mojo's
        layout, S.WORDS float32 words an element): enqueued, nothing waited for. `marks`: the completion words of a
        device executor's launches (sequence/mlp_lbfgs.mojo `Minimizer`), empty on a host. Never called for another
        form."""
        raise Error("RuntimeError: mojolearn core: this form of the multi-layer perceptron has no binary64 L-BFGS")

    def wide_lbfgs_trial[E: Exec](
        mut self, mut ex: E, lw: FP, p: Int, c: Int, step_size: Float64, mut marks: List[Witness],
    ) raises:
        """A WIDE form's trial point: the parameters of parity 1 - c = those of c + step_size x direction of c."""
        raise Error("RuntimeError: mojolearn core: this form of the multi-layer perceptron has no binary64 L-BFGS")

    def wide_lbfgs_step[E: Exec](
        mut self, mut ex: E, lw: FP, p: Int, c: Int, step_size: Float64, tol: Float64, mut marks: List[Witness],
    ) raises:
        """A WIDE form's judgement of the trial; on accept the new pair and the next direction at parity 1 - c."""
        raise Error("RuntimeError: mojolearn core: this form of the multi-layer perceptron has no binary64 L-BFGS")

    def train_forward[E: Exec](
        mut self, mut tape: Tape, mut ex: E, net: MLPNet, P: FP, Gr: FP, acts: List[FP], B: Int, alpha: Float32,
    ) raises -> Tensor:
        """acts[0] holds the batch [B, D]; fills acts[1 ..] (acts[L] the prediction). The answer is handed back to
        `train_backward` of the same batch and read by nothing else."""
        ...

    def train_backward[E: Exec](
        mut self, mut tape: Tape, mut ex: E, net: MLPNet, logits: Tensor, delta: FP, P: FP, Gr: FP, acts: List[FP],
        B: Int, alpha: Float32,
    ) raises:
        """`delta` [B, O]: the loss's gradient at the output layer's pre-activation (p - y). Writes every parameter's
        gradient into its slot of Gr: (A^T dZ + alpha W) / B for a layer's weights, the column mean of dZ for its
        intercepts."""
        ...

    def forward[E: Exec](mut self, mut ex: E, net: MLPNet, P: FP, acts: List[FP], B: Int) raises:
        """The inference forward of B rows (a predict chunk, a held-out chunk): acts[0] the rows, acts[L] the
        prediction."""
        ...


@fieldwise_init
struct MLPStepF32(MLPStep):
    """The float32 form: this file's tape forward and backward for a training step and the hand forward for
    inference, the calls `mlp_fit` and `mlp_predict` made before the seam, unchanged. No state."""
    comptime WIDE: Bool = False
    comptime WORDS: Int = 1
    comptime RAW_ROWS: Bool = False

    def launch_wide[E: Exec, //, OP: Int](mut self, mut ex: E, a: Args, n: Int) raises:
        """Never reached (WIDE is False: `_launch` is the executor's launch)."""
        raise Error("RuntimeError: mojolearn core: the float32 form of the multi-layer perceptron has no launch of "
            + "its own")

    def train_link[E: Exec](mut self, mut ex: E, net: MLPNet, acts: List[FP], B: Int) raises:
        if net.out_act == ACT_EXP:
            _act_launch(ex, acts[net.n_layers()], B, net.sizes[net.n_layers()], ACT_EXP)

    @always_inline
    def train_forward[E: Exec](
        mut self, mut tape: Tape, mut ex: E, net: MLPNet, P: FP, Gr: FP, acts: List[FP], B: Int, alpha: Float32,
    ) raises -> Tensor:
        return mlp_forward_autograd(tape, ex, net, P, Gr, acts, B, alpha)

    @always_inline
    def train_backward[E: Exec](
        mut self, mut tape: Tape, mut ex: E, net: MLPNet, logits: Tensor, delta: FP, P: FP, Gr: FP, acts: List[FP],
        B: Int, alpha: Float32,
    ) raises:
        mlp_backward_autograd(tape, ex, net, logits, delta, P, Gr, B, alpha)

    @always_inline
    def forward[E: Exec](mut self, mut ex: E, net: MLPNet, P: FP, acts: List[FP], B: Int) raises:
        mlp_forward(ex, net, P, acts, B)


@always_inline
def _launch[E: Exec, S: MLPStep, //, OP: Int](mut ex: E, mut step: S, a: Args, n: Int) raises:
    """One launch of the loop in the form `step` (the note above trait MLPStep): the executor's own launch of
    operation OP, as every such line was before lane w972, or, for a WIDE form (compile time), the form's."""
    comptime if S.WIDE:
        step.launch_wide[OP](ex, a, n)
    else:
        ex.launch[OP](a, n)


def _wide_rows[E: Exec, S: MLPStep](mut ex: E, mut step: S, src: FP, count: Int, on_device: Bool) raises -> FP:
    """A WIDE form's block of the `count` float32 words at `src` (host words, uploaded once; or, `on_device`, this
    executor's own words, read in place): each widened exactly, one launch. The C interface gives X and a float target
    as float32; a binary64 fit reads each as the binary64 number it is (as `astype(float64)` of float32 data: nothing
    is rounded, a float32 subnormal is a normal double). Once a fit or a predict; never called for another form."""
    var words = src
    if not on_device:
        words = ex.alloc_unfilled(count)
        ex.upload(words, src, count)
    var wide = ex.alloc_unfilled(count * S.WORDS)
    var a = Args()
    a.p0 = words
    a.p1 = wide
    step.launch_wide[MLP_WIDE_WIDEN](ex, a, count)
    if not on_device:
        ex.free(words)  # (the queued launch that reads it still runs first: sequence/exec_trait.mojo `free`)
    return wide


def _l2_blocked[E: Exec](mut ex: E, net: MLPNet, P: FP, l2: FP, parts: FP) raises:
    """MLP_BLOCKED_FOLDS (sequence/mlp.mojo): l2[i] = ||W_i||^2 in the blocked
    order. Up to four layers: one launch of every block, one of the folds;
    more layers: one block launch and one fold per layer."""
    var L = net.n_layers()
    if L <= 4:
        var q = Args()
        q.p0 = P
        q.p1 = parts
        q.i1 = MLP_L2_BLOCK
        q.i2 = L
        var nb = 0
        for i in range(L):
            var o_ = net.w_off(i)
            var c_ = net.sizes[i] * net.sizes[i + 1]
            nb += (c_ + MLP_L2_BLOCK - 1) // MLP_L2_BLOCK
            if i == 0:
                q.i4 = o_
                q.i5 = c_
            elif i == 1:
                q.i6 = o_
                q.i7 = c_
            elif i == 2:
                q.i8 = o_
                q.i9 = c_
            else:
                q.i10 = o_
                q.i11 = c_
        ex.launch[OP_MLP_L2PART](q, nb)
        var f = q
        f.p0 = parts
        f.p1 = l2
        ex.launch[OP_MLP_L2FOLD](f, L)
        return
    var poff = 0
    for i in range(L):
        var c_ = net.sizes[i] * net.sizes[i + 1]
        var nb = (c_ + MLP_L2_BLOCK - 1) // MLP_L2_BLOCK
        var b = Args()
        b.p0 = P + net.w_off(i)
        b.p1 = parts + poff
        b.i0 = c_
        b.i1 = MLP_L2_BLOCK
        ex.launch[OP_AF_BLK_SUMSQ](b, nb)
        var f = Args()
        f.p0 = parts + poff
        f.p1 = l2
        f.i0 = i
        f.i1 = nb
        ex.launch[OP_MLP_L2FOLD](f, 1)
        poff += nb


# ------------------------------------------------------------------ pass-3 loss block (MLP_LOSSBLOCK)
@always_inline
def _lb_set_layer(mut a: Args, j: Int, off: Int, cnt: Int):
    """op_mlp_lb_part's layer j (offset, count) slot, op_sumsq's packing."""
    if j == 0:
        a.i4 = off
        a.i5 = cnt
    elif j == 1:
        a.i6 = off
        a.i7 = cnt
    elif j == 2:
        a.i8 = off
        a.i9 = cnt
    else:
        a.i10 = off
        a.i11 = cnt


@always_inline
def _lb_set_count(mut a: Args, j: Int, cnt: Int):
    """op_mlp_lb_fold's layer j count slot (i6..i9)."""
    if j == 0:
        a.i6 = cnt
    elif j == 1:
        a.i7 = cnt
    elif j == 2:
        a.i8 = cnt
    else:
        a.i9 = cnt


def mlp_lb_l2_parts(net: MLPNet) -> Int:
    """Floats of L2 block-partial storage the loss block needs for `net`."""
    var n = 0
    for i in range(net.n_layers()):  # driver-loop: over layers
        n += mlp_lb_blocks(net.sizes[i] * net.sizes[i + 1])
    return n


def mlp_lb_row_parts(max_rows: Int) -> Int:
    """Floats of row block-partial storage covering any batch of up to
    `max_rows` rows (autograd/fold.mojo fold_partials_bound: R(max_rows)
    blocks always suffice)."""
    return fold_partials_bound(max_rows)


def mlp_loss_block[E: Exec, //, ROWS: Bool = MLP_LB_ROWS](
    mut ex: E, net: MLPNet, P: FP, pred: FP, y: FP, seed: FP, rowparts: FP, l2parts: FP, l2: FP,
    dloss: FP, bi: Int, B: Int, loss_kind: Int, half_alpha: Float32, rowloss: FP,
) raises:
    """MLP_LOSSBLOCK (sequence/mlp.mojo): one batch's loss block. seed[0:B O]
    = pred - y, l2[i] = ||W_i||^2 and dloss[bi] = the batch's reported loss
    (data term + half_alpha sum(l2) / B), every sum a blocked fold with the
    tape's block rule. The data term is the B row losses' blocked sum (row
    partials written to `rowparts`; the handed-in data sum of the deleted
    -D MOJOLEARN_AUTOGRAD_LOSS arm went with it, lane X3). Launches: one op_mlp_lb_part and one op_mlp_lb_fold per
    group of four layers (2 for L <= 4).
    ROWS (MLP_LB_ROWS, the default; False is the check's reference):
    the row losses one thread per row into `rowloss` (B floats), the row
    blocks and the per-layer norms folded by many threads, then a one-thread
    batch loss: one more launch (3 for L <= 4), the same bits."""
    comptime if ROWS:
        var form = MLPStepF32()  # (no state: the float32 form of `_mlp_loss_block_rows`, the launches this call made)
        _mlp_loss_block_rows(
            ex, form, net, P, pred, y, seed, rowparts, l2parts, l2, dloss, bi, B, loss_kind, half_alpha, rowloss,
        )
        return
    var L = net.n_layers()
    var O = net.sizes[L]
    var groups = (L + 3) // 4
    var pstart = 0
    for g in range(groups):  # driver-loop: over groups of four layers
        var p = Args()
        p.p0 = pred
        p.p1 = y
        p.p2 = seed
        p.p3 = rowparts
        p.p4 = P
        p.p5 = l2parts.unsafe_offset(pstart)
        p.i0 = loss_kind
        p.i1 = O
        p.i2 = B if g == 0 else 0
        var threads = (B * O + mlp_lb_blocks(B)) if g == 0 else 0
        for j in range(4):  # driver-loop: over the group's layers
            var l = 4 * g + j
            if l < L:
                var c = net.sizes[l] * net.sizes[l + 1]
                _lb_set_layer(p, j, net.w_off(l), c)
                threads += mlp_lb_blocks(c)
                pstart += mlp_lb_blocks(c)
        ex.launch[OP_MLP_LB_PART](p, threads)
    pstart = 0
    for g in range(groups):  # driver-loop: over groups of four layers
        var f = Args()
        f.p0 = rowparts
        f.p1 = l2parts.unsafe_offset(pstart)
        f.p2 = dloss
        f.p3 = l2
        f.i0 = bi
        f.i1 = B
        f.i2 = O
        f.i3 = L
        f.i4 = loss_kind
        f.i5 = mlp_lb_blocks(B)
        f.i10 = 4 * g
        f.i11 = 1 if g == groups - 1 else 0
        f.f0 = half_alpha
        for j in range(4):  # driver-loop: over the group's layers
            var l = 4 * g + j
            if l < L:
                var c = net.sizes[l] * net.sizes[l + 1]
                _lb_set_count(f, j, c)
                pstart += mlp_lb_blocks(c)
        ex.launch[OP_MLP_LB_FOLD](f, 1)


def _mlp_loss_block_rows[E: Exec, S: MLPStep](
    mut ex: E, mut step: S, net: MLPNet, P: FP, pred: FP, y: FP, seed: FP, rowparts: FP, l2parts: FP, l2: FP,
    dloss: FP, bi: Int, B: Int, loss_kind: Int, half_alpha: Float32, rowloss: FP,
) raises:
    """mlp_loss_block under MLP_LB_ROWS (sequence/mlp.mojo's loss-section
    comment): per group of four layers one op_mlp_lb_part (group 0: B O seed
    threads and B row threads) and one
    op_mlp_lb_fold with i11 = 2 (group 0: the row blocks; every group: one
    thread per layer), then one op_mlp_lb_fold with i11 = 3 (1 thread).
    In the form `step` (lane w972): the launches are the executor's, or a WIDE form's own with these argument slots; a
    WIDE form's `l2parts` holds S.WORDS float32 words a partial, and it reads 0.5 alpha from its own float64 word, not
    from `half_alpha`. Two halves, `_lb_parts` and `_lb_folds` (inlined: the launches are the ones that stood here), so
    that a weighted batch's weights go between them (`_loss_block_general`)."""
    _lb_parts[OP_MLP_LB_PART](ex, step, net, P, pred, y, seed, l2parts, B, loss_kind, rowloss)
    _lb_folds(ex, step, net, rowparts, l2parts, l2, dloss, bi, B, loss_kind, half_alpha, rowloss)


@always_inline
def _lb_parts[E: Exec, S: MLPStep, //, PART: Int](
    mut ex: E, mut step: S, net: MLPNet, P: FP, pred: FP, y: FP, seed: FP, l2parts: FP, B: Int, loss_kind: Int,
    rowloss: FP,
) raises:
    """The loss block's first launches: the seed, the row losses and the L2 block partials. PART: OP_MLP_LB_PART, or
    OP_MLP_LB_PART_POISSON for loss='poisson'."""
    var L = net.n_layers()
    var O = net.sizes[L]
    var groups = (L + 3) // 4
    var rows = B
    var pstart = 0
    for g in range(groups):  # driver-loop: over groups of four layers
        var p = Args()
        p.p0 = pred
        p.p1 = y
        p.p2 = seed
        p.p3 = rowloss
        p.p4 = P
        p.p5 = l2parts.unsafe_offset(pstart * S.WORDS)
        p.i0 = loss_kind
        p.i1 = O
        p.i2 = B if g == 0 else 0
        p.i3 = 1
        var threads = (B * O + rows) if g == 0 else 0
        for j in range(4):  # driver-loop: over the group's layers
            var l = 4 * g + j
            if l < L:
                var c = net.sizes[l] * net.sizes[l + 1]
                _lb_set_layer(p, j, net.w_off(l), c)
                threads += mlp_lb_blocks(c)
                pstart += mlp_lb_blocks(c)
        _launch[PART](ex, step, p, threads)


@always_inline
def _lb_folds[E: Exec, S: MLPStep, //](
    mut ex: E, mut step: S, net: MLPNet, rowparts: FP, l2parts: FP, l2: FP, dloss: FP, bi: Int, B: Int, loss_kind: Int,
    half_alpha: Float32, rowloss: FP,
) raises:
    """The loss block's folds: the row blocks and each layer's norm, then the batch loss into dloss[bi]."""
    var L = net.n_layers()
    var O = net.sizes[L]
    var groups = (L + 3) // 4
    var rows = B
    var pstart = 0
    for g in range(groups):  # driver-loop: over groups of four layers
        var f = Args()
        f.p0 = rowloss
        f.p1 = l2parts.unsafe_offset(pstart * S.WORDS)
        f.p3 = l2
        f.p4 = rowparts
        f.i1 = B
        f.i5 = mlp_lb_blocks(rows) if g == 0 else 0
        f.i10 = 4 * g
        f.i11 = 2
        var nl = 0
        for j in range(4):  # driver-loop: over the group's layers
            var l = 4 * g + j
            if l < L:
                var c = net.sizes[l] * net.sizes[l + 1]
                _lb_set_count(f, j, c)
                pstart += mlp_lb_blocks(c)
                nl += 1
        _launch[OP_MLP_LB_FOLD](ex, step, f, f.i5 + nl)
    var b = Args()
    b.p0 = rowparts
    b.p2 = dloss
    b.p3 = l2
    b.i0 = bi
    b.i1 = B
    b.i2 = O
    b.i3 = L
    b.i4 = loss_kind
    b.i5 = mlp_lb_blocks(B)
    b.i11 = 3
    b.f0 = half_alpha
    _launch[OP_MLP_LB_FOLD](ex, step, b, 1)


# ------------------------------------------------------------------ the Poisson loss and sample weights (lane w987)
# The arithmetic and the reason for its form: sequence/mlp.mojo, the section of the same name. Reached by the GENERAL
# variant of `mlp_fit_step` (a fit with loss='poisson' or sample_weight) and by sequence/mlp_lbfgs.mojo; the variant every
# other fit runs compiles none of it.

def _loss_block_general[E: Exec, S: MLPStep, //](
    mut ex: E, mut step: S, net: MLPNet, P: FP, pred: FP, y: FP, seed: FP, rowparts: FP, l2parts: FP, l2: FP,
    dloss: FP, bi: Int, B: Int, loss_kind: Int, half_alpha: Float32, rowloss: FP, weighted: Bool, weights: FP, total: FP,
    total_rows: Int,
) raises:
    """`_mlp_loss_block_rows` for any loss of the family and, when `weighted`, a batch's sample weights [B] and the word
    of the sum over the `total_rows` rows the loss is taken over (B; every row for a block of the full batch): one
    launch more, between the parts and the folds."""
    if loss_kind == LOSS_POISSON:
        _lb_parts[OP_MLP_LB_PART_POISSON](ex, step, net, P, pred, y, seed, l2parts, B, loss_kind, rowloss)
    else:
        _lb_parts[OP_MLP_LB_PART](ex, step, net, P, pred, y, seed, l2parts, B, loss_kind, rowloss)
    if weighted:
        var O = net.sizes[net.n_layers()]
        var a = Args()
        a.p0 = seed
        a.p1 = rowloss
        a.p2 = l2parts
        a.p3 = weights
        a.p4 = total
        a.i0 = B
        a.i1 = O
        a.i2 = mlp_lb_l2_parts(net)
        a.i3 = total_rows
        _launch[OP_MLP_LB_WEIGH](ex, step, a, B * O + B + a.i2)
    _lb_folds(ex, step, net, rowparts, l2parts, l2, dloss, bi, B, loss_kind, half_alpha, rowloss)


def _l2_over_sum[E: Exec, S: MLPStep, //](
    mut ex: E, mut step: S, net: MLPNet, P: FP, Gr: FP, total: FP, alpha: Float32,
) raises:
    """A weighted batch's L2 gradient, (alpha / the weights' sum) W, added to each layer's weight gradient: a launch a
    layer (the intercepts have none)."""
    for l in range(net.n_layers()):  # driver-loop: over layers
        var a = Args()
        a.p0 = Gr.unsafe_offset(net.w_off(l) * S.WORDS)
        a.p1 = P.unsafe_offset(net.w_off(l) * S.WORDS)
        a.p2 = total
        a.f0 = alpha
        _launch[OP_MLP_L2_OVER](ex, step, a, net.sizes[l] * net.sizes[l + 1])


def _sum_column[E: Exec, S: MLPStep, //](mut ex: E, mut step: S, column: FP, n: Int, parts: FP, dst: FP) raises:
    """dst[0] = the sum of the n words of `column`, by the held-out score's two launches (block partials, their fold);
    `parts` holds mlp_lb_blocks(n) elements."""
    var a = Args()
    a.p1 = column
    a.p2 = parts
    a.i0 = MLP_VAL_SUM
    a.i1 = 1
    a.i2 = n
    a.i3 = 1
    a.i4 = mlp_lb_block(n)
    _launch[OP_MLP_VAL_PART](ex, step, a, mlp_lb_blocks(n))
    var f = Args()
    f.p0 = parts
    f.p1 = dst
    f.i1 = mlp_lb_blocks(n)
    _launch[OP_MLP_VAL_FOLD](ex, step, f, 1)


def _gather_column[E: Exec, S: MLPStep, //](
    mut ex: E, mut step: S, src: FP, idx: FP, off: Int, n: Int, dst: FP,
) raises:
    """dst[k] = src[idx[off + k]] for k < n: the sample weights in the order of the rows, one launch."""
    var g = Args()
    g.p0 = src
    g.p1 = idx
    g.p2 = dst
    g.i0 = n
    g.i1 = 1
    g.i2 = off
    _launch[OP_GATHER_ROWS](ex, step, g, n)


def load_reals[E: Exec, S: MLPStep, //](
    mut ex: E, mut step: S, src: FP, count: Int, on_device: Bool,
) raises -> FP:
    """`count` float32 words at `src` (the host's; or, `on_device`, this executor's own memory, read in place and never
    freed here) as a block of the form's real words: X of a fit and of a predict, the sample weights. Once a call."""
    comptime if S.WIDE:
        return _wide_rows(ex, step, src, count, on_device)
    else:
        if on_device:
            return src
        var dst = ex.alloc_unfilled(count)  # (the upload writes it whole)
        ex.upload(dst, src, count)
        return dst


def refuse_zero_sums[E: Exec, S: MLPStep, //](mut ex: E, mut step: S, sums: FP, count: Int) raises:
    """A weighted loss that is not a number: when a batch's weights sum to zero, scikit-learn's refusal (numpy's
    `average`), else nothing (the fit diverged). One read-back, on that path only."""
    var home = HomeReals(count)
    home.read[S.WIDE](ex, sums)
    for k in range(count):  # small-loop(the batches' sums, once, before a refusal)
        if home.values[k] == 0.0:
            raise Error("ZeroDivisionError: Weights sum to zero, can't be normalized")


def ask_nonfinite[E: Exec, S: MLPStep, //](mut ex: E, mut step: S, P: FP, n: Int, mut home: HomeReals) raises:
    """THE END OF EVERY FIT, whatever its solver and form: whether any of the n fitted parameters at P is NaN or infinite,
    one launch over them and one word queued home into `home` (one word) with the fit's own last copies; `refuse_nonfinite`
    reads it after the caller's `sync`. Once a fit or partial_fit, after the loop."""
    var flag = ex.alloc(S.WORDS)  # (zero-filled)
    var a = Args()
    a.p0 = P
    a.p1 = flag
    a.i0 = 0
    _launch[OP_MLP_NONFINITE](ex, step, a, n)
    home.ask[S.WIDE](ex, flag)


def refuse_nonfinite[WIDE: Bool](mut home: HomeReals) raises:
    """scikit-learn's refusal at the end of `_fit`, its words, when `ask_nonfinite` found one."""
    home.take[WIDE]()
    if home.values[0] != 0.0:
        raise Error("ValueError: Solver produced non-finite parameter weights. The input data may contain large values "
            + "and need to be preprocessed.")


def mlp_epoch_loss_block[E: Exec](
    mut ex: E, dloss: FP, parts: FP, dcurve: FP, n_batches: Int, bs: Int, N: Int, it: Int,
) raises:
    """The float32 epoch loss: `_mlp_epoch_loss_block` (below, which has the arithmetic) in the float32 form. The name
    and the signature every caller had before lane w972."""
    var form = MLPStepF32()  # (no state)
    _mlp_epoch_loss_block(ex, form, dloss, parts, dcurve, n_batches, bs, N, it)


def _mlp_epoch_loss_block[E: Exec, S: MLPStep](
    mut ex: E, mut step: S, dloss: FP, parts: FP, dcurve: FP, n_batches: Int, bs: Int, N: Int, it: Int,
) raises:
    """MLP_LOSSBLOCK: dcurve[it] = (sum over batches of dloss[bi] * B_bi) / N
    as a blocked fold (blocks of mlp_lb_block(n_batches) batches, one fma
    each ascending from +0.0, then the partials ascending): two launches an
    epoch. `parts` holds mlp_lb_row_parts(n_batches) floats. In the form `step` (lane w972): the executor's launches, or
    a WIDE form's own (a rounded product added, where the float32 body fuses)."""
    var R = mlp_lb_block(n_batches)
    var e = Args()
    e.p0 = dloss
    e.p1 = parts
    e.i0 = n_batches
    e.i1 = bs
    e.i2 = N
    e.i4 = R
    _launch[OP_MLP_LB_EPOCH_PART](ex, step, e, mlp_lb_blocks(n_batches))
    var f = Args()
    f.p0 = parts
    f.p2 = dcurve
    f.i0 = mlp_lb_blocks(n_batches)
    f.i2 = N
    f.i3 = it
    _launch[OP_MLP_LB_EPOCH_FOLD](ex, step, f, 1)


# ------------------------------------------------------------------ early stopping (lane w698)
#: rows one held-out forward runs at once (the predict's chunk, sequence/xseq_neural_run.mojo): a bound on the hidden
#: activations' memory
comptime MLP_VAL_CHUNK = 4096


def _gather_pair[E: Exec, S: MLPStep](
    mut ex: E, mut step: S, X: FP, Y: FP, idx: FP, off: Int, B: Int, D: Int, YW: Int, x_dst: FP, y_dst: FP,
) raises:
    """Rows idx[off : off + B] of X [., D] and Y [., YW] into x_dst and y_dst: one launch, in the form `step`."""
    var g = Args()
    g.p0 = X
    g.p1 = idx
    g.p2 = x_dst
    g.p3 = Y
    g.p4 = y_dst
    g.i0 = B
    g.i1 = D
    g.i2 = off
    g.i3 = YW
    _launch[OP_GATHER_ROWS](ex, step, g, B * (D + YW))


struct MLPHoldout(Copyable, Movable):
    """An early-stopping fit's held-out rows and its score's storage on the executor, made once a fit: x [n, D] and
    y [n, yw] the rows; pred [n, O] the predictions; acts the forward's layer outputs (the hidden layers hold
    min(n, MLP_VAL_CHUNK) rows); parts [cols nb] the block partials, nb = mlp_lb_blocks(n); sums [cols] their folds;
    cols = O for a regressor (r2_score's uniform average over the outputs), 1 for a classifier (the accuracy).
    `hits`: a classifier's sum, MLP_VAL_HITS, or MLP_VAL_SUBSET for one logistic output a label (a multilabel fit: the
    subset accuracy, scikit-learn's accuracy_score of an indicator); chosen once a fit.
    `den`: each output's sum (y - mean)^2 (`prepare`, once a fit). `item` (lane w972): the float32 words of an element
    of every block above (the fit's form's WORDS); a binary64 form's sums are read into `wide` and `wide_den`, float64
    words, where the float32 forms read `words` and `den`. SAMPLE WEIGHTS (lane w987; the methods' compile-time WEIGHTED,
    so an unweighted fit's score is the statements it was): `take_weights` once a fit; w [n] the rows' weights, total one
    word, their sum, `weight_sum` that word on the host (scikit-learn's score with sample_weight)."""
    var w: FP
    var total: FP
    var weight_sum: Float64
    var hits: Int
    var n: Int
    var yw: Int
    var outputs: Int
    var cols: Int
    var item: Int
    var x: FP
    var y: FP
    var pred: FP
    var acts: List[FP]
    var parts: FP
    var sums: FP
    var words: List[Float32]
    var den: List[Float32]
    var wide: List[Float64]
    var wide_den: List[Float64]

    def __init__[E: Exec](
        out self, mut ex: E, net: MLPNet, n: Int, yw: Int, regression: Bool, item: Int = 1,
    ) raises:
        var L = net.n_layers()
        self.w = dummy_ptr()
        self.total = dummy_ptr()
        self.weight_sum = 0.0
        self.hits = MLP_VAL_SUBSET if (net.out_act == ACT_LOGISTIC and net.sizes[L] > 1) else MLP_VAL_HITS
        self.n = n
        self.yw = yw
        self.outputs = net.sizes[L]
        self.cols = net.sizes[L] if regression else 1
        self.item = item
        self.x = ex.alloc(n * net.sizes[0] * item)
        self.y = ex.alloc(n * yw * item)
        self.pred = ex.alloc(n * net.sizes[L] * item)
        self.acts = List[FP]()
        self.acts.append(self.x)
        for i in range(1, L):  # driver-loop: over hidden layers
            self.acts.append(ex.alloc(min(n, MLP_VAL_CHUNK) * net.sizes[i] * item))
        self.acts.append(self.pred)
        self.parts = ex.alloc(self.cols * mlp_lb_blocks(n) * item)
        self.sums = ex.alloc(self.cols * item)
        self.words = List[Float32](length=self.cols, fill=Float32(0.0))
        self.den = List[Float32]()
        self.wide = List[Float64](length=self.cols if item == 2 else 0, fill=0.0)
        self.wide_den = List[Float64]()

    def take_weights[E: Exec, S: MLPStep, //](mut self, mut ex: E, mut step: S, weights: FP, order: FP, off: Int) raises:
        """The held-out rows' weights, weights[order[off + k]], and their sum: once a weighted fit, before `prepare`."""
        self.w = ex.alloc(self.n * S.WORDS)
        self.total = ex.alloc(S.WORDS)
        _gather_column(ex, step, weights, order, off, self.n, self.w)
        _sum_column(ex, step, self.w, self.n, self.parts, self.total)
        var home = HomeReals(1)
        home.read[S.WIDE](ex, self.total)
        self.weight_sum = home.values[0]

    def sum_into[E: Exec, S: MLPStep, //, WEIGHTED: Bool = False](
        self, mut ex: E, mut step: S, what: Int, means: FP, dst: FP, over: Int,
    ) raises:
        """dst[j] = the `what` sum (sequence/mlp.mojo MLP_VAL_*) of column j over the held-out rows, divided by `over`
        when it is positive: two launches, block partials then a fold a column, in the form `step`. WEIGHTED: each term
        times its row's weight (op_mlp_valw_part: `means` are then the undivided weighted sums)."""
        var nb = mlp_lb_blocks(self.n)
        var a = Args()
        a.p0 = self.pred
        a.p1 = self.y
        a.p2 = self.parts
        a.p3 = means
        a.i0 = what
        a.i1 = self.outputs
        a.i2 = self.n
        a.i3 = self.yw
        a.i4 = mlp_lb_block(self.n)
        comptime if WEIGHTED:
            a.p4 = self.w
            a.p5 = self.total
            _launch[OP_MLP_VALW_PART](ex, step, a, self.cols * nb)
        else:
            _launch[OP_MLP_VAL_PART](ex, step, a, self.cols * nb)
        var f = Args()
        f.p0 = self.parts
        f.p1 = dst
        f.i0 = over
        f.i1 = nb
        _launch[OP_MLP_VAL_FOLD](ex, step, f, self.cols)

    def read_sums[E: Exec, //, WIDE: Bool = False](mut self, mut ex: E, src: FP) raises:
        """The `cols` words at `src` into `words` (a WIDE form's 64-bit words into `wide`): one wait, one read-back."""
        ex.sync()
        comptime if WIDE:
            ex.download(FP(unsafe_from_address=Int(self.wide.unsafe_ptr())), src, self.cols * 2)
        else:
            ex.download(FP(unsafe_from_address=Int(self.words.unsafe_ptr())), src, self.cols)

    def prepare[E: Exec, S: MLPStep, //, WEIGHTED: Bool = False](
        mut self, mut ex: E, mut step: S, regression: Bool,
    ) raises:
        """A regressor's denominators, once a fit (the held-out targets do not change)."""
        if not regression:
            return
        var means = ex.alloc(self.cols * S.WORDS)
        self.sum_into[WEIGHTED](ex, step, MLP_VAL_SUM, dummy_ptr(), means, 0 if WEIGHTED else self.n)
        self.sum_into[WEIGHTED](ex, step, MLP_VAL_DEV, means, self.sums, 0)
        self.read_sums[S.WIDE](ex, self.sums)
        comptime if S.WIDE:
            self.wide_den = self.wide.copy()
        else:
            self.den = self.words.copy()

    def hit_share[WEIGHTED: Bool](self, hits: Float64) -> Float64:
        """The accuracy of a hits' sum: over the rows, or over the weights' sum (0: the one NaN word)."""
        comptime if WEIGHTED:
            return nan_f64() if self.weight_sum == 0.0 else hits / self.weight_sum
        else:
            return hits / Float64(self.n)

    def score[E: Exec, S: MLPStep, //, WEIGHTED: Bool = False](
        mut self, mut ex: E, mut step: S, net: MLPNet, P: FP,
    ) raises -> Float64:
        """scikit-learn's `score` of the parameters P on the held-out rows, an epoch's end: the forward pass by chunks
        (the predict's launches, in the fit's own form `step`: MLPStep), the sums, one read-back of `cols` words. The
        accuracy hits / n, or R^2 averaged over
        the outputs (1 - num / den; den 0: 1 for a perfect fit, else 0), in float64 divisions and sums of the float32
        words (of the binary64 words for a WIDE form: lane w972). NaN when a prediction of the regressor is not finite
        (its sum is not)."""
        var L = net.n_layers()
        var b0 = 0
        while b0 < self.n:  # driver-loop: over the held-out rows' chunks
            var B = min(MLP_VAL_CHUNK, self.n - b0)
            self.acts[0] = self.x.unsafe_offset(b0 * net.sizes[0] * S.WORDS)
            self.acts[L] = self.pred.unsafe_offset(b0 * self.outputs * S.WORDS)
            step.forward(ex, net, P, self.acts, B)
            b0 += B
        comptime if S.WIDE:
            var regression = len(self.wide_den) > 0
            self.sum_into[WEIGHTED](ex, step, MLP_VAL_RES if regression else self.hits, dummy_ptr(), self.sums, 0)
            self.read_sums[True](ex, self.sums)
            if not regression:
                return self.hit_share[WEIGHTED](self.wide[0])
            var total = Float64(0.0)
            for j in range(self.cols):  # small-loop(the outputs)
                var num = self.wide[j]
                var den = self.wide_den[j]
                if not (num - num == 0.0):
                    return nan_f64()  # a prediction is not finite (its sum is an infinity or a NaN): the one NaN word
                if den == 0.0:
                    total += 1.0 if num == 0.0 else 0.0
                else:
                    total += 1.0 - num / den
            return total / Float64(self.cols)
        else:
            var regression = len(self.den) > 0
            self.sum_into[WEIGHTED](ex, step, MLP_VAL_RES if regression else self.hits, dummy_ptr(), self.sums, 0)
            self.read_sums(ex, self.sums)
            if not regression:
                return self.hit_share[WEIGHTED](Float64(self.words[0]))
            var total = Float64(0.0)
            for j in range(self.cols):  # small-loop(the outputs)
                var num = Float64(self.words[j])
                var den = Float64(self.den[j])
                if not (num < 1.0e39):
                    # a prediction is not finite (no float32 sum reaches 1e39): the one NaN word, never inf - inf, whose
                    # sign differs between an x86 and an arm64 host (the score is published: validation_scores_)
                    return nan_f64()
                if den == 0.0:
                    total += 1.0 if num == 0.0 else 0.0
                else:
                    total += 1.0 - num / den
            return total / Float64(self.cols)


def mlp_fit[E: Exec, //, EARLY: Bool = False](
    mut ex: E, net: MLPNet, X: FP, Y: FP, N_rows: Int, Pio: FP, curve: FP,
    loss_kind: Int, solver: Int, lr_sched: Int, nesterov: Bool, batch: Int, max_iter: Int,
    shuffle: Bool, seed: UInt64, n_iter_no_change: Int,
    lr_init: Float32, b1: Float32, b2: Float32, eps: Float32, momentum: Float32,
    power_t: Float64, alpha: Float32, tol: Float64, y_codes: Int = 0, loop_words: Int = 0,
    x_device: Bool = False, progress_address: Int = 0, previous_moments: Int = 0,
    next_moments: Int = 0, previous_order: Int = 0, next_order: Int = 0,
    n_val: Int = 0, val_order: Int = 0, val_scores: Int = 0,
) raises -> Int:
    """The float32 fit: `mlp_fit_step` (below, which has the arguments' meaning) in the float32 form `MLPStepF32`.
    The name and the signature every caller had before the seam (lane w951); once per fit."""
    var step = MLPStepF32()
    return mlp_fit_step[EARLY](
        ex, step, net, X, Y, N_rows, Pio, curve, loss_kind, solver, lr_sched, nesterov, batch, max_iter, shuffle, seed,
        n_iter_no_change, lr_init, b1, b2, eps, momentum, power_t, alpha, tol, y_codes, loop_words, x_device,
        progress_address, previous_moments, next_moments, previous_order, next_order, n_val, val_order, val_scores,
    )


def load_target[E: Exec, S: MLPStep, //](
    mut ex: E, mut step: S, Y: FP, N_rows: Int, O: Int, YW: Int, y_codes: Int, expand: Bool, on_device: Bool = False,
) raises -> FP:
    """The target on the executor, N_rows x YW elements, once a fit (`mlp_fit_step`'s `y_codes` and THE STORED TARGET
    WIDTH there): one body for the epoch loop and for sequence/mlp_lbfgs.mojo. `on_device` (lane w1108): `Y` is this
    executor's own memory (a hand-off y the member store took), read in place and never freed here, as `load_reals` reads
    an X there."""
    var coded = y_codes == 1 or (y_codes == 2 and O == 1)
    comptime if not S.WIDE:
        if on_device and not coded:
            return Y
    var dY = ex.alloc_unfilled(N_rows * YW * S.WORDS)  # (each branch below writes it whole)
    if coded:
        var dC = Y
        if not on_device:
            dC = ex.alloc_unfilled(N_rows)
            ex.upload(dC, Y, N_rows)
        var oh = Args()
        oh.p0 = dC
        oh.p1 = dY
        oh.i0 = YW
        oh.i1 = 1 if (y_codes == 2 or expand) else 0
        _launch[OP_ONE_HOT](ex, step, oh, N_rows * YW)
    else:
        comptime if S.WIDE:
            # a float target: the float32 words uploaded, then widened exactly into dY (one launch, once a fit)
            var y32 = Y
            if not on_device:
                y32 = ex.alloc_unfilled(N_rows * O)
                ex.upload(y32, Y, N_rows * O)
            var wy = Args()
            wy.p0 = y32
            wy.p1 = dY
            step.launch_wide[MLP_WIDE_WIDEN](ex, wy, N_rows * O)
            if not on_device:
                ex.free(y32)  # (the queued launch that reads it still runs first)
        else:
            ex.upload(dY, Y, N_rows * O)
    return dY


def mlp_fit_step[E: Exec, S: MLPStep, //, EARLY: Bool = False, GENERAL: Bool = False](
    mut ex: E, mut step: S, net: MLPNet, X: FP, Y: FP, N_rows: Int, Pio: FP, curve: FP,
    loss_kind: Int, solver: Int, lr_sched: Int, nesterov: Bool, batch: Int, max_iter: Int,
    shuffle: Bool, seed: UInt64, n_iter_no_change: Int,
    lr_init: Float32, b1: Float32, b2: Float32, eps: Float32, momentum: Float32,
    power_t: Float64, alpha: Float32, tol: Float64, y_codes: Int = 0, loop_words: Int = 0,
    x_device: Bool = False, progress_address: Int = 0, previous_moments: Int = 0,
    next_moments: Int = 0, previous_order: Int = 0, next_order: Int = 0,
    n_val: Int = 0, val_order: Int = 0, val_scores: Int = 0, weights: Optional[FP] = None, y_device: Bool = False,
) raises -> Int:
    """THE FIT, in the form `step` (MLPStep: the layer products of each batch's forward and backward and of the
    held-out score; everything else below is one loop for every form).
    Returns n_iter; curve[0:n_iter] is the epoch loss (float32 of the
    float64 accumulation; under MLP_EPOCH_DEV the float32 fold of
    `op_mlp_epoch_loss`). `y_codes` (cpu2-l11-neural): 0, `Y` is the
    dense (N, O) target; 1, `Y` holds N int32 class codes and the (N, O)
    one-hot target is built on the executor (`OP_ONE_HOT`); 2 (O = 1), the
    codes themselves as the float target. Not in host NumPy either way.
    `loop_words` (lane alm-neural, 2026-11-24): the address of the
    `FitLoop` words (sequence/fit_loop_words.mojo), or 0. The loop region
    is the epoch loop below: the clock is read once before epoch 0's first
    launch (after the uploads and allocations) and once when the loop ends;
    every epoch already ends on `ex.sync()` and its loss readback, so the
    last epoch's work is done there (no synchronization added, nothing
    inside the loop); its iterations are the epochs run (`n_iter`).
    EARLY STOPPING (lane w698; scikit-learn's `_fit_stochastic` with
    early_stopping): `EARLY` (compile time, chosen once per fit) with
    `n_val` > 0 held-out rows, `val_order` the address of
    the N_rows float32 order words [training rows | held-out rows]. Both
    parts are gathered once, before the loop, so the loop below runs on the
    N = N_rows - n_val training rows with the statements every fit runs;
    each epoch's end then scores the held-out rows (`MLPHoldout.score`), the
    score decides the patience (below the best + tol: no improvement), the
    best epoch's parameters are kept on the executor and returned (the
    start's when no epoch had a score: every one NaN); the checkpoint's
    moments and counters are the last epoch's, as scikit-learn's optimizer
    keeps them, so a partial_fit continues from both. `val_scores`: max_iter
    float64 words, the epochs' scores. The default instantiation compiles
    none of it.
    A WIDE FORM (lane w972; the note above trait MLPStep; operand_format='float64'): `Pio`, `curve`, the previous and
    the next moments are 64-bit words (S.WORDS float32 words an element); `X` and a float `Y` are float32 words, widened
    exactly on the executor; the form holds the eight float64 hyperparameters itself (`wide_reals`), and the float32
    ones of this signature are not read by its launches.
    THE GENERAL VARIANT (lane w987; compile time, chosen once a fit; the default instantiation compiles none of it):
    loss_kind LOSS_POISSON with the output activation ACT_EXP, and `weights`, the host's N_rows float32 sample
    weights (None: every row alike), by scikit-learn's rules (sequence/mlp.mojo, the section of that name): a batch's loss and
    gradients over its weights' sum, an epoch's loss the batches' losses by their row counts, a weighted held-out score.
    A batch whose weights sum to zero is refused in scikit-learn's words at the end of its epoch.
    A CONTINUED FIT (`progress_address` with epochs > 0: partial_fit, or a warm start, whose record the member hands with
    the optimizer's rate and powers renewed and no previous moments) with EARLY reads the best held-out score so far in
    val_scores[0]; its parameters are the ones handed in."""
    # the loop is the `identical` form's for a WIDE form in every build (the note above trait MLPStep); for every other
    # form these are MLP_EPOCH_DEV and MLP_LOSSBLOCK themselves
    comptime EPOCH_DEV = MLP_EPOCH_DEV or S.WIDE
    comptime LOSSBLOCK = MLP_LOSSBLOCK or S.WIDE or GENERAL
    var N = N_rows
    comptime if EARLY:
        N = N_rows - n_val
    # TOMBSTONE: MOJOLEARN_AUTOGRAD_MLP_OFF (DELETED-superseded) deleted 2026-10-19 by 6784245b2; code recoverable at 6784245b2^.
    # Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_MLP_OFF.patch
    # The removed refusal lives here, not in core/six_lane_experiment_guards.mojo: a core line rebuilds 76 bindings (rebuild fence).
    comptime assert not is_defined["MOJOLEARN_AUTOGRAD_MLP_OFF"](), "removed 2026-10-19 (lane/del-mlp, 6784245b2): AUTOGRAD_MLP_OFF (the hand-assembled MLP backward) was superseded by the tape: same 48 check digests on host, Metal, NVIDIA and AMD; HIGGS 1M (256,) b512 hand -> fused tape NV 0.476 -> 0.526 s, AMD 0.408 -> 0.366 s, digest 8f410a4ae2d620af on both arms; recoverable at 6784245b2^"
    var L = net.n_layers()
    var D = net.sizes[0]
    var O = net.sizes[L]
    var np_ = net.n_params()
    var bs = batch if batch < N else N
    # Lane vdf-scope-neural: `x_device`, X is already this executor's
    # memory (a fold's rows the member store took on the device,
    # sequence/seq_member_store.mojo), read in place as the resident
    # parameters are: the same words, no upload. Read only (the shuffle
    # gathers into Xp), never freed here.
    var dX = load_reals(ex, step, X, N_rows * D, x_device)
    # THE STORED TARGET WIDTH (lane audit-tfix4, 2026-12-06; autograd/model.mojo model_fit's rule): a classifier's
    # one-hot rows (y_codes 1, O classes) were made for the whole fit once, N x O words on the device; the fit now
    # keeps the N codes as float values (YW = 1, OP_ONE_HOT's i1 = 1 words) and expands each batch's gathered codes to
    # its (B, O) rows in one OP_ONE_HOT launch (i1 = 2): memory N x O -> N + bs x O, one launch a batch more, the same
    # 0/1 words in the same rows (bits unchanged on every column).
    # LOOP-NEURAL (2026-12-06): only when the whole fit's one-hot rows would pass the gather-epoch memory rule
    # (gather_epoch_fits(N, O): N x O float32 words over GATHER_EPOCH_MAX_BYTES, 1 GiB). Below it the fit makes them
    # once, as at f2ed0dbf1e, so a classifier batch pays no extra launch; the per-batch launch is the price only of the
    # fits whose one-hot rows are too big to keep (the 16 GB case above). A memory rule, not a shape rule.
    var expand = y_codes == 1 and O > 1 and not gather_epoch_fits(N_rows, O * S.WORDS)
    var YW = 1 if expand else O
    var dY = load_target(ex, step, Y, N_rows, O, YW, y_codes, expand, y_device)
    var P = ex.alloc_unfilled(np_ * S.WORDS)
    ex.upload(P, Pio, np_ * S.WORDS)
    # SAMPLE WEIGHTS (GENERAL; the note in the docstring): every row's, then an epoch's in its order, and a word a batch
    # for the batches' sums
    var weighted = False
    var dW = dummy_ptr()
    var Wp = dummy_ptr()
    var wsums = dummy_ptr()
    var backward_alpha = alpha
    comptime if GENERAL:
        if weights:
            weighted = True
            dW = load_reals(ex, step, weights.value(), N_rows, False)
            wsums = ex.alloc(((N + bs - 1) // bs) * S.WORDS)
            backward_alpha = Float32(0.0)  # the L2 gradient is added over the weights' sum (`_l2_over_sum`)
            step.wide_l2(True, False)
    # EARLY STOPPING: the two parts on the executor, the held-out score's storage and the best epoch's parameters
    # (np_ words, the start's until an epoch is the best: scikit-learn's _best_coefs)
    var held = List[MLPHoldout]()
    var Pbest = dummy_ptr()
    var best_score = -inf[DType.float64]()
    comptime if EARLY:
        Pbest = ex.alloc_unfilled(np_ * S.WORDS)
        ex.upload(Pbest, Pio, np_ * S.WORDS)
        var dorder = ex.alloc_unfilled(N_rows)
        ex.upload(dorder, FP(unsafe_from_address=val_order), N_rows)
        var tX = ex.alloc_unfilled(N * D * S.WORDS)
        var tY = ex.alloc_unfilled(N * YW * S.WORDS)
        var regression = loss_kind == LOSS_SQUARED or loss_kind == LOSS_POISSON  # (its score is R^2 for either loss)
        held.append(MLPHoldout(ex, net, n_val, YW, regression, S.WORDS))
        _gather_pair(ex, step, dX, dY, dorder, 0, N, D, YW, tX, tY)
        _gather_pair(ex, step, dX, dY, dorder, N, n_val, D, YW, held[0].x, held[0].y)
        comptime if GENERAL:
            if weighted:
                var tW = ex.alloc_unfilled(N * S.WORDS)
                _gather_column(ex, step, dW, dorder, 0, N, tW)
                held[0].take_weights(ex, step, dW, dorder, N)
                held[0].prepare[True](ex, step, regression)
                dW = tW
            else:
                held[0].prepare(ex, step, regression)
        else:
            held[0].prepare(ex, step, regression)
        dX = tX
        dY = tY
    var Gr = ex.alloc(np_ * S.WORDS)
    # TOMBSTONE: MOJOLEARN_AUTOGRAD_OPTIM (promoted: the executor optimizer is the trainers' one update; the hand arm deleted) deleted 2026-11-08 by 75825f479c; code recoverable at c3b7dc42e6^.
    # Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPTIM.patch
    # Restored 2026-11-09 (lane r2-restore-unmeasured-defaults): the hand OP_OPT state s1, s2, s3 is the default.
    # TOMBSTONE: MOJOLEARN_AUTOGRAD_OPTIM (decided B arm, the executor optimizer step_lr; L40S ba08dac006 gru/lstm/mlp/rnn fit B 0.99-1.01x, same speed) deleted 2026-11-17 by lane/fb12-loser-arms; code recoverable at 2203db7094.
    # Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPTIM.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.
    # (lane w1359: the slots the solver's body reads, `op_opt_with`: SGD has the one, no solver here the third)
    var s1 = ex.alloc(np_ * S.WORDS)
    var s2 = s1  # (a slot no body reads names live storage)
    if solver == SOLVER_ADAM:
        s2 = ex.alloc(np_ * S.WORDS)
    if previous_moments:
        var saved = FP(unsafe_from_address=previous_moments)
        ex.upload(s1, saved, np_ * S.WORDS)
        if solver == SOLVER_ADAM:
            ex.upload(s2, saved.unsafe_offset(np_ * S.WORDS), np_ * S.WORDS)
    var acts = List[FP]()
    var tape = Tape()
    var tape_logits = Tensor(0, 0, -1)
    # AN UNSHUFFLED FIT ON THE DEVICE ORDER (lane w1359): every epoch's order is the rows as they lie, so a batch reads its
    # rows of X, y and the weights in place: no order words, no permuted copy, no gather. Every consumer loads a word as
    # the gather did (`ld`), and a batch's rows are only read (the predict reads X so too). A form whose layer products
    # read the rows' words as they are (S.RAW_ROWS: a pack takes its scale from them) gets the gather's words, a subnormal
    # flushed: once, in the fit's own copy of X; an X that is another owner's memory is gathered, never written. (EARLY:
    # the training rows were gathered above.)
    var in_place = False
    comptime if EPOCH_DEV:
        in_place = not shuffle
        comptime if S.RAW_ROWS and not EARLY:
            if in_place and x_device:
                in_place = False
            elif in_place:
                flush_rows(ex, dX, N * D)
    # Lane ag-pass5-composed (PASS5_IDEAS idea 6), AUTOGRAD_GATHER_EPOCH: when
    # the permuted copy of X and y fits (autograd/data.mojo
    # gather_epoch_fits, a memory rule), one gather per epoch writes it and
    # each batch reads its rows as a contiguous slice: acts[0] and yb point
    # into the copy. The same words (op_gather_rows either way).
    var epoch_gather = in_place
    var Xp = dX
    var Yp = dY
    comptime if AUTOGRAD_GATHER_EPOCH:
        if not in_place and gather_epoch_fits(N, (D + YW) * S.WORDS):
            epoch_gather = True
            Xp = ex.alloc_unfilled(N * D * S.WORDS)
            Yp = ex.alloc_unfilled(N * YW * S.WORDS)
    comptime if GENERAL:
        if weighted:
            Wp = dW
            if not in_place:
                Wp = ex.alloc_unfilled(N * S.WORDS)
    # (slot 0 is a batch's rows: a slice of Xp when `epoch_gather`, set a batch below)
    acts.append(Xp)
    if not epoch_gather:
        acts[0] = ex.alloc_unfilled(bs * D * S.WORDS)
    for i in range(1, L + 1):  # driver-loop: over layers
        acts.append(ex.alloc(bs * net.sizes[i] * S.WORDS))
    # the gradient seed p - y at the logits (OP_MLP_ROWLOSS / the loss block)
    var dlogits = ex.alloc(bs * O * S.WORDS)
    var yb = Yp  # (as slot 0: a batch's targets, a slice of Yp unless they are gathered or expanded here)
    if expand or not epoch_gather:
        yb = ex.alloc_unfilled(bs * O * S.WORDS)
    var yc = dummy_ptr()  # an expanded fit's batch codes (THE STORED TARGET WIDTH)
    if expand and not epoch_gather:
        yc = ex.alloc_unfilled(bs * S.WORDS)
    var rowloss = ex.alloc(bs * S.WORDS)
    var l2 = ex.alloc(L * S.WORDS)
    var n_batches = (N + bs - 1) // bs
    var dloss = ex.alloc(n_batches * S.WORDS)
    var didx = dummy_ptr()
    if not in_place:
        didx = ex.alloc_unfilled(N)
    # MLP_LOSSBLOCK: the loss block's L2, row and epoch block partials
    var lb_l2parts = ex.alloc((mlp_lb_l2_parts(net) if LOSSBLOCK else 1) * S.WORDS)
    var lb_rowparts = ex.alloc((mlp_lb_row_parts(bs) if LOSSBLOCK else 1) * S.WORDS)
    var lb_epochparts = ex.alloc((mlp_lb_row_parts(n_batches) if LOSSBLOCK else 1) * S.WORDS)
    # TOMBSTONE: MOJOLEARN_AUTOGRAD_LOSS (opt-in arm, no A/B; the default reported-loss folds kept) deleted 2026-11-08 by dbab55bea7; code recoverable at c3b7dc42e6^.
    # Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_LOSS.patch
    # MLP_EPOCH_DEV: the epoch losses stay on the executor, one word read back
    var dcurve = ex.alloc((max_iter if EPOCH_DEV else 1) * S.WORDS)
    var loss_word = List[Float32](length=1, fill=Float32(0.0))
    # a WIDE form's epoch loss, read back as one 64-bit word (no word for any other form)
    var loss_wide = List[Float64](length=1 if S.WIDE else 0, fill=0.0)
    var perm = List[Float32]()  # (the host walk's order words: none under EPOCH_DEV, which makes its order on the executor)
    comptime if not EPOCH_DEV:
        perm.reserve(N)
        for i in range(N):
            perm.append(Float32(i))
        if previous_order:
            unsafe_memcpy(dest=perm.unsafe_ptr(), src=FP(unsafe_from_address=previous_order), count=N)
    var rng = SplitMix(seed)
    var host_loss = List[Float32](length=n_batches, fill=Float32(0.0))
    var best = Float64(1.0e308)
    var no_imp = 0
    var lr = lr_init
    var updates = 0  # the optimizer's updates so far (Adam's t)
    var t_samples = 0
    var first_epoch = 0
    var progress = MutPointer[MLPProgress, MutUntrackedOrigin](unsafe_from_address=progress_address)
    # the epochs' validation scores, the caller's words (an EARLY fit's only: never read or written by another)
    var scores_out = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=val_scores)
    if progress_address and progress[].epochs:
        first_epoch = Int(progress[].epochs)
        t_samples = Int(progress[].samples)
        no_imp = Int(progress[].no_improvement)
        lr = Float32(progress[].rate)
        updates = Int(progress[].updates)
        comptime if S.WIDE:
            step.wide_resume(progress[].rate, updates)
        best = progress[].best
        rng.s = progress[].shuffle_rng
        comptime if EARLY:
            best_score = scores_out[unsafe_offset=0]
    var n_iter = 0
    var half_alpha = ftz(identical_mul(Float32(0.5), alpha))  # the reported loss's L2 factor
    # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
    # clock, outside the loop, so the loop region holds loop work only
    ex.sync()
    var loop_start = fit_loop_start()
    for it in range(max_iter):
        comptime if EPOCH_DEV:
            # (the epoch's order is float32 row numbers in every form: integers, the executor's own launch)
            if shuffle:
                ex.launch[OP_MLP_PERM](mlp_perm_args(N, mlp_epoch_key(seed, first_epoch + it), didx), N)
            comptime if S.RAW_ROWS:
                if it == 0 and not shuffle and not in_place:  # (the rows as they lie, for the gathers: `in_place`'s note)
                    epoch_order(ex, False, seed, 0, N, didx)
        else:
            # (the order changes only when shuffling: an unshuffled fit keeps epoch 0's words)
            if shuffle:
                fisher_yates(rng, perm)
            if shuffle or it == 0:
                ex.upload(didx, FP(unsafe_from_address=Int(perm.unsafe_ptr())), N)
        comptime if AUTOGRAD_GATHER_EPOCH:
            # the order changes only when shuffling: an unshuffled fit keeps epoch 0's copy
            if epoch_gather and not in_place and (shuffle or it == 0):
                comptime if S.WIDE:
                    # (`gather_epoch`'s one launch, its two-gather form over the whole epoch, in the form's word)
                    _gather_pair(ex, step, dX, dY, didx, 0, N, D, YW, Xp, Yp)
                else:
                    gather_epoch(ex, dX, dY, didx, N, D, YW, Xp, Yp)
        comptime if GENERAL:
            if weighted and not in_place and (shuffle or it == 0):
                _gather_column(ex, step, dW, didx, 0, N, Wp)
        for bi in range(n_batches):
            var off = bi * bs
            var B = bs if off + bs <= N else N - off
            var codes_at = yc
            if epoch_gather:
                acts[0] = Xp.unsafe_offset(off * D * S.WORDS)
                if expand:
                    codes_at = Yp.unsafe_offset(off * S.WORDS)
                else:
                    yb = Yp.unsafe_offset(off * O * S.WORDS)
            else:
                # X and y rows in one launch (apple2; the same copies; an expanded fit's codes into yc)
                var gx = Args()
                gx.p0 = dX
                gx.p1 = didx
                gx.p2 = acts[0]
                gx.p3 = dY
                gx.p4 = yb
                if expand:  # an if, never a pointer ternary
                    gx.p4 = yc
                gx.i0 = B
                gx.i1 = D
                gx.i2 = off
                gx.i3 = YW
                _launch[OP_GATHER_ROWS](ex, step, gx, B * (D + YW))
            if expand:
                # the batch's (B, O) one-hot rows from its gathered codes (float values), one launch
                var bo = Args()
                bo.p0 = codes_at
                bo.p1 = yb
                bo.i0 = O
                bo.i1 = 2
                _launch[OP_ONE_HOT](ex, step, bo, B * O)
            # TOMBSTONE: MOJOLEARN_AUTOGRAD_MLP_OFF (DELETED-superseded) deleted 2026-10-19 by 6784245b2; code recoverable at 6784245b2^.
            # Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_MLP_OFF.patch
            tape_logits = step.train_forward(tape, ex, net, P, Gr, acts, B, backward_alpha)
            comptime if GENERAL:
                # the output's exponential where the loss is the Poisson one; the loss block of any loss, a weighted
                # batch's weights applied to it over their sum
                step.train_link(ex, net, acts, B)
                if weighted:
                    _sum_column(ex, step, Wp.unsafe_offset(off * S.WORDS), B, lb_rowparts, wsums.unsafe_offset(bi * S.WORDS))
                _loss_block_general(
                    ex, step, net, P, acts[L], yb, dlogits, lb_rowparts, lb_l2parts, l2, dloss, bi, B, loss_kind,
                    half_alpha, rowloss, weighted, Wp.unsafe_offset(off * S.WORDS),
                    wsums.unsafe_offset(bi * S.WORDS), B,
                )
            elif LOSSBLOCK:
                # lane ag-pass3-lossblock: seed, row-loss and L2 sums and the
                # batch loss in 2 launches (was 5; sequence/mlp.mojo's
                # loss-section comment). FAST: below.
                # lane ag-pass5-loss (MLP_LB_ROWS): row losses one thread per
                # row into rowloss, 3 launches, the same bits.
                comptime if S.WIDE:
                    # the rows form, in the form's word (its launch of the batch loss reads 0.5 alpha from the
                    # form's own float64 word: the float32 one given here is not read)
                    _mlp_loss_block_rows(
                        ex, step, net, P, acts[L], yb, dlogits, lb_rowparts, lb_l2parts, l2, dloss, bi, B, loss_kind,
                        Float32(0.0), rowloss,
                    )
                else:
                    mlp_loss_block(
                        ex, net, P, acts[L], yb, dlogits, lb_rowparts, lb_l2parts, l2, dloss, bi, B, loss_kind,
                        half_alpha, rowloss,
                    )
            else:
                var a = Args()
                a.p0 = acts[L]
                a.p1 = yb
                a.p2 = dlogits
                a.p3 = rowloss
                a.i0 = loss_kind
                a.i1 = O
                ex.launch[OP_MLP_ROWLOSS](a, B)
                if L <= 4:
                    # every layer's ||W||^2 in one launch, a thread each (apple2)
                    var q = Args()
                    q.p0 = P
                    q.p1 = l2
                    q.i2 = L
                    for i in range(L):
                        var o_ = net.w_off(i)
                        var c_ = net.sizes[i] * net.sizes[i + 1]
                        if i == 0:
                            q.i4 = o_
                            q.i5 = c_
                        elif i == 1:
                            q.i6 = o_
                            q.i7 = c_
                        elif i == 2:
                            q.i8 = o_
                            q.i9 = c_
                        else:
                            q.i10 = o_
                            q.i11 = c_
                    ex.launch[OP_SUMSQ](q, L)
                else:
                    for i in range(L):
                        var q = Args()
                        q.p0 = P.unsafe_offset(net.w_off(i))
                        q.p1 = l2
                        q.i0 = i
                        q.i1 = net.sizes[i] * net.sizes[i + 1]
                        ex.launch[OP_SUMSQ](q, 1)
                var bl = Args()
                bl.p0 = rowloss
                bl.p1 = l2
                bl.p2 = dloss
                bl.i0 = bi
                bl.i1 = B
                bl.i2 = O
                bl.i3 = L
                bl.i4 = loss_kind
                bl.f0 = half_alpha
                ex.launch[OP_MLP_BLOSS](bl, 1)
            # TOMBSTONE: MOJOLEARN_AUTOGRAD_MLP_OFF (DELETED-superseded) deleted 2026-10-19 by 6784245b2; code recoverable at 6784245b2^.
            # Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_MLP_OFF.patch
            step.train_backward(tape, ex, net, tape_logits, dlogits, P, Gr, acts, B, backward_alpha)
            comptime if GENERAL:
                if weighted:
                    _l2_over_sum(ex, step, net, P, Gr, wsums.unsafe_offset(bi * S.WORDS), alpha)
            # TOMBSTONE: MOJOLEARN_AUTOGRAD_OPTIM (promoted: the executor optimizer is the trainers' one update; the hand arm deleted) deleted 2026-11-08 by 75825f479c; code recoverable at c3b7dc42e6^.
            # Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPTIM.patch
            # Restored 2026-11-09 (lane r2-restore-unmeasured-defaults): the hand OP_OPT launch is the default.
            # TOMBSTONE: MOJOLEARN_AUTOGRAD_OPTIM (decided B arm, the executor optimizer step_lr; L40S ba08dac006 gru/lstm/mlp/rnn fit B 0.99-1.01x, same speed) deleted 2026-11-17 by lane/fb12-loser-arms; code recoverable at 2203db7094.
            # Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPTIM.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.
            var o = Args()
            o.p0 = P
            o.p1 = Gr
            o.p2 = s1
            o.p3 = s2
            o.p4 = s1
            comptime if S.WIDE:
                # the form's launch advances its own float64 powers of beta_1 and beta_2 and reads its own rate
                # (`MLPStep.wide_*`); the slots say which update and whether Nesterov's
                o.i0 = OPT_SK_ADAM if solver == SOLVER_ADAM else OPT_SK_SGD
                o.i2 = 1 if nesterov else 0
                step.launch_wide[OP_OPT](ex, o, np_)
                updates += 1
            else:
                if solver == SOLVER_ADAM:
                    updates += 1
                    o.i0 = OPT_SK_ADAM
                    o.f1 = b1
                    o.f2 = b2
                    o.f3 = eps
                    # the power of t is the optimizer's identity contract (training/IDENTICAL_OPTIMIZER_CONTRACT.md 5.1: a step's correction depends on t alone, so a fit, a hand-stepped optimizer and a resumed checkpoint give the same words); its cost is host scalar products only (about 2 log2 t a step), no launch, read or allocation
                    o.f5 = ftz(identical_div(
                        ftz(identical_mul(lr, ftz(identical_sqrt(Float32(1.0) - torch_beta_power(b2, updates))))),
                        Float32(1.0) - torch_beta_power(b1, updates)))
                else:
                    o.i0 = OPT_SK_SGD
                    o.i2 = 1 if nesterov else 0
                    o.f0 = lr
                    o.f1 = momentum
                ex.launch[OP_OPT](o, np_)
        var loss: Float64
        comptime if EPOCH_DEV:
            # the epoch loss as a blocked fold (2 launches, chains ~sqrt(n_batches));
            # MLP_EPOCH_DEV and MLP_LOSSBLOCK are both IDENTICAL
            _mlp_epoch_loss_block(ex, step, dloss, lb_epochparts, dcurve, n_batches, bs, N, it)
            # (the download is the epoch's one wait)
            comptime if S.WIDE:
                # one 64-bit word read back; the curve is float64 words
                ex.download(FP(unsafe_from_address=Int(loss_wide.unsafe_ptr())), dcurve.unsafe_offset(it * S.WORDS), S.WORDS)
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(curve))[unsafe_offset=it] = loss_wide[0]
                loss = loss_wide[0]
            else:
                ex.download(FP(unsafe_from_address=Int(loss_word.unsafe_ptr())), dcurve.unsafe_offset(it), 1)
                curve.unsafe_store(it, loss_word[0])
                loss = Float64(loss_word[0])
        else:
            ex.download(FP(unsafe_from_address=Int(host_loss.unsafe_ptr())), dloss, n_batches)
            var acc = Float64(0.0)
            for bi in range(n_batches):
                var off = bi * bs
                var B = bs if off + bs <= N else N - off
                acc += Float64(host_loss[bi]) * Float64(B)
            loss = acc / Float64(N)
            curve.unsafe_store(it, Float32(loss))
        comptime if GENERAL:
            if weighted and loss != loss:
                refuse_zero_sums(ex, step, wsums, n_batches)
        n_iter = it + 1
        t_samples += N
        comptime if EARLY:
            # early stopping (lane w698): the held-out score, scikit-learn's `_update_no_improvement_count`
            var score: Float64
            comptime if GENERAL:
                score = held[0].score[True](ex, step, net, P) if weighted else held[0].score(ex, step, net, P)
            else:
                score = held[0].score(ex, step, net, P)
            scores_out[unsafe_offset=it] = score
            if score < best_score + tol:
                no_imp += 1
            else:
                no_imp = 0
            if score > best_score:
                best_score = score
                var cp = Args()
                cp.p0 = P
                cp.p1 = Pbest
                _launch[OP_COPY](ex, step, cp, np_)
        else:
            if loss > best - tol:
                no_imp += 1
            else:
                no_imp = 0
        if loss < best:
            best = loss
        if solver == SOLVER_SGD and lr_sched == LR_INVSCALING:
            comptime if S.WIDE:
                step.wide_invscaling(t_samples + 1, power_t)
            else:
                lr = Float32(Float64(lr_init) / identical_pow64(Float64(t_samples + 1), power_t))
        if no_imp > n_iter_no_change:
            comptime if S.WIDE:
                if solver == SOLVER_SGD and lr_sched == LR_ADAPTIVE and step.wide_adaptive():
                    no_imp = 0
                else:
                    break
            else:
                if solver == SOLVER_SGD and lr_sched == LR_ADAPTIVE and lr > Float32(1e-6):
                    lr = ftz(identical_div(lr, Float32(5.0)))
                    no_imp = 0
                else:
                    break
    # the last epoch ended on its loss readback, which waits: the loop's work is done
    fit_loop_publish(loop_words, fit_loop_stop(loop_start, n_iter))
    # lane ag-fusion: return the tape's storage now, not at the end of ex
    tape.release(ex)
    comptime if EARLY:
        P = Pbest  # restore the best epoch's parameters (scikit-learn's _best_coefs)
    var finite = HomeReals(1)
    ask_nonfinite(ex, step, P, np_, finite)
    if progress_address:
        var saved = FP(unsafe_from_address=next_moments)
        ex.download_async(Pio, P, np_ * S.WORDS)
        ex.download_async(saved, s1, np_ * S.WORDS)
        if solver == SOLVER_ADAM:
            ex.download_async(saved.unsafe_offset(np_ * S.WORDS), s2, np_ * S.WORDS)
        ex.sync()
        comptime if not EPOCH_DEV:
            if next_order:
                unsafe_memcpy(dest=FP(unsafe_from_address=next_order), src=perm.unsafe_ptr(), count=N)
        comptime if S.WIDE:
            progress[] = MLPProgress(Int64(first_epoch + n_iter), Int64(t_samples), Int64(no_imp),
                                     Int64(seed), rng.s, step.wide_rate(), Float64(updates), 0.0, best)
        else:
            progress[] = MLPProgress(Int64(first_epoch + n_iter), Int64(t_samples), Int64(no_imp),
                                     Int64(seed), rng.s, Float64(lr), Float64(updates), 0.0, best)
    else:
        ex.download(Pio, P, np_ * S.WORDS)  # (its wait ends `ask_nonfinite`'s copy too)
    refuse_nonfinite[S.WIDE](finite)
    _ = perm^
    _ = host_loss^
    _ = loss_word^
    _ = loss_wide^
    return n_iter


# TOMBSTONE: MOJOLEARN_AUTOGRAD_PREDICT (folded in: the tape forward is the one predict path) deleted 2026-11-08 by c3b7dc42e6; code recoverable at c3b7dc42e6^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_PREDICT.patch
# The hand mlp_predict (the same chunking, copies and proba2 over the hand mlp_forward) is gone; mlp_predict below
# is the former mlp_predict_autograd under the public name.


def mlp_predict[E: Exec](mut ex: E, net: MLPNet, X: FP, N: Int, Pin: FP, dst: FP, chunk: Int,
                         proba2: Bool = False, resident: Bool = False, x_device: Bool = False) raises:
    """The float32 predict: `mlp_predict_step` (below) in the float32 form `MLPStepF32`. The name and the signature
    every caller had before the seam (lane w951); once per predict."""
    var step = MLPStepF32()
    mlp_predict_step(ex, step, net, X, N, Pin, dst, chunk, proba2, resident, x_device)


def mlp_predict_step[E: Exec, S: MLPStep](
    mut ex: E, mut step: S, net: MLPNet, X: FP, N: Int, Pin: FP, dst: FP, chunk: Int,
    proba2: Bool = False, resident: Bool = False, x_device: Bool = False, to: Int = 0,
) raises:
    """THE PREDICT, in the form `step` (MLPStep: each chunk's forward; for the float32 form, as before:)
    `to` (lane w1041): a hand-off slot's negative word: the answer stays on the device there as float32 words
    (a WIDE form's rounded once), `dst` unread; 0: host memory at `dst`. One compare a predict.
    The hand predict (RESTORED 2026-11-17, see the note above
    AUTOGRAD_PREDICT): each chunk of `chunk` rows runs mlp_forward, one
    OP_GEMM_EPI launch a layer (+ OP_SOFTMAX for a softmax output), reading
    its rows of the uploaded input and writing its rows of the output in
    place (no per-chunk copy). `proba2`
    (cpu2-l11-neural): a one-output logistic net writes the (N, 2)
    probability `[1 - p, p]` (`OP_PROBA2` on the executor). `resident`
    (perf3-seq-neural): `Pin` is already this executor's memory (the model's
    resident fitted block, sequence/perf3_seq_resident.mojo), read in place:
    no per-call allocation and upload of the parameters."""
    var L = net.n_layers()
    var D = net.sizes[0]
    var O = net.sizes[L]
    var bs = chunk if chunk < N else N
    # Lane vdf-scope-neural: `x_device` (see `mlp_fit`): X read in place.
    # A WIDE form (lane w972; the note above trait MLPStep): X is float32 words widened exactly on the executor; `Pin`
    # and `dst` are 64-bit words (S.WORDS float32 words an element).
    var dX = load_reals(ex, step, X, N * D, x_device)
    var P: FP
    if resident:
        P = Pin
    else:
        P = ex.alloc_unfilled(net.n_params() * S.WORDS)
        ex.upload(P, Pin, net.n_params() * S.WORDS)
    var dout = ex.alloc_unfilled(N * O * S.WORDS)  # (the chunks' last layers write every row)
    # Lane fx-percall-copies (2026-11-20): each chunk's first layer reads its rows of dX in place and its last
    # layer writes its rows of dout in place. Before, every chunk ran two device-to-device OP_COPY launches
    # (B x D floats in, B x O floats out) around the same forward, and held bs x (D + O) floats of staging.
    # Same products on the same values in the same order: no bits change. Only the hidden activations are
    # allocated; slots 0 and L of `acts` are re-pointed per chunk (two pointer stores, no allocation).
    var acts = List[FP]()
    acts.append(dX)
    for i in range(1, L):  # driver-loop: over hidden layers
        acts.append(ex.alloc_unfilled(bs * net.sizes[i] * S.WORDS))
    acts.append(dout)
    var b0 = 0
    while b0 < N:  # driver-loop: over prediction chunks
        var B = bs if b0 + bs <= N else N - b0
        acts[0] = dX.unsafe_offset(b0 * D * S.WORDS)
        acts[L] = dout.unsafe_offset(b0 * O * S.WORDS)
        step.forward(ex, net, P, acts, B)
        b0 += B
    if proba2 and O == 1:
        var two = ex.alloc_unfilled(N * 2 * S.WORDS)
        var q = Args()
        q.p0 = dout
        q.p1 = two
        _launch[OP_PROBA2](ex, step, q, N * 2)
        ex.sync()
        if to < 0:
            ex.leave(to, two, N * 2, LEAVE_ROUNDED if S.WIDE else LEAVE_CANON)
            return
        ex.download(dst, two, N * 2 * S.WORDS)
        # NAN_CANON_ON (default on; core/nan_canon.mojo):
        # the returned predictions' NaN words become the one canonical word,
        # on the device executor and on the host one alike (this function is
        # generic over both, so every column takes the same pass).
        # (a WIDE form's launches store the canonical word themselves: sequence/mlp_d64_ops.mojo)
        comptime if NAN_CANON_ON and not S.WIDE:
            _ = nan_canon_f32(dst, N * 2)
        return
    ex.sync()
    if to < 0:
        ex.leave(to, dout, N * O, LEAVE_ROUNDED if S.WIDE else LEAVE_CANON)
        return
    ex.download(dst, dout, N * O * S.WORDS)
    comptime if NAN_CANON_ON and not S.WIDE:
        _ = nan_canon_f32(dst, N * O)


# TOMBSTONE: MOJOLEARN_AUTOGRAD_PREDICT (DROPPED-slower: tape predict 1.04-1.06x on the four MLP infer cells, NV L40S 2026-11-18) deleted 2026-11-18 by lane/fb15-ab-verdicts; code recoverable at c989eb9222.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_PREDICT-2026-11-18.patch; record in docs/TOMBSTONES.md.
# mlp_predict_autograd (the tape forward in inference mode, chunk by chunk) is gone: see the verdict above
# AUTOGRAD_PREDICT's former place. The tape forward still trains every MLP (mlp_forward_autograd).
