# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# The tape trainers' one optimizer set (lane ag-optim, 2026-10-19).
#
# What it is: the recurrent trainer's OptConfig / opt_scalars / opt_step
# (sequence/recurrent.mojo) generalised to every kind the OP_OPT element
# body knows (sequence/ops.mojo::op_opt: torch SGD, Adam, AdamW, RMSprop,
# Adagrad, Lion, Adamax, NAdam and sklearn's Adam and SGD, the two the MLP
# trainer uses), with the moment buffers owned by the executor, a
# global-norm gradient clip and host learning-rate schedules.
#
# Why it does not import sequence.recurrent: rnn_fit and mlp_fit update through
# this module under -D MOJOLEARN_AUTOGRAD_OPTIM (promoted 2026-11-08 by lane
# x3-mlp-rnn-predict-on-tape with no measurement; the hand opt_step / OP_OPT
# launch is the default again since 2026-11-09, lane
# r2-restore-unmeasured-defaults, and this is the A/B arm), so
# sequence.recurrent imports it; this module
# imports only sequence.ops, sequence.exec_trait, checks.numerics,
# autograd.ops and autograd.composed_ops (sequence.ops and sequence.mlp). recurrent.mojo keeps its opt_scalars / opt_step for their
# other callers (autograd/model.mojo, sequence/opt_resident.mojo, sequence/ops_impl.mojo).
#
# Identity: the update is ONE OP_OPT launch over the flat parameter vector
# (the same element body every sequence trainer already runs) with the
# same host scalars computed the same way, so a trainer that moves onto
# this module issues the same launch with the same argument words and gets
# the same bits. The clip, when on, is the library's one clip_grad_norm_
# ("clip_grad_norm_, ONE ORDER" below): two launches for the coefficient,
# and the scale inside the update's launch.
from sequence.exec_trait import Exec
from sequence.ops import (
    FP,
    Args,
    dummy_ptr,
    OP_FILL,
    OP_OPT,
    OPT_ADAGRAD,
    OPT_ADAM,
    OPT_ADAMAX,
    OPT_ADAMW,
    OPT_LION,
    OPT_NADAM,
    OPT_RMSPROP,
    OPT_SGD,
    OPT_SK_ADAM,
    OPT_SK_SGD,
    add,
    ld,
    mul,
    op_opt,
    st,
)
from std.memory import bitcast
from autograd.ops import ag_fold_block
from autograd.composed_ops import OP_AGC_OPT_FINISH, AGC_FINISH_TENSORS, agc_set_bound
from checks.numerics import ftz, identical_cos, identical_div, identical_mul, identical_pow64, identical_sqrt
# lane w703a: the clip in the contract's order (its leaf rule, its fused step, LAMB's table readers)
from checks.numerics import identical_mul_add
from sequence.opt_torch_body import torch_adam_scalars, torch_beta_power  # lane w995: the one bias-correction rule
from sequence.opt_torch_scalars64 import torch_nadam_scalars
from core.gemm_contract_leaf import contract_leaf_size
from sequence.adafactor import lamb_seg_of, lamb_ti

# Lane ag-pass5-composed (2026-10-19, PASS5_IDEAS idea 5), default on: a
# trainer that finishes its raw gradients with OP_L2GRAD (weights: (g +
# alpha w) / divisor) and OP_DIVS (biases: g / divisor) before the step
# hands those ranges to launch_opt_finish / step_lr_finish instead, which
# run the finish and the update in ONE launch (autograd/composed_ops.mojo
# OP_AGC_OPT_FINISH). Bits: identical by construction (the same two bodies
# on the same words, stored, then op_opt on the stored word; the gradient
# vector ends holding the finished words, as before). Launches: 2 a
# parameter tensor pair fewer each step (the composed tape MLP: 4 a batch
# for one hidden layer).
# TOMBSTONE: MOJOLEARN_AUTOGRAD_OPT_FUSE_OFF (separate finish launches, arm A; old path, no A/B recorded) deleted
# 2026-11-15 by lane/expdel2-24-neural; code recoverable at 8535432c53.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPT_FUSE_OFF.patch
# (Sweep 2026-11-15: the AUTOGRAD_OPT_FUSE = True constant removed; nothing imports it.)

# Operation codes of this family, a range of their own clear of the tape's
# 1000..1010 (autograd/ops.mojo); sequence/dispatch.mojo routes the range
# and asserts it overlaps no other family.
# The clip ("clip_grad_norm_, ONE ORDER" below). A tensor in a buffer of its own: its leaves, then its norm into the
# step's cell. Every tensor of one flat gradient: all their leaves, then one thread that folds them.
comptime OP_AGO_SUMSQ_PART = 1110
comptime OP_AGO_NORM_ACC = 1111
comptime OP_AGO_CLIP_LEAF = 1112
comptime OP_AGO_CLIP_FOLD = 1113
comptime OP_AGO_FIRST = OP_AGO_SUMSQ_PART
comptime OP_AGO_LAST = OP_AGO_CLIP_FOLD

# (Lane w995 audit, 2026-12-28: OP_AGH_OPT_CLIP (2400), step_lr's one-tensor clip fused into the update, removed: every
# thread added the ~ sqrt(n) partials again, in an order no other clip takes, and nothing of the library reached it, for
# every optimizer that clips does so across its step's tensors (`optimizer_clips`). Never measured (docs/apple-fast/
# EXPERIMENTS.md, the CLIP_FUSE rows: no A/B run). Its code: this file at 3fd5b8a68c.)
# TOMBSTONE: MOJOLEARN_AUTOGRAD_OPT_CLIP_FUSE_OFF (the three clip launches before OP_OPT, arm A; old path, no A/B
# recorded) deleted 2026-11-15 by lane/expdel2-24-neural with clip_grad_norm and the AUTOGRAD_OPT_CLIP_FUSE alias;
# code recoverable at e770fd25b9.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPT_CLIP_FUSE_OFF.patch

# The pass-6 host lane's family (2400..; sequence/dispatch.mojo routes the
# range and asserts it overlaps no other family).
# Lane fx-ops-session-blocks (2026-11-19): the update of one tensor of a step
# that clips across its tensors (op_agh_opt_scaled below).
comptime OP_AGH_OPT_SCALED = 2401
comptime OP_AGH_FIRST = OP_AGH_OPT_SCALED
comptime OP_AGH_LAST = OP_AGH_OPT_SCALED

# torch.nn.utils.clip_grad_norm_: coef = max_norm / (total_norm + 1e-6)
# (the certified LM clip's clip_eps, training/checks/optimizer_contract.mojo).
comptime CLIP_EPS = Float32(1.0e-6)

# Learning-rate schedule kinds (LrSchedule.kind).
comptime SCHED_CONSTANT = 0
comptime SCHED_STEP = 1
comptime SCHED_COSINE = 2


# ------------------------------------------------------------------ the clip: clip_grad_norm_, ONE ORDER
# Every clip_grad_norm_ of the library folds in the order of training/IDENTICAL_OPTIMIZER_CONTRACT.md section 3, the
# one the optimizers over arrays run as 1 x 1 x N GEMMs (training/checks/optimizer.mojo
# identical_clip_grad_norm_batched) and their oracle writes out (training/checks/optimizer_oracle.mojo
# clip_grad_norm_oracle): an optimizer bound to a model, a compiled fit, the recurrent estimators' fits, a session's
# or a program's optimizer (every parameter group's tensors, in the order the step lists them) and, in float64 /
# float16 words, sequence/seq_wide.mojo.
#
#   leaf      sum over k ascending from +0.0 of g_k^2, one identical_mul_add a term, the leaves of tensor j
#             contract_leaf_size(N_j) values each (clause 3.2)
#   sumsq_j   the leaves folded by the fixed balanced tree: adjacent pairs, an odd tail carried unchanged
#   norm_j    ftz(identical_sqrt(sumsq_j))
#   total     sqrt of the same leaf-and-tree sum of norm_j^2 over the tensors in order (clauses 3.1, 3.3)
#   coef      min(1, max_norm / (total + CLIP_EPS)), a NaN kept (clause 3.4, torch.clamp)
#   g_k       coef * g_k, then clip_grad_value's clamp to [-v, v] when set (clip_grad_word), then the update
#
# THE SCHEDULE (lane w995 audit, 2026-12-28): TWO launches whatever the tensor count, the count of the flat fold it
# replaced. (1) One thread a GROUP of `group` = 2^k adjacent leaves of one tensor: the leaves' sums, then the tree over
# them. Level k of a tensor's tree has exactly these groups for nodes: a group starts at a multiple of 2^k, so every
# level below k pairs inside it, and the last, shorter group folds and carries its odd tail as the whole tree does
# there. So k moves no bit. (2) One thread folds the group nodes of every tensor (the tree's remaining levels), takes
# the square roots and folds the norms. k is the least for which the nodes number at most the partials the flat fold's
# one thread added, about sqrt(n), plus one a tensor (`_clip_group`): that thread's chain is the old one's length, and a
# group's chain is at most twice the old block's. When a tensor lies in a buffer of its own (a session's gradients) the
# pair is launched a tensor, as before, the running sum over the norms kept in the step's cell (`clip_total_add`).
# tests/native/optimizer_bound_step_check.mojo compares the bits with the arrays'.

#: The step's cell: [0] total_norm, [1] coef, [2] the open leaf's sum over the norms, [3 ..] one word a level of the
#: tree over the closed leaves (at most log2(CONTRACT_MAX_LEAVES) = 10 of them).
comptime CLIP_CELL_WORDS = 16


@fieldwise_init
struct ClipPlan(ImplicitlyCopyable, Movable):
    """The shape of a clip over the tensors of one flat gradient, made once with their table (`clip_tensor_table`):
    the tensors, all their leaves (the scratch's words), the leaves a thread folds and the threads."""
    var tensors: Int
    var leaves: Int
    var group: Int
    var threads: Int


@always_inline
def _ceil_over(a: Int, b: Int) -> Int:
    return (a + b - 1) // b


@always_inline
def clip_leaf_sumsq(g: FP, lo: Int, hi: Int) -> Float32:
    """One leaf: the squares of g[lo:hi) added ascending from +0.0, one fused multiply-add a term."""
    var s = Float32(0)
    for k in range(lo, hi):
        var x = ld(g, k)
        s = ftz(identical_mul_add(x, x, s))
    return s


@always_inline
def clip_fold_tree(nodes: FP, count: Int, stride: Int) -> Float32:
    """The fixed balanced tree over `count` >= 1 nodes `stride` words apart, in place: each level adds adjacent pairs
    and carries an odd last node unchanged (written ascending, so a node is read before its place is reused)."""
    var width = count
    while width > 1:
        var pairs = width // 2
        for q in range(pairs):
            st(nodes, q * stride, add(ld(nodes, 2 * q * stride), ld(nodes, (2 * q + 1) * stride)))
        if width % 2 != 0:
            st(nodes, pairs * stride, ld(nodes, (width - 1) * stride))
        width = width - pairs
    return ld(nodes, 0)


@always_inline
def clip_group_sumsq(g: FP, first: Int, n: Int, group: Int, b: Int, nodes: FP):
    """Group b of the tensor g[first : first + n]: its leaves' sums into `nodes` (the tensor's, one word a leaf), folded
    in place into the group's first word."""
    var leaf = contract_leaf_size(n)
    var at = b * group
    var count = min(group, _ceil_over(n, leaf) - at)
    for q in range(count):
        var lo = first + (at + q) * leaf
        st(nodes, at + q, clip_leaf_sumsq(g, lo, min(lo + leaf, first + n)))
    _ = clip_fold_tree(nodes.unsafe_offset(at), count, 1)


@always_inline
def clip_tensor_norm(nodes: FP, leaves: Int, group: Int) -> Float32:
    """norm_j: the tensor's group nodes folded by the tree's remaining levels, and the square root."""
    return ftz(identical_sqrt(clip_fold_tree(nodes, _ceil_over(leaves, group), group)))


@always_inline
def clip_total_add(cell: FP, j: Int, nt: Int, norm: Float32, max_norm: Float32):
    """The norm of tensor j of nt, in order, joins the total: its square the open leaf's next term; a leaf that is full
    (or the last) joins the tree of the closed ones, kept as one word a level: a level's word is the sum of 2^level
    leaves, two equal ones add to the next, and the last tensor adds the words left from the smallest up, which is how
    the level-by-level tree carries its odd tails. After the last tensor the cell holds [total_norm, coef]."""
    var leaf = contract_leaf_size(nt)
    var s = Float32(0) if j % leaf == 0 else ld(cell, 2)
    s = ftz(identical_mul_add(norm, norm, s))
    var last = j + 1 == nt
    if (j + 1) % leaf != 0 and not last:
        st(cell, 2, s)
        return
    var closed = j // leaf  # the leaves closed before this one: a set bit is a level that holds a word
    var level = 0
    while closed > 0 and (last or (closed & 1) != 0):
        if (closed & 1) != 0:
            s = add(ld(cell, 3 + level), s)
        closed = closed >> 1
        level += 1
    if not last:
        st(cell, 3 + level, s)
        return
    var total = ftz(identical_sqrt(s))
    var coef = ftz(identical_div(max_norm, add(total, CLIP_EPS)))
    if coef > Float32(1.0):
        coef = Float32(1.0)
    st(cell, 0, total)
    st(cell, 1, coef)


@always_inline
def op_ago_sumsq_part(t: Int, a: Args):
    """Group t of the one tensor p0 (i0 values): p1 its nodes (one word a leaf), i1 the leaves a group."""
    clip_group_sumsq(a.p0, 0, a.i0, a.i1, t, a.p1)


@always_inline
def op_ago_norm_acc(t: Int, a: Args):
    """One thread: tensor i2 of the step's i3 joins the step's cell p1. p0 its nodes, i0 its values, i1 the leaves a
    group, f0 max_norm."""
    if t == 0:
        var leaves = _ceil_over(a.i0, contract_leaf_size(a.i0))
        clip_total_add(a.p1, a.i2, a.i3, clip_tensor_norm(a.p0, leaves, a.i1), a.f0)


@always_inline
def op_ago_clip_leaf(t: Int, a: Args):
    """Group t of every tensor's groups: p0 the gradient, p1 the nodes (one a leaf), p2 the table, i0 the tensors, i1
    the leaves a group."""
    var nt = a.i0
    var j = lamb_seg_of(a.p2, 2 * (nt + 1), nt, t)
    var first = lamb_ti(a.p2, j)
    clip_group_sumsq(a.p0, first, lamb_ti(a.p2, j + 1) - first, a.i1, t - lamb_ti(a.p2, 2 * (nt + 1) + j),
                     a.p1.unsafe_offset(lamb_ti(a.p2, nt + 1 + j)))


@always_inline
def op_ago_clip_fold(t: Int, a: Args):
    """One thread: every tensor's norm from its group nodes (p1, the table p2, i0 the tensors, i1 the leaves a group),
    in order, into the cell p3. f0 max_norm."""
    if t == 0:
        var nt = a.i0
        for j in range(nt):
            var at = lamb_ti(a.p2, nt + 1 + j)
            var norm = clip_tensor_norm(a.p1.unsafe_offset(at), lamb_ti(a.p2, nt + 2 + j) - at, a.i1)
            clip_total_add(a.p3, j, nt, norm, a.f0)


def _clip_group(n: Int, leaves: List[Int]) -> Int:
    """The leaves one thread folds (the schedule above): the least power of two that leaves at most ag_fold_block's
    partials over the n values and one a tensor for the folding thread."""
    var most = _ceil_over(n, ag_fold_block(n)) + len(leaves)
    var group = 0
    var nodes = most + 1
    while nodes > most:  # (ends: a group past every leaf count leaves one node a tensor)
        group = max(1, 2 * group)
        nodes = 0
        for j in range(len(leaves)):  # driver-loop: over the parameter tensors (once per optimizer)
            nodes += _ceil_over(leaves[j], group)
    return group


def clip_tensor_table(offs: List[Int], mut tab: List[Float32]) -> ClipPlan:
    """The clip's table over tensors [offs[j], offs[j + 1]) (each holding at least one value), as int32 bit patterns in
    float32 words (copied, never converted): the nt + 1 element offsets, each tensor's first leaf and the leaf count,
    each tensor's first group and the group count (LAMB's form, sequence/adafactor.mojo THE TABLE, with the groups'
    row). Once per optimizer."""
    var nt = len(offs) - 1
    var counts = List[Int](capacity=nt)
    tab.clear()
    for j in range(nt + 1):  # driver-loop: over the parameter tensors (their offsets, once)
        tab.append(bitcast[DType.float32](Int32(offs[j])))
    var leaves = 0
    for j in range(nt):  # driver-loop: over the parameter tensors (their first leaves, once)
        tab.append(bitcast[DType.float32](Int32(leaves)))
        var n = offs[j + 1] - offs[j]
        counts.append(_ceil_over(n, contract_leaf_size(n)))
        leaves += counts[j]
    tab.append(bitcast[DType.float32](Int32(leaves)))
    var group = _clip_group(offs[nt] - offs[0], counts)
    var threads = 0
    for j in range(nt):  # driver-loop: over the parameter tensors (their first groups, once)
        tab.append(bitcast[DType.float32](Int32(threads)))
        threads += _ceil_over(counts[j], group)
    tab.append(bitcast[DType.float32](Int32(threads)))
    return ClipPlan(nt, leaves, group, threads)


def clip_layout_table(offsets: List[Int], n: Int, mut tab: List[Float32]) -> ClipPlan:
    """`clip_tensor_table` over a model's checkpoint layout (autograd/model_checkpoint.mojo model_layout) of n words:
    the offsets that rise strictly from 0 to n (an empty tensor is none; words the layout does not cover are one
    tensor, as NnLamb reads the same list). Once per fit."""
    var offs = List[Int](capacity=len(offsets) + 1)
    offs.append(0)
    for k in range(1, len(offsets)):  # driver-loop: over parameter tensors (description metadata, once a fit)
        if offsets[k] > offs[len(offs) - 1] and offsets[k] <= n:
            offs.append(offsets[k])
    if offs[len(offs) - 1] < n:
        offs.append(n)
    return clip_tensor_table(offs, tab)


def clip_tensors_norm[E: Exec](
    mut ex: E, grads: FP, n: Int, table: FP, nodes: FP, cell: FP, plan: ClipPlan, max_norm: Float32,
) raises:
    """[total_norm, coef] of the plan's tensors (n values) of `grads` into `cell` (CLIP_CELL_WORDS) in the one order
    (above): two launches, nothing read back. `nodes` holds plan.leaves words of scratch."""
    var a = Args()
    a.p0 = grads
    a.p1 = nodes
    a.p2 = table
    a.i0 = plan.tensors
    a.i1 = plan.group
    a.i3 = n // plan.threads  # the host executor's task weight only (sequence/exec.mojo `_element_weight`)
    ex.launch[OP_AGO_CLIP_LEAF](a, plan.threads)
    var b = Args()
    b.p1 = nodes
    b.p2 = table
    b.p3 = cell
    b.i0 = plan.tensors
    b.i1 = plan.group
    b.f0 = max_norm
    ex.launch[OP_AGO_CLIP_FOLD](b, 1)


@always_inline
def clip_grad_word(g: Float32, coef: Float32, bits: Int, v: Float32) -> Float32:
    """The body of one gradient word's clip: bits bit 0 scales it by the
    norm clip's coefficient (clip_grad_norm_), bit 1 then clamps it to
    [-v, v] (clip_grad_value_; a NaN stays a NaN, as torch.clamp). Called by
    op_agh_opt_scaled and by the Sequential fit's clip
    (autograd/nn_optim_ops.mojo op_nno_clip_apply): one body, the same words."""
    var w = g
    if (bits & 1) != 0:
        w = mul(coef, w)
    if (bits & 2) != 0:
        if w > v:
            w = v
        elif w < -v:
            w = -v
    return w


@always_inline
def op_agh_opt_scaled(t: Int, a: Args):
    """One tensor's update in a step that clips across its tensors: op_opt's
    slots plus p6 the step's cell [total_norm, coef]; i3 bit 0: scale the
    gradient by the cell's coef (clip_grad_norm), bit 1: then clamp it to
    [-v, v] (clip_grad_value; a NaN stays a NaN, as torch.clamp), v = the
    bit pattern in i4. The clipped word is stored, then op_opt reads it."""
    var coef = ld(a.p6, 1) if (a.i3 & 1) != 0 else Float32(1.0)
    st(a.p1, t, clip_grad_word(ld(a.p1, t), coef, a.i3, bitcast[DType.float32](UInt32(a.i4))))
    op_opt(t, a)


@always_inline
def apply_optim_fused[OP: Int](t: Int, a: Args):
    comptime if OP == OP_AGH_OPT_SCALED:
        op_agh_opt_scaled(t, a)


@always_inline
def apply_optim[OP: Int](t: Int, a: Args):
    comptime if OP == OP_AGO_SUMSQ_PART:
        op_ago_sumsq_part(t, a)
    elif OP == OP_AGO_NORM_ACC:
        op_ago_norm_acc(t, a)
    elif OP == OP_AGO_CLIP_LEAF:
        op_ago_clip_leaf(t, a)
    elif OP == OP_AGO_CLIP_FOLD:
        op_ago_clip_fold(t, a)


# ------------------------------------------------------------------ configuration
@fieldwise_init
struct OptimizerConfig(ImplicitlyCopyable, Movable):
    """One parameter group's optimizer.

    kind: an OPT_* code of sequence/ops.mojo. lr: the base learning rate.
    momentum: SGD / sklearn SGD momentum, RMSprop momentum. beta1, beta2:
    the Adam family's and Lion's betas. eps: the denominator's epsilon.
    weight_decay: coupled (g += wd p) or, for AdamW, Lion and NAdam with
    `decoupled`, decoupled (p *= 1 - lr wd). nesterov: SGD's Nesterov
    step. clip: the global gradient-norm bound, <= 0 for no clip.
    dampening: SGD's. alpha: RMSprop's smoothing constant. lr_decay:
    Adagrad's. centered: RMSprop's. decoupled: NAdam's decoupled decay.
    momentum_decay: NAdam's. clip_global: `clip` is the bound of the norm
    over ALL the tensors of one step (torch's clip_grad_norm_), computed by
    the step's caller (`clip_norm_accumulate`, `step_lr_clipped`; `step_lr`
    refuses a configuration that clips). clip_value: the
    elementwise bound of clip_grad_value_, <= 0 for none. init_acc:
    Adagrad's initial accumulator value (the second state buffer's fill)."""

    var kind: Int
    var lr: Float32
    var momentum: Float32
    var beta1: Float32
    var beta2: Float32
    var eps: Float32
    var weight_decay: Float32
    var nesterov: Bool
    var clip: Float32
    var dampening: Float32
    var alpha: Float32
    var lr_decay: Float32
    var centered: Bool
    var decoupled: Bool
    var momentum_decay: Float32
    var clip_global: Bool
    var clip_value: Float32
    var init_acc: Float32

    def flags(self) -> Int:
        """OP_OPT's i2: bit 0 is Nesterov (SGD kinds), centered (RMSprop) or
        decoupled decay (NAdam)."""
        var k = self.kind
        if k == OPT_SGD or k == OPT_SK_SGD:
            return 1 if self.nesterov else 0
        if k == OPT_RMSPROP:
            return 1 if self.centered else 0
        if k == OPT_NADAM:
            return 1 if self.decoupled else 0
        return 0

    def f1(self) -> Float32:
        """OP_OPT's f1: momentum (SGD kinds), lr_decay (Adagrad), beta1."""
        var k = self.kind
        if k == OPT_SGD or k == OPT_SK_SGD:
            return self.momentum
        if k == OPT_ADAGRAD:
            return self.lr_decay
        if k == OPT_RMSPROP:
            return Float32(0.0)
        return self.beta1

    def f2(self) -> Float32:
        """OP_OPT's f2: alpha (RMSprop), else beta2."""
        if self.kind == OPT_RMSPROP:
            return self.alpha
        return self.beta2

    def f7(self) -> Float32:
        """OP_OPT's f7 before the host scalars: dampening (SGD), momentum
        (RMSprop), momentum_decay (NAdam)."""
        var k = self.kind
        if k == OPT_SGD:
            return self.dampening
        if k == OPT_RMSPROP:
            return self.momentum
        if k == OPT_NADAM:
            return self.momentum_decay
        return Float32(0.0)


def optimizer_config(kind: Int, lr: Float32) -> OptimizerConfig:
    """A configuration with every coefficient at its neutral value (no
    momentum, no decay, no clip); the caller sets the fields its kind
    reads. betas default to torch's (0.9, 0.999), eps to 1e-8, alpha to 0.99."""
    return OptimizerConfig(
        kind, lr, Float32(0.0), Float32(0.9), Float32(0.999), Float32(1.0e-8), Float32(0.0),
        False, Float32(0.0), Float32(0.0), Float32(0.99), Float32(0.0), False, False, Float32(0.004),
        False, Float32(0.0), Float32(0.0),
    )


def optimizer_clips(cfg: OptimizerConfig) -> Bool:
    """Whether a step with this configuration clips across its tensors
    (clip_grad_norm with `clip_global`, or clip_grad_value): its caller
    then steps with `clip_norm_accumulate` and `step_lr_clipped`."""
    return cfg.clip_global or cfg.clip_value > Float32(0.0)


def optimizer_refuse_sparse(cfg: OptimizerConfig) raises:
    """torch.optim's rule for a parameter whose gradient is sparse (a table
    read by an embedding called with sparse=True): SGD (its momentum,
    dampening and nesterov included) and Adagrad step it, neither with
    weight_decay; every other optimizer raises. The first words are torch's
    Adagrad's; its SGD fails inside the addition of the dense decay to the
    sparse gradient ("add(sparse, dense) is not supported")."""
    if (cfg.kind == OPT_ADAGRAD or cfg.kind == OPT_SGD) and cfg.weight_decay != Float32(0.0):
        raise Error("RuntimeError: weight_decay option is not compatible with sparse gradients (embedding was called "
                    + "with sparse=True): give the table's parameter group weight_decay=0, or call embedding with "
                    + "sparse=False")
    if cfg.kind != OPT_SGD and cfg.kind != OPT_ADAGRAD:
        raise Error("RuntimeError: this optimizer does not support sparse gradients (embedding was called with "
                    + "sparse=True): step the table with 'sgd' or 'adagrad', or give sparse=False")


def optimizer_config_packed(
    kind: Int, flags: Int, f1: Float32, f2: Float32, eps: Float32, wd: Float32, f7: Float32, lr: Float32,
) -> OptimizerConfig:
    """The configuration of sequence/recurrent.mojo's packed OptConfig
    (kind, flags, f1, f2, eps, wd, f7): each packed word lands in the
    field that packs back to it, so flags(), f1(), f2() and f7() return
    the packed words (RMSprop's f1, which OP_OPT does not read, packs as
    0)."""
    var c = optimizer_config(kind, lr)
    c.eps = eps
    c.weight_decay = wd
    var bit = (flags & 1) != 0
    if kind == OPT_SGD or kind == OPT_SK_SGD:
        c.momentum = f1
        c.nesterov = bit
        c.dampening = f7
        c.beta2 = f2
    elif kind == OPT_RMSPROP:
        c.alpha = f2
        c.momentum = f7
        c.centered = bit
    elif kind == OPT_ADAGRAD:
        c.lr_decay = f1
        c.beta2 = f2
    else:
        c.beta1 = f1
        c.beta2 = f2
        if kind == OPT_NADAM:
            c.momentum_decay = f7
            c.decoupled = bit
    return c


def optimizer_slots(cfg: OptimizerConfig) -> Tuple[Bool, Bool, Bool]:
    """Which of the three state buffers OP_OPT reads or writes for this
    configuration (providers/python/sequence_pyapi.mojo::opt_slots, plus the sklearn kinds)."""
    var k = cfg.kind
    if k == OPT_SGD:
        return (cfg.momentum != Float32(0.0), False, False)
    if k == OPT_SK_SGD:
        return (True, False, False)
    if k == OPT_RMSPROP:
        return (cfg.momentum > Float32(0.0), True, cfg.centered)
    if k == OPT_ADAGRAD:
        return (False, True, False)
    if k == OPT_LION:
        return (True, False, False)
    # Adam, AdamW, Adamax, NAdam, sklearn Adam
    return (True, True, False)


# ------------------------------------------------------------------ learning-rate schedules
@fieldwise_init
struct LrSchedule(ImplicitlyCopyable, Movable):
    """kind: SCHED_CONSTANT, SCHED_STEP (lr gamma^floor((t - 1) / step_size))
    or SCHED_COSINE (min_lr + (lr - min_lr) (1 + cos(pi min(t - 1, total) /
    total)) / 2). warmup > 0 multiplies the scheduled rate by t / warmup
    for t <= warmup (linear warmup). The rate is a per-step host scalar,
    not data: it is computed here, in Mojo, and travels in the launch's
    arguments."""

    var kind: Int
    var total: Int
    var warmup: Int
    var step_size: Int
    var gamma: Float32
    var min_lr: Float32


def scheduled_lr(s: LrSchedule, base: Float32, t: Int) -> Float32:
    """The learning rate of one-based step t."""
    var lr = base
    if s.kind == SCHED_STEP and s.step_size > 0:
        var k = (t - 1) // s.step_size
        lr = ftz(identical_mul(base, Float32(identical_pow64(Float64(s.gamma), Float64(k)))))
    elif s.kind == SCHED_COSINE and s.total > 0:
        var done = min(max(t - 1, 0), s.total)
        var frac = ftz(identical_div(Float32(done), Float32(s.total)))
        var c = ftz(identical_cos(ftz(identical_mul(Float32(3.14159265358979), frac))))
        var half = ftz(identical_mul(Float32(0.5), ftz(base - s.min_lr)))
        lr = ftz(s.min_lr + ftz(identical_mul(half, ftz(Float32(1.0) + c))))
    if s.warmup > 0 and t <= s.warmup:
        lr = ftz(identical_div(ftz(identical_mul(lr, Float32(t))), Float32(s.warmup)))
    return lr


# ------------------------------------------------------------------ state
struct OptimizerState(Movable):
    """The moment buffers on the executor (allocated once, sized by the
    slots the kind uses; an unused slot is a one-float buffer the element
    body never dereferences), the clip's nodes and cell (`block` the
    leaves a thread folds, `nparts` the threads, `_clip_group`), and the
    host scalars' state: beta1^t and beta2^t of the last step (written
    from t alone, kept for the checkpoints) and NAdam's mu product.
    `release` returns every buffer through Exec.free."""

    var s1: FP
    var s2: FP
    var s3: FP
    var parts: FP
    var cell: FP
    var n: Int
    var block: Int
    var nparts: Int
    var pw1: Float32
    var pw2: Float32
    var mu_prod: Float32

    def __init__(out self):
        """An empty state that owns nothing (no allocation): a placeholder a
        trainer replaces with a real state when its optimizer seam is on.
        Never stepped and never released."""
        var d = dummy_ptr()
        self.s1 = d
        self.s2 = d
        self.s3 = d
        self.parts = d
        self.cell = d
        self.n = 0
        self.block = 1
        self.nparts = 0
        self.pw1 = Float32(1.0)
        self.pw2 = Float32(1.0)
        self.mu_prod = Float32(1.0)

    def __init__[E: Exec](out self, mut ex: E, cfg: OptimizerConfig, n: Int, init_acc: Float32 = Float32(0.0)) raises:
        """`init_acc` fills the second state buffer (Adagrad's
        initial_accumulator_value), as rnn_fit does."""
        var used = optimizer_slots(cfg)
        var n2 = n if used[1] else 1
        var acquired = List[FP]()
        var clip = cfg.clip > Float32(0.0)
        var leaves = _ceil_over(n, contract_leaf_size(n)) if clip else 1
        var one: List[Int] = [leaves]
        var block = _clip_group(n, one) if clip else 1
        var nparts = _ceil_over(leaves, block)
        try:
            var s2 = ex.alloc(n2)
            acquired.append(s2)
            if init_acc != Float32(0.0):
                var f = Args()
                f.p0 = s2
                f.f0 = init_acc
                ex.launch[OP_FILL](f, n2)
            var s1 = ex.alloc(n if used[0] else 1)
            acquired.append(s1)
            var s3 = ex.alloc(n if used[2] else 1)
            acquired.append(s3)
            var parts = ex.alloc(leaves)
            acquired.append(parts)
            var cell = ex.alloc(CLIP_CELL_WORDS if clip else 2)
            acquired.append(cell)
            self.s1 = s1
            self.s2 = s2
            self.s3 = s3
            self.parts = parts
            self.cell = cell
        except error:
            for buffer in acquired:  # driver-loop: over acquired optimizer state buffers
                ex.free(buffer)
            raise error
        self.n = n
        self.block = block
        self.nparts = nparts
        self.pw1 = Float32(1.0)
        self.pw2 = Float32(1.0)
        self.mu_prod = Float32(1.0)

    def release[E: Exec](mut self, mut ex: E) raises:
        ex.free(self.s1)
        ex.free(self.s2)
        ex.free(self.s3)
        ex.free(self.parts)
        ex.free(self.cell)


def optimizer_scalars(
    cfg: OptimizerConfig, mut st: OptimizerState, t: Int, lr: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """(f5, f6, f7) of step t (one-based), advancing the running state.
    The torch kinds are sequence/recurrent.mojo::opt_scalars word for word;
    sklearn Adam is sequence/mlp_fit.mojo's lr_t = lr sqrt(1 - b2^t) /
    (1 - b1^t), word for word."""
    var f5 = Float32(0.0)
    var f6 = Float32(0.0)
    var f7 = cfg.f7()
    var b1 = cfg.f1()
    var b2 = cfg.f2()
    var k = cfg.kind
    # THE ONE BIAS-CORRECTION RULE (lane w995, 2026-12-28): beta^t by squaring, a function of t alone
    # (sequence/opt_torch_body.mojo torch_beta_power; NAdam's float64 scalars sequence/opt_torch_scalars64.mojo), as
    # opt_scalars takes it. pw1 and pw2 are kept because checkpoints store them; nothing reads them. They were a
    # product a step: BITS CHANGE from step 4 on every column together.
    # the power of t is the optimizer's identity contract (training/IDENTICAL_OPTIMIZER_CONTRACT.md 5.1: a step's correction depends on t alone, so a fit, a hand-stepped optimizer and a resumed checkpoint give the same words); its cost is host scalar products only (about 2 log2 t a step), no launch, read or allocation
    if k == OPT_ADAM or k == OPT_ADAMW:
        var adam = torch_adam_scalars(lr, b1, b2, t)
        st.pw1 = adam[0]
        st.pw2 = adam[1]
        f5 = adam[4]
        f6 = adam[5]
    elif k == OPT_SK_ADAM:
        # scikit-learn's AdamOptimizer: lr_t = lr sqrt(1 - beta2^t) / (1 - beta1^t), t one-based
        st.pw1 = torch_beta_power(b1, t)
        st.pw2 = torch_beta_power(b2, t)
        f5 = ftz(identical_div(ftz(identical_mul(lr, ftz(identical_sqrt(Float32(1.0) - st.pw2)))),
                               Float32(1.0) - st.pw1))
    elif k == OPT_ADAMAX:
        st.pw1 = torch_beta_power(b1, t)
        st.pw2 = torch_beta_power(b2, t)
        f5 = ftz(identical_div(lr, Float32(1.0) - st.pw1))
    elif k == OPT_NADAM:
        var nadam = torch_nadam_scalars(lr, b1, b2, f7, t, st.mu_prod)
        f5 = nadam[0]
        f6 = nadam[1]
        f7 = nadam[2]
        st.mu_prod = nadam[3]
        st.pw1 = nadam[4]
        st.pw2 = nadam[5]
    elif k == OPT_ADAGRAD:
        f5 = ftz(identical_div(lr, Float32(1.0) + ftz(identical_mul(Float32(t - 1), b1))))
    return (f5, f6, f7)


# ------------------------------------------------------------------ the step
def step_lr[E: Exec](
    mut ex: E, cfg: OptimizerConfig, mut state: OptimizerState, params: FP, grads: FP, n: Int, t: Int, lr: Float32,
) raises:
    """One update of the n parameters at one-based step t with learning
    rate lr: ONE OP_OPT launch. The trainer calls it every step in order
    (NAdam's mu product runs from step to step)."""
    if n != state.n:
        raise Error("autograd optim: the parameter count differs from the state's")
    if optimizer_clips(cfg) or cfg.clip > Float32(0.0):
        # a step loop that was not taught the clip across tensors must not
        # run it as a per-tensor clip or drop it
        raise Error("ValueError: this training path does not support clip_grad_norm or clip_grad_value")
    var a = Args()
    a.p0 = params
    a.p1 = grads
    a.p2 = state.s1
    a.p3 = state.s2
    a.p4 = state.s3
    a.i0 = cfg.kind
    a.i1 = t
    a.i2 = cfg.flags()
    a.f0 = lr
    a.f1 = cfg.f1()
    a.f2 = cfg.f2()
    a.f3 = cfg.eps
    a.f4 = cfg.weight_decay
    var sc = optimizer_scalars(cfg, state, t, lr)
    a.f5 = sc[0]
    a.f6 = sc[1]
    a.f7 = sc[2]
    ex.launch[OP_OPT](a, n)


def clip_norm_accumulate[E: Exec](
    mut ex: E, cfg: OptimizerConfig, state: OptimizerState, grads: FP, n: Int, cell: FP, j: Int, tensors: Int,
) raises:
    """Tensor j's share of the norm over a step's `tensors` tensors
    ("clip_grad_norm_, ONE ORDER" above): its group nodes into
    `state.parts`, then its norm into the running total of the step's
    `cell` (one tensor's `OptimizerState.cell`); the last tensor's call
    leaves [total_norm, coef] there. Called for every tensor of the step,
    in the step's order, before any `step_lr_clipped`. Two launches, no
    read-back."""
    if n != state.n:
        raise Error("autograd optim: the parameter count differs from the state's")
    var p = Args()
    p.p0 = grads
    p.p1 = state.parts
    p.i0 = n
    p.i1 = state.block
    p.i3 = n // state.nparts  # the host executor's task weight only (sequence/exec.mojo `_element_weight`)
    ex.launch[OP_AGO_SUMSQ_PART](p, state.nparts)
    var q = Args()
    q.p0 = state.parts
    q.p1 = cell
    q.i0 = n
    q.i1 = state.block
    q.i2 = j
    q.i3 = tensors
    q.f0 = cfg.clip
    ex.launch[OP_AGO_NORM_ACC](q, 1)


def step_lr_clipped[E: Exec](
    mut ex: E, cfg: OptimizerConfig, mut state: OptimizerState, params: FP, grads: FP, n: Int, t: Int, lr: Float32,
    cell: FP,
) raises:
    """`step_lr` for one tensor of a step that clips across its tensors
    (`optimizer_clips`): the gradient scaled by the step's coefficient in
    `cell` (when `clip_global`), clamped (when `clip_value` > 0), then the
    update, in ONE launch (op_agh_opt_scaled). op_opt's arguments are
    step_lr's, word for word."""
    if n != state.n:
        raise Error("autograd optim: the parameter count differs from the state's")
    var a = Args()
    a.p0 = params
    a.p1 = grads
    a.p2 = state.s1
    a.p3 = state.s2
    a.p4 = state.s3
    a.i0 = cfg.kind
    a.i1 = t
    a.i2 = cfg.flags()
    a.f0 = lr
    a.f1 = cfg.f1()
    a.f2 = cfg.f2()
    a.f3 = cfg.eps
    a.f4 = cfg.weight_decay
    var sc = optimizer_scalars(cfg, state, t, lr)
    a.f5 = sc[0]
    a.f6 = sc[1]
    a.f7 = sc[2]
    a.p6 = cell
    a.i3 = (1 if cfg.clip_global else 0) + (2 if cfg.clip_value > Float32(0.0) else 0)
    a.i4 = Int(bitcast[DType.uint32](cfg.clip_value))
    ex.launch[OP_AGH_OPT_SCALED](a, n)


def step[E: Exec](
    mut ex: E, cfg: OptimizerConfig, mut state: OptimizerState, params: FP, grads: FP, n: Int, t: Int,
) raises:
    """`step_lr` at the configuration's own learning rate."""
    step_lr(ex, cfg, state, params, grads, n, t, cfg.lr)


# ------------------------------------------------------------------ fused gradient finish