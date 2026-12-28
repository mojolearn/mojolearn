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
# the same bits. The clip, when on, is a blocked fold with a fixed order
# (block length ag_fold_block(n), a function of n alone): one launch of
# block partials of g^2 (one fused multiply-add per term, ascending), one
# launch that adds the partials ascending from +0.0 and forms the
# coefficient on the device, then one elementwise scale launch.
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
    fma3,
    ld,
    mul,
    op_opt,
    st,
)
from std.memory import bitcast
from autograd.ops import ag_fold_block
from autograd.composed_ops import OP_AGC_OPT_FINISH, AGC_FINISH_TENSORS, agc_set_bound
from checks.numerics import ftz, identical_cos, identical_div, identical_mul, identical_mul64, identical_pow64, identical_sqrt
# lane w703a: the clip in the contract's order (its leaf rule, its fused step, LAMB's table readers)
from checks.numerics import identical_mul_add
from sequence.opt_torch_body import torch_beta_power  # lane w995: the one bias-correction rule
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
comptime OP_AGO_SUMSQ_PART = 1110
# (Sweep 2026-11-15: OP_AGO_CLIP_COEF (1111) and OP_AGO_CLIP_SCALE (1112), never emitted since the clip fused into
# OP_AGH_OPT_CLIP, removed with op_ago_clip_coef / op_ago_clip_scale; the family range is the one op.)
# Lane fx-ops-session-blocks (2026-11-19): the global-norm clip's running
# total across the tensors of one step (op_ago_norm_acc below). 1111 was this
# family's own code until the 2026-11-15 sweep, so it overlaps no family.
comptime OP_AGO_NORM_ACC = 1111
# lane w703a: the standalone optimizers' clip (training/IDENTICAL_OPTIMIZER_CONTRACT.md section 3) over every tensor of
# one flat gradient, in three launches whatever the tensor count ("the clip in the contract's order" below)
comptime OP_AGO_CLIP_LEAF = 1112
comptime OP_AGO_CLIP_TENSOR = 1113
comptime OP_AGO_CLIP_FINISH = 1114
comptime OP_AGO_FIRST = OP_AGO_SUMSQ_PART
comptime OP_AGO_LAST = OP_AGO_CLIP_FINISH

# Lane ag-pass6-host (2026-10-19, PASS6_IDEAS idea H(2)), default on: the
# clip's coefficient and scale run inside the update launch. After the
# OP_AGO_SUMSQ_PART partials, OP_AGH_OPT_CLIP's thread t adds the nparts
# partials ascending from +0.0 (OP_AGO_CLIP_COEF's chain, word for word),
# forms the same coefficient, stores coef * g_t (OP_AGO_CLIP_SCALE's word)
# and runs op_opt on it; thread 0 also stores [total_norm, coef] in the
# cell, as CLIP_COEF did. Bits: identical by construction (the same
# operations on the same words in the same order; each thread redoes the
# nparts ~ sqrt(n) adds). Launches: 2 fewer a step with a clip (CLIP_COEF
# and CLIP_SCALE).
# TOMBSTONE: MOJOLEARN_AUTOGRAD_OPT_CLIP_FUSE_OFF (the three clip launches before OP_OPT, arm A; old path, no A/B
# recorded) deleted 2026-11-15 by lane/expdel2-24-neural with clip_grad_norm and the AUTOGRAD_OPT_CLIP_FUSE alias;
# code recoverable at e770fd25b9.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_OPT_CLIP_FUSE_OFF.patch

# The pass-6 host lane's family (2400..; sequence/dispatch.mojo routes the
# range and asserts it overlaps no other family).
comptime OP_AGH_OPT_CLIP = 2400
# Lane fx-ops-session-blocks (2026-11-19): the update of one tensor of a step
# that clips across its tensors (op_agh_opt_scaled below).
comptime OP_AGH_OPT_SCALED = 2401
comptime OP_AGH_FIRST = OP_AGH_OPT_CLIP
comptime OP_AGH_LAST = OP_AGH_OPT_SCALED

# torch.nn.utils.clip_grad_norm_: coef = max_norm / (total_norm + 1e-6)
# (the certified LM clip's clip_eps, training/checks/optimizer_contract.mojo).
comptime CLIP_EPS = Float32(1.0e-6)

# Learning-rate schedule kinds (LrSchedule.kind).
comptime SCHED_CONSTANT = 0
comptime SCHED_STEP = 1
comptime SCHED_COSINE = 2


# ------------------------------------------------------------------ element bodies
@always_inline
def op_ago_sumsq_part(t: Int, a: Args):
    """p0 gradient (i0 elements), p1 partials; i1 block length B. Thread t =
    block t: p1[t] = sum over k in [t B, min((t + 1) B, n)) of g_k^2, k
    ascending from +0.0, one fused multiply-add per term."""
    var lo = t * a.i1
    var hi = min(lo + a.i1, a.i0)
    var s = Float32(0)
    for k in range(lo, hi):
        var g = ld(a.p0, k)
        s = fma3(g, g, s)
    st(a.p1, t, s)


@always_inline
def _clip_norm_coef(parts: FP, nparts: Int, max_norm: Float32) -> Tuple[Float32, Float32]:
    """(total_norm, coef) from the partials: op_ago_clip_coef's chain."""
    var s = Float32(0)
    for k in range(nparts):
        s = add(s, ld(parts, k))
    var norm = ftz(identical_sqrt(s))
    var coef = ftz(identical_div(max_norm, add(norm, CLIP_EPS)))
    if not (coef < Float32(1.0)):
        coef = Float32(1.0)
    return (norm, coef)


@always_inline
def op_agh_opt_clip(t: Int, a: Args):
    """The clip's coefficient and scale, then op_opt, on parameter t.

    op_opt's slots (p0 params, p1 grads, p2..p4 state, i0 kind, i1 step,
    i2 flags, f0..f7) plus: p5 the sum-of-squares partials, p6 the cell
    [total_norm, coef], i3 the partial count, i4 the bit pattern of
    max_norm (every float slot is op_opt's). Thread 0 writes the cell."""
    var nc = _clip_norm_coef(a.p5, a.i3, bitcast[DType.float32](UInt32(a.i4)))
    if t == 0:
        st(a.p6, 0, nc[0])
        st(a.p6, 1, nc[1])
    st(a.p1, t, mul(nc[1], ld(a.p1, t)))
    op_opt(t, a)


# ------------------------------------------------------------------ the clip across a step's tensors
# torch.nn.utils.clip_grad_norm_ over SEVERAL parameter tensors (lane
# fx-ops-session-blocks, 2026-11-19). The fold, the same on every vendor and
# the host column (it extends this module's one-tensor clip fold, the
# optimizer contract's blocked fold, across the step's tensors in the order
# the step lists them):
#
#   part[i][b] = sum over k in block b of tensor i, k ascending from +0.0,
#                of g_k^2, one fused multiply-add per term (op_ago_sumsq_part;
#                block length ag_fold_block(n_i))
#   s[i]       = sum over b ascending from +0.0 of part[i][b]
#   total      = (((+0.0 + s[0]) + s[1]) + ...) + s[P-1]
#   norm       = ftz(identical_sqrt(total))
#   coef       = min(1, ftz(identical_div(max_norm, norm + CLIP_EPS)))
#   g_k        = coef * g_k   (identical mul), then clip_grad_value's clamp
#                to [-v, v] when set, then op_opt on the stored word
#
# One tensor gives the one-tensor clip's words (+0.0 + s[0] = s[0]).
@always_inline
def op_ago_norm_acc(t: Int, a: Args):
    """One thread. p0 one tensor's sum-of-squares partials (i0 of them), p1
    the step's cell [running total, coef]; i1 bit 0: the step's first tensor
    (the running total starts at +0.0), bit 1: its last (the cell becomes
    [total_norm, coef]); f0 max_norm."""
    if t == 0:
        var s = Float32(0)
        for k in range(a.i0):
            s = add(s, ld(a.p0, k))
        var before = Float32(0)
        if (a.i1 & 1) == 0:
            before = ld(a.p1, 0)
        var total = add(before, s)
        if (a.i1 & 2) != 0:
            var norm = ftz(identical_sqrt(total))
            var coef = ftz(identical_div(a.f0, add(norm, CLIP_EPS)))
            if not (coef < Float32(1.0)):
                coef = Float32(1.0)
            st(a.p1, 0, norm)
            st(a.p1, 1, coef)
        else:
            st(a.p1, 0, total)


# ------------------------------------------------------------------ the clip in the contract's order (lane w703a)
# clip_grad_norm_ of the standalone optimizers: training/IDENTICAL_OPTIMIZER_CONTRACT.md section 3, whose reductions the
# array optimizers run as 1 x 1 x N GEMMs (training/checks/optimizer.mojo identical_clip_grad_norm_batched, one GEMM a
# tensor; training/checks/optimizer_oracle.mojo clip_grad_norm_oracle on the host). An optimizer over a model
# (sequence/model_live_step.mojo) clips in the same order, so the two give the same bits:
#
#   leaf      sum over k ascending from +0.0 of g_k^2, one identical_mul_add a term, the leaves of tensor j
#             contract_leaf_size(N_j) values each (clause 3.2)
#   sumsq_j   the leaves folded by the fixed balanced tree: adjacent pairs, an odd tail carried unchanged
#   norm_j    ftz(identical_sqrt(sumsq_j))
#   total     sqrt of the same leaf-and-tree sum of norm_j^2 over the tensors in order (clauses 3.1, 3.3)
#   coef      min(1, max_norm / (total + CLIP_EPS)), a NaN kept (clause 3.4, torch.clamp)
#
# It departs from the GEMM's code, not from its arithmetic: every leaf of every tensor is a thread of ONE launch (the
# GEMM route is a launch a tensor), then a thread a tensor folds its leaves, then one thread folds the norms. The table
# (`clip_tensor_table`) is LAMB's form (sequence/adafactor.mojo THE TABLE): the nt + 1 element offsets, then each
# tensor's first leaf and the leaf count. tests/native/optimizer_bound_step_check.mojo compares the bits.
@always_inline
def clip_leaf_sumsq(g: FP, lo: Int, hi: Int) -> Float32:
    """One leaf: the squares of g[lo:hi) added ascending from +0.0, one fused multiply-add a term."""
    var s = Float32(0)
    for k in range(lo, hi):
        var x = ld(g, k)
        s = ftz(identical_mul_add(x, x, s))
    return s


@always_inline
def clip_fold_tree(nodes: FP, count: Int) -> Float32:
    """The fixed balanced tree over `count` >= 1 nodes, in place: each level adds adjacent pairs and carries an odd last
    node unchanged (written ascending, so a node is read before its place is reused)."""
    var width = count
    while width > 1:
        var pairs = width // 2
        for q in range(pairs):
            st(nodes, q, add(ld(nodes, 2 * q), ld(nodes, 2 * q + 1)))
        if width % 2 != 0:
            st(nodes, pairs, ld(nodes, width - 1))
        width = width - pairs
    return ld(nodes, 0)


@always_inline
def op_ago_clip_leaf(t: Int, a: Args):
    """Leaf t of every tensor's leaves: p0 the gradient, p1 the nodes (one a leaf), p2 the table, i0 the tensors."""
    var nt = a.i0
    var j = lamb_seg_of(a.p2, nt + 1, nt, t)
    var first = lamb_ti(a.p2, j)
    var end = lamb_ti(a.p2, j + 1)
    var leaf = contract_leaf_size(end - first)
    var lo = first + (t - lamb_ti(a.p2, nt + 1 + j)) * leaf
    st(a.p1, t, clip_leaf_sumsq(a.p0, lo, min(lo + leaf, end)))


@always_inline
def op_ago_clip_tensor(t: Int, a: Args):
    """Tensor t's norm: its leaves in p1 folded in place, its square root into p1[i1 + t] (i1 the leaf count: the norms
    follow the leaves). p2 the table, i0 the tensors."""
    var nt = a.i0
    var at = lamb_ti(a.p2, nt + 1 + t)
    var s = clip_fold_tree(a.p1.unsafe_offset(at), lamb_ti(a.p2, nt + 2 + t) - at)
    st(a.p1, a.i1 + t, ftz(identical_sqrt(s)))


@always_inline
def op_ago_clip_finish(t: Int, a: Args):
    """One thread: the i0 norms at p0 squared, summed leaf by leaf and folded (in place: a leaf's sum is written below
    the norms the next leaf reads), then [total_norm, coef] into p1. f0 max_norm."""
    if t == 0:
        var nt = a.i0
        var leaf = contract_leaf_size(nt)
        var leaves = (nt + leaf - 1) // leaf
        for k in range(leaves):
            st(a.p0, k, clip_leaf_sumsq(a.p0, k * leaf, min((k + 1) * leaf, nt)))
        var norm = ftz(identical_sqrt(clip_fold_tree(a.p0, leaves)))
        var coef = ftz(identical_div(a.f0, add(norm, CLIP_EPS)))
        if coef > Float32(1.0):
            coef = Float32(1.0)
        st(a.p1, 0, norm)
        st(a.p1, 1, coef)


def clip_tensor_table(offs: List[Int], mut tab: List[Float32]) -> Int:
    """The clip's table over tensors [offs[j], offs[j + 1]) (each holding at least one value), as int32 bit patterns in
    float32 words (copied, never converted). Answers the leaf count. Once per optimizer."""
    var nt = len(offs) - 1
    tab.clear()
    for j in range(nt + 1):  # driver-loop: over the parameter tensors (their offsets, once)
        tab.append(bitcast[DType.float32](Int32(offs[j])))
    var leaves = 0
    for j in range(nt):  # driver-loop: over the parameter tensors (their first leaves, once)
        tab.append(bitcast[DType.float32](Int32(leaves)))
        var n = offs[j + 1] - offs[j]
        var leaf = contract_leaf_size(n)
        leaves += (n + leaf - 1) // leaf
    tab.append(bitcast[DType.float32](Int32(leaves)))
    return leaves


def clip_tensors_norm[E: Exec](
    mut ex: E, grads: FP, n: Int, table: FP, nodes: FP, cell: FP, nt: Int, leaves: Int, max_norm: Float32,
) raises:
    """[total_norm, coef] of the nt tensors (n values) of `grads` into `cell` in the contract's order (above): three
    launches, nothing read back. `nodes` holds leaves + nt words of scratch."""
    var a = Args()
    a.p0 = grads
    a.p1 = nodes
    a.p2 = table
    a.i0 = nt
    a.i3 = n // leaves  # the host executor's task weight only (sequence/exec.mojo `_element_weight`)
    ex.launch[OP_AGO_CLIP_LEAF](a, leaves)
    var b = Args()
    b.p1 = nodes
    b.p2 = table
    b.i0 = nt
    b.i1 = leaves
    b.i3 = leaves // nt  # (as above)
    ex.launch[OP_AGO_CLIP_TENSOR](b, nt)
    var c = Args()
    c.p0 = nodes.unsafe_offset(leaves)
    c.p1 = cell
    c.i0 = nt
    c.f0 = max_norm
    ex.launch[OP_AGO_CLIP_FINISH](c, 1)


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
    comptime if OP == OP_AGH_OPT_CLIP:
        op_agh_opt_clip(t, a)
    elif OP == OP_AGH_OPT_SCALED:
        op_agh_opt_scaled(t, a)


@always_inline
def apply_optim[OP: Int](t: Int, a: Args):
    comptime if OP == OP_AGO_SUMSQ_PART:
        op_ago_sumsq_part(t, a)
    elif OP == OP_AGO_NORM_ACC:
        op_ago_norm_acc(t, a)
    elif OP == OP_AGO_CLIP_LEAF:
        op_ago_clip_leaf(t, a)
    elif OP == OP_AGO_CLIP_TENSOR:
        op_ago_clip_tensor(t, a)
    elif OP == OP_AGO_CLIP_FINISH:
        op_ago_clip_finish(t, a)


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
    the step's caller (`clip_norm_accumulate`, `step_lr_clipped`); False:
    `clip` bounds this one tensor's norm inside `step_lr`. clip_value: the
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
    body never dereferences), the clip's partials and cell, and the host
    scalars' running state: beta1^t and beta2^t as running products (one
    identical_mul a step, so the step's bias correction is a function of
    t, the trainer running every step in order) and NAdam's mu product.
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
        var block = ag_fold_block(n)
        var nparts = (n + block - 1) // block
        var clip = cfg.clip > Float32(0.0)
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
            var parts = ex.alloc(nparts if clip else 1)
            acquired.append(parts)
            var cell = ex.alloc(2)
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
    if k == OPT_ADAM or k == OPT_ADAMW or k == OPT_ADAMAX or k == OPT_NADAM or k == OPT_SK_ADAM:
        # lane w995 (2026-12-28): THE ONE BIAS-CORRECTION RULE (sequence/opt_torch_body.mojo torch_beta_power, powers
        # by squaring: a function of t alone), as opt_scalars now takes it; these two words were a running product
        # (one product a step). The state keeps them (checkpoints store them) and never reads them. BITS CHANGE
        # from step 4, on every column together. Per step, on the host, about 2 log2(t) products for two.
        st.pw1 = torch_beta_power(b1, t)
        st.pw2 = torch_beta_power(b2, t)
    if k == OPT_ADAM or k == OPT_ADAMW:
        f5 = ftz(identical_div(lr, Float32(1.0) - st.pw1))
        f6 = ftz(identical_sqrt(Float32(1.0) - st.pw2))
    elif k == OPT_SK_ADAM:
        f5 = ftz(identical_div(ftz(identical_mul(lr, ftz(identical_sqrt(Float32(1.0) - st.pw2)))),
                               Float32(1.0) - st.pw1))
    elif k == OPT_ADAMAX:
        f5 = ftz(identical_div(lr, Float32(1.0) - st.pw1))
    elif k == OPT_NADAM:
        # torch _single_tensor_nadam (see sequence/recurrent.mojo::opt_scalars)
        var md = Float64(f7)
        var b164 = Float64(b1)
        # CONTRACTION CENSUS (lane w95-census-b, 2026-12-14, box job cpc1-0018: this function and its inlined copies
        # in program_runtime _train_program_control fused 2 on host, sm_89 and gfx942): every float64 product that
        # meets an addition or subtraction is pinned, as sequence/recurrent.mojo opt_scalars. Bits change (NAdam's
        # step scalars) on every column together.
        var mu = identical_mul64(b164, 1.0 - identical_mul64(0.5, identical_pow64(0.96, Float64(t) * md)))
        var mu_next = identical_mul64(b164, 1.0 - identical_mul64(0.5, identical_pow64(0.96, Float64(t + 1) * md)))
        st.mu_prod = ftz(identical_mul(st.mu_prod, Float32(mu)))
        var mp = Float64(st.mu_prod)
        var lr64 = Float64(lr)
        f5 = Float32(1.0) - st.pw2
        f6 = Float32(-lr64 * (1.0 - mu) / (1.0 - mp))
        f7 = Float32(-lr64 * mu_next / (1.0 - identical_mul64(mp, mu_next)))
    elif k == OPT_ADAGRAD:
        f5 = ftz(identical_div(lr, Float32(1.0) + ftz(identical_mul(Float32(t - 1), b1))))
    return (f5, f6, f7)


# ------------------------------------------------------------------ the step
def step_lr[E: Exec](
    mut ex: E, cfg: OptimizerConfig, mut state: OptimizerState, params: FP, grads: FP, n: Int, t: Int, lr: Float32,
) raises:
    """One update of the n parameters at one-based step t with learning
    rate lr: the clip (cfg.clip > 0), then ONE OP_OPT launch. The trainer
    calls it every step in order (the running bias-correction products)."""
    if n != state.n:
        raise Error("autograd optim: the parameter count differs from the state's")
    if optimizer_clips(cfg):
        # a step loop that was not taught the clip across tensors must not
        # run it as a per-tensor clip or drop it
        raise Error("ValueError: this training path does not support clip_grad_norm or clip_grad_value")
    var fuse_clip = cfg.clip > Float32(0.0)
    if fuse_clip:
        # the partials only; the coefficient and scale run in the update
        var p = Args()
        p.p0 = grads
        p.p1 = state.parts
        p.i0 = n
        p.i1 = state.block
        ex.launch[OP_AGO_SUMSQ_PART](p, state.nparts)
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
    if fuse_clip:
        a.p5 = state.parts
        a.p6 = state.cell
        a.i3 = state.nparts
        a.i4 = Int(bitcast[DType.uint32](cfg.clip))
        ex.launch[OP_AGH_OPT_CLIP](a, n)
        return
    ex.launch[OP_OPT](a, n)


def clip_norm_accumulate[E: Exec](
    mut ex: E, cfg: OptimizerConfig, state: OptimizerState, grads: FP, n: Int, cell: FP, first: Bool, last: Bool,
) raises:
    """One tensor's share of the norm over a step's tensors (the fold above
    `op_ago_norm_acc`): its block partials into `state.parts`, then the
    running total in the step's `cell`; the last tensor's call leaves
    [total_norm, coef] there. Called for every tensor of the step, in the
    step's order, before any `step_lr_clipped`. Two launches, no read-back."""
    if n != state.n:
        raise Error("autograd optim: the parameter count differs from the state's")
    var p = Args()
    p.p0 = grads
    p.p1 = state.parts
    p.i0 = n
    p.i1 = state.block
    ex.launch[OP_AGO_SUMSQ_PART](p, state.nparts)
    var q = Args()
    q.p0 = state.parts
    q.p1 = cell
    q.i0 = state.nparts
    q.i1 = (1 if first else 0) + (2 if last else 0)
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