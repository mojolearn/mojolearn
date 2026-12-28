# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MIXED-PRECISION TRAINING OF A SEQUENTIAL MODEL (lane mixed-precision, 2026-12-07): PyTorch's automatic mixed
precision, `torch.autocast(dtype=torch.float16 | torch.bfloat16)` around the forward and the loss, and
`torch.amp.GradScaler` around the backward and the optimizer step, as `Sequential.compile(autocast=, grad_scaler=,
init_scale=, growth_factor=, backoff_factor=, growth_interval=)`. Autocast is `fast` mode only: a half-precision
product does not give float32's bits (AGENTS.md: BF16 tensor cores are not identical), so an identical build refuses
it. amp-fix (2026-12-08): the scaler WITHOUT autocast trains in `identical` too (float32 arithmetic, power-of-two
scales, a deterministic skip rule; every kernel an identical one: autograd/amp_words.mojo nn_amp_admit_build).

WHAT RUNS IN HALF PRECISION. The layers that have a half-precision product kernel today: Linear (the bf16 matrix-unit
products of gemm/fast_bf16_resident.mojo and the linalg bf16 kernels are matrix products). Its input, weight and bias
are cast to the autocast dtype, the product accumulates in float32 and its output is rounded to the dtype, as
autocast's lower-precision list runs `linear`. Every other layer runs as autocast runs an op it does not cast: in its
input's dtype (an activation, a pool, a pad, a reshape of a half tensor gives a half tensor, computed in float32 and
rounded once), or in float32 where autocast's float32 list puts it (softmax, log_softmax, the norms, softplus,
upsampling). A layer with a half-precision form in torch but no half kernel here (the convolutions, prelu) and a layer
with no autocast form in the inference plan (attention, the block kinds, the recurrent layers, embeddings, lm_head)
runs in float32: its half inputs are read as float32 (exact) and its output is float32. Parameters stay float32
(the master weights): a half layer reads a cast copy made once a forward, and its weight gradient, a half tensor's
gradient, is rounded to the dtype and accumulated into the float32 gradient. The loss is float32 (autocast's float32
list holds every loss).

THE NUMBERS. A cast is the round-to-nearest-even of the value into the dtype, held in a float32 word
(autograd/amp_ops.mojo OP_AMP_ROUND); the products are the float32 kernels over those values. A float16 or bfloat16
product accumulated in float32 is exact in a TF32 or float32 product (11 and 8 significant bits fit TF32's 11), so
the values are the half kernels' values up to the order of the float32 accumulation. This form (float32 words
holding half values) is the host column's, Apple's and the A/B arm MOJOLEARN_NN_FAST_AMP_HALF_OFF's. On a GPU of a
fast build (NVIDIA, AMD) lane mixed-precision2 runs every Linear on the half-precision product with 16-bit operands
and 16-bit stored activations between half Linears, its weight images refreshed once per optimizer step: the speed
and the memory (autograd/amp_half.mojo).

THE GRADIENT. autograd keeps a tensor's gradient in its dtype, so the gradient of every half tensor is rounded to the
dtype once, after its consumers' contributions are summed (torch sums them in half, rounding each partial sum: the
one difference, and why `fast`). Every half tensor here is the output of one cast node (AmpRules' tag), whose
backward is that rounding.

THE SCALER (GradScaler's semantics, autograd/amp_ops.mojo module note): the loss is multiplied by the scale before
the backward (a tape product with the cell's scale word: its gradient seeds the backward with the scale); the
gradients are unscaled with the non-finite check after the backward (before accumulation's mean and before the clip:
torch's "unscale before clip"); the optimizer step is skipped on the device when a gradient is not finite; the scale
is updated after every optimizer step. The skip is decided on the device (no read back): the step counter and the
step scalars live in the cell and advance only on a taken step, for every optimizer of a Sequential fit (sgd and
momentum, adam, adamw, rmsprop, adagrad, adamax; since lane mixed-precision2 nadam, lamb, radam, adadelta and
adafactor too, their writing launches gated: amp_step_lamb, amp_step2, amp_adafactor_update; amp-fix: parameter
groups, amp_step_groups). The scaler's state (scale, growth tracker, and since amp-fix the optimizer's TRUE step
count) is part of the fit's training state (autograd/model.mojo FS_AMP, autograd/amp_words.mojo AMP_PART_*), so a
resumed fit (with or without the scaler), train_step after a fit and a saved checkpoint continue it. In a device
training session the cell stays on the device between steps (autograd/amp_half.mojo AmpSession) and is read back
when the session settles.

Nothing here runs for a fit compiled without these options: autograd/model.mojo's fit loop has an AMP instance
(chosen once a fit), and the float32 instance is compiled as it was.
"""
from std.memory import bitcast
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OPT_RMSPROP
from sequence.recurrent import OptConfig
from autograd.tape import Tape, Tensor, BackwardRules
from autograd.model_blocks import ModelRules
from autograd.amp_ops import (
    OP_AMP_ROUND, OP_AMP_UNSCALE, OP_AMP_PREPARE, OP_AMP_STEP, OP_AMP_UPDATE, AMP_CELL_SCALE, AMP_CELL_TRACKER,
    AMP_CELL_SKIPPED, AMP_CELL_TAKEN, AMP_CELL_PW1, AMP_CELL_PW2, AMP_CELL_WORDS,
)
# lane mixed-precision2: the scaler over the host-advanced optimizers (LAMB, NAdam, RAdam, Adadelta, Adafactor)
from autograd.amp_ops import (
    AMP_CELL_MU, AMP_PREP_LAMB, AMP_PREP_RADAM, AMP_PREP_ADADELTA, AMP_PREP_ADAFACTOR, OP_AMP_NNO_STEP,
    OP_AMP_LAMB_UPD, OP_AMP_LAMB_APPLY, OP_AMP_AF_ALPHA, OP_AMP_AF_SCALE, OP_AMP_AF_ROW, OP_AMP_AF_COL,
    OP_AMP_AF_VEC, OP_AMP_AF_APPLY, OP_AMP_PREPARE64,
)
# amp-fix: the scaler over parameter groups (each group's block of the cell)
from autograd.amp_ops import (
    AMP_PREP_OPT, AMP_PREP_TAKE, AMP_PREP_GROUP, AMP_GROUP_PW1, AMP_GROUP_PW2, AMP_GROUP_F5, AMP_GROUP_WORDS,
    amp_group_at, AMP_GROUP_TAKEN, AMP_GROUP_MU,
)
from autograd.nn_pgseq import PgSeqTable, PgSeqLamb, pgseq_rate
from sequence.ops import OPT_NADAM
from sequence.ops import OP_AF_RMEAN, OP_AF_UPDATE_MAT, OP_AF_DENOM, OP_AF_STACK
from sequence.adafactor import AF_STACK_MEAN, AF_STACK_UPDATE, af_columns, af_elements, af_matrices
from sequence.lamb_core import lamb_clip, lamb_trust, lamb_unit_ratio
from sequence.adafactor import AF_NORM_BLOCK
from sequence.adafactor_update import FAST_NORM_MIN, _fast_norms, _blocked_norms, _chunk_sumsq, _blk_sumsq
from checks.numerics import ftz, identical_mul
from autograd.nn_optim import NnLamb, NN_OPT_RADAM, NN_LAMB_BIAS_CORRECTION
from autograd.nn_optim import NN_LAMB_CLIP  # amp-fix: the grouped LAMB step's one clip
# the words, the config and the refusals (a leaf, also read by compile's admission)
from autograd.amp_words import AmpConfig
# lane mixed-precision2: the half-precision Linear node (its backward is this rule set's third tag)
from autograd.amp_half import AMP_HALF_TAG, amp_half_backward

#: the custom tape tag of a cast node (AmpRules; clear of every rule family's tags)
comptime AMP_ROUND_TAG = 0x414D50


# ---------------------------------------------------------------- the cast node and its backward
@fieldwise_init
struct AmpRules(BackwardRules, ImplicitlyCopyable, Movable):
    """ModelRules plus the cast node's backward (AMP_ROUND_TAG): the incoming gradient rounded to the cast's dtype
    (saved.i0) into the input's destination, one launch, every word written (no zero fill)."""
    var inner: ModelRules

    def supports(self, tag: Int) -> Bool:
        if tag == AMP_ROUND_TAG or tag == AMP_HALF_TAG:
            return True
        return self.inner.supports(tag)

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        if tag == AMP_ROUND_TAG or tag == AMP_HALF_TAG:
            # lane mixed-precision2: the half Linear overwrites dW, db and (when x wants it) dX; an unwritten dX
            # belongs to an input that needs no gradient
            return False
        return self.inner.zeroed_destination(tag, saved, edge)

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        if tag == AMP_ROUND_TAG or tag == AMP_HALF_TAG:
            return False
        return self.inner.writes_total(tag, saved, edge)

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag == AMP_ROUND_TAG:
            var a = Args()
            a.p0 = upstream
            a.p1 = gradients[0]
            a.i0 = saved.i0
            ex.launch[OP_AMP_ROUND](a, rows[0] * cols[0])
            return
        if tag == AMP_HALF_TAG:
            amp_half_backward(ex, saved, output, upstream, gradients)  # lane mixed-precision2 (autograd/amp_half.mojo)
            return
        self.inner.apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)


def amp_cast[E: Exec](mut tape: Tape, mut ex: E, h: Tensor, kind: Int) raises -> Tensor:
    """autocast's cast of tensor h to dtype `kind`: a new tensor of h's shape holding h's values rounded (one
    launch, parallel over the elements, tape storage until the tape's next reset), recorded as a cast node whose
    backward rounds its gradient (AmpRules). h keeps its float32 words (another layer may read it)."""
    var src = tape.value_of(ex, h)
    var shape = tape.shape_of(h)
    var n = tape.rows(h) * tape.cols(h)
    var buf = tape.reserve(ex, n)
    var a = Args()
    a.p0 = src
    a.p1 = buf
    a.i0 = kind
    ex.launch[OP_AMP_ROUND](a, n)
    var saved = Args()
    saved.i0 = kind
    return tape.custom_nd(ex, [h], buf, shape, AMP_ROUND_TAG, saved)


# ---------------------------------------------------------------- the scaler on the executor
def amp_cell_words(groups: Int) -> Int:
    """The cell's float32 words: AMP_CELL_WORDS, and a block a parameter group (amp-fix, autograd/amp_ops.mojo
    amp_group_at)."""
    return AMP_CELL_WORDS + groups * AMP_GROUP_WORDS


def amp_cell_fill[E: Exec](mut ex: E, cell: FP, scale: Float32, tracker: Int, skipped: Int, taken: Int, pw1: Float32,
                           pw2: Float32, mu: Float32, group_pw1: List[Float32], group_pw2: List[Float32]) raises:
    """The cell's words (autograd/amp_ops.mojo module note) uploaded into `cell` (amp_cell_words(len(group_pw1))
    words): one upload. amp-fix: each parameter group's running products of the taken steps into its block (empty
    lists: no groups); a device training session's resident cell is filled here once, at the session's first
    scaled step (autograd/model.mojo `_model_fit_state`)."""
    var G = len(group_pw1)
    var n = amp_cell_words(G)
    var w = List[Float32](length=n, fill=Float32(0.0))
    w[AMP_CELL_SCALE] = scale
    w[AMP_CELL_TRACKER] = Float32(tracker)
    w[AMP_CELL_SKIPPED] = Float32(skipped)
    w[AMP_CELL_TAKEN] = Float32(taken)
    w[AMP_CELL_PW1] = pw1
    w[AMP_CELL_PW2] = pw2
    w[AMP_CELL_MU] = mu
    for g in range(G):  # driver-loop: over parameter groups (once a fit)
        w[amp_group_at(g) + AMP_GROUP_TAKEN] = Float32(taken)  # lane w1065: a block counts its own steps
        w[amp_group_at(g) + AMP_GROUP_PW1] = group_pw1[g]
        w[amp_group_at(g) + AMP_GROUP_PW2] = group_pw2[g]
        w[amp_group_at(g) + AMP_GROUP_MU] = Float32(1.0)  # (no compiled fit groups NAdam's tensors)
    _amp_cell_put(ex, cell, w)


def _amp_cell_put[E: Exec](mut ex: E, cell: FP, w: List[Float32]) raises:
    """The host words `w` into the cell: one upload."""
    # upload reads the host words in the call (exec_trait: only download_async defers); no wait is added here, the
    # fit's setup drains its queue once before the loop
    ex.upload(cell, FP(unsafe_from_address=Int(w.unsafe_ptr())), len(w))


def amp_cell_open[E: Exec](mut ex: E, scale: Float32, tracker: Int, skipped: Int, taken: Int, pw1: Float32,
                           pw2: Float32, mu: Float32) raises -> FP:
    """The fit's cell (autograd/amp_ops.mojo module note), uploaded once a fit (lane mixed-precision2: `mu`, NAdam's
    mu product of the taken steps). No parameter groups (amp_cell_open_groups)."""
    return amp_cell_open_groups(ex, scale, tracker, skipped, taken, pw1, pw2, mu, List[Float32](), List[Float32]())


def amp_cell_open_groups[E: Exec](mut ex: E, scale: Float32, tracker: Int, skipped: Int, taken: Int, pw1: Float32,
                                  pw2: Float32, mu: Float32, group_pw1: List[Float32],
                                  group_pw2: List[Float32]) raises -> FP:
    """amp_cell_open with a block a parameter group (amp-fix): allocated and filled once a fit."""
    var cell = ex.alloc(amp_cell_words(len(group_pw1)))
    amp_cell_fill(ex, cell, scale, tracker, skipped, taken, pw1, pw2, mu, group_pw1, group_pw2)
    return cell


struct AmpBlock(ImplicitlyCopyable, Movable):
    """Lane w1065: one block of a session program's scaled step (autograd/program_runtime.mojo): the tensors of one
    optimizer configuration that stand at one step count, and that count with its running products."""
    var optimizer: Int
    var group: Int
    var taken: Int
    var pw1: Float32
    var pw2: Float32
    var mu: Float32

    def __init__(out self, optimizer: Int, group: Int, taken: Int, pw1: Float32, pw2: Float32, mu: Float32):
        self.optimizer = optimizer
        self.group = group
        self.taken = taken
        self.pw1 = pw1
        self.pw2 = pw2
        self.mu = mu

    def same(self, other: Self) -> Bool:
        return (self.optimizer == other.optimizer and self.group == other.group and self.taken == other.taken
                and self.mu == other.mu)


def amp_cell_open_blocks[E: Exec](mut ex: E, scale: Float32, tracker: Int, skipped: Int,
                                  blocks: List[AmpBlock]) raises -> FP:
    """Lane w1065: the cell of a scaled Program.fit, a block an AmpBlock at its own count and products: allocated and
    filled once a fit (one upload). The cell's own counter starts at the first block's count."""
    var w = List[Float32](length=amp_cell_words(len(blocks)), fill=Float32(0.0))
    w[AMP_CELL_SCALE] = scale
    w[AMP_CELL_TRACKER] = Float32(tracker)
    w[AMP_CELL_SKIPPED] = Float32(skipped)
    w[AMP_CELL_TAKEN] = Float32(blocks[0].taken)
    for g in range(len(blocks)):  # driver-loop: over the step's blocks (once a fit)
        var at = amp_group_at(g)
        w[at + AMP_GROUP_TAKEN] = Float32(blocks[g].taken)
        w[at + AMP_GROUP_PW1] = blocks[g].pw1
        w[at + AMP_GROUP_PW2] = blocks[g].pw2
        w[at + AMP_GROUP_MU] = blocks[g].mu
    var cell = ex.alloc(len(w))
    _amp_cell_put(ex, cell, w)
    return cell


def amp_cell_read[E: Exec](mut ex: E, cell: FP, mut dst: List[Float32], blocks: Int = 0) raises:
    """The cell's words (and its first `blocks` blocks', lane w1065) to the host, once a fit (after the fit's last
    sync): one download."""
    var n = amp_cell_words(blocks)
    dst = List[Float32](length=n, fill=Float32(0.0))
    ex.download(FP(unsafe_from_address=Int(dst.unsafe_ptr())), cell, n)


def amp_word_int(w: List[Float32], k: Int) -> Int:
    return Int(w[k])  # a counter word is a float32 value (autograd/amp_ops.mojo THE CELL)


def amp_scale_loss[E: Exec](mut tape: Tape, mut ex: E, loss: Tensor, cell: FP) raises -> Tensor:
    """GradScaler.scale(loss): the loss times the cell's scale word, a tape product whose backward seeds the loss's
    gradient with the scale (the scale is read in place, no gradient)."""
    var s = tape.variable(ex, cell.unsafe_offset(AMP_CELL_SCALE), 1, 1, False)
    return tape.multiply(ex, loss, s)


def amp_unscale[E: Exec](mut ex: E, Gr: FP, n: Int, cell: FP) raises:
    """GradScaler.unscale_: the n gradient words times 1 / scale, the cell's flag set by a non-finite one."""
    var a = Args()
    a.p0 = Gr
    a.p1 = cell
    ex.launch[OP_AMP_UNSCALE](a, n)


def amp_step[E: Exec](
    mut ex: E, cfg: OptConfig, lr: Float32, P: FP, Gr: FP, s1: FP, s2: FP, s3: FP, n: Int, cell: FP,
) raises:
    """GradScaler.step(optimizer): the step's scalars (one thread, nothing on a skipped step), then op_opt's update
    unless the flag is set: two launches, nothing read back. The buffers as nn_opt_step binds them (centered RMSprop
    keeps its gradient average in s1 and its momentum buffer in s3)."""
    amp_prepare_opt(ex, cell, cfg.kind, lr, cfg.f1, cfg.f2, cfg.f7)
    if cfg.kind == OPT_RMSPROP and (cfg.flags & 1) != 0:
        amp_step_gated(ex, cfg.kind, cfg.flags, lr, cfg.f1, cfg.f2, cfg.eps, cfg.wd, P, Gr, s3, s2, s1, n, cell)
    else:
        amp_step_gated(ex, cfg.kind, cfg.flags, lr, cfg.f1, cfg.f2, cfg.eps, cfg.wd, P, Gr, s1, s2, s3, n, cell)


def amp_prepare_opt[E: Exec](mut ex: E, cell: FP, kind: Int, lr: Float32, f1: Float32, f2: Float32,
                             f7: Float32) raises:
    """GradScaler.step's prepare thread for an op_opt kind, ONCE an optimizer step (lane mixed-precision2 split it
    from amp_step: a step over several tensors, a session program's, prepares once and gates each tensor)."""
    var p = Args()
    p.p0 = cell
    p.i0 = kind
    p.f0 = lr
    p.f1 = f1
    p.f2 = f2
    p.f7 = f7
    if kind == OPT_NADAM:
        ex.launch[OP_AMP_PREPARE64](p, 1)  # NAdam's float64 scalars (sequence/opt_torch_scalars64.mojo)
        return
    ex.launch[OP_AMP_PREPARE](p, 1)


def amp_step_gated[E: Exec](
    mut ex: E, kind: Int, flags: Int, lr: Float32, f1: Float32, f2: Float32, eps: Float32, wd: Float32, P: FP, Gr: FP,
    b2: FP, b3: FP, b4: FP, n: Int, cell: FP, scalars_at: Int = 0,
) raises:
    """op_opt's update of one tensor with the cell's counter and scalars, nothing when the flag is set: one launch
    (b2 .. b4 op_opt's p2 .. p4, as the caller binds its state). `scalars_at` (lane core-asks): 0 for the cell's own
    scalars, else a parameter group's (`amp_group_scalars_at`; autograd/amp_ops.mojo amp_scalars_at)."""
    var a = Args()
    a.i7 = scalars_at
    a.p0 = P
    a.p1 = Gr
    a.p2 = b2
    a.p3 = b3
    a.p4 = b4
    a.p5 = cell
    a.i0 = kind
    a.i2 = flags
    a.f0 = lr
    a.f1 = f1
    a.f2 = f2
    a.f3 = eps
    a.f4 = wd
    ex.launch[OP_AMP_STEP](a, n)


def amp_update[E: Exec](mut ex: E, cell: FP, amp: AmpConfig) raises:
    """GradScaler.update(): the scale's rule (one thread), the flag cleared."""
    amp_update_with(ex, cell, amp.growth_factor, amp.backoff_factor, amp.growth_interval)


def amp_update_with[E: Exec](mut ex: E, cell: FP, growth_factor: Float32, backoff_factor: Float32,
                             growth_interval: Int) raises:
    """GradScaler.update() with the factors given (a GradScaler object's, lane mixed-precision2)."""
    var a = Args()
    a.p0 = cell
    a.f0 = growth_factor
    a.f1 = backoff_factor
    a.i0 = growth_interval
    ex.launch[OP_AMP_UPDATE](a, 1)


# ---------------------------------------------------------------- lane mixed-precision2: the scaler over every optimizer
# GradScaler.step for the optimizers whose step scalars the host advanced: the prepare thread advances the TAKEN
# counter and writes the family's scalars into the cell (nothing on a skipped step), and every launch that writes the
# parameters or the optimizer state is its gated code (autograd/nn_optim_ops.mojo apply_amp_gated). Nothing is read
# back. NAdam is an op_opt kind: amp_step above runs it (its scalars and mu product in OP_AMP_PREPARE).
def _amp_prepare[E: Exec](mut ex: E, cell: FP, family: Int, lr: Float32, f1: Float32, f2: Float32, f3: Float32,
                          i2: Int) raises:
    var p = Args()
    p.p0 = cell
    p.i1 = family
    p.i2 = i2
    p.f0 = lr
    p.f1 = f1
    p.f2 = f2
    p.f3 = f3
    if family == AMP_PREP_RADAM or family == AMP_PREP_ADAFACTOR:
        ex.launch[OP_AMP_PREPARE64](p, 1)
        return
    ex.launch[OP_AMP_PREPARE](p, 1)


def amp_step_lamb[E: Exec](
    mut ex: E, cfg: OptConfig, lr: Float32, P: FP, Gr: FP, s1: FP, s2: FP, n: Int, cell: FP, lamb: NnLamb,
) raises:
    """GradScaler.step(LAMB): autograd/nn_optim.mojo nn_opt_step's lamb_core launches in their order, the bias
    corrections from the cell (the taken steps' products), the moment update and the apply gated."""
    _amp_prepare(ex, cell, AMP_PREP_LAMB, lr, cfg.f1, cfg.f2, Float32(0.0),
                 1 if (cfg.flags & NN_LAMB_BIAS_CORRECTION) != 0 else 0)
    var clip = (cfg.flags & 16) != 0
    if clip:
        lamb_clip(ex, Gr, lamb.TAB, lamb.partsA, lamb.nrm, lamb.scal, lamb.nt, lamb.nb, cfg.f7)
    # lamb_upd's launch (sequence/lamb_core.mojo), bc1 and sqrt(bc2) read from the cell
    var u = Args()
    u.p0 = P
    u.p1 = Gr
    u.p2 = s1
    u.p3 = s2
    u.p4 = lamb.U
    u.p5 = lamb.scal
    u.p6 = cell
    u.i0 = 1 if clip else 0
    u.f1 = cfg.f1
    u.f2 = cfg.f2
    u.f3 = cfg.eps
    u.f4 = cfg.wd
    u.f7 = (Float32(1.0) - cfg.f1) if (cfg.flags & 4) != 0 else Float32(1.0)
    ex.launch[OP_AMP_LAMB_UPD](u, n)
    if cfg.wd != Float32(0.0) or (cfg.flags & 2) != 0:
        lamb_trust(ex, P, lamb.U, lamb.TAB, lamb.partsA, lamb.partsB, lamb.ratio, lamb.nt, lamb.nb, cfg.flags)
    else:
        lamb_unit_ratio(ex, lamb.ratio, lamb.nt)
    var ap = Args()
    ap.p0 = P
    ap.p1 = lamb.U
    ap.p2 = lamb.ratio
    ap.p3 = lamb.TAB
    ap.p6 = cell
    ap.i0 = lamb.nt
    ap.f0 = lr
    ex.launch[OP_AMP_LAMB_APPLY](ap, n)


def amp_step2[E: Exec](
    mut ex: E, cfg: OptConfig, lr: Float32, P: FP, Gr: FP, s1: FP, s2: FP, n: Int, cell: FP,
) raises:
    """GradScaler.step(RAdam / Adadelta): autograd/nn_optim.mojo nn_opt2_step's one launch, gated, RAdam's scalars
    from the cell (torch_radam_scalars of the taken count)."""
    var radam = cfg.kind == NN_OPT_RADAM
    _amp_prepare(ex, cell, AMP_PREP_RADAM if radam else AMP_PREP_ADADELTA, lr, cfg.f1, cfg.f2, Float32(0.0), 0)
    var a = Args()
    a.p0 = P
    a.p1 = Gr
    a.p2 = s1
    a.p3 = s2
    a.p6 = cell
    a.i2 = cfg.flags
    a.i3 = 0 if radam else 1
    a.f0 = lr
    a.f1 = cfg.f1
    a.f2 = cfg.f2
    a.f3 = cfg.eps
    a.f4 = cfg.wd
    ex.launch[OP_AMP_NNO_STEP](a, n)


def amp_prepare_take[E: Exec](mut ex: E, cell: FP) raises:
    """A grouped step's head (amp-fix; lane core-asks made it one body for Sequential's and a session program's
    grouped steps): one AMP_PREP_TAKE thread advances the shared taken-step counter (nothing on a skipped step)."""
    var head = Args()
    head.p0 = cell
    head.i1 = AMP_PREP_TAKE
    ex.launch[OP_AMP_PREPARE](head, 1)


def amp_prepare_group[E: Exec](mut ex: E, cell: FP, g: Int, family: Int, kind: Int, lamb_bias: Bool, lr: Float32,
                               f1: Float32, f2: Float32, f7: Float32) raises:
    """Group g's prepare thread (amp-fix): its running products advanced and its step scalars written into its block
    of the cell (`family` AMP_PREP_OPT with the op_opt `kind`, or AMP_PREP_LAMB), at the block's own count, its rate
    `lr`. One thread a group a step, after `amp_prepare_take`. NAdam's scalars (a block of a session program's step,
    lane w1065) are the float64 prepare's, as `amp_prepare_opt` launches them."""
    var q = Args()
    q.p0 = cell
    q.i0 = kind
    q.i1 = AMP_PREP_GROUP
    q.i2 = 1 if lamb_bias else 0
    q.i3 = amp_group_at(g)
    q.i4 = family
    q.f0 = lr
    q.f1 = f1
    q.f2 = f2
    q.f7 = f7
    if kind == OPT_NADAM and family == AMP_PREP_OPT:
        ex.launch[OP_AMP_PREPARE64](q, 1)
        return
    ex.launch[OP_AMP_PREPARE](q, 1)


@always_inline
def amp_group_scalars_at(g: Int) -> Int:
    """The cell word of group g's three step scalars (a gated launch's Args.i7; lane core-asks)."""
    return amp_group_at(g) + AMP_GROUP_F5


def amp_step_groups[E: Exec](
    mut ex: E, table: PgSeqTable, lrs: List[Float32], P: FP, Gr: FP, s1: FP, s2: FP, s3: FP, cell: FP,
    lamb: NnLamb, plamb: PgSeqLamb,
) raises:
    """amp-fix (2026-12-08): GradScaler.step over parameter groups (Sequential.compile(param_groups=,
    grad_scaler=True)): autograd/nn_pgseq.mojo pgseq_step's launches in their order, each writing launch gated, skipped
    on the device when a gradient was not finite. torch's scaler skips the whole optimizer.step, so the groups share
    the cell's flag and taken-step count: one AMP_PREP_TAKE thread advances the count, then one AMP_PREP_GROUP thread
    a group advances that group's running products and writes its step scalars into its block of the cell (the
    formulas of pgseq_step's host scalars: opt_scalars and LAMB's bias corrections, at the TAKEN count, each group at
    its own rate `pgseq_rate`), then every run's update reads its group's block (Args.i7, autograd/amp_ops.mojo
    amp_scalars_at). Nothing is read back. Launches a step: pgseq_step's, plus 1 + G one-thread prepares (pgseq_step
    made the G groups' scalars on the host). Adafactor's grouped steps are the loop's per-tensor gated launches."""
    amp_prepare_take(ex, cell)
    var c0 = table.cfgs[0]
    var bias = plamb.on and (c0.flags & NN_LAMB_BIAS_CORRECTION) != 0  # LAMB's flags are optimizer-wide
    for g in range(table.groups()):  # driver-loop: over parameter groups (one prepare thread a group a step)
        var c = table.cfgs[g]
        amp_prepare_group(ex, cell, g, AMP_PREP_LAMB if plamb.on else AMP_PREP_OPT, c.kind, bias,
                          pgseq_rate[E](table, lrs, g), c.f1, c.f2, c.f7)
    if not plamb.on:
        for r in range(table.runs()):  # driver-loop: over runs of one group's tensors (a few a model)
            var g = table.run_group[r]
            var c = table.cfgs[g]
            var lo = table.run_lo[r]
            var a = Args()
            a.p0 = P.unsafe_offset(lo)
            a.p1 = Gr.unsafe_offset(lo)
            if c.kind == OPT_RMSPROP and (c.flags & 1) != 0:
                # nn_opt_step's binding: centered RMSprop keeps its gradient average in s1, its momentum in s3
                a.p2 = s3.unsafe_offset(lo)
                a.p3 = s2.unsafe_offset(lo)
                a.p4 = s1.unsafe_offset(lo)
            else:
                a.p2 = s1.unsafe_offset(lo)
                a.p3 = s2.unsafe_offset(lo)
                a.p4 = s3.unsafe_offset(lo)
            a.p5 = cell
            a.i0 = c.kind
            a.i2 = c.flags
            a.i7 = amp_group_at(g) + AMP_GROUP_F5
            a.f0 = pgseq_rate[E](table, lrs, g)
            a.f1 = c.f1
            a.f2 = c.f2
            a.f3 = c.eps
            a.f4 = c.wd
            ex.launch[OP_AMP_STEP](a, table.run_hi[r] - lo)
        return
    # LAMB: ONE clip over every tensor of every group, before any update (pgseq_step's order)
    var clip = (c0.flags & NN_LAMB_CLIP) != 0
    if clip:
        lamb_clip(ex, Gr, lamb.TAB, lamb.partsA, lamb.nrm, lamb.scal, lamb.nt, lamb.nb, c0.f7)
    for r in range(table.runs()):  # driver-loop: over runs of one group's tensors (a few a model)
        var g = table.run_group[r]
        var c = table.cfgs[g]
        var lo = table.run_lo[r]
        var u = Args()
        u.p0 = P.unsafe_offset(lo)
        u.p1 = Gr.unsafe_offset(lo)
        u.p2 = s1.unsafe_offset(lo)
        u.p3 = s2.unsafe_offset(lo)
        u.p4 = lamb.U.unsafe_offset(lo)
        u.p5 = lamb.scal
        u.p6 = cell
        u.i0 = 1 if clip else 0
        u.i7 = amp_group_at(g) + AMP_GROUP_F5
        u.f1 = c.f1
        u.f2 = c.f2
        u.f3 = c.eps
        u.f4 = c.wd
        u.f7 = (Float32(1.0) - c.f1) if (c0.flags & 4) != 0 else Float32(1.0)
        ex.launch[OP_AMP_LAMB_UPD](u, table.run_hi[r] - lo)
    if plamb.any_trust:
        lamb_trust(ex, P, lamb.U, lamb.TAB, lamb.partsA, lamb.partsB, lamb.ratio, lamb.nt, lamb.nb, c0.flags)
        for r in range(table.runs()):  # driver-loop: over runs (ratio one where the group takes no trust ratio)
            if not plamb.trust[table.run_group[r]]:
                lamb_unit_ratio(ex, lamb.ratio.unsafe_offset(table.run_t0[r]), table.run_nt[r])
    else:
        lamb_unit_ratio(ex, lamb.ratio, lamb.nt)
    for r in range(table.runs()):  # driver-loop: over runs of one group's tensors (a few a model)
        var lo = table.run_lo[r]
        var ap = Args()
        ap.p0 = P.unsafe_offset(lo)
        ap.p1 = lamb.U.unsafe_offset(lo)
        ap.p2 = lamb.ratio.unsafe_offset(table.run_t0[r])
        ap.p3 = plamb.TABS.unsafe_offset(plamb.tab_at[r])
        ap.p6 = cell
        ap.i0 = table.run_nt[r]
        ap.f0 = pgseq_rate[E](table, lrs, table.run_group[r])
        ex.launch[OP_AMP_LAMB_APPLY](ap, table.run_hi[r] - lo)


def amp_adafactor_prepare[E: Exec](mut ex: E, cell: FP, lr: Float32, beta2_decay: Float64) raises:
    """GradScaler.step(Adafactor), once a step before its tensors: the taken count, w and rho into the cell.
    audit-amp: beta2_decay travels as its float64 bits (a.i3), so w = t^beta2_decay is adafactor_update's own
    float64 power (a float32 word made it t^-0.800000011920929, not t^-0.8)."""
    var p = Args()
    p.p0 = cell
    p.i1 = AMP_PREP_ADAFACTOR
    p.i3 = Int(bitcast[DType.int64](beta2_decay))
    p.f0 = lr
    ex.launch[OP_AMP_PREPARE64](p, 1)


def amp_adafactor_update[E: Exec](
    mut ex: E, P: FP, G: FP, S1: FP, S2: FP, R: Int, columns: Int, lr: Float64, epsilon1: Float64, epsilon2: Float64,
    clip: Float64, decay: Float64, U: FP, sc: FP, parts: FP, cell: FP,
) raises:
    """sequence/adafactor_update.mojo adafactor_update's launches in their order over one tensor, w and rho from the
    cell (amp_adafactor_prepare), the launches that write P, S1 or S2 gated; the scratch launches as they are."""
    var C = af_columns(columns)
    var matrices = af_matrices(columns)
    var n = af_elements(R, columns)
    var eps1 = Float32(epsilon1)
    var eps1sq = ftz(identical_mul(eps1, eps1))
    var wd = Float32(decay)
    var fast = _fast_norms() and n >= FAST_NORM_MIN
    var blocked = _blocked_norms() and n > AF_NORM_BLOCK
    var a = Args()
    a.p0 = P
    a.p1 = sc
    a.p6 = cell
    a.i0 = n
    a.f0 = Float32(epsilon2)
    a.f1 = Float32(1.0)  # rho's sign (not maximize); its value is the cell's
    if fast:
        a.p2 = parts
        a.i2 = _chunk_sumsq(ex, P, 0, n, parts, 0)
    elif blocked:
        a.p2 = parts
        a.i2 = _blk_sumsq(ex, P, n, parts)
    ex.launch[OP_AMP_AF_ALPHA](a, 1)
    if wd != Float32(0.0):
        var s = Args()
        s.p0 = P
        s.p6 = cell
        s.f0 = Float32(1.0) - ftz(identical_mul(Float32(lr), wd))
        ex.launch[OP_AMP_AF_SCALE](s, n)
    if C > 0:
        var r = Args()
        r.p0 = G
        r.p1 = S1
        r.p6 = cell
        r.i0 = C
        ex.launch[OP_AMP_AF_ROW](r, R)
    if matrices > 0:
        # a tensor of more than two dimensions (lane w1047), adafactor_update's launches: the columns gated
        var k = Args()
        k.p0 = G
        k.p1 = S2
        k.p6 = cell
        k.i0 = R // matrices
        k.i1 = C
        k.i2 = 1
        ex.launch[OP_AMP_AF_COL](k, matrices * C)
        var means = ex.alloc(matrices)
        k.p0 = S1
        k.p1 = means
        k.i3 = AF_STACK_MEAN
        k.f0 = eps1
        ex.launch[OP_AF_STACK](k, matrices)
        k.p0 = G
        k.p1 = S1
        k.p2 = S2
        k.p3 = means
        k.p4 = U
        k.i3 = AF_STACK_UPDATE
        k.f0 = eps1sq
        ex.launch[OP_AF_STACK](k, n)
        ex.free(means)
    elif C > 0:
        var c = Args()
        c.p0 = G
        c.p1 = S2
        c.p6 = cell
        c.i0 = R
        c.i1 = C
        ex.launch[OP_AMP_AF_COL](c, C)
        var m = Args()
        m.p0 = S1
        m.p1 = sc
        m.i0 = R
        m.f0 = eps1
        ex.launch[OP_AF_RMEAN](m, 1)
        var u = Args()
        u.p0 = G
        u.p1 = S1
        u.p2 = S2
        u.p3 = sc
        u.p4 = U
        u.i0 = C
        u.f0 = eps1sq
        ex.launch[OP_AF_UPDATE_MAT](u, n)
    else:
        var v = Args()
        v.p0 = G
        v.p1 = S1
        v.p2 = U
        v.p6 = cell
        v.f1 = eps1sq
        ex.launch[OP_AMP_AF_VEC](v, n)
    var d = Args()
    d.p0 = U
    d.p1 = sc
    d.i0 = n
    d.f0 = Float32(clip)
    if fast:
        d.p2 = parts
        d.i2 = _chunk_sumsq(ex, U, 0, n, parts, 0)
    elif blocked:
        d.p2 = parts
        d.i2 = _blk_sumsq(ex, U, n, parts)
    ex.launch[OP_AF_DENOM](d, 1)
    var ap = Args()
    ap.p0 = P
    ap.p1 = U
    ap.p2 = sc
    ap.p6 = cell
    ex.launch[OP_AMP_AF_APPLY](ap, n)
