# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MIXED-PRECISION TRAINING OF A SEQUENTIAL MODEL (lane mixed-precision, 2026-12-07): PyTorch's automatic mixed
precision, `torch.autocast(dtype=torch.float16 | torch.bfloat16)` around the forward and the loss, and
`torch.amp.GradScaler` around the backward and the optimizer step, as `Sequential.compile(autocast=, grad_scaler=,
init_scale=, growth_factor=, backoff_factor=, growth_interval=)`. `fast` mode only: a half-precision product does not
give float32's bits (AGENTS.md: BF16 tensor cores are not identical), so an identical build refuses the options.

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
the values are the half kernels' values up to the order of the float32 accumulation. The speed and the memory of a
half-precision storage are NOT delivered by this lane: the operands are float32 words holding half values (design
in the lane's RESULT: route the cast Linear through gemm/fast_bf16_resident.mojo's resident images).

THE GRADIENT. autograd keeps a tensor's gradient in its dtype, so the gradient of every half tensor is rounded to the
dtype once, after its consumers' contributions are summed (torch sums them in half, rounding each partial sum: the
one difference, and why `fast`). Every half tensor here is the output of one cast node (AmpRules' tag), whose
backward is that rounding.

THE SCALER (GradScaler's semantics, autograd/amp_ops.mojo module note): the loss is multiplied by the scale before
the backward (a tape product with the cell's scale word: its gradient seeds the backward with the scale); the
gradients are unscaled with the non-finite check after the backward (before accumulation's mean and before the clip:
torch's "unscale before clip"); the optimizer step is skipped on the device when a gradient is not finite; the scale
is updated after every optimizer step. The skip is decided on the device (no read back), so the scaler steps the
optimizers whose step scalars the device advances: sgd (and momentum), adam, adamw, rmsprop, adagrad, adamax. The
scaler's state (scale, growth tracker, skipped steps) is part of the fit's training state (autograd/model.mojo FS_AMP),
so a resumed fit, train_step after a fit and a saved checkpoint continue it.

Nothing here runs for a fit compiled without these options: autograd/model.mojo's fit loop has an AMP instance
(chosen once a fit), and the float32 instance is compiled as it was.
"""
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OPT_RMSPROP
from sequence.recurrent import OptConfig
from autograd.tape import Tape, Tensor, BackwardRules
from autograd.model_blocks import ModelRules
from autograd.amp_ops import (
    OP_AMP_ROUND, OP_AMP_UNSCALE, OP_AMP_PREPARE, OP_AMP_STEP, OP_AMP_UPDATE, AMP_CELL_SCALE, AMP_CELL_TRACKER,
    AMP_CELL_SKIPPED, AMP_CELL_TAKEN, AMP_CELL_PW1, AMP_CELL_PW2, AMP_CELL_WORDS,
)
# the words, the config and the refusals (a leaf, also read by compile's admission)
from autograd.amp_words import AmpConfig

#: the custom tape tag of a cast node (AmpRules; clear of every rule family's tags)
comptime AMP_ROUND_TAG = 0x414D50


# ---------------------------------------------------------------- the cast node and its backward
@fieldwise_init
struct AmpRules(BackwardRules, ImplicitlyCopyable, Movable):
    """ModelRules plus the cast node's backward (AMP_ROUND_TAG): the incoming gradient rounded to the cast's dtype
    (saved.i0) into the input's destination, one launch, every word written (no zero fill)."""
    var inner: ModelRules

    def supports(self, tag: Int) -> Bool:
        if tag == AMP_ROUND_TAG:
            return True
        return self.inner.supports(tag)

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        if tag == AMP_ROUND_TAG:
            return False
        return self.inner.zeroed_destination(tag, saved, edge)

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        if tag == AMP_ROUND_TAG:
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
def amp_cell_open[E: Exec](mut ex: E, scale: Float32, tracker: Int, skipped: Int, taken: Int, pw1: Float32,
                           pw2: Float32) raises -> FP:
    """The fit's cell (autograd/amp_ops.mojo module note), uploaded once a fit."""
    var w = List[Float32](length=AMP_CELL_WORDS, fill=Float32(0.0))
    w[AMP_CELL_SCALE] = scale
    w[AMP_CELL_TRACKER] = Float32(tracker)
    w[AMP_CELL_SKIPPED] = Float32(skipped)
    w[AMP_CELL_TAKEN] = Float32(taken)
    w[AMP_CELL_PW1] = pw1
    w[AMP_CELL_PW2] = pw2
    var cell = ex.alloc(AMP_CELL_WORDS)
    # upload reads the host words in the call (exec_trait: only download_async defers); no wait is added here, the
    # fit's setup drains its queue once before the loop
    ex.upload(cell, FP(unsafe_from_address=Int(w.unsafe_ptr())), AMP_CELL_WORDS)
    _ = w^
    return cell


def amp_cell_read[E: Exec](mut ex: E, cell: FP, mut dst: List[Float32]) raises:
    """The cell's words to the host, once a fit (after the fit's last sync)."""
    dst = List[Float32](length=AMP_CELL_WORDS, fill=Float32(0.0))
    ex.download(FP(unsafe_from_address=Int(dst.unsafe_ptr())), cell, AMP_CELL_WORDS)


def amp_word_int(w: List[Float32], k: Int) -> Int:
    return Int(w[k])  # a counter word is a float32 value (autograd/amp_ops.mojo THE CELL)


def amp_scale_loss[E: Exec](mut tape: Tape, mut ex: E, loss: Tensor, cell: FP) raises -> Tensor:
    """GradScaler.scale(loss): the loss times the cell's scale word, a tape product whose backward seeds the loss's
    gradient with the scale (the scale is read in place, no gradient)."""
    var s = tape.variable(ex, cell + AMP_CELL_SCALE, 1, 1, False)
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
    var p = Args()
    p.p0 = cell
    p.i0 = cfg.kind
    p.f0 = lr
    p.f1 = cfg.f1
    p.f2 = cfg.f2
    p.f7 = cfg.f7
    ex.launch[OP_AMP_PREPARE](p, 1)
    var a = Args()
    a.p0 = P
    a.p1 = Gr
    if cfg.kind == OPT_RMSPROP and (cfg.flags & 1) != 0:
        a.p2 = s3
        a.p3 = s2
        a.p4 = s1
    else:
        a.p2 = s1
        a.p3 = s2
        a.p4 = s3
    a.p5 = cell
    a.i0 = cfg.kind
    a.i2 = cfg.flags
    a.f0 = lr
    a.f1 = cfg.f1
    a.f2 = cfg.f2
    a.f3 = cfg.eps
    a.f4 = cfg.wd
    ex.launch[OP_AMP_STEP](a, n)


def amp_update[E: Exec](mut ex: E, cell: FP, amp: AmpConfig) raises:
    """GradScaler.update(): the scale's rule (one thread), the flag cleared."""
    var a = Args()
    a.p0 = cell
    a.f0 = amp.growth_factor
    a.f1 = amp.backoff_factor
    a.i0 = amp.growth_interval
    ex.launch[OP_AMP_UPDATE](a, 1)
