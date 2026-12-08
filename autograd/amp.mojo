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
from std.memory import bitcast
from sequence.exec_trait import Exec
from sequence.ops import (
    FP, Args, OPT_SGD, OPT_ADAM, OPT_ADAMW, OPT_RMSPROP, OPT_ADAGRAD, OPT_ADAMAX,
)
from sequence.recurrent import OptConfig
from autograd.tape import Tape, Tensor, BackwardRules
from autograd.model_blocks import ModelRules
from autograd.amp_ops import (
    OP_AMP_ROUND, OP_AMP_UNSCALE, OP_AMP_PREPARE, OP_AMP_STEP, OP_AMP_UPDATE, AMP_OFF, AMP_FLOAT16, AMP_BFLOAT16,
    AMP_CELL_SCALE, AMP_CELL_FOUND, AMP_CELL_TRACKER, AMP_CELL_SKIPPED, AMP_CELL_TAKEN, AMP_CELL_PW1, AMP_CELL_PW2,
    AMP_CELL_WORDS,
)
from checks.mode_policy import FAST_BUILD

#: The fit's float words of compile's mixed-precision options, behind this mark after the loss words
#: (autograd/nn_losses3.mojo NN_LOSS_MARK) and before the parameter groups' (a group block starts with its group
#: count, never the mark), only when autocast or the scaler is on: [NN_AMP_MARK, dtype (AMP_FLOAT16 / AMP_BFLOAT16, 0
#: none), grad_scaler (0 / 1), init_scale, growth_factor, backoff_factor, growth_interval].
comptime NN_AMP_MARK = 0x414D5057
comptime NN_AMP_WORDS = 7

#: GradScaler's defaults (torch.amp.GradScaler.__init__)
comptime AMP_INIT_SCALE = 65536.0
comptime AMP_GROWTH_FACTOR = 2.0
comptime AMP_BACKOFF_FACTOR = 0.5
comptime AMP_GROWTH_INTERVAL = 2000

#: the custom tape tag of a cast node (AmpRules; clear of every rule family's tags)
comptime AMP_ROUND_TAG = 0x414D50

#: the fit's training-state words of the scaler (autograd/model.mojo FS_AMP .. FS_AMP + AMP_STATE_WORDS - 1):
#: [1 once a scaled fit wrote them, the scale (float32 bits), the growth tracker, the skipped optimizer steps]
comptime AMP_STATE_WORDS = 4


struct AmpConfig(ImplicitlyCopyable, Movable):
    """compile's mixed-precision options of one fit (the NN_AMP_MARK words), admitted once a fit."""
    var kind: Int
    var scaler: Bool
    var init_scale: Float32
    var growth_factor: Float32
    var backoff_factor: Float32
    var growth_interval: Int

    def __init__(out self):
        self.kind = AMP_OFF
        self.scaler = False
        self.init_scale = Float32(AMP_INIT_SCALE)
        self.growth_factor = Float32(AMP_GROWTH_FACTOR)
        self.backoff_factor = Float32(AMP_BACKOFF_FACTOR)
        self.growth_interval = AMP_GROWTH_INTERVAL

    def on(self) -> Bool:
        """The fit runs the AMP instance of the loop (autocast, the scaler or both)."""
        return self.kind != AMP_OFF or self.scaler


def _finite64(v: Float64) -> Bool:
    return v == v and abs(v) <= 1.7976931348623157e308


def nn_amp_name(kind: Int) -> String:
    if kind == AMP_FLOAT16:
        return String("float16")
    if kind == AMP_BFLOAT16:
        return String("bfloat16")
    return String("None")


def nn_amp_admit(kind: Int, scaler: Bool, init_scale: Float64, growth_factor: Float64, backoff_factor: Float64,
                 growth_interval: Float64) raises:
    """The refusals of compile's mixed-precision options (compile and model_fit_setup both call it), GradScaler's
    own words where torch has them."""
    if kind != AMP_OFF and kind != AMP_FLOAT16 and kind != AMP_BFLOAT16:
        raise Error("ValueError: autocast must be None, 'float16' or 'bfloat16'")
    if kind == AMP_OFF and not scaler:
        return
    comptime if not FAST_BUILD:
        raise Error("ValueError: autocast and grad_scaler are fast-mode training: float16 and bfloat16 products do "
                    + "not give float32's bits, so the identical build does not train with them; use the fast build")
    if not scaler:
        return
    # torch.amp.GradScaler.__init__: `assert growth_factor > 1.0, "The growth factor must be > 1.0."`,
    # `assert backoff_factor < 1.0, "The backoff factor must be < 1.0."`
    if not (growth_factor > 1.0):
        raise Error("ValueError: The growth factor must be > 1.0.")
    if not (backoff_factor < 1.0):
        raise Error("ValueError: The backoff factor must be < 1.0.")
    # the scale and the factors are float32 words on the device (torch keeps a float32 scale too): a scale that is
    # not a positive finite float32, or a factor that is not a positive finite float32, would make every step
    # non-finite (torch has no refusal; this one names the cause)
    if not (_finite64(init_scale) and init_scale > 0.0 and Float32(init_scale) <= Float32.MAX_FINITE
            and Float32(init_scale) > Float32(0.0)):
        raise Error("ValueError: init_scale must be a positive finite float32 number")
    if not (_finite64(growth_factor) and Float32(growth_factor) <= Float32.MAX_FINITE):
        raise Error("ValueError: growth_factor must be a finite float32 number")
    if not (backoff_factor > 0.0):
        raise Error("ValueError: backoff_factor must be > 0")
    if not (growth_interval >= 1.0 and growth_interval <= 2147483647.0 and Float64(Int(growth_interval))
            == growth_interval):
        raise Error("ValueError: growth_interval must be an integer >= 1")


def nn_amp_admit_fit(amp: AmpConfig, opt_kind: Int, grouped: Bool, adafactor: Bool, lamb: Bool, opt2: Bool) raises:
    """The fit-side refusals (once a fit): what the AMP instance of the loop does not train."""
    if not amp.on():
        return
    if grouped:
        raise Error("NotImplementedError: autocast and grad_scaler train one parameter group: compile without "
                    + "param_groups and no_decay to train in mixed precision")
    if adafactor:
        raise Error("NotImplementedError: autocast and grad_scaler do not train with adafactor; choose another "
                    + "optimizer")
    if not amp.scaler:
        return
    if not (opt_kind == OPT_SGD or opt_kind == OPT_ADAM or opt_kind == OPT_ADAMW or opt_kind == OPT_RMSPROP
            or opt_kind == OPT_ADAGRAD or opt_kind == OPT_ADAMAX) or lamb or opt2:
        raise Error("NotImplementedError: grad_scaler steps sgd, momentum, adam, adamw, rmsprop, adagrad and adamax: "
                    + "a skipped step is decided on the device, and this optimizer's step reads scalars the host "
                    + "advances; train it with autocast='bfloat16' and grad_scaler=False (bfloat16 needs no scaler)")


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
    w[AMP_CELL_TRACKER] = bitcast[DType.float32](Int32(tracker))
    w[AMP_CELL_SKIPPED] = bitcast[DType.float32](Int32(skipped))
    w[AMP_CELL_TAKEN] = bitcast[DType.float32](Int32(taken))
    w[AMP_CELL_PW1] = pw1
    w[AMP_CELL_PW2] = pw2
    var cell = ex.alloc(AMP_CELL_WORDS)
    ex.upload(cell, FP(unsafe_from_address=Int(w.unsafe_ptr())), AMP_CELL_WORDS)
    ex.sync()
    _ = w^
    return cell


def amp_cell_read[E: Exec](mut ex: E, cell: FP, mut dst: List[Float32]) raises:
    """The cell's words to the host, once a fit (after the fit's last sync)."""
    dst = List[Float32](length=AMP_CELL_WORDS, fill=Float32(0.0))
    ex.download(FP(unsafe_from_address=Int(dst.unsafe_ptr())), cell, AMP_CELL_WORDS)


def amp_word_int(w: List[Float32], k: Int) -> Int:
    return Int(bitcast[DType.int32](w[k]))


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
