# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS AND REFUSALS OF MIXED-PRECISION TRAINING (lane mixed-precision, 2026-12-07; autograd/amp.mojo is the
module note). A leaf: compile's admission (autograd/sequential_compile_admit.mojo), the fit's setup
(autograd/model_execution.mojo) and the fit loop (autograd/model.mojo) read the same words and refusals from here,
without importing the tape or the backward rules. Once a compile or a fit; never inside a loop."""
from sequence.ops import OPT_SGD, OPT_ADAM, OPT_ADAMW, OPT_RMSPROP, OPT_ADAGRAD, OPT_ADAMAX
from autograd.amp_ops import AMP_OFF, AMP_FLOAT16, AMP_BFLOAT16
from checks.mode_policy import FAST_BUILD

#: The fit's float words of compile's mixed-precision options, behind this mark after the loss words
#: (autograd/nn_losses3.mojo NN_LOSS_MARK) and before the parameter groups' (a group block starts with its group
#: count, never the mark), only when autocast or the scaler is on: [NN_AMP_MARK, dtype (AMP_FLOAT16 / AMP_BFLOAT16, 0
#: none), grad_scaler (0 / 1), init_scale, growth_factor, backoff_factor, growth_interval]. compile's stored words
#: carry the same seven words after its SEQ_COMPILE_WORDS (autograd/sequential_compile_admit.mojo seq_compile_amp_at),
#: and a checkpoint's float words carry them where the fit reads them.
comptime NN_AMP_MARK = 0x414D5057
comptime NN_AMP_WORDS = 7

#: GradScaler's defaults (torch.amp.GradScaler.__init__)
comptime AMP_INIT_SCALE = 65536.0
comptime AMP_GROWTH_FACTOR = 2.0
comptime AMP_BACKOFF_FACTOR = 0.5
comptime AMP_GROWTH_INTERVAL = 2000

#: the fit's training-state words of the scaler (autograd/model.mojo FS_AMP .. FS_AMP + AMP_STATE_WORDS - 1):
#: [flags, the scale (float32 bits), the growth tracker, the optimizer's step count]. The flags word: AMP_PART_SCALER
#: once a scaled fit wrote the scale and the tracker; AMP_PART_TAKEN (amp-fix, 2026-12-08) when the fourth word is the
#: optimizer's TRUE step count (the steps actually taken). A scaled fit writes both; any fit resumed from a state whose
#: steps were skipped carries the true count forward (autograd/model.mojo `_fit_opt_skip`, `_fit_taken_store`), so
#: every resume, with or without the scaler, steps the optimizer at the right t. A state without AMP_PART_TAKEN (every
#: checkpoint before amp-fix, flags 0 or 1) holds the SKIPPED steps in the fourth word (0 when no step was skipped),
#: and loads as it did: the true count is the counted steps less it.
comptime AMP_STATE_WORDS = 4
comptime AMP_PART_SCALER = 1
comptime AMP_PART_TAKEN = 2


struct ProgramScalerState(ImplicitlyCopyable, Movable):
    """Lane w1065: THE SCALER STATE of a training checkpoint (autograd/program_array_position.mojo carries one): what
    torch.amp.GradScaler's state_dict holds (the scale, the two factors, the interval and the growth count) and the skipped
    steps, which the dropout keys of a continued fit count (autograd/program_runtime.mojo `_FitScaler`). `present` False:
    the fit had no enabled scaler."""
    var present: Bool
    var scale: Float32
    var growth_factor: Float32
    var backoff_factor: Float32
    var growth_interval: Int
    var tracker: Int
    var skipped: Int

    def __init__(out self):
        self.present = False
        self.scale = Float32(1.0)
        self.growth_factor = Float32(2.0)
        self.backoff_factor = Float32(0.5)
        self.growth_interval = 1
        self.tracker = 0
        self.skipped = 0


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
    nn_amp_admit_build(kind)
    if not scaler:
        return
    amp_scaler_admit(init_scale, growth_factor, backoff_factor, growth_interval)


def nn_amp_admit_build(kind: Int) raises:
    """THE IDENTICAL-BUILD RULE (amp-fix, 2026-12-08, the orchestrator's decision; one body for compile, the fit's
    setup and its dispatch). Autocast (16-bit operands: float16 and bfloat16 products do not give float32's bits) is
    `fast` training only: an identical build refuses it. A gradient scaler WITHOUT autocast is float32 arithmetic with
    power-of-two scales and a deterministic skip rule, so it trains in `identical` everywhere (Sequential.fit, train_step,
    Program.fit, nn.GradScaler) with the same bits on every vendor. Every kernel it runs is one an identical build
    already runs, with identical arithmetic (autograd/amp_ops.mojo: OP_AMP_UNSCALE identical_div and the float32
    product; OP_AMP_PREPARE identical_mul / identical_div / identical_sqrt, sequence/recurrent.mojo opt_scalars' formula
    on the taken count; OP_AMP_STEP op_opt; OP_AMP_UPDATE identical_mul; the gated LAMB / RAdam / Adadelta / Adafactor
    bodies of autograd/nn_optim_ops.mojo, each the body it gates; lamb_core's clip and trust launches; the loss times
    the scale, the tape's multiply; OP_AMP_PREPARE64, the float64 step scalars of NAdam, RAdam and Adafactor in the two
    words of core/d64_words.mojo, the same bodies the host step forms them with: sequence/opt_torch_scalars64.mojo)."""
    if kind == AMP_OFF:
        return
    comptime if not FAST_BUILD:
        raise Error("ValueError: autocast is fast-mode training: float16 and bfloat16 products do not give float32's "
                    + "bits, so the identical build does not train with it; use the fast build, or grad_scaler alone")


def amp_scaler_admit(init_scale: Float64, growth_factor: Float64, backoff_factor: Float64,
                     growth_interval: Float64) raises:
    """GradScaler's own refusals (lane mixed-precision2: the one body of Sequential.compile's grad_scaler and of the
    standalone nn.GradScaler, autograd/amp_scaler.mojo)."""
    # torch.amp.GradScaler.__init__: `assert growth_factor > 1.0, "The growth factor must be > 1.0."`,
    # `assert backoff_factor < 1.0, "The backoff factor must be < 1.0."`
    if not (growth_factor > 1.0):
        raise Error("ValueError: The growth factor must be > 1.0.")
    if not (backoff_factor < 1.0):
        raise Error("ValueError: The backoff factor must be < 1.0.")
    # the scale and the factors are float32 words on the device (torch keeps a float32 scale too): a scale that is
    # not a positive finite float32, or a factor that is not a positive finite float32, would make every step
    # non-finite (torch has no refusal; these name the cause)
    if not (_finite64(init_scale) and init_scale > 0.0 and Float32(init_scale) <= Float32.MAX_FINITE
            and Float32(init_scale) > Float32(0.0)):
        raise Error("ValueError: init_scale must be a positive finite float32 number")
    if not (_finite64(growth_factor) and Float32(growth_factor) <= Float32.MAX_FINITE):
        raise Error("ValueError: growth_factor must be a finite float32 number")
    if not (backoff_factor > 0.0):
        raise Error("ValueError: backoff_factor must be > 0")
    # the growth tracker is a float32 value on the device (exact to 2^24): torch has no bound; this one names it
    if not (growth_interval >= 1.0 and growth_interval <= 16777216.0 and Float64(Int(growth_interval))
            == growth_interval):
        raise Error("ValueError: growth_interval must be an integer from 1 to 16777216")


def nn_amp_admit_fit(amp: AmpConfig, opt_kind: Int, grouped: Bool, adafactor: Bool, lamb: Bool, opt2: Bool) raises:
    """The refusals of what the AMP instance of the fit loop does not train (compile and the fit's dispatch). Lane
    mixed-precision2: autocast trains every optimizer, with or without param_groups (the grouped instances of the
    loop); the scaler steps every optimizer (lamb, nadam, radam, adadelta and adafactor too: their counters on the
    device, autograd/amp.mojo). amp-fix (2026-12-08): the scaler steps parameter groups too (autograd/amp.mojo
    amp_step_groups: each group's products and scalars in its block of the cell, autograd/amp_ops.mojo
    AMP_PREP_GROUP); the refusal of grad_scaler with param_groups is removed. `opt_kind`, `grouped`, `adafactor`,
    `lamb` and `opt2` are kept for the callers' words; none refuses now."""
    if not amp.on():
        return
