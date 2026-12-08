# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE ELEMENT BODIES OF MIXED-PRECISION TRAINING (`Sequential.compile(autocast=, grad_scaler=)`, lane mixed-precision,
# 2026-12-07; the drivers are autograd/amp.mojo and autograd/model.mojo's AMP instance of the fit loop).
#
# One `@always_inline` body per code, shared by HostExec and DeviceExec through sequence/dispatch.mojo (the codes sit
# in the Sequential optimizer family's range, autograd/nn_optim_ops.mojo 7540..7559, which dispatches them), so the
# host column and every GPU run the same words. Nothing here is reached by a fit compiled without autocast: no
# existing optimizer, schedule, loss or layer body changes.
#
# THE REFERENCE (PyTorch 2.x, torch.amp):
#   round     torch.autocast's casts: a float32 tensor cast to float16 (IEEE binary16, round to nearest even:
#             core/half_round.mojo half_round_bits) or to bfloat16 (c10::BFloat16 round_to_nearest_even: a NaN is
#             the quiet 0x7FC0, else (u + 0x7FFF + ((u >> 16) & 1)) >> 16; no flush, bfloat16 keeps float32's
#             exponent range), the value held in a float32 word. The backward of a cast is the cast of the gradient
#             back to the source dtype; the gradient of a half tensor is itself half (autograd keeps a gradient in
#             its tensor's dtype), so the rule rounds the incoming gradient the same way (autograd/amp.mojo AmpRules).
#   unscale   torch._amp_foreach_non_finite_check_and_unscale_ (aten/src/ATen/native/cuda/AmpKernels.cu): for each
#             gradient value `val`, `if (!isfinite(val)) *found_inf = 1.f;` then `inv_scale == 1.f ? val :
#             val * inv_scale`, inv_scale = 1 / scale (GradScaler.unscale_: `self._scale.double().reciprocal()
#             .float()`; here the float32 quotient of 1 by the float32 scale: the same float for every power-of-two
#             scale the update rule makes from a power-of-two init_scale).
#   prepare   GradScaler.step's skip, kept on the device: torch's `if not sum(found_inf): optimizer.step()` reads the
#             flag on the host (`.item()`); a fit on the GPU path reads nothing back, so the optimizer's step
#             counter and its bias-correction products live in the cell and advance only on a step that is taken
#             (the counter of a skipped step does not move, as torch's `state['step']` does not). One thread.
#   step      sequence/ops.mojo op_opt with the cell's counter and scalars, skipped when the flag is set.
#   update    torch._amp_update_scale_ (AmpKernels.cu amp_update_scale_cuda_kernel): found_inf: scale *=
#             backoff_factor, growth_tracker = 0; else successful = growth_tracker + 1; successful ==
#             growth_interval: new_scale = scale * growth_factor, kept only when finite, growth_tracker = 0; else
#             growth_tracker = successful. Then the flag is cleared for the next step (torch makes a fresh found_inf
#             a step). One thread. torch multiplies the float scale by the double factor; here the float32 factor
#             (the same float for 2.0 and 0.5, the defaults).
#
# THE CELL (AMP_CELL_WORDS float32 words, one device buffer a fit): the scale; the found_inf flag (0.0 / 1.0); the
# growth tracker, the skipped optimizer steps and the taken optimizer steps (float32 values, exact to 2^24: the
# admission caps growth_interval there; a taken count past 2^24 rounds, as the host's Float32(t - 1) of Adagrad
# does); beta1^t and beta2^t of the taken steps; the step's three scalars (op_opt's f5, f6, f7).
from std.memory import bitcast
from sequence.ops import FP, Args, ld, st, mul, op_opt, OPT_SGD, OPT_ADAM, OPT_ADAMW, OPT_RMSPROP, OPT_ADAGRAD
from sequence.ops import OPT_ADAMAX
from checks.numerics import ftz, identical_div, identical_mul, identical_sqrt
from core.half_round import half_round_bits

comptime OP_AMP_ROUND = 7544
comptime OP_AMP_UNSCALE = 7545
comptime OP_AMP_PREPARE = 7546
comptime OP_AMP_STEP = 7547
comptime OP_AMP_UPDATE = 7548
comptime OP_AMP_FIRST = OP_AMP_ROUND
comptime OP_AMP_LAST = OP_AMP_UPDATE

#: autocast's low-precision dtypes (the compile word; 0: autocast off)
comptime AMP_OFF = 0
comptime AMP_FLOAT16 = 1
comptime AMP_BFLOAT16 = 2

#: the cell's words (module note)
comptime AMP_CELL_SCALE = 0
comptime AMP_CELL_FOUND = 1
comptime AMP_CELL_TRACKER = 2
comptime AMP_CELL_SKIPPED = 3
comptime AMP_CELL_TAKEN = 4
comptime AMP_CELL_PW1 = 5
comptime AMP_CELL_PW2 = 6
comptime AMP_CELL_F5 = 7
comptime AMP_CELL_F6 = 8
comptime AMP_CELL_F7 = 9
comptime AMP_CELL_WORDS = 10


@always_inline
def amp_bf16_round_bits(b: UInt32) -> UInt32:
    """The float32 bits of the bfloat16 value nearest to float32 bits `b`: c10::BFloat16's round_to_nearest_even
    (a NaN is the quiet NaN 0x7FC0 << 16; an overflow rounds into the infinity encoding). Integer statements only."""
    if (b & UInt32(0x7F800000)) == UInt32(0x7F800000) and (b & UInt32(0x007FFFFF)) != UInt32(0):
        return UInt32(0x7FC00000)
    var r = (b + UInt32(0x7FFF) + ((b >> UInt32(16)) & UInt32(1))) >> UInt32(16)
    return r << UInt32(16)


@always_inline
def amp_round_bits(b: UInt32, kind: Int) -> UInt32:
    """`b` rounded to autocast's dtype `kind` (AMP_FLOAT16 or AMP_BFLOAT16), held in float32 bits."""
    if kind == AMP_BFLOAT16:
        return amp_bf16_round_bits(b)
    return half_round_bits(b)


@always_inline
def _word_int(p: FP, k: Int) -> Int:
    # a counter is held as a float32 value (exact to 2^24; growth_interval is admitted up to 2^24), never as int32
    # bits: the cell is copied by OP_COPY (the best-epoch snapshot), whose flush to zero would erase small patterns
    return Int(p.unsafe_load(k))


@always_inline
def _put_int(p: FP, k: Int, v: Int):
    p.unsafe_store(k, Float32(v))


@always_inline
def op_amp_round(t: Int, a: Args):
    """p1[t] = p0[t] rounded to dtype i0 (AMP_FLOAT16 / AMP_BFLOAT16), as bit patterns (never through ld / st):
    the forward of an autocast cast and the backward of its gradient. p1 may be p0 (in place)."""
    var w = bitcast[DType.uint32](a.p0.unsafe_load(t))
    a.p1.unsafe_store(t, bitcast[DType.float32](amp_round_bits(w, a.i0)))


@always_inline
def op_amp_unscale(t: Int, a: Args):
    """p0 the gradients (in place), p1 the cell: the flag is set by any non-finite word (read as it is stored,
    before the product), then the word times 1 / scale (left as it is when that is 1)."""
    var g = a.p0.unsafe_load(t)
    var bits = bitcast[DType.uint32](g)
    if (bits & UInt32(0x7F800000)) == UInt32(0x7F800000):
        # every thread that sees one stores the same 1.0: a benign race
        a.p1.unsafe_store(AMP_CELL_FOUND, Float32(1.0))
    var inv = ftz(identical_div(Float32(1.0), a.p1.unsafe_load(AMP_CELL_SCALE)))
    if inv != Float32(1.0):
        st(a.p0, t, mul(ld(a.p0, t), inv))


@always_inline
def op_amp_prepare(t: Int, a: Args):
    """One thread. p0 the cell; i0 the optimizer kind, f0 lr, f1 beta1 / lr_decay, f2 beta2, f7 op_opt's f7
    (dampening / RMSprop momentum). A step whose flag is set changes nothing; otherwise the taken-step counter and
    the running products advance and the step's scalars are written: sequence/recurrent.mojo opt_scalars, word for
    word, on the device (for the kinds the scaler admits: sgd, adam, adamw, rmsprop, adagrad, adamax)."""
    var c = a.p0
    if c.unsafe_load(AMP_CELL_FOUND) != Float32(0.0):
        return
    var taken = _word_int(c, AMP_CELL_TAKEN) + 1
    _put_int(c, AMP_CELL_TAKEN, taken)
    var kind = a.i0
    var lr = a.f0
    var f5 = Float32(0.0)
    var f6 = Float32(0.0)
    if kind == OPT_ADAM or kind == OPT_ADAMW or kind == OPT_ADAMAX:
        var pw1 = ftz(identical_mul(c.unsafe_load(AMP_CELL_PW1), a.f1))
        var pw2 = ftz(identical_mul(c.unsafe_load(AMP_CELL_PW2), a.f2))
        c.unsafe_store(AMP_CELL_PW1, pw1)
        c.unsafe_store(AMP_CELL_PW2, pw2)
        f5 = ftz(identical_div(lr, Float32(1.0) - pw1))
        if kind != OPT_ADAMAX:
            f6 = ftz(identical_sqrt(Float32(1.0) - pw2))
    elif kind == OPT_ADAGRAD:
        f5 = ftz(identical_div(lr, Float32(1.0) + ftz(identical_mul(Float32(taken - 1), a.f1))))
    c.unsafe_store(AMP_CELL_F5, f5)
    c.unsafe_store(AMP_CELL_F6, f6)
    c.unsafe_store(AMP_CELL_F7, a.f7)


@always_inline
def op_amp_step(t: Int, a: Args):
    """op_opt's update of parameter t (p0 .. p4, i0 kind, i2 flags, f0 .. f4 as op_opt reads them) with the cell's
    (p5) taken-step counter and scalars, or nothing when the cell's flag is set (the skipped step)."""
    var c = a.p5
    if c.unsafe_load(AMP_CELL_FOUND) != Float32(0.0):
        return
    var b = a
    b.i1 = _word_int(c, AMP_CELL_TAKEN)
    b.f5 = c.unsafe_load(AMP_CELL_F5)
    b.f6 = c.unsafe_load(AMP_CELL_F6)
    b.f7 = c.unsafe_load(AMP_CELL_F7)
    op_opt(t, b)


@always_inline
def op_amp_update(t: Int, a: Args):
    """One thread. p0 the cell; f0 growth_factor, f1 backoff_factor, i0 growth_interval: torch's
    _amp_update_scale_ (module note), a skipped step counted, then the flag cleared."""
    var c = a.p0
    var scale = c.unsafe_load(AMP_CELL_SCALE)
    if c.unsafe_load(AMP_CELL_FOUND) != Float32(0.0):
        c.unsafe_store(AMP_CELL_SCALE, identical_mul(scale, a.f1))
        _put_int(c, AMP_CELL_TRACKER, 0)
        _put_int(c, AMP_CELL_SKIPPED, _word_int(c, AMP_CELL_SKIPPED) + 1)
    else:
        var successful = _word_int(c, AMP_CELL_TRACKER) + 1
        if successful == a.i0:
            var grown = identical_mul(scale, a.f0)
            if (bitcast[DType.uint32](grown) & UInt32(0x7F800000)) != UInt32(0x7F800000):
                c.unsafe_store(AMP_CELL_SCALE, grown)
            _put_int(c, AMP_CELL_TRACKER, 0)
        else:
            _put_int(c, AMP_CELL_TRACKER, successful)
    c.unsafe_store(AMP_CELL_FOUND, Float32(0.0))


@always_inline
def apply_amp[OP: Int](t: Int, a: Args):
    comptime if OP == OP_AMP_ROUND:
        op_amp_round(t, a)
    elif OP == OP_AMP_UNSCALE:
        op_amp_unscale(t, a)
    elif OP == OP_AMP_PREPARE:
        op_amp_prepare(t, a)
    elif OP == OP_AMP_STEP:
        op_amp_step(t, a)
    elif OP == OP_AMP_UPDATE:
        op_amp_update(t, a)
