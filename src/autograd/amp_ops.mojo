# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
# does); beta1^t and beta2^t of the taken steps; the step's three scalars (op_opt's f5, f6, f7); since lane
# mixed-precision2 NAdam's mu product of the taken steps. Lane mixed-precision2 also moved the step counters of LAMB,
# NAdam, RAdam, Adadelta and Adafactor here (OP_AMP_PREPARE's families) and gates their writing launches
# (OP_AMP_GATED_FIRST .. OP_AMP_GATED_LAST, bodies in autograd/nn_optim_ops.mojo), so the scaler skips their steps on
# the device too.
from std.memory import bitcast
from sequence.ops import FP, Args, ld, st, mul, op_opt_with, OPT_SGD, OPT_ADAM, OPT_ADAMW, OPT_RMSPROP, OPT_ADAGRAD
from sequence.ops import OPT_ADAMAX, OPT_NADAM
from checks.numerics import ftz, identical_div, identical_mul, identical_sqrt, identical_pow64, pinned_mul_f64
from checks.numerics import f32_to_bf16_bits_rne  # lane w641a: the one bfloat16 narrowing
from sequence.opt_torch_body import torch_adam_scalars, torch_beta_power  # lane w995: the one bias-correction rule
from core.d64_words import dsqrt64
from autograd.half_round import half_round_bits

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
#: lane mixed-precision2: NAdam's mu product of the taken steps (OptState.mu_prod, float32)
comptime AMP_CELL_MU = 10
comptime AMP_CELL_WORDS = 11

#: lane mixed-precision2: OP_AMP_PREPARE's families (a.i1): whose step scalars the prepare thread writes
comptime AMP_PREP_OPT = 0        # sequence/ops.mojo op_opt's kinds (i0 the kind; NAdam since lane 2)
comptime AMP_PREP_LAMB = 1       # LAMB: bc1 into F5, sqrt(bc2) into F6 (i2 = 1: bias_correction)
comptime AMP_PREP_RADAM = 2      # RAdam: the step scale A into F5, 1 when rectified into F6
comptime AMP_PREP_ADADELTA = 3   # Adadelta: no step scalar, the counter only
comptime AMP_PREP_ADAFACTOR = 4  # Adafactor: beta2_t's weight t^beta2_decay into F5 (i3 beta2_decay's float64 bits), rho into F6
# amp-fix (2026-12-08): GradScaler.step over parameter groups (Sequential.compile(param_groups=, grad_scaler=True);
# autograd/amp.mojo amp_step_groups). torch's scaler skips the whole optimizer.step, so the groups share the cell's
# flag and its taken-step counter; each group keeps its own running products and step scalars in a block of
# AMP_GROUP_WORDS words after the cell's AMP_CELL_WORDS (group g's at amp_group_at(g)): [beta1^t, beta2^t, f5, f6, f7]
# of the taken steps, as pgseq_step's PgSeqState keeps them on the host for an unscaled fit.
comptime AMP_PREP_TAKE = 5       # the taken-step counter only (a grouped step's head, one thread)
comptime AMP_PREP_GROUP = 6      # one group's products and scalars at block i3 (i4 its family: AMP_PREP_OPT or
                                 # AMP_PREP_LAMB), the counter read, not moved; nothing on a skipped step
comptime AMP_GROUP_PW1 = 0
comptime AMP_GROUP_PW2 = 1
comptime AMP_GROUP_F5 = 2
comptime AMP_GROUP_WORDS = 5


@always_inline
def amp_group_at(g: Int) -> Int:
    """The cell word where group g's block starts (amp-fix)."""
    return AMP_CELL_WORDS + g * AMP_GROUP_WORDS


@always_inline
def amp_scalars_at(at: Int) -> Int:
    """The cell word of a gated launch's three step scalars (f5, f6, f7): Args.i7, 0 for the cell's own (AMP_CELL_F5,
    every ungrouped step), else a group's (amp-fix: amp_group_at(g) + AMP_GROUP_F5)."""
    return AMP_CELL_F5 if at == 0 else at

#: lane mixed-precision2: the gated element codes of the optimizers whose step was host-advanced (autograd/
#: nn_optim_ops.mojo dispatches them: their bodies live beside the bodies they gate). Each reads the cell at p6.
comptime OP_AMP_NNO_STEP = 7549    # RAdam (i3 = 0) / Adadelta (i3 = 1)
comptime OP_AMP_LAMB_UPD = 7550
comptime OP_AMP_LAMB_APPLY = 7551
comptime OP_AMP_AF_ALPHA = 7552
comptime OP_AMP_AF_SCALE = 7553
comptime OP_AMP_AF_ROW = 7554
comptime OP_AMP_AF_COL = 7555
comptime OP_AMP_AF_VEC = 7556
comptime OP_AMP_AF_APPLY = 7557
comptime OP_AMP_PREPARE64 = 7558   # the prepare's float64 families (NAdam, RAdam, Adafactor)
comptime OP_AMP_GATED_FIRST = OP_AMP_NNO_STEP
comptime OP_AMP_GATED_LAST = OP_AMP_PREPARE64


@always_inline
def amp_bf16_round_bits(b: UInt32) -> UInt32:
    """The float32 bits of the bfloat16 value nearest to float32 bits `b`: c10::BFloat16's round_to_nearest_even
    (a NaN is the quiet NaN 0x7FC0 << 16; an overflow rounds into the infinity encoding). lane w641a: the library's
    ONE bfloat16 narrowing, checks/numerics.mojo `f32_to_bf16_bits_rne` (this was a second copy of its formula),
    widened back to its float32 bits by the shift. Integer statements only."""
    return UInt32(f32_to_bf16_bits_rne(bitcast[DType.float32](b))) << UInt32(16)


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
    before the product), then the word times 1 / scale (left as it is when that is 1). audit-amp: i1 != 0 gives
    1 / scale in f0, made once by a caller that holds the scale on the host (autograd/amp_scaler.mojo), so a
    host pass makes no division a word; on the device the scale is the cell's (no read back) and each thread
    divides once."""
    var g = a.p0.unsafe_load(t)
    var bits = bitcast[DType.uint32](g)
    if (bits & UInt32(0x7F800000)) == UInt32(0x7F800000):
        # every thread that sees one stores the same 1.0: a benign race
        a.p1.unsafe_store(AMP_CELL_FOUND, Float32(1.0))
    var inv = a.f0
    if a.i1 == 0:
        inv = ftz(identical_div(Float32(1.0), a.p1.unsafe_load(AMP_CELL_SCALE)))
    if inv != Float32(1.0):
        st(a.p0, t, mul(ld(a.p0, t), inv))


def amp_radam_scalars(b1: Float32, b2: Float32, t: Int, lr: Float32) -> Tuple[Float32, Float32]:
    """(A, rectified) of RAdam's step t (one-based), torch's _single_tensor_radam in float64: bc1 = 1 - b1^t,
    bc2 = 1 - b2^t, rho_inf = 2 / (1 - b2) - 1, rho_t = rho_inf - 2 t b2^t / bc2; for rho_t > 5,
    rect = sqrt((rho_t - 4)(rho_t - 2) rho_inf / ((rho_inf - 4)(rho_inf - 2) rho_t)) and A = lr rect sqrt(bc2) / bc1
    (the element body divides by sqrt(v) + eps), else A = lr / bc1 (the unadapted step). Every product that meets
    an addition is pinned; sqrt and division are correctly rounded. The one body of the host's step scalars
    (autograd/nn_optim.mojo nn_radam_scalars calls it) and of the scaler's device-side prepare (lane
    mixed-precision2 moved it here, word for word, so both read one formula)."""
    var B1 = Float64(b1)
    var B2 = Float64(b2)
    var T = Float64(t)
    var p1 = identical_pow64(B1, T)
    var p2 = identical_pow64(B2, T)
    var bc1 = 1.0 - p1
    var bc2 = 1.0 - p2
    var rho_inf = 2.0 / (1.0 - B2) - 1.0
    var rho_t = rho_inf - pinned_mul_f64(pinned_mul_f64(2.0, T), p2) / bc2
    var lr64 = Float64(lr)
    if rho_t > 5.0:
        var num = pinned_mul_f64(pinned_mul_f64(rho_t - 4.0, rho_t - 2.0), rho_inf)
        var den = pinned_mul_f64(pinned_mul_f64(rho_inf - 4.0, rho_inf - 2.0), rho_t)
        # lane mathlint (2026-12-09): the owned float64 sqrt (host IEEE, the kernel's sf64_sqrt), one body for the
        # host step scalars and op_amp_prepare64's device thread
        var rect = dsqrt64(num / den)
        return (Float32(pinned_mul_f64(pinned_mul_f64(lr64, rect), dsqrt64(bc2)) / bc1), Float32(1.0))
    return (Float32(lr64 / bc1), Float32(0.0))


@always_inline
def _amp_take(c: FP) -> Int:
    """The prepare's head: 0 when the cell's flag is set (a skipped step changes nothing), else the taken-step
    counter advanced and returned (one-based)."""
    if c.unsafe_load(AMP_CELL_FOUND) != Float32(0.0):
        return 0
    var taken = _word_int(c, AMP_CELL_TAKEN) + 1
    _put_int(c, AMP_CELL_TAKEN, taken)
    return taken


@always_inline
def _amp_put_scalars(c: FP, f5: Float32, f6: Float32, f7: Float32):
    c.unsafe_store(AMP_CELL_F5, f5)
    c.unsafe_store(AMP_CELL_F6, f6)
    c.unsafe_store(AMP_CELL_F7, f7)


@always_inline
def _amp_scalars(c: FP, taken: Int, family: Int, kind: Int, lamb_bias: Bool, lr: Float32, f1: Float32, f2: Float32,
                 f7: Float32, pw: Int, dst: Int):
    """The float32 step scalars of taken step `taken` (one-based) of `family` (AMP_PREP_OPT, AMP_PREP_LAMB,
    AMP_PREP_ADADELTA): the running products at c[pw], c[pw + 1] advanced, f5, f6, f7 into c[dst .. dst + 2]. One
    body for the cell's own words (pw AMP_CELL_PW1, dst AMP_CELL_F5) and a group's block (amp-fix)."""
    var f5 = Float32(0.0)
    var f6 = Float32(0.0)
    if family == AMP_PREP_LAMB:
        f5 = Float32(1.0)
        f6 = Float32(1.0)
        if lamb_bias:
            # LAMB's own rule, kept: timm's bias corrections as every LAMB of the library takes them (a running
            # product: sequence/opt_public.mojo, autograd/nn_optim.mojo nn_opt_step, autograd/nn_pgseq.mojo)
            var pw1 = ftz(identical_mul(c.unsafe_load(pw), f1))
            var pw2 = ftz(identical_mul(c.unsafe_load(pw + 1), f2))
            c.unsafe_store(pw, pw1)
            c.unsafe_store(pw + 1, pw2)
            f5 = Float32(1.0) - pw1
            f6 = ftz(identical_sqrt(Float32(1.0) - pw2))  # lamb_upd's u.f6 = sqrt(bc2)
    elif family == AMP_PREP_OPT:
        # lane w995 (2026-12-28): THE ONE BIAS-CORRECTION RULE, sequence/opt_torch_body.mojo torch_beta_power at
        # the TAKEN count (opt_scalars' statements, which this thread mirrors): powers by squaring where the cell's
        # two words were multiplied once a taken step. The words stay in the cell (a checkpoint stores them) and
        # are written, never read. One thread a step: about 2 log2(taken) products where there were two. BITS
        # CHANGE from the fourth taken step, on every column together.
        if kind == OPT_ADAM or kind == OPT_ADAMW:
            var adam = torch_adam_scalars(lr, f1, f2, taken)
            c.unsafe_store(pw, adam[0])
            c.unsafe_store(pw + 1, adam[1])
            f5 = adam[4]
            f6 = adam[5]
        elif kind == OPT_ADAMAX:
            var pw1 = torch_beta_power(f1, taken)
            c.unsafe_store(pw, pw1)
            c.unsafe_store(pw + 1, torch_beta_power(f2, taken))
            f5 = ftz(identical_div(lr, Float32(1.0) - pw1))
        elif kind == OPT_ADAGRAD:
            f5 = ftz(identical_div(lr, Float32(1.0) + ftz(identical_mul(Float32(taken - 1), f1))))
    c.unsafe_store(dst, f5)
    c.unsafe_store(dst + 1, f6)
    c.unsafe_store(dst + 2, f7)


@always_inline
def op_amp_prepare(t: Int, a: Args):
    """One thread, float32 only (every column and build). p0 the cell; i1 the family (AMP_PREP_OPT, AMP_PREP_LAMB,
    AMP_PREP_ADADELTA; amp-fix: AMP_PREP_TAKE, AMP_PREP_GROUP); i0 the op_opt kind, i2 LAMB's bias_correction; f0
    lr, f1 beta1 / lr_decay, f2 beta2, f7 op_opt's f7 (dampening / RMSprop momentum). A step whose flag is set
    changes nothing; otherwise the taken-step counter and the running products advance and the step's scalars are
    written, each family's host formula with the TAKEN count as t: sequence/recurrent.mojo opt_scalars (sgd, adam,
    adamw, rmsprop, adagrad, adamax), autograd/nn_optim.mojo nn_opt_step's LAMB bias corrections. NAdam, RAdam and
    Adafactor need float64 scalars: OP_AMP_PREPARE64 (lane mixed-precision2 split them out, so a build or a GPU
    without float64, Apple's, and the identical builds' session programs never compile them). A grouped step
    (amp-fix) is one AMP_PREP_TAKE thread, then one AMP_PREP_GROUP thread a group (its block at i3, its family in
    i4, the count the head advanced)."""
    var c = a.p0
    var family = a.i1
    if family == AMP_PREP_GROUP:
        if c.unsafe_load(AMP_CELL_FOUND) != Float32(0.0):
            return
        _amp_scalars(c, _word_int(c, AMP_CELL_TAKEN), a.i4, a.i0, a.i2 != 0, a.f0, a.f1, a.f2, a.f7,
                     a.i3 + AMP_GROUP_PW1, a.i3 + AMP_GROUP_F5)
        return
    var taken = _amp_take(c)
    if taken == 0 or family == AMP_PREP_TAKE:
        return
    _amp_scalars(c, taken, family, a.i0, a.i2 != 0, a.f0, a.f1, a.f2, a.f7, AMP_CELL_PW1, AMP_CELL_F5)


@always_inline
def op_amp_prepare64(t: Int, a: Args):
    """One thread: OP_AMP_PREPARE's float64 families (lane mixed-precision2). i1 AMP_PREP_OPT with i0 OPT_NADAM
    (opt_scalars' NAdam arm, word for word: f1 beta1, f2 beta2, f7 momentum_decay; the mu product in the cell),
    AMP_PREP_RADAM (amp_radam_scalars: f1, f2) or AMP_PREP_ADAFACTOR (adafactor_update's w = t^beta2_decay, i3 its float64 bits, and
    rho = min(lr, 1 / sqrt(t))); f0 lr; t the TAKEN count. Launched only where float64 exists on the column (the
    drivers refuse these optimizers with the scaler on an Apple GPU: autograd/amp.mojo)."""
    var c = a.p0
    var taken = _amp_take(c)
    if taken == 0:
        return
    var lr = a.f0
    var family = a.i1
    if family == AMP_PREP_RADAM:
        var sc = amp_radam_scalars(a.f1, a.f2, taken, lr)
        _amp_put_scalars(c, sc[0], sc[1], a.f7)
    elif family == AMP_PREP_ADAFACTOR:
        # audit-amp: beta2_decay is the float64 of i3's bits (adafactor_update's exponent, exactly)
        var decay = bitcast[DType.float64](Int64(a.i3))
        _amp_put_scalars(c, Float32(identical_pow64(Float64(taken), decay)),
                         Float32(min(Float64(lr), Float64(1.0) / dsqrt64(Float64(taken)))), a.f7)
    else:
        # lane w995: opt_scalars' NAdam arm, the powers by the one rule (torch_beta_power at the taken count)
        var pw1 = torch_beta_power(a.f1, taken)
        var pw2 = torch_beta_power(a.f2, taken)
        c.unsafe_store(AMP_CELL_PW1, pw1)
        c.unsafe_store(AMP_CELL_PW2, pw2)
        var md = Float64(a.f7)
        var b1 = Float64(a.f1)
        # CONTRACTION CENSUS (lane w95-census-b, 2026-12-14, box job cpc1-0018: HostExec OP_AMP_PREPARE64 fused 3 on
        # the host column): every float64 product that meets an addition or subtraction is pinned, the products
        # sequence/recurrent.mojo opt_scalars pins (this thread is its NAdam arm word for word), so the host column
        # and the device thread compute the same correctly rounded steps. Bits change on every column together.
        var mu = pinned_mul_f64(b1, 1.0 - pinned_mul_f64(0.5, identical_pow64(0.96, Float64(taken) * md)))
        var mu_next = pinned_mul_f64(b1, 1.0 - pinned_mul_f64(0.5, identical_pow64(0.96, Float64(taken + 1) * md)))
        var mu_prod = ftz(identical_mul(c.unsafe_load(AMP_CELL_MU), Float32(mu)))
        c.unsafe_store(AMP_CELL_MU, mu_prod)
        var mp = Float64(mu_prod)
        var lr64 = Float64(lr)
        _amp_put_scalars(c, Float32(1.0) - pw2, Float32(-lr64 * (1.0 - mu) / (1.0 - mp)),
                         Float32(-lr64 * mu_next / (1.0 - pinned_mul_f64(mp, mu_next))))


@always_inline
def op_amp_step(t: Int, a: Args):
    """op_opt's update of parameter t (p0 .. p4, i0 kind, i2 flags, f0 .. f4 as op_opt reads them) with the cell's
    (p5) taken-step counter and scalars, or nothing when the cell's flag is set (the skipped step). amp-fix: the
    scalars at i7 (amp_scalars_at: the cell's own, or a parameter group's block)."""
    var c = a.p5
    if c.unsafe_load(AMP_CELL_FOUND) != Float32(0.0):
        return
    var at = amp_scalars_at(a.i7)
    op_opt_with(t, a, _word_int(c, AMP_CELL_TAKEN), c.unsafe_load(at), c.unsafe_load(at + 1), c.unsafe_load(at + 2))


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
