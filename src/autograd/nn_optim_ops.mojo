# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE ELEMENT BODIES OF THE SEQUENTIAL OPTIMIZERS RADAM AND ADADELTA, GRADIENT ACCUMULATION AND THE GRADIENT CLIP OF
# `Sequential.compile` (lane p090n-optim, 2026-12-01).
#
# One `@always_inline` body per code, shared by HostExec and DeviceExec through sequence/dispatch.mojo, so the host
# column and every GPU run the same words. Codes OP_NNO_FIRST..OP_NNO_LAST (7540..7559). The drivers are
# autograd/nn_optim.mojo (nn_opt2_step, NnTrainLane). Nothing here is reached by an optimizer, schedule or fit that
# existed before this lane: sgd .. adafactor keep sequence/ops.mojo op_opt, lamb_core and adafactor_update.
#
# THE ARITHMETIC (torch.optim, float32 words, every intermediate flushed as every identical kernel does):
#   radam     m = lerp(m, g, 1 - b1) (op_opt's lerp, the body Adamax and NAdam use); v = b2 v + (1 - b2) g g;
#             rectified steps (rho_t > 5): p -= A m / (sqrt(v) + eps), else p -= A m, with A the host scalar of
#             autograd/nn_optim.mojo nn_radam_scalars (lr rect sqrt(1 - b2^t) / (1 - b1^t), or lr / (1 - b1^t)).
#             Weight decay: g += wd p, or with decoupled_weight_decay p *= 1 - lr wd (flags bit 0).
#   adadelta  v = rho v + (1 - rho) g g; delta = sqrt(u + eps) / sqrt(v + eps) g; u = rho u + (1 - rho) delta^2;
#             p -= lr delta (u is the accumulated update, s1; v the square average, s2). Weight decay g += wd p.
#   accum     the k batches of an accumulation group: A = g1, A = A + g_j (ascending), and at the group's last batch
#             g = (A + g_k) / k, the mean, left in the gradient vector for the step.
#   clip      clip_grad_norm_'s coefficient (autograd/optim.mojo op_ago_norm_acc's cell [total_norm, coef]) times
#             each word, then clip_grad_value_'s clamp to [-v, v] (a NaN stays a NaN, as torch.clamp), stored.
#             The one body is autograd/optim.mojo clip_grad_word, which the session's clip (op_agh_opt_scaled,
#             fused there into op_opt's launch) calls too (lane p090n-loss2: nno_clip_word, its second copy, is gone).
from sequence.ops import FP, Args, add, fma3, ld, lerp, mul, st, st_param, sub
from checks.numerics import ftz, identical_div, identical_mul, identical_sqrt
from autograd.optim import clip_grad_word
# lane mixed-precision (2026-12-07): autocast's casts and the GradScaler's unscale, gated step and update
# (autograd/amp_ops.mojo), codes 7544..7548 of this family's range, dispatched below after every older code
from autograd.amp_ops import OP_AMP_FIRST, OP_AMP_LAST, apply_amp
# lane mixed-precision2: the gated bodies of the host-advanced optimizers and the float64 prepare (codes 7549..7558)
from autograd.amp_ops import (
    OP_AMP_GATED_FIRST, OP_AMP_GATED_LAST, OP_AMP_NNO_STEP, OP_AMP_LAMB_UPD, OP_AMP_LAMB_APPLY, OP_AMP_AF_ALPHA,
    OP_AMP_AF_SCALE, OP_AMP_AF_ROW, OP_AMP_AF_COL, OP_AMP_AF_VEC, OP_AMP_AF_APPLY, AMP_CELL_FOUND, AMP_CELL_TAKEN,
    AMP_CELL_F5, AMP_CELL_F6, OP_AMP_PREPARE64,
    amp_scalars_at,  # amp-fix: a parameter group's scalars
)
# the float64 step scalars of NAdam, RAdam and Adafactor on every column
from autograd.amp_ops import AMP_CELL_F7, AMP_CELL_PW1, AMP_CELL_PW2, AMP_CELL_MU, AMP_PREP_RADAM, AMP_PREP_ADAFACTOR
from autograd.step_scalars_d64 import (
    STEP_NADAM, STEP_RADAM, STEP_ADAFACTOR, step_powers, nadam_mu, nadam_scalars, radam_scalars, adafactor_scalars,
)
from core.d64_words import dto_f32
from std.memory import bitcast
from sequence.adafactor import (
    op_lamb_upd_with, op_lamb_apply_all, op_af_alpha_with, op_af_row_with, op_af_col_with, op_af_vec_with, op_af_apply,
)
from sequence.vecar import op_scale
from training.maximize import maximize_negate  # lane w703: maximize=True's sign flip (sequence/ops.mojo imports it too)

comptime OP_NNO_RADAM = 7540
comptime OP_NNO_ADADELTA = 7541
comptime OP_NNO_ACCUM = 7542
comptime OP_NNO_CLIP_APPLY = 7543
#: lane w703: RAdam / Adadelta with maximize=True (the last code of the range; autograd/amp_ops.mojo holds 7544 .. 7558)
comptime OP_NNO_OPT2_NEG = 7559
comptime OP_NNO_FIRST = 7540
comptime OP_NNO_LAST = 7559

#: op_nno_accum's modes (a.i0)
comptime NNO_ACCUM_FIRST = 0
comptime NNO_ACCUM_ADD = 1
comptime NNO_ACCUM_FINISH = 2


@always_inline
def op_nno_radam(t: Int, a: Args):
    """p0 params, p1 grads, p2 first moment (s1), p3 second moment (s2); i2 flags (bit 0 decoupled weight decay);
    f0 lr, f1 beta1, f2 beta2, f3 eps, f4 weight_decay, f5 the step scale A, f6 1 when the step is rectified."""
    op_nno_radam_with(t, a, a.f5, a.f6)


@always_inline
def op_nno_radam_with[NEG: Bool = False](t: Int, a: Args, f5: Float32, f6: Float32):
    """op_nno_radam's one body with its two step scalars given (sequence/ops.mojo op_opt_with's rule). NEG (lane w703):
    torch's `maximize=True`, `grad = grad if not maximize else -grad` before everything else (torch/optim/radam.py
    `_single_tensor_radam`), the sign flipped in the register; NEG False compiles as before."""
    var p = ld(a.p0, t)
    var g = ld(a.p1, t)
    comptime if NEG:
        g = maximize_negate(g)
    if a.f4 != Float32(0.0):
        if (a.i2 & 1) != 0:
            p = mul(p, sub(Float32(1.0), mul(a.f0, a.f4)))
        else:
            g = fma3(a.f4, p, g)
    var m = lerp(ld(a.p2, t), g, sub(Float32(1.0), a.f1))
    var v = fma3(a.f2, ld(a.p3, t), mul(mul(sub(Float32(1.0), a.f2), g), g))
    st(a.p2, t, m)
    st(a.p3, t, v)
    if f6 != Float32(0.0):
        var den = add(ftz(identical_sqrt(v)), a.f3)
        st_param(a.p0, t, fma3(-f5, ftz(identical_div(m, den)), p))
    else:
        st_param(a.p0, t, fma3(-f5, m, p))


@always_inline
def op_nno_adadelta[NEG: Bool = False](t: Int, a: Args):
    """p0 params, p1 grads, p2 accumulated update u (s1), p3 square average v (s2); f0 lr, f2 rho, f3 eps,
    f4 weight_decay. NEG (lane w703): torch's `maximize=True` (torch/optim/adadelta.py `_single_tensor_adadelta`:
    `grad = grad if not maximize else -grad` first); NEG False compiles as before."""
    var p = ld(a.p0, t)
    var g = ld(a.p1, t)
    comptime if NEG:
        g = maximize_negate(g)
    if a.f4 != Float32(0.0):
        g = fma3(a.f4, p, g)
    var rho = a.f2
    var one_minus = sub(Float32(1.0), rho)
    var v = fma3(rho, ld(a.p3, t), mul(mul(one_minus, g), g))
    var u_old = ld(a.p2, t)
    var std = ftz(identical_sqrt(add(v, a.f3)))
    var dl = ftz(identical_sqrt(add(u_old, a.f3)))
    var delta = mul(ftz(identical_div(dl, std)), g)
    var u = fma3(rho, u_old, mul(mul(one_minus, delta), delta))
    st(a.p3, t, v)
    st(a.p2, t, u)
    st_param(a.p0, t, fma3(-a.f0, delta, p))


@always_inline
def op_nno_opt2_neg(t: Int, a: Args):
    """OP_NNO_OPT2_NEG (lane w703): RAdam (i3 = 0) or Adadelta (i3 = 1) on the negated gradient (maximize=True), the
    slots and words of op_nno_radam / op_nno_adadelta; only an optimizer constructed with maximize=True launches it."""
    if a.i3 == 0:
        op_nno_radam_with[True](t, a, a.f5, a.f6)
    else:
        op_nno_adadelta[True](t, a)


@always_inline
def op_nno_accum(t: Int, a: Args):
    """p0 the batch's gradients, p1 the accumulator; i0 mode: NNO_ACCUM_FIRST A = g, NNO_ACCUM_ADD A = A + g,
    NNO_ACCUM_FINISH g = (A + g) / f0 (f0 the group's batch count)."""
    var g = ld(a.p0, t)
    if a.i0 == NNO_ACCUM_FIRST:
        st(a.p1, t, g)
    elif a.i0 == NNO_ACCUM_ADD:
        st(a.p1, t, add(ld(a.p1, t), g))
    else:
        st(a.p0, t, ftz(identical_div(add(ld(a.p1, t), g), a.f0)))


@always_inline
def op_nno_clip_apply(t: Int, a: Args):
    """p0 grads, p1 the step's cell [total_norm, coef] (autograd/optim.mojo op_ago_norm_acc); i0 bits (bit 0 the
    norm clip, bit 1 the value clamp), f0 the clamp bound v. The clipped word is stored in place."""
    st(a.p0, t, clip_grad_word(ld(a.p0, t), ld(a.p1, 1) if (a.i0 & 1) != 0 else Float32(1.0), a.i0, a.f0))


# ---------------------------------------------------------------- lane mixed-precision2: the GradScaler's gates
# The writing launches of the optimizers whose step scalars the host advanced (RAdam, Adadelta, LAMB, Adafactor),
# each the body it gates with the cell's (p6, autograd/amp_ops.mojo THE CELL) step scalars, or nothing when the
# cell's flag is set (a skipped step: parameters and state untouched, torch's `if not found_inf: optimizer.step()`).
# The launches that write only a step's scratch (LAMB's clip and trust partials, Adafactor's row mean, update and
# denominator) run as they are: a skipped step's scratch is never read.
@always_inline
def _amp_skipped(a: Args) -> Bool:
    return a.p6.unsafe_load(AMP_CELL_FOUND) != Float32(0.0)


@always_inline
def op_amp_nno_step(t: Int, a: Args):
    """RAdam (i3 = 0: f5 A and f6 rectified from the cell) or Adadelta (i3 = 1), gated."""
    if _amp_skipped(a):
        return
    if a.i3 == 0:
        op_nno_radam_with(t, a, a.p6.unsafe_load(AMP_CELL_F5), a.p6.unsafe_load(AMP_CELL_F6))
    else:
        op_nno_adadelta(t, a)


@always_inline
def op_amp_lamb_upd(t: Int, a: Args):
    """op_lamb_upd with bc1 (f5) and sqrt(bc2) (f6) from the cell, gated. amp-fix: at i7 (amp_scalars_at: the
    cell's own, or a parameter group's block)."""
    if _amp_skipped(a):
        return
    var at = amp_scalars_at(a.i7)
    op_lamb_upd_with(t, a, a.p6.unsafe_load(at), a.p6.unsafe_load(at + 1))


@always_inline
def op_amp_af_alpha(t: Int, a: Args):
    """op_af_alpha with rho (f1) from the cell (its sign: f1 < 0 asks for maximize's negated rho). Not gated: it
    writes the step's scratch only."""
    var rho = a.p6.unsafe_load(AMP_CELL_F6)
    op_af_alpha_with(a, -rho if a.f1 < Float32(0.0) else rho)


@always_inline
def op_amp_af_ema(t: Int, a: Args, which: Int):
    """op_af_row (0), op_af_col (1) or op_af_vec (2) with the weight w (f0) from the cell, gated."""
    if _amp_skipped(a):
        return
    var w = a.p6.unsafe_load(AMP_CELL_F5)
    if which == 0:
        op_af_row_with(t, a, w)
    elif which == 1:
        op_af_col_with(t, a, w)
    else:
        op_af_vec_with(t, a, w)


@always_inline
def op_amp_prepare_d64(t: Int, a: Args):
    """One thread, every column and build: the step scalars of the optimizers whose formulas are float64
    (autograd/step_scalars_d64.mojo), written into the cell (p0) at the TAKEN count, nothing on a skipped step. i1
    AMP_PREP_RADAM (f1, f2), AMP_PREP_ADAFACTOR (i3 beta2_decay's float64 bits) or NAdam (AMP_PREP_OPT; f1, f2, f7
    momentum_decay; the running products and the mu product in the cell, as sequence/recurrent.mojo opt_scalars keeps
    them); f0 lr."""
    var c = a.p0
    if c.unsafe_load(AMP_CELL_FOUND) != Float32(0.0):
        return
    var taken = Int(c.unsafe_load(AMP_CELL_TAKEN)) + 1  # a counter word is a float32 value (autograd/amp_ops.mojo)
    c.unsafe_store(AMP_CELL_TAKEN, Float32(taken))
    var kind = STEP_RADAM if a.i1 == AMP_PREP_RADAM else (
        STEP_ADAFACTOR if a.i1 == AMP_PREP_ADAFACTOR else STEP_NADAM)
    var powers = step_powers(kind, taken, a.f1, a.f2, a.f7, bitcast[DType.uint64](Int64(a.i3)))
    var f7 = a.f7
    var two: SIMD[DType.float32, 2]
    if kind == STEP_RADAM:
        two = radam_scalars(a.f0, a.f2, taken, powers)
    elif kind == STEP_ADAFACTOR:
        two = adafactor_scalars(a.f0, taken, powers[0])
    else:
        var pw1 = ftz(identical_mul(c.unsafe_load(AMP_CELL_PW1), a.f1))
        var pw2 = ftz(identical_mul(c.unsafe_load(AMP_CELL_PW2), a.f2))
        c.unsafe_store(AMP_CELL_PW1, pw1)
        c.unsafe_store(AMP_CELL_PW2, pw2)
        var mu = nadam_mu(a.f1, powers[0])
        var product = ftz(identical_mul(c.unsafe_load(AMP_CELL_MU), dto_f32(mu)))
        c.unsafe_store(AMP_CELL_MU, product)
        var steps = nadam_scalars(a.f0, mu, nadam_mu(a.f1, powers[1]), product)
        two = SIMD[DType.float32, 2](Float32(1.0) - pw2, steps[0])
        f7 = steps[1]
    c.unsafe_store(AMP_CELL_F5, two[0])
    c.unsafe_store(AMP_CELL_F6, two[1])
    c.unsafe_store(AMP_CELL_F7, f7)


@always_inline
def apply_amp_gated[OP: Int](t: Int, a: Args):
    comptime if OP == OP_AMP_NNO_STEP:
        op_amp_nno_step(t, a)
    elif OP == OP_AMP_LAMB_UPD:
        op_amp_lamb_upd(t, a)
    elif OP == OP_AMP_LAMB_APPLY:
        if not _amp_skipped(a):
            op_lamb_apply_all(t, a)
    elif OP == OP_AMP_AF_ALPHA:
        op_amp_af_alpha(t, a)
    elif OP == OP_AMP_AF_SCALE:
        if not _amp_skipped(a):
            op_scale(t, a)
    elif OP == OP_AMP_AF_ROW:
        op_amp_af_ema(t, a, 0)
    elif OP == OP_AMP_AF_COL:
        op_amp_af_ema(t, a, 1)
    elif OP == OP_AMP_AF_VEC:
        op_amp_af_ema(t, a, 2)
    elif OP == OP_AMP_AF_APPLY:
        if not _amp_skipped(a):
            op_af_apply(t, a)
    elif OP == OP_AMP_PREPARE64:
        op_amp_prepare_d64(t, a)


@always_inline
def apply_nn_optim[OP: Int](t: Int, a: Args):
    comptime if OP == OP_NNO_RADAM:
        op_nno_radam(t, a)
    elif OP == OP_NNO_ADADELTA:
        op_nno_adadelta(t, a)
    elif OP == OP_NNO_ACCUM:
        op_nno_accum(t, a)
    elif OP == OP_NNO_CLIP_APPLY:
        op_nno_clip_apply(t, a)
    elif OP == OP_NNO_OPT2_NEG:
        comptime assert OP_NNO_OPT2_NEG > OP_AMP_GATED_LAST, "the maximize code meets the amp gates"
        op_nno_opt2_neg(t, a)
    elif OP >= OP_AMP_FIRST and OP <= OP_AMP_LAST:
        comptime assert OP_AMP_FIRST > OP_NNO_CLIP_APPLY and OP_AMP_LAST <= OP_NNO_LAST, "amp opcodes leave the range"
        apply_amp[OP](t, a)
    elif OP >= OP_AMP_GATED_FIRST and OP <= OP_AMP_GATED_LAST:
        comptime assert OP_AMP_GATED_FIRST > OP_AMP_LAST and OP_AMP_GATED_LAST <= OP_NNO_LAST, "amp gates leave the range"
        apply_amp_gated[OP](t, a)
