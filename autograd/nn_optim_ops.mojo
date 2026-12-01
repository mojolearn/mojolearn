# SPDX-License-Identifier: Apache-2.0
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
#             The same operations as autograd/optim.mojo op_agh_opt_scaled's prelude (the session's clip); that
#             prelude is fused there into op_opt's launch, which this lane cannot reach without editing the shared
#             module, so the words are written once more here: `nno_clip_word` (DOUBT for the integrator: make
#             op_agh_opt_scaled call nno_clip_word, or move it to a module both import).
from std.sys.compile import is_defined
from sequence.ops import FP, Args, add, fma3, ld, lerp, mul, st, sub
from checks.numerics import ftz, identical_div, identical_sqrt

comptime OP_NNO_RADAM = 7540
comptime OP_NNO_ADADELTA = 7541
comptime OP_NNO_ACCUM = 7542
comptime OP_NNO_CLIP_APPLY = 7543
comptime OP_NNO_FIRST = 7540
comptime OP_NNO_LAST = 7559

#: op_nno_accum's modes (a.i0)
comptime NNO_ACCUM_FIRST = 0
comptime NNO_ACCUM_ADD = 1
comptime NNO_ACCUM_FINISH = 2

#: Fault injection (the verify lane's coverage arms, autograd/checks/sabotage/; never in a product build): RAdam
#: rectifies every step (the warm-up steps take the adaptive form), and the accumulation's mean divides by one
#: batch fewer.
comptime NNO_SAB_RADAM_RECT = is_defined["MOJOLEARN_NNO_SABOTAGE_RADAM_RECT"]()
comptime NNO_SAB_ACCUM = is_defined["MOJOLEARN_NNO_SABOTAGE_ACCUM"]()


@always_inline
def nno_clip_word(g: Float32, coef: Float32, bits: Int, v: Float32) -> Float32:
    """One gradient word clipped: times the norm clip's coefficient (bits bit 0), then clamped to [-v, v] (bit 1)."""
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
def op_nno_radam(t: Int, a: Args):
    """p0 params, p1 grads, p2 first moment (s1), p3 second moment (s2); i2 flags (bit 0 decoupled weight decay);
    f0 lr, f1 beta1, f2 beta2, f3 eps, f4 weight_decay, f5 the step scale A, f6 1 when the step is rectified."""
    var p = ld(a.p0, t)
    var g = ld(a.p1, t)
    if a.f4 != Float32(0.0):
        if (a.i2 & 1) != 0:
            p = mul(p, sub(Float32(1.0), mul(a.f0, a.f4)))
        else:
            g = fma3(a.f4, p, g)
    var m = lerp(ld(a.p2, t), g, sub(Float32(1.0), a.f1))
    var v = fma3(a.f2, ld(a.p3, t), mul(mul(sub(Float32(1.0), a.f2), g), g))
    st(a.p2, t, m)
    st(a.p3, t, v)
    var rect = a.f6 != Float32(0.0)
    comptime if NNO_SAB_RADAM_RECT:
        rect = True
    if rect:
        var den = add(ftz(identical_sqrt(v)), a.f3)
        st(a.p0, t, fma3(-a.f5, ftz(identical_div(m, den)), p))
    else:
        st(a.p0, t, fma3(-a.f5, m, p))


@always_inline
def op_nno_adadelta(t: Int, a: Args):
    """p0 params, p1 grads, p2 accumulated update u (s1), p3 square average v (s2); f0 lr, f2 rho, f3 eps,
    f4 weight_decay."""
    var p = ld(a.p0, t)
    var g = ld(a.p1, t)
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
    st(a.p0, t, fma3(-a.f0, delta, p))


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
        var k = a.f0
        comptime if NNO_SAB_ACCUM:
            k = sub(k, Float32(1.0))
        st(a.p0, t, ftz(identical_div(add(ld(a.p1, t), g), k)))


@always_inline
def op_nno_clip_apply(t: Int, a: Args):
    """p0 grads, p1 the step's cell [total_norm, coef] (autograd/optim.mojo op_ago_norm_acc); i0 bits (bit 0 the
    norm clip, bit 1 the value clamp), f0 the clamp bound v. The clipped word is stored in place."""
    st(a.p0, t, nno_clip_word(ld(a.p0, t), ld(a.p1, 1) if (a.i0 & 1) != 0 else Float32(1.0), a.i0, a.f0))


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
