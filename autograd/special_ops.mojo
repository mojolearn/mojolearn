# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE KERNELS OF THE SPECIAL-FUNCTION FAMILY (lane scvi-1, 2026-11-29): lgamma, digamma and their VJPs, the seeded
# standard-normal draw, and the NB / ZINB / Poisson log-likelihoods and their VJP.
#
# Codes OP_SPF_FIRST..OP_SPF_LAST (7400..7419), a range no other family uses; sequence/dispatch.mojo routes them
# at the end of its compile-time chain, so no existing opcode's dispatch changes. Every body is one thread per
# element with no order to declare (a word is a function of the words it reads), through ld / st (ftz) and the
# bodies of autograd/special_fn.mojo, so HostExec and DeviceExec write the same words.
#
# THE DRAW (OP_SPF_RANDN). Element t of randn_like at (seed, counter) is core/philox_neural.mojo neural_normal_at
# (seed lo, seed hi, stream = counter, t, mean 0, sd 1): the neural stream's Box-Muller layout (element t reads
# block t // 2, words 2 (t % 2) and 2 (t % 2) + 1), a pure function of (seed, counter, t) on every vendor and every
# launch geometry. The seed and counter are carried in Args.i0..i5 as 16-bit words (autograd/data_ops.mojo
# dropout_args' layout).
#
# The _SAB codes are the sabotage arms' kernels (autograd/special_sabotage.mojo): a recorder launches them only
# under a sabotage switch, chosen at compile time, so the product's kernels are the plain codes' bodies.
from sequence.ops import FP, Args, ld, st, mul
from core.philox_neural import neural_normal_at
from autograd.special_fn import spf_unary_value, spf_unary_vjp_value, spf_count_value, spf_count_grad, SpfCountGrad
from autograd.special_fn import spf_gamma_draw, spf_poisson_draw, spf_zi_zero

comptime OP_SPF_UNARY = 7400
comptime OP_SPF_UNARY_VJP = 7401
comptime OP_SPF_RANDN = 7402
comptime OP_SPF_COUNT_FWD = 7403
comptime OP_SPF_COUNT_VJP = 7404
# lane scvi-2: the count samplers (autograd/special_fn.mojo spf_gamma_draw, spf_poisson_draw, spf_zi_zero)
comptime OP_SPF_GAMMA_DRAW = 7405
comptime OP_SPF_POISSON_DRAW = 7406
comptime OP_SPF_ZI_ZERO = 7407
comptime OP_SPF_UNARY_VJP_SAB = 7410
comptime OP_SPF_RANDN_SAB = 7411
comptime OP_SPF_COUNT_FWD_SAB = 7412
comptime OP_SPF_FIRST = 7400
comptime OP_SPF_LAST = 7419


@always_inline
def spf_seed_args(seed: UInt64, counter: Int) -> Args:
    """The draw's scalar slots: i0..i3 the 64-bit seed as 16-bit words (low first), i4, i5 the 32-bit counter."""
    var a = Args()
    a.i0 = Int(seed & UInt64(0xFFFF))
    a.i1 = Int((seed >> UInt64(16)) & UInt64(0xFFFF))
    a.i2 = Int((seed >> UInt64(32)) & UInt64(0xFFFF))
    a.i3 = Int((seed >> UInt64(48)) & UInt64(0xFFFF))
    a.i4 = counter & 0xFFFF
    a.i5 = (counter >> 16) & 0xFFFF
    return a


@always_inline
def _spf_randn_word[SAB: Bool](t: Int, a: Args) -> Float32:
    var seed_lo = UInt32(a.i0) | (UInt32(a.i1) << UInt32(16))
    var seed_hi = UInt32(a.i2) | (UInt32(a.i3) << UInt32(16))
    var stream = UInt32(a.i4) | (UInt32(a.i5) << UInt32(16))
    comptime if SAB:
        stream = UInt32(0)  # SABOTAGE: the counter ignored
    return neural_normal_at(seed_lo, seed_hi, stream, t, Float32(0), Float32(1))


@always_inline
def op_spf_unary(t: Int, a: Args):
    """p0 x, p1 y. i1 kind (autograd/special_fn.mojo SPF_LGAMMA, SPF_DIGAMMA). Thread t = element t."""
    st(a.p1, t, spf_unary_value(a.i1, ld(a.p0, t)))


@always_inline
def op_spf_unary_vjp[SAB: Bool](t: Int, a: Args):
    """p0 the forward input, p2 upstream, p3 destination. i1 kind. Thread t = element t."""
    st(a.p3, t, spf_unary_vjp_value[SAB](a.i1, ld(a.p2, t), ld(a.p0, t)))


@always_inline
def op_spf_randn[SAB: Bool](t: Int, a: Args):
    """p0 y. i0..i5 spf_seed_args. Thread t = element t: a standard normal word."""
    st(a.p0, t, _spf_randn_word[SAB](t, a))


@always_inline
def op_spf_count_fwd[SAB: Bool](t: Int, a: Args):
    """p0 x (counts), p1 mu, p2 theta (unread for Poisson), p3 pi logits (read for ZINB only), p4 the
    log-likelihood. i1 kind, f0 eps. Thread t = element t."""
    var kind = a.i1
    var theta = Float32(0)
    var pi = Float32(0)
    # the operands a kind does not take may be unbound: a branch, never a pointer select
    if kind != 3:
        theta = ld(a.p2, t)
    if kind == 2:
        pi = ld(a.p3, t)
    st(a.p4, t, spf_count_value[SAB](kind, ld(a.p0, t), ld(a.p1, t), theta, pi, a.f0))


@always_inline
def op_spf_count_vjp(t: Int, a: Args):
    """p0 x, p1 mu, p2 theta, p3 pi (as the forward binds them), p5 upstream; destinations p6 x (+0.0), p7 mu,
    p8 theta (NB, ZINB), p9 pi (ZINB). i1 kind, f0 eps. Thread t = element t."""
    var kind = a.i1
    var theta = Float32(0)
    var pi = Float32(0)
    if kind != 3:
        theta = ld(a.p2, t)
    if kind == 2:
        pi = ld(a.p3, t)
    var g = ld(a.p5, t)
    var d = spf_count_grad(kind, ld(a.p0, t), ld(a.p1, t), theta, pi, a.f0)
    st(a.p6, t, Float32(0))
    st(a.p7, t, mul(g, d.d_mu))
    if kind != 3:
        st(a.p8, t, mul(g, d.d_theta))
    if kind == 2:
        st(a.p9, t, mul(g, d.d_pi))


@always_inline
def _spf_stream_words(a: Args) -> SIMD[DType.uint32, 4]:
    """(seed lo, seed hi, stream) of spf_seed_args' slots, in words 0..2."""
    var seed_lo = UInt32(a.i0) | (UInt32(a.i1) << UInt32(16))
    var seed_hi = UInt32(a.i2) | (UInt32(a.i3) << UInt32(16))
    var stream = UInt32(a.i4) | (UInt32(a.i5) << UInt32(16))
    return SIMD[DType.uint32, 4](seed_lo, seed_hi, stream, UInt32(0))


@always_inline
def op_spf_gamma_draw(t: Int, a: Args):
    """p0 concentration (alpha), p1 rate, p2 the draw. i0..i5 spf_seed_args. Thread t = element t."""
    var w = _spf_stream_words(a)
    st(a.p2, t, spf_gamma_draw(w[0], w[1], w[2], t, ld(a.p0, t), ld(a.p1, t)))


@always_inline
def op_spf_poisson_draw(t: Int, a: Args):
    """p0 rate, p1 the count. i0..i5 spf_seed_args. Thread t = element t."""
    var w = _spf_stream_words(a)
    st(a.p1, t, spf_poisson_draw(w[0], w[1], w[2], t, ld(a.p0, t)))


@always_inline
def op_spf_zi_zero(t: Int, a: Args):
    """p0 counts (written in place: a structural zero is +0.0), p1 zero-inflation logits. i0..i5 spf_seed_args.
    Thread t = element t."""
    var w = _spf_stream_words(a)
    if spf_zi_zero(w[0], w[1], w[2], t, ld(a.p1, t)):
        st(a.p0, t, Float32(0))


@always_inline
def apply_special[OP: Int](t: Int, a: Args):
    comptime if OP == OP_SPF_UNARY:
        op_spf_unary(t, a)
    elif OP == OP_SPF_UNARY_VJP:
        op_spf_unary_vjp[False](t, a)
    elif OP == OP_SPF_RANDN:
        op_spf_randn[False](t, a)
    elif OP == OP_SPF_COUNT_FWD:
        op_spf_count_fwd[False](t, a)
    elif OP == OP_SPF_COUNT_VJP:
        op_spf_count_vjp(t, a)
    elif OP == OP_SPF_GAMMA_DRAW:
        op_spf_gamma_draw(t, a)
    elif OP == OP_SPF_POISSON_DRAW:
        op_spf_poisson_draw(t, a)
    elif OP == OP_SPF_ZI_ZERO:
        op_spf_zi_zero(t, a)
    elif OP == OP_SPF_UNARY_VJP_SAB:
        op_spf_unary_vjp[True](t, a)
    elif OP == OP_SPF_RANDN_SAB:
        op_spf_randn[True](t, a)
    elif OP == OP_SPF_COUNT_FWD_SAB:
        op_spf_count_fwd[True](t, a)
