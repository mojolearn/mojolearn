# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SPECIAL-FUNCTION AND COUNT-LIKELIHOOD BODIES OF THE TAPE (lane scvi-1, 2026-11-29).
#
# One `@always_inline` body per operation (AGENTS.md "One body per operation"): autograd/special_ops.mojo's
# kernels call them on HostExec and DeviceExec alike, so the host column and every GPU compute the same words.
# Every operation goes through the flushed primitives (sequence/ops.mojo add / sub / mul, autograd/ops.mojo div)
# and the identical_* seams of checks/numerics.mojo (log, softplus, sigmoid): no raw std.math call, no fused
# multiply-add, one fixed evaluation order.
#
# lane scvi-2: the three series below are written ONCE, in core/special_scalar.mojo (special_lgamma,
# special_digamma, special_trigamma: the same series, constants and order as described here), and called from
# here; the description is kept beside the gradients that use them.
# lgamma(x), x > 0. THE SHIFT: while z < 6, P *= z and z += 1 (at most six factors, each below 6, so P < 6^6 and
# never overflows; a tiny x keeps P ~ 120 x). Then lgamma(x) = S(z) - log(P), with Stirling's series at z >= 6
#     S(z) = (z - 1/2) log z - z + log(2 pi) / 2 + 1/(12 z) - 1/(360 z^3) + 1/(1260 z^5).
# The next term, 1/(1680 z^7), is below 2.2e-9 at z = 6, under half an FP32 ulp of S(6) = 4.79 (ulp 4.8e-7), so
# the truncation never shows. One log of the product replaces up to six logs of the factors (fewer roundings and
# fewer transcendentals than the per-factor recurrence of x_decomp/cells.mojo lgamma, which keeps its own bits).
# ACCURACY (FP32, by construction; the measured error against a float64 oracle is in
# checks/native_tests/special_fn.mojo): x >= 6, a relative error of a few ulps (the series' five roundings, one
# log); 0 < x < 6, an absolute error of a few ulps of S(z) for z in [6, 7) (S - log P cancels near the zeros at 1
# and 2), at most ~2e-6. torch.lgamma in float32 is within the same order. x = 0 gives +inf; x = +inf gives +inf;
# NaN gives NaN; x < 0 has the reflection formula and +inf at the poles (lane w530-t1: SciPy's and torch's words).
#
# digamma(x) = psi(x), x > 0. THE SHIFT: the same z, with P and its derivative D = dP/dx updated together
# (D = D z + P before P = P z), so the recurrence's sum of 1/(x + k) is D / P: one division instead of six. Then
#     psi(x) = log z - 1/(2 z) - 1/(12 z^2) + 1/(120 z^4) - 1/(252 z^6) - D / P.
# The next term, 1/(240 z^8), is below 2.5e-9 at z = 6. x = 0 gives -inf; x = +inf gives +inf; NaN gives
# NaN; x < 0 the reflection formula, NaN at the negative integers. ACCURACY: a relative error of a few ulps for x >= 6; below 6 a few ulps of log z absolute (~1e-6), plus a
# relative ulp or two of D / P, which dominates as x -> 0 (psi(x) ~ -1/x).
#
# trigamma(x) = psi'(x) = zeta(2, x) (digamma's derivative; the VJP of digamma). The shift adds 1/(x + k)^2 for each
# z < 6 (at most six divisions; this body runs only in a digamma backward), then
#     psi'(z) = 1/z + 1/(2 z^2) + 1/(6 z^3) - 1/(30 z^5) + 1/(42 z^7) - 1/(30 z^9).
# The next term, 5/(66 z^11), is below 2.1e-10 at z = 6. Lane w530-t19: this is the order-2 instance of the float32
# zeta body (core/special_scalar.mojo `special_hurwitz_pos[2]`), the body of the public `special.polygamma(1, x)` of a
# float32 array too (the same words); x = 0 and the negative integers give +inf, x < 0 otherwise the reflected
# identity (it was NaN, where digamma itself has values), +inf gives 0, NaN gives NaN.
#
# COUNT LOG-LIKELIHOODS (scvi-tools scvi/distributions/_negative_binomial.py log_nb_positive, log_zinb_positive;
# torch.distributions.Poisson.log_prob). x the count (any float >= 0; non-integer counts are accepted as the
# reference accepts them), mu the mean, theta the inverse dispersion, pi the zero-inflation LOGIT, eps the
# reference's 1e-8 guard:
#   NB:   l = theta (log(theta + eps) - log(theta + mu + eps)) + x (log(mu + eps) - log(theta + mu + eps))
#             + lgamma(x + theta) - lgamma(theta) - lgamma(x + 1)
#   ZINB: a = -pi + theta (log(theta + eps) - log(theta + mu + eps)), s = softplus(-pi)
#         x < eps: l = softplus(a) - s
#         x > eps: l = -s + a + x (log(mu + eps) - log(theta + mu + eps)) + lgamma(x + theta) - lgamma(theta)
#                      - lgamma(x + 1)
#         (x == eps exactly contributes 0, as the reference's two masks do)
#   POISSON: l = x log(mu) - mu - lgamma(x + 1), with 0 log(0) = 0 (torch's xlogy).
# Each sum is evaluated left to right in the order written. The gradients (the VJP multiplies each by the upstream
# word): with r = 1 / (theta + mu + eps),
#   NB:   d mu = x / (mu + eps) - (theta + x) r
#         d theta = log(theta + eps) - log(theta + mu + eps) + theta / (theta + eps) - (theta + x) r
#                   + psi(x + theta) - psi(theta)
#   ZINB: da/dtheta = log(theta + eps) - log(theta + mu + eps) + theta / (theta + eps) - theta r, da/dmu = -theta r
#         x < eps: d pi = sigmoid(-pi) - sigmoid(a), d theta = sigmoid(a) da/dtheta, d mu = sigmoid(a) da/dmu
#         x > eps: d pi = sigmoid(-pi) - 1, d theta = da/dtheta - x r + psi(x + theta) - psi(theta),
#                  d mu = da/dmu + x / (mu + eps) - x r
#   POISSON: d mu = x / mu - 1 (x = 0: -1).
# The count x takes no gradient (its destination is written +0.0); a session refuses a count that requires one
# (autograd/special_session.mojo, lane w1097).
from sequence.ops import add, sub, mul
from autograd.ops import div
from checks.numerics import (
    ftz, identical_log, identical_softplus, identical_sigmoid, identical_exp,
)
from std.memory import bitcast
from core.special_scalar import (
    special_lgamma, special_digamma, special_trigamma, special_nan, special_finite,
)
from core.special_scalar import special_polygamma_f32  # lane w1301c: the trigamma node's VJP word (SPF_TRIGAMMA)
from core.philox_neural import neural_block, neural_unit
# lane w530-t18: the count samplers' one bodies (header at "the count samplers")
from randstreams.stream import (
    rs_stream_words, rs_gamma_consts, rs_gamma_at, rs_poisson_consts, rs_poisson_at, RS_COUNT_MAX,
)

# Kinds of the unary special functions (Args.i1 of OP_SPF_UNARY / OP_SPF_UNARY_VJP).
comptime SPF_LGAMMA = 1
comptime SPF_DIGAMMA = 2
# lane w1301c: the trigamma as a node of its own, which a RECORDED backward alone makes (autograd/higher_import.mojo:
# digamma's VJP written as g * trigamma(x), a node, so that a second derivative through digamma has a graph). The
# forward body below answered it for this kind already; its own VJP word is g * polygamma(2, x)
comptime SPF_TRIGAMMA = 3
# Kinds of the count log-likelihoods (Args.i1 of OP_SPF_COUNT_FWD / OP_SPF_COUNT_VJP).
comptime SPF_NB = 1
comptime SPF_ZINB = 2
comptime SPF_POISSON = 3

# lane scvi-2 (2026-11-29): the lgamma / digamma / trigamma bodies moved to core/special_scalar.mojo, the ONE body
# the decomposition and preprocessing families now call too (AGENTS.md "One body per operation"); these names
# are called here in that module's checked forms (special_lgamma, special_digamma, special_trigamma), the same
# words as before the move.


@always_inline
def spf_unary_value(kind: Int, x: Float32) -> Float32:
    """The forward word of special function `kind` at x."""
    if kind == SPF_LGAMMA:
        return special_lgamma(x)
    if kind == SPF_DIGAMMA:
        return special_digamma(x)
    return special_trigamma(x)


@always_inline
def spf_unary_vjp_value(kind: Int, g: Float32, x: Float32) -> Float32:
    """The VJP word of special function `kind`: lgamma' = psi, psi' = psi_1. The trigamma node's own VJP word is
    `spf_trigamma_vjp_value`, in a kernel of its own (audit w1333: lane w1301c put it here, behind these two, which
    added the float32 zeta body of a run-time exponent, three sums and the reflection, to the kernel every lgamma and
    digamma backward launches; AGENTS.md part 6: a Metal kernel's inlined size, a kernel that chooses among float
    formulas by a run-time code). This kernel holds what it held before that lane."""
    if kind == SPF_LGAMMA:
        return mul(g, special_digamma(x))
    if kind == SPF_DIGAMMA:
        return mul(g, special_trigamma(x))
    return Float32(0)


@always_inline
def spf_trigamma_vjp_value(g: Float32, x: Float32) -> Float32:
    """The VJP word of the trigamma node (SPF_TRIGAMMA: a node a recorded backward of digamma alone makes): psi_1' =
    psi_2 = polygamma(2, x), the public float32 polygamma's own body (core/special_scalar.mojo
    `special_polygamma_f32`: the same words). OP_SPF_TRIGAMMA_VJP's element (autograd/special_ops.mojo)."""
    return mul(g, special_polygamma_f32(Float32(2), x))


@always_inline
def spf_count_value(
    kind: Int, x: Float32, mu: Float32, theta: Float32, pi: Float32, eps: Float32
) -> Float32:
    """The log-likelihood word of count model `kind` (header) at one element."""
    if kind == SPF_POISSON:
        var lp = Float32(0)
        if x != Float32(0):
            lp = mul(x, ftz(identical_log(mu)))
        return sub(sub(lp, mu), special_lgamma(add(x, Float32(1))))
    var lte = ftz(identical_log(add(theta, eps)))
    var ltme = ftz(identical_log(add(add(theta, mu), eps)))
    var lme = ftz(identical_log(add(mu, eps)))
    if kind == SPF_NB:
        var l = mul(theta, sub(lte, ltme))
        l = add(l, mul(x, sub(lme, ltme)))
        return _spf_add_lgammas(l, x, theta)
    # SPF_ZINB
    var s = ftz(identical_softplus(-pi))
    var a = add(-pi, mul(theta, sub(lte, ltme)))
    if x < eps:
        return sub(ftz(identical_softplus(a)), s)
    if x > eps:
        var l = add(-s, a)
        l = add(l, mul(x, sub(lme, ltme)))
        return _spf_add_lgammas(l, x, theta)
    return Float32(0)


@always_inline
def _spf_add_lgammas(l: Float32, x: Float32, theta: Float32) -> Float32:
    """l + lgamma(x + theta) - lgamma(theta) - lgamma(x + 1), left to right (the reference's order)."""
    var r = add(l, special_lgamma(add(x, theta)))
    r = sub(r, special_lgamma(theta))
    return sub(r, special_lgamma(add(x, Float32(1))))


@fieldwise_init
struct SpfCountGrad(ImplicitlyCopyable, Movable):
    """The per-element derivatives of a count log-likelihood: mu, theta, pi."""
    var d_mu: Float32
    var d_theta: Float32
    var d_pi: Float32


@always_inline
def spf_count_grad(kind: Int, x: Float32, mu: Float32, theta: Float32, pi: Float32, eps: Float32) -> SpfCountGrad:
    """d l / d mu, d theta, d pi of count model `kind` at one element (header), before the upstream word."""
    if kind == SPF_POISSON:
        var dm = Float32(-1)
        if x != Float32(0):
            dm = sub(div(x, mu), Float32(1))
        return SpfCountGrad(dm, Float32(0), Float32(0))
    var tme = add(add(theta, mu), eps)
    var r = div(Float32(1), tme)
    var lte = ftz(identical_log(add(theta, eps)))
    var ltme = ftz(identical_log(tme))
    var x_over_me = div(x, add(mu, eps))
    var dig = sub(special_digamma(add(x, theta)), special_digamma(theta))
    var theta_te = div(theta, add(theta, eps))
    if kind == SPF_NB:
        var tx = add(theta, x)
        var dm = sub(x_over_me, mul(tx, r))
        var dt = sub(lte, ltme)
        dt = add(dt, theta_te)
        dt = sub(dt, mul(tx, r))
        dt = add(dt, dig)
        return SpfCountGrad(dm, dt, Float32(0))
    # SPF_ZINB
    var da_dt = add(sub(lte, ltme), sub(theta_te, mul(theta, r)))
    var da_dm = -mul(theta, r)
    var sig_neg_pi = ftz(identical_sigmoid(-pi))
    if x < eps:
        var a = add(-pi, mul(theta, sub(lte, ltme)))
        var sa = ftz(identical_sigmoid(a))
        return SpfCountGrad(mul(sa, da_dm), mul(sa, da_dt), sub(sig_neg_pi, sa))
    if x > eps:
        var dm = sub(add(da_dm, x_over_me), mul(x, r))
        var dt = add(sub(da_dt, mul(x, r)), dig)
        return SpfCountGrad(dm, dt, sub(sig_neg_pi, Float32(1)))
    return SpfCountGrad(Float32(0), Float32(0), Float32(0))


# ---------------------------------------------------------------- the count samplers (lane scvi-2, 2026-11-29)
# For posterior predictive sampling (scvi-tools NegativeBinomial / ZeroInflatedNegativeBinomial / Poisson .sample:
# a Gamma(theta, theta / mu) draw, a Poisson draw at that rate, and, for ZINB, a zero with probability
# sigmoid(zi_logits)). Every word is a pure function of (seed, stream, element t, the operands): the draws read
# core/philox_neural.mojo's stream (randstreams' 64-bit stream), element t's attempts reading the blocks
# named below of the stream (its words `stream` and `stream_hi`; no other element and no launch geometry enters), so the
# host column and every GPU
# write the same words. The arithmetic is the flushed one of this file and of randstreams/stream.mojo.
#
# GAMMA(alpha, rate) and POISSON(lam) are randstreams/stream.mojo's ONE samplers (lane w530-t18, task T18: the two
# private copies that stood here, a Marsaglia-Tsang loop with a squeeze over blocks t * 64 + k and a PTRS loop
# whose acceptance test took float32 lgamma of large counts, are folded onto `rs_gamma_at` and `rs_poisson_at`, the
# bodies RandomStream.gamma / poisson run; their copies are recoverable at the lane's base, lane/w506). Element t is
# draw t of the stream (seed_lo, seed_hi, stream, stream_hi), which is `neural_block`'s stream of the same words
# (randstreams/INTERFACE.md): the gamma reads blocks t * 256 + a,
# the Poisson t * 64 + a. The callers give each kind its own stream (autograd/scvi_model.mojo: counter, counter + 1,
# counter + 2), so no two kinds read one block. GAMMA: alpha or rate not positive, or NaN: NaN; else the draw of
# shape alpha, divided by the rate. POISSON: lam NaN or negative: NaN; lam = 0 gives 0; lam is clamped to 2^24
# (randstreams' RS_COUNT_MAX, below which every count is an exact float32 integer; scvi-tools clamps at 1e8, which no
# float32 count resolves); the count as a float32 integer. Bits change against the copies (another block layout,
# PTRS's mass from Loader's form), on every column together. COST per element against the copies (audit w530-t18a):
# the gamma keeps the squeeze (no logarithm on about nine attempts in ten, as the copy); the Poisson computes its
# arm's set-up only (randstreams/stream.mojo `rs_poisson_consts`) and one compare more per inversion term; PTRS's
# acceptance test (past the squeeze only) evaluates Loader's log mass in place of one lgamma.
#
# ZERO INFLATION (ZINB): element t is set to 0 when unit(word 2 of attempt 0) <= sigmoid(logit) (scvi-tools:
# rand_like(sample) <= zi_probs). Use a different stream from the Poisson draw's.

#: the zero inflation's block of element t is t * SPF_DRAW_TRIES (attempt 0 of the former layout, kept)
comptime SPF_DRAW_TRIES = 64


@always_inline
def spf_draw_cell(seed_lo: UInt32, seed_hi: UInt32, stream: UInt32, stream_hi: UInt32, t: Int,
                  k: Int) -> SIMD[DType.uint32, 4]:
    """The four stream words of element t's attempt k (header)."""
    return neural_block(seed_lo, seed_hi, stream, UInt64(t) * UInt64(SPF_DRAW_TRIES) + UInt64(k), stream_hi)


@always_inline
def spf_gamma_draw(seed_lo: UInt32, seed_hi: UInt32, stream: UInt32, stream_hi: UInt32, t: Int, alpha_in: Float32,
                   rate_in: Float32) -> Float32:
    """A Gamma(alpha, rate) draw for element t: randstreams' gamma draw t of shape alpha (`rs_gamma_at`, the one
    sampler; header), divided by the rate."""
    var alpha = ftz(alpha_in)
    var rate = ftz(rate_in)
    if not (alpha > Float32(0)) or not (rate > Float32(0)) or not special_finite(alpha):
        return special_nan()
    var dc = rs_gamma_consts(alpha)
    var s = rs_stream_words(seed_lo, seed_hi, stream, stream_hi)
    return div(rs_gamma_at(s, UInt64(t), alpha, Float32(1), dc[0], dc[1]), rate)


@always_inline
def spf_poisson_draw(seed_lo: UInt32, seed_hi: UInt32, stream: UInt32, stream_hi: UInt32, t: Int,
                     lam_in: Float32) -> Float32:
    """A Poisson(lam) count for element t as a float32 integer: randstreams' Poisson draw t (`rs_poisson_at`, the one
    sampler; header), lam clamped to 2^24."""
    var lam = ftz(lam_in)
    if lam != lam or lam < Float32(0):
        return special_nan()
    if lam > Float32(RS_COUNT_MAX):
        lam = Float32(RS_COUNT_MAX)
    var s = rs_stream_words(seed_lo, seed_hi, stream, stream_hi)
    return Float32(Int(rs_poisson_at(s, UInt64(t), lam, rs_poisson_consts(lam))))


@always_inline
def spf_zi_zero(seed_lo: UInt32, seed_hi: UInt32, stream: UInt32, stream_hi: UInt32, t: Int, logit: Float32) -> Bool:
    """True when element t is a structural zero (header: unit(word 2) <= sigmoid(logit))."""
    var w0 = spf_draw_cell(seed_lo, seed_hi, stream, stream_hi, t, 0)
    return neural_unit(w0[2]) <= ftz(identical_sigmoid(logit))
