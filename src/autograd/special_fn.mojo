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
# The count x takes no gradient (its destination is written +0.0).
from sequence.ops import add, sub, mul
from autograd.ops import div
from checks.numerics import (
    ftz, identical_log, identical_softplus, identical_sigmoid, identical_exp, identical_sqrt, identical_cos,
)
from std.math import floor
from std.memory import bitcast
from core.special_scalar import (
    special_lgamma, special_digamma, special_trigamma, special_nan, special_finite, special_lgamma_pos,
)
from core.philox_neural import neural_block, neural_unit, neural_unit_open, neural_normal_words

# Kinds of the unary special functions (Args.i1 of OP_SPF_UNARY / OP_SPF_UNARY_VJP).
comptime SPF_LGAMMA = 1
comptime SPF_DIGAMMA = 2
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
def spf_unary_vjp_value[SAB: Bool = False](kind: Int, g: Float32, x: Float32) -> Float32:
    """The VJP word of special function `kind`: lgamma' = psi, psi' = psi_1. trigamma has no recorded gradient
    (it is never a tape node of its own; the kind is reached only as digamma's derivative). SAB: the DIGAMMA
    sabotage arm (False in the product)."""
    if kind == SPF_LGAMMA:
        return mul(g, special_digamma[SAB](x))
    if kind == SPF_DIGAMMA:
        return mul(g, special_trigamma(x))
    return Float32(0)


@always_inline
def spf_count_value[SAB: Bool = False](
    kind: Int, x: Float32, mu: Float32, theta: Float32, pi: Float32, eps: Float32
) -> Float32:
    """The log-likelihood word of count model `kind` (header) at one element. SAB: the ZINB_ZERO sabotage arm
    (False in the product)."""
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
        comptime if SAB:
            return ftz(identical_softplus(a))  # SABOTAGE: the zero case without - softplus(-pi)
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
# core/philox_neural.mojo's stream, element t's attempt k reading the four words of block t * 64 + k of stream
# `stream` (no other element and no launch geometry enters), so the host column and every GPU write the same
# words. The arithmetic is the flushed one of this file; no raw std.math call but floor (exact).
#
# GAMMA(alpha, rate), alpha > 0, rate > 0: Marsaglia and Tsang (2000), the method torch and numpy use. With
# a = alpha (alpha >= 1) or alpha + 1 (alpha < 1, the boost), d = a - 1/3, c = 1 / sqrt(9 d), attempt k: x the
# stream normal of words 0, 1 (neural_normal_words), v = (1 + c x)^3 (v <= 0 rejects), u = unit_open(word 2);
# accept d v when u < 1 - 0.0331 x^4 or log u < x^2 / 2 + d (1 - v + log v). The boost multiplies by
# u_b^(1/alpha), u_b = unit_open(word 3 of attempt 0). The result is divided by the rate. EXACTNESS: the method is
# exact in real arithmetic (no approximation of the density); here its uniforms are 24-bit and its operations are
# float32, so the draw is the exact method up to float32 rounding. An attempt accepts with probability >= 0.951
# for every a >= 1, so all 64 attempts reject with probability < 1e-83; then the draw is d / rate (stated, never
# reached in practice). alpha or rate not positive, or NaN: NaN.
#
# POISSON(lam), lam >= 0 (clamped to 1e8, as scvi-tools clamps the gamma draw): lam = 0 gives 0. lam < 10: the
# inversion of the CDF by sequential search with ONE uniform u = unit(word 0 of attempt 0): k = the least count
# with u <= F(k), F accumulated as p_k = p_{k-1} lam / k from p_0 = exp(-lam) (at most 1024 terms: F(1024) is 1
# to float32 for lam < 10). lam >= 10: PTRS, Hormann (1993) "The transformed rejection method for generating
# Poisson random variables" (numpy's random_poisson_ptrs, the same constants and tests): attempt k reads
# U = unit(word 0) - 1/2, V = unit(word 1). EXACTNESS: inversion is exact up to the float32 rounding of F; PTRS is
# an exact rejection method (its squeeze and its acceptance test are exact bounds of the Poisson mass, which uses
# lgamma: core/special_scalar.mojo), up to float32 rounding. Counts are float32 integers, exact below 2^24.
# PTRS accepts with probability > 0.87 an attempt, so 64 rejections have probability < 1e-56; then floor(lam).
#
# ZERO INFLATION (ZINB): element t is set to 0 when unit(word 2 of attempt 0) <= sigmoid(logit) (scvi-tools:
# rand_like(sample) <= zi_probs). Use a different stream from the Poisson draw's.

#: rejection attempts an element may take (header); the block of attempt k is t * SPF_DRAW_TRIES + k
comptime SPF_DRAW_TRIES = 64
#: below this rate the Poisson draw inverts the CDF; at and above it, PTRS
comptime SPF_POISSON_SMALL = Float32(10.0)
#: the inversion's term bound
comptime SPF_POISSON_SEARCH = 1024
#: scvi-tools' clamp of the rate (torch.clamp(p_means, max=1e8))
comptime SPF_RATE_MAX = Float32(1.0e8)


@always_inline
def spf_draw_cell(seed_lo: UInt32, seed_hi: UInt32, stream: UInt32, t: Int, k: Int) -> SIMD[DType.uint32, 4]:
    """The four stream words of element t's attempt k (header)."""
    return neural_block(seed_lo, seed_hi, stream, UInt64(t) * UInt64(SPF_DRAW_TRIES) + UInt64(k))


@always_inline
def spf_gamma_draw(seed_lo: UInt32, seed_hi: UInt32, stream: UInt32, t: Int, alpha_in: Float32,
                   rate_in: Float32) -> Float32:
    """A Gamma(alpha, rate) draw for element t (header: Marsaglia and Tsang with the boost below 1)."""
    var alpha = ftz(alpha_in)
    var rate = ftz(rate_in)
    if not (alpha > Float32(0)) or not (rate > Float32(0)) or not special_finite(alpha):
        return special_nan()
    var boost = alpha < Float32(1)
    var a = add(alpha, Float32(1)) if boost else alpha
    var d = sub(a, Float32(0.3333333333333333))
    var c = div(Float32(1), ftz(identical_sqrt(mul(Float32(9), d))))
    var g = d
    var ub = Float32(1)
    for k in range(SPF_DRAW_TRIES):  # small-loop(64 attempts, a fixed bound): one element's rejection attempts
        var w = spf_draw_cell(seed_lo, seed_hi, stream, t, k)
        if k == 0:
            ub = neural_unit_open(w[3])
        var x = neural_normal_words(w[0], w[1])
        var v = add(Float32(1), mul(c, x))
        if not (v > Float32(0)):
            continue
        v = mul(mul(v, v), v)
        var u = neural_unit_open(w[2])
        var x2 = mul(x, x)
        if u < sub(Float32(1), mul(Float32(0.0331), mul(x2, x2))):
            g = mul(d, v)
            break
        var rhs = add(mul(Float32(0.5), x2), mul(d, add(sub(Float32(1), v), ftz(identical_log(v)))))
        if ftz(identical_log(u)) < rhs:
            g = mul(d, v)
            break
    if boost:
        g = mul(g, ftz(identical_exp(div(ftz(identical_log(ub)), alpha))))
    return div(g, rate)


@always_inline
def spf_poisson_draw(seed_lo: UInt32, seed_hi: UInt32, stream: UInt32, t: Int, lam_in: Float32) -> Float32:
    """A Poisson(lam) count for element t as a float32 integer (header: inversion below 10, PTRS above)."""
    var lam = ftz(lam_in)
    if lam != lam or lam < Float32(0):
        return special_nan()
    if lam == Float32(0):
        return Float32(0)
    if lam > SPF_RATE_MAX:
        lam = SPF_RATE_MAX
    if lam < SPF_POISSON_SMALL:
        var w0 = spf_draw_cell(seed_lo, seed_hi, stream, t, 0)
        var u = neural_unit(w0[0])
        var p = ftz(identical_exp(-lam))
        var f = p
        var k = 0
        while u > f and k < SPF_POISSON_SEARCH:  # small-loop(at most 1024 terms of one element's CDF)
            k += 1
            p = div(mul(p, lam), Float32(k))
            f = add(f, p)
        return Float32(k)
    var slam = ftz(identical_sqrt(lam))
    var loglam = ftz(identical_log(lam))
    var b = add(Float32(0.931), mul(Float32(2.53), slam))
    var a = add(Float32(-0.059), mul(Float32(0.02483), b))
    var invalpha = add(Float32(1.1239), div(Float32(1.1328), sub(b, Float32(3.4))))
    var vr = sub(Float32(0.9277), div(Float32(3.6224), sub(b, Float32(2))))
    var log_ia = ftz(identical_log(invalpha))
    for k in range(SPF_DRAW_TRIES):  # small-loop(64 attempts, a fixed bound): one element's rejection attempts
        var w = spf_draw_cell(seed_lo, seed_hi, stream, t, k)
        var uu = sub(neural_unit(w[0]), Float32(0.5))
        var vv = neural_unit(w[1])
        var us = sub(Float32(0.5), abs(uu))
        if not (us > Float32(0)):
            continue
        var kk = floor(add(add(mul(add(div(mul(Float32(2), a), us), b), uu), lam), Float32(0.43)))
        if us >= Float32(0.07) and vv <= vr:
            return kk
        if kk < Float32(0) or (us < Float32(0.013) and vv > us):
            continue
        var lhs = sub(add(ftz(identical_log(vv)), log_ia), ftz(identical_log(add(div(a, mul(us, us)), b))))
        var rhs = sub(add(-lam, mul(kk, loglam)), special_lgamma_pos(add(kk, Float32(1))))
        if lhs <= rhs:
            return kk
    return floor(lam)


@always_inline
def spf_zi_zero(seed_lo: UInt32, seed_hi: UInt32, stream: UInt32, t: Int, logit: Float32) -> Bool:
    """True when element t is a structural zero (header: unit(word 2) <= sigmoid(logit))."""
    var w0 = spf_draw_cell(seed_lo, seed_hi, stream, t, 0)
    return neural_unit(w0[2]) <= ftz(identical_sigmoid(logit))
