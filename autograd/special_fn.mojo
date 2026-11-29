# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SPECIAL-FUNCTION AND COUNT-LIKELIHOOD BODIES OF THE TAPE (lane scvi-1, 2026-11-29).
#
# One `@always_inline` body per operation (AGENTS.md "One body per operation"): autograd/special_ops.mojo's
# kernels call them on HostExec and DeviceExec alike, so the host column and every GPU compute the same words.
# Every operation goes through the flushed primitives (sequence/ops.mojo add / sub / mul, autograd/ops.mojo div)
# and the identical_* seams of checks/numerics.mojo (log, softplus, sigmoid): no raw std.math call, no fused
# multiply-add, one fixed evaluation order.
#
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
# x < 0 and NaN give NaN (the domain of the count likelihoods is x >= 0; the negative axis is not served).
#
# digamma(x) = psi(x), x > 0. THE SHIFT: the same z, with P and its derivative D = dP/dx updated together
# (D = D z + P before P = P z), so the recurrence's sum of 1/(x + k) is D / P: one division instead of six. Then
#     psi(x) = log z - 1/(2 z) - 1/(12 z^2) + 1/(120 z^4) - 1/(252 z^6) - D / P.
# The next term, 1/(240 z^8), is below 2.5e-9 at z = 6. x = 0 gives -inf; x = +inf gives +inf; x < 0 and NaN give
# NaN. ACCURACY: a relative error of a few ulps for x >= 6; below 6 a few ulps of log z absolute (~1e-6), plus a
# relative ulp or two of D / P, which dominates as x -> 0 (psi(x) ~ -1/x).
#
# trigamma(x) = psi'(x), x > 0 (digamma's derivative; the VJP of digamma). The shift adds 1/(x + k)^2 for each
# z < 6 (at most six divisions; this body runs only in a digamma backward), then
#     psi'(z) = 1/z + 1/(2 z^2) + 1/(6 z^3) - 1/(30 z^5) + 1/(42 z^7) - 1/(30 z^9).
# The next term, 5/(66 z^11), is below 2.1e-10 at z = 6. x = 0 gives +inf; NaN and x < 0 give NaN.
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
from checks.numerics import ftz, identical_log, identical_softplus, identical_sigmoid
from std.memory import bitcast

# Kinds of the unary special functions (Args.i1 of OP_SPF_UNARY / OP_SPF_UNARY_VJP).
comptime SPF_LGAMMA = 1
comptime SPF_DIGAMMA = 2
comptime SPF_TRIGAMMA = 3

# Kinds of the count log-likelihoods (Args.i1 of OP_SPF_COUNT_FWD / OP_SPF_COUNT_VJP).
comptime SPF_NB = 1
comptime SPF_ZINB = 2
comptime SPF_POISSON = 3

#: the shift threshold of the three series (z >= 6 before the asymptotic series)
comptime SPF_SHIFT = Float32(6.0)
#: log(2 pi) / 2, rounded once to float32
comptime SPF_HALF_LOG_2PI = Float32(0.9189385332046727)


@always_inline
def spf_inf() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def spf_nan() -> Float32:
    return bitcast[DType.float32](UInt32(0x7FC00000))


@always_inline
def _spf_finite(x: Float32) -> Bool:
    """True for a finite word (inf - inf and NaN - NaN are NaN)."""
    return sub(x, x) == Float32(0)


@always_inline
def spf_lgamma(x_in: Float32) -> Float32:
    """log Gamma(x) for x >= 0 (header: the shift product, Stirling's series to 1/(1260 z^5))."""
    var x = ftz(x_in)
    if x != x or x < Float32(0):
        return spf_nan()
    if x == Float32(0) or not _spf_finite(x):
        return spf_inf()
    var z = x
    var prod = Float32(1)
    while z < SPF_SHIFT:  # at most six factors: z grows by one each step from x > 0
        prod = mul(prod, z)
        z = add(z, Float32(1))
    var inv = div(Float32(1), z)
    var inv2 = mul(inv, inv)
    # 1/(12 z) - 1/(360 z^3) + 1/(1260 z^5), Horner in inv2
    var t = mul(inv2, Float32(0.0007936507936507937))
    t = sub(Float32(0.002777777777777778), t)
    t = mul(inv2, t)
    t = sub(Float32(0.08333333333333333), t)
    t = mul(inv, t)
    var r = mul(sub(z, Float32(0.5)), identical_log(z))
    r = sub(r, z)
    r = add(r, SPF_HALF_LOG_2PI)
    r = add(r, t)
    if prod == Float32(1):
        return r
    return sub(r, ftz(identical_log(prod)))


@always_inline
def spf_digamma[SAB: Bool = False](x_in: Float32) -> Float32:
    """psi(x) for x >= 0 (header: the shift's sum as D / P, the asymptotic series to 1/(252 z^6)). SAB: the
    sabotage arm of autograd/special_sabotage.mojo DIGAMMA (the -1/(12 z^2) term dropped); False in the product."""
    var x = ftz(x_in)
    if x != x or x < Float32(0):
        return spf_nan()
    if x == Float32(0):
        return -spf_inf()
    if not _spf_finite(x):
        return spf_inf()
    var z = x
    var prod = Float32(1)
    var dprod = Float32(0)
    while z < SPF_SHIFT:  # at most six factors
        dprod = add(mul(dprod, z), prod)
        prod = mul(prod, z)
        z = add(z, Float32(1))
    var inv = div(Float32(1), z)
    var inv2 = mul(inv, inv)
    # 1/(12 z^2) - 1/(120 z^4) + 1/(252 z^6), Horner in inv2
    var t = mul(inv2, Float32(0.003968253968253968))
    t = sub(Float32(0.008333333333333333), t)
    t = mul(inv2, t)
    t = sub(Float32(0.08333333333333333), t)
    comptime if SAB:
        t = sub(t, Float32(0.08333333333333333))  # SABOTAGE: the -1/(12 z^2) term dropped
    t = mul(inv2, t)
    var r = ftz(identical_log(z))
    r = sub(r, mul(Float32(0.5), inv))
    r = sub(r, t)
    if dprod == Float32(0):
        return r
    return sub(r, div(dprod, prod))


@always_inline
def spf_trigamma(x_in: Float32) -> Float32:
    """psi'(x) for x >= 0 (header: the shift's squares, the asymptotic series to 1/(30 z^9))."""
    var x = ftz(x_in)
    if x != x or x < Float32(0):
        return spf_nan()
    if x == Float32(0):
        return spf_inf()
    if not _spf_finite(x):
        return Float32(0)
    var z = x
    var acc = Float32(0)
    while z < SPF_SHIFT:  # at most six terms
        var q = div(Float32(1), z)
        acc = add(acc, mul(q, q))
        z = add(z, Float32(1))
    var inv = div(Float32(1), z)
    var inv2 = mul(inv, inv)
    # 1/z + 1/(2 z^2) + 1/(6 z^3) - 1/(30 z^5) + 1/(42 z^7) - 1/(30 z^9)
    #   = inv (1 + inv (1/2 + inv (1/6 + inv2 (-1/30 + inv2 (1/42 - inv2 / 30)))))
    var t = mul(inv2, Float32(0.03333333333333333))
    t = sub(Float32(0.023809523809523808), t)
    t = mul(inv2, t)
    t = sub(t, Float32(0.03333333333333333))
    t = mul(inv2, t)
    t = add(Float32(0.16666666666666666), t)
    t = mul(inv, t)
    t = add(Float32(0.5), t)
    t = mul(inv, t)
    t = add(Float32(1), t)
    t = mul(inv, t)
    return add(acc, t)


@always_inline
def spf_unary_value(kind: Int, x: Float32) -> Float32:
    """The forward word of special function `kind` at x."""
    if kind == SPF_LGAMMA:
        return spf_lgamma(x)
    if kind == SPF_DIGAMMA:
        return spf_digamma(x)
    return spf_trigamma(x)


@always_inline
def spf_unary_vjp_value[SAB: Bool = False](kind: Int, g: Float32, x: Float32) -> Float32:
    """The VJP word of special function `kind`: lgamma' = psi, psi' = psi_1. trigamma has no recorded gradient
    (it is never a tape node of its own; the kind is reached only as digamma's derivative). SAB: the DIGAMMA
    sabotage arm (False in the product)."""
    if kind == SPF_LGAMMA:
        return mul(g, spf_digamma[SAB](x))
    if kind == SPF_DIGAMMA:
        return mul(g, spf_trigamma(x))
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
        return sub(sub(lp, mu), spf_lgamma(add(x, Float32(1))))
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
    var r = add(l, spf_lgamma(add(x, theta)))
    r = sub(r, spf_lgamma(theta))
    return sub(r, spf_lgamma(add(x, Float32(1))))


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
    var dig = sub(spf_digamma(add(x, theta)), spf_digamma(theta))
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
