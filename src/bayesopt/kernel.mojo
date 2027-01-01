# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TWO COVARIANCE FUNCTIONS of a Bayesian optimization's process and the normal distribution's logarithms its acquisition functions take, in
float64 words (core/d64_words.mojo). With r the distance measured in lengthscales and s the scale:
    Matern 5/2   s (1 + sqrt5 r + 5/3 r^2) e^(-sqrt5 r)        slope word h = 5/3 s (1 + sqrt5 r) e^(-sqrt5 r)
    RBF          s e^(-r^2 / 2)                                 h = the value
so that d k / d x_a = -h (x_a - z_a) / l_a^2 and d k / d log l_a = h ((x_a - z_a) / l_a)^2.

Both, and Matern's slope, are core/stationary_forms.mojo's one body, which the float32 estimators of gaussian_process/ call at their own
width: an acquisition value is a small difference of posterior numbers, so it is float64 here. No state."""
from core.d64_words import (
    D64, D64_ONE, D64_ZERO, dadd, ddiv, dexp, dfma, dgt, dlog, dlt, dmul, dneg, dsqrt, dsub,
)
from core.special_d64 import sd_ndtr
from core.stationary_forms import exp_form, matern52_slope, matern52_value
from core.tails_d64 import d_mills, d_norm_logpdf
from bayesopt.words import KN_RBF

comptime BW = MutPointer[UInt64, MutAnyOrigin]

comptime _SQRT5 = UInt64(0x4001E3779B97F4A8)        # 2.23606797749979
comptime _LESS_HALF = UInt64(0xBFE0000000000000)    # -1/2
comptime _HUNDRED = UInt64(0x4059000000000000)
comptime _THREE = UInt64(0x4008000000000000)
comptime _FIFTEEN = UInt64(0x402E000000000000)
comptime _HUNDRED_FIVE = UInt64(0x405A400000000000)


@always_inline
def bo_distance2(a: BW, b: BW, lengths: BW, d: Int) -> D64:
    """The squared distance of two points in lengthscales."""
    var total = D64_ZERO
    for j in range(d):  # the variables
        var u = ddiv(dsub(a[unsafe_offset=j], b[unsafe_offset=j]), lengths[unsafe_offset=j])
        total = dfma(u, u, total)
    return total


@always_inline
def bo_kernel(kind: Int, r2: D64, scale: D64, mut slope: D64) -> D64:
    """k at the squared distance r2, and h (module note)."""
    if kind == KN_RBF:
        slope = dmul(scale, exp_form[DType.uint64, 1](_LESS_HALF, r2))
        return slope
    var t = dmul(_SQRT5, dsqrt(r2))
    var e = dmul(scale, dexp(dneg(t)))
    slope = matern52_slope[DType.uint64, 1](D64_ONE, t, e)
    return matern52_value[DType.uint64, 1](t, e)


@always_inline
def bo_log_h(u: D64, mut ratio: D64) -> D64:
    """log h(u), h(u) = phi(u) + u Phi(u) the expected improvement of a standard normal; ratio = h'(u) / h(u) = Phi(u) / h(u). Above -1 as
    written. Below, with a = -u and R(a) = Phi(-a) / phi(a): h = phi(u) (1 - a R), whose second factor is 1/a^2 - 3/a^4 + 15/a^6 - 105/a^8 past
    a hundred, where the subtraction would leave few digits."""
    if dgt(u, dneg(D64_ONE)):
        var below = sd_ndtr(u)
        var h = dfma(u, below, dexp(d_norm_logpdf(u)))
        ratio = ddiv(below, h)
        return dlog(h)
    var a = dneg(u)
    var tail: D64
    var rest: D64
    if dlt(a, _HUNDRED):
        tail = ddiv(D64_ONE, d_mills(a))
        rest = dsub(D64_ONE, dmul(a, tail))
    else:
        var i = ddiv(D64_ONE, dmul(a, a))
        var series = dsub(_FIFTEEN, dmul(_HUNDRED_FIVE, i))
        series = dfma(i, series, dneg(_THREE))
        rest = dmul(i, dfma(i, series, D64_ONE))
        tail = ddiv(dsub(D64_ONE, rest), a)
    ratio = ddiv(tail, rest)
    return dadd(d_norm_logpdf(u), dlog(rest))
