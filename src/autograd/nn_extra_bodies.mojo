# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The element bodies of the import family's unary kinds 23 .. 31 (lane post090-neural-1, 2026-12-01): the forward
word and the vector-Jacobian word of hardtanh (relu6 is hardtanh(0, 6)), selu, celu, softsign, tanhshrink,
logsigmoid, hardshrink, softshrink and threshold, one body each.

They live here, in the neural family, and not beside the older activation bodies in checks/numerics.mojo: that
module is compiled into every binding, and these bodies have one caller, autograd/import_ops.mojo
(_extra_unary_value / _extra_unary_vjp_value), hence the Sequential layers 83 .. 92 (autograd/nn_extra.mojo) on the
host column and every device. Each word is a function of its own input word, so there is no order to declare.
Products are `identical_mul`, every result is flushed (`ftz`), as the older bodies do.
"""
from checks.numerics import (
    ftz, identical_mul, identical_div, identical_exp, identical_clamp, identical_tanh, identical_softplus,
    identical_sigmoid,
)


@always_inline
def _act_mul(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(a, b))


# The import family's scalar cells (identical_round_even, identical_abs, identical_signed_pow, unit_word), which the
# preprocessing family applies too, are core/elementwise_cells.mojo's (lane w814).

comptime SELU_SCALE = Float32(1.0507009873554805)
comptime SELU_NEGATIVE = Float32(1.7580993408473766)


@always_inline
def identical_hardtanh(x: Float32, low: Float32, high: Float32) -> Float32:
    """`clamp(x, low, high)` (PyTorch's Hardtanh; ReLU6 is low 0, high 6)."""
    return ftz(identical_clamp(x, low, high))


@always_inline
def identical_hardtanh_vjp(g: Float32, x: Float32, low: Float32, high: Float32) -> Float32:
    """g strictly inside (low, high), 0 at the bounds and outside (PyTorch's hardtanh_backward)."""
    if x <= low or x >= high:
        return Float32(0)
    return g


@always_inline
def identical_selu(x: Float32) -> Float32:
    """`scale * x` for x > 0, else `scale * alpha * (exp(x) - 1)` (PyTorch's SELU)."""
    if x > Float32(0):
        return _act_mul(SELU_SCALE, x)
    return _act_mul(SELU_NEGATIVE, ftz(ftz(identical_exp(x)) - Float32(1)))


@always_inline
def identical_selu_vjp(g: Float32, x: Float32) -> Float32:
    """g * scale for x > 0, else g * scale * alpha * exp(x)."""
    if x > Float32(0):
        return _act_mul(g, SELU_SCALE)
    return _act_mul(g, _act_mul(SELU_NEGATIVE, ftz(identical_exp(x))))


@always_inline
def identical_celu(x: Float32, alpha: Float32) -> Float32:
    """`x` for x >= 0, else `alpha * (exp(x / alpha) - 1)` (PyTorch's CELU; alpha is not zero)."""
    if x >= Float32(0):
        return x
    return _act_mul(alpha, ftz(ftz(identical_exp(ftz(identical_div(x, alpha)))) - Float32(1)))


@always_inline
def identical_celu_vjp(g: Float32, x: Float32, alpha: Float32) -> Float32:
    """g for x > 0, else g * exp(x / alpha)."""
    if x > Float32(0):
        return g
    return _act_mul(g, ftz(identical_exp(ftz(identical_div(x, alpha)))))


@always_inline
def _act_one_plus_abs(x: Float32) -> Float32:
    if x < Float32(0):
        return ftz(Float32(1) - x)
    return ftz(Float32(1) + x)


@always_inline
def identical_softsign(x: Float32) -> Float32:
    """`x / (1 + |x|)` (PyTorch's Softsign)."""
    return ftz(identical_div(x, _act_one_plus_abs(x)))


@always_inline
def identical_softsign_vjp(g: Float32, x: Float32) -> Float32:
    """g / (1 + |x|)^2."""
    var d = _act_one_plus_abs(x)
    return ftz(identical_div(g, _act_mul(d, d)))


@always_inline
def identical_tanhshrink(x: Float32) -> Float32:
    """`x - tanh(x)` (PyTorch's Tanhshrink)."""
    return ftz(x - ftz(identical_tanh(x)))


@always_inline
def identical_tanhshrink_vjp(g: Float32, x: Float32) -> Float32:
    """g * tanh(x)^2."""
    var t = ftz(identical_tanh(x))
    return _act_mul(g, _act_mul(t, t))


@always_inline
def identical_logsigmoid(x: Float32) -> Float32:
    """`log(sigmoid(x))`, computed as `-softplus(-x)` (PyTorch's LogSigmoid)."""
    return -ftz(identical_softplus(-x))


@always_inline
def identical_logsigmoid_vjp(g: Float32, x: Float32) -> Float32:
    """g * sigmoid(-x)."""
    return _act_mul(g, ftz(identical_sigmoid(-x)))


@always_inline
def identical_hardshrink(x: Float32, lambd: Float32) -> Float32:
    """`x` where |x| > lambd, else 0 (PyTorch's Hardshrink)."""
    if x >= -lambd and x <= lambd:
        return Float32(0)
    return x


@always_inline
def identical_shrink_vjp(g: Float32, x: Float32, lambd: Float32) -> Float32:
    """The input gradient of hardshrink and of softshrink: g where |x| > lambd, else 0."""
    if x >= -lambd and x <= lambd:
        return Float32(0)
    return g


@always_inline
def identical_softshrink(x: Float32, lambd: Float32) -> Float32:
    """`x - lambd` for x > lambd, `x + lambd` for x < -lambd, else 0 (PyTorch's Softshrink; lambd >= 0)."""
    if x > lambd:
        return ftz(x - lambd)
    if x < -lambd:
        return ftz(x + lambd)
    if x != x:
        return x
    return Float32(0)


@always_inline
def identical_threshold(x: Float32, threshold: Float32, value: Float32) -> Float32:
    """`value` for x <= threshold, else `x` (PyTorch's Threshold, whose NaN input answers NaN)."""
    if x <= threshold:
        return value
    return x


@always_inline
def identical_threshold_vjp(g: Float32, x: Float32, threshold: Float32) -> Float32:
    """g for x > threshold, else 0 (PyTorch's threshold_backward passes g at a NaN input)."""
    if x <= threshold:
        return Float32(0)
    return g
