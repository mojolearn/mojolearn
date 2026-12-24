# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Four element bodies two families apply: the import family's unary and binary kinds (autograd/import_ops.mojo) and
FunctionTransformer's named functions (x_prep/sc_prep.mojo). Pure `@always_inline` functions of values, no state.

Moved here unchanged from autograd/nn_extra_bodies.mojo (lane w814, 2026-12-24; audit w550-a1b had moved them there from
autograd/import_ops.mojo `_round_even`, `_abs`, `_pow`, `_unit`), so that the preprocessing, metrics, neighbours and
statistics libraries do not compile the neural activation bodies: an edit of one rebuilt them.
"""
from std.math import floor
from std.memory import bitcast
from checks.numerics import ftz, identical_div, identical_pow
from core.special_scalar import _zf_ipow  # the one whole power by binary products (imports checks/numerics alone)


@always_inline
def identical_round_even(x: Float32) -> Float32:
    """x to the nearest integer, a half to the even one (exact: floor and
    the difference of two nearby floats round nothing)."""
    var r = floor(x)
    var diff = x - r
    if diff > Float32(0.5):
        return r + Float32(1)
    if diff < Float32(0.5):
        return r
    var half = r * Float32(0.5)
    if floor(half) == half:
        return r
    return r + Float32(1)


@always_inline
def identical_abs(x: Float32) -> Float32:
    # 0.8.60 PTX/Apple graph verification reproduced different NaN words
    # after abs: NVIDIA 0x7fffffff, Apple the sign-cleared input payload.
    # The compiler can recognize the integer sign mask as floating abs.
    # Give NaNs the shared canonical word before that operation; ordinary
    # values, infinities and signed zero still use the exact sign mask.
    # Reproduction: verify-graph / broadcast_relu_words_and_cost; retained
    # measurements/verification/0.8.60/ptx-20261026/ (graph-word-probe.py).
    if (bitcast[DType.uint32](x) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
        return bitcast[DType.float32](UInt32(0x7FC00000))
    return bitcast[DType.float32](bitcast[DType.uint32](x) & UInt32(0x7FFFFFFF))


#: the largest whole exponent x ** p forms by repeated products (six squarings at most)
comptime _POW_WHOLE_MAX = Float32(64)


@always_inline
def identical_signed_pow(x: Float32, p: Float32) -> Float32:
    """x ** p. A whole exponent up to 64 in size is the binary product
    (core/special_scalar.mojo `_zf_ipow`; a negative one its reciprocal), so
    x ** 1 is x and 3 ** 3 is 27, as PyTorch's; exp(p log x) answered
    27.000002 (verify run r18, lane w719). Any other exponent: identical_pow
    for x >= 0; a negative x with an integral exponent is |x| ** p with the
    sign of an odd exponent (NaN otherwise)."""
    if floor(p) == p and p != Float32(0) and p <= _POW_WHOLE_MAX and p >= -_POW_WHOLE_MAX and x == x:
        var v = ftz(x)  # flushed before any compare: Metal's compares flush
        var m = _zf_ipow(v, Int(p) if p > Float32(0) else Int(-p))
        if p > Float32(0):
            return m
        # (a product flushed to 0 has a reciprocal that may still be finite: the exponential route below)
        if m != Float32(0) or v == Float32(0):
            return ftz(identical_div(Float32(1), m))
    if x < Float32(0) and floor(p) == p:
        var m = ftz(identical_pow(-x, p))
        var h = p * Float32(0.5)
        if floor(h) != h:
            return -m
        return m
    return ftz(identical_pow(x, p))


@always_inline
def unit_word(b: Bool) -> Float32:
    """1.0 for True, 0.0 for False (the comparison and logical kinds' word)."""
    if b:
        return Float32(1)
    return Float32(0)
