# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The pinned float32 scalar operations: one spelling of each product, quotient, sum, fused multiply-add, root,
exponential, logarithm, power, `acos` and `cos` through the IDENTICAL seams of checks/numerics.mojo, every word through
`ftz`. Pure `@always_inline` functions of values: no state, no pointer, no loop over data.

WHY A MODULE OF ITS OWN (lane w814, 2026-12-24): these were the first half of pkpd/bodies.mojo. The one pairwise
distance body (neighbors/impl/distance/detail/distance_cells.mojo) needs them for the haversine distance, so 26 of the
30 libraries compiled the pharmacometrics package's module, and through its import line pkpd/codes.mojo: a dosing code
rebuilt the trees and the neural layers. Moved here unchanged (the same statements: the same bits). pkpd/bodies.mojo
imports them back, so the pharmacometrics, optimize and pharmadev importers are unchanged; a module that another
library also compiles imports THIS file (tools/ops/layering.json, service "distance-cells", keeps the cut).
"""
from std.memory import bitcast
from checks.numerics import (
    ftz, identical_div, identical_exp, identical_log, identical_mul, identical_mul_add, identical_pow, identical_sqrt,
    identical_cos,
)


@always_inline
def pk_m(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(ftz(a), ftz(b)))


@always_inline
def pk_q(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(ftz(a), ftz(b)))


@always_inline
def pk_a(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) + ftz(b))


@always_inline
def pk_s(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) - ftz(b))


@always_inline
def pk_fma(a: Float32, b: Float32, c: Float32) -> Float32:
    """a * b + c, one rounding (the contraction pin of checks/numerics.mojo)."""
    return ftz(identical_mul_add(ftz(a), ftz(b), ftz(c)))


@always_inline
def pk_exp(x: Float32) -> Float32:
    return ftz(identical_exp(ftz(x)))


@always_inline
def pk_log(x: Float32) -> Float32:
    return ftz(identical_log(ftz(x)))


@always_inline
def pk_sqrt(x: Float32) -> Float32:
    return ftz(identical_sqrt(ftz(x)))


@always_inline
def pk_pow(x: Float32, p: Float32) -> Float32:
    """x ** p for x >= 0 (exp(p log x) through the seams; 0 ** p is 0 for p > 0)."""
    return ftz(identical_pow(ftz(x), ftz(p)))


@always_inline
def pk_inf() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def pk_finite(x: Float32) -> Bool:
    return (bitcast[DType.uint32](x) & UInt32(0x7F800000)) != UInt32(0x7F800000)


@always_inline
def pk_nonfinite(x: Float32) -> Bool:
    """A NaN or an infinity, by the exponent bits."""
    return (bitcast[DType.uint32](x) & UInt32(0x7F800000)) == UInt32(0x7F800000)


@always_inline
def pk_is_nan(x: Float32) -> Bool:
    """Whether x is a NaN, by its bits: a comparison could be compiled away under fast math."""
    return (bitcast[DType.uint32](x) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000)


@always_inline
def pk_abs(x: Float32) -> Float32:
    return x if x >= Float32(0) else -x


@always_inline
def pk_max(a: Float32, b: Float32) -> Float32:
    return a if a >= b else b


@always_inline
def pk_min(a: Float32, b: Float32) -> Float32:
    return a if a <= b else b


comptime PK_LN2 = Float32(0.6931471805599453)


@always_inline
def pk_log2(x: Float32) -> Float32:
    return pk_q(pk_log(x), PK_LN2)


@always_inline
def pk_ceil(x: Float32) -> Int:
    """ceil(x) for |x| < 2^31 (an exact operation: the same integer on every column)."""
    var i = Int(x)
    if Float32(i) < x:
        i += 1
    return i


@always_inline
def pk_ulp_next(t: Float32) -> Float32:
    """nextafter(t, +inf) - t, the spacing SciPy's minimum step is ten times of (float32 words)."""
    var b = bitcast[DType.uint32](t)
    var nb: UInt32
    if t > Float32(0):
        nb = b + UInt32(1)
    elif t < Float32(0):
        nb = b - UInt32(1)
    else:
        nb = UInt32(1)
    return ftz(bitcast[DType.float32](nb) - t)


@always_inline
def pk_one_minus_exp(x: Float32) -> Float32:
    """1 - exp(-x) for x >= 0 without the cancellation of the direct form near 0: below 2^-5 the four-term series
    x - x^2/2 + x^3/6 - x^4/24 (its truncation error x^5/120 is under one float32 ulp of the result there)."""
    if x < Float32(0.03125):
        var t = pk_fma(x, Float32(-1.0 / 24.0), Float32(1.0 / 6.0))
        t = pk_fma(x, t, Float32(-0.5))
        t = pk_fma(x, t, Float32(1.0))
        return pk_m(x, t)
    return pk_s(Float32(1.0), pk_exp(-x))


# ---------------------------------------------------------------- acos (Cephes acosf / asinf, float32)
@always_inline
def _pk_asin_small(x: Float32) -> Float32:
    """asin(x) for |x| <= 0.5: Cephes asinf's polynomial branch."""
    var z = pk_m(x, x)
    var p = pk_fma(Float32(4.2163199048e-2), z, Float32(2.4181311049e-2))
    p = pk_fma(p, z, Float32(4.5470025998e-2))
    p = pk_fma(p, z, Float32(7.4953002686e-2))
    p = pk_fma(p, z, Float32(1.6666752422e-1))
    return pk_fma(pk_m(x, z), p, x)


@always_inline
def pk_acos(x_in: Float32) -> Float32:
    """acos(x), x clamped to [-1, 1] (Cephes acosf's three ranges; the same words on every column)."""
    var x = pk_max(Float32(-1.0), pk_min(Float32(1.0), x_in))
    comptime PI = Float32(3.14159265358979)
    comptime PIO2 = Float32(1.5707963267948966)
    if x < Float32(-0.5):
        return pk_s(PI, pk_m(Float32(2.0), _pk_asin_small(pk_sqrt(pk_m(Float32(0.5), pk_a(Float32(1.0), x))))))
    if x > Float32(0.5):
        return pk_m(Float32(2.0), _pk_asin_small(pk_sqrt(pk_m(Float32(0.5), pk_s(Float32(1.0), x)))))
    return pk_s(PIO2, _pk_asin_small(x))


@always_inline
def pk_cos(x: Float32) -> Float32:
    return ftz(identical_cos(ftz(x)))
