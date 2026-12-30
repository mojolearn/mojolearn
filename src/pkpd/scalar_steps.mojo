# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The scalar steps of the matrix exponentials, the integrators and the compartment models: the base-2 logarithm, the
ceiling, the spacing above a word, 1 - exp(-x) and `acos`, each written over the pinned operations of
core/pinned_scalar.mojo. Pure `@always_inline` functions of values: no state, no pointer, no loop over data.

They stand here and not beside the pinned operations because this family (pkpd, nlme, pharmadev, astro) and the matrix
exponential alone read them, while every kernel library compiles that file. pkpd/bodies.mojo imports them back.
"""
from std.memory import bitcast
from checks.numerics import ftz
from core.pinned_scalar import pk_a, pk_exp, pk_fma, pk_log, pk_m, pk_max, pk_min, pk_q, pk_s, pk_sqrt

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
