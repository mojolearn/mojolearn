# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The pinned float32 scalar operations: one spelling of each product, quotient, sum, fused multiply-add, root,
exponential, logarithm, power and `cos` through the IDENTICAL seams of checks/numerics.mojo, every word through `ftz`.
Elementary operations only (every kernel library compiles this file; a family's step is its own: pkpd/scalar_steps.mojo).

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


@always_inline
def pk_cos(x: Float32) -> Float32:
    return ftz(identical_cos(ftz(x)))
