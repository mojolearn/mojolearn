# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The float32 arithmetic of the nonlinear mixed-effects family (lane nlme-1).

Every product, quotient, exponential, logarithm and square root the family's
math makes goes through these helpers, so the device kernels and the host
column round each operation the same way (AGENTS.md "One body per operation";
IDENTITY_PATHS rows 9, 10, 12, 49):

  ml(a, b)   the pinned product (checks/numerics.mojo identical_mul: never fused
             into a neighbouring add), its result flushed (ftz)
  ad, sb     a + b, a - b, flushed
  dv(a, b)   identical_div (flushed operands, one correctly rounded division)
  ex, lg     identical_exp, identical_log (the portable Cephes forms)
  sq         identical_sqrt (correctly rounded)

In a fast build the same helpers compile to the plain operations (the mode
policy rows of checks/mode_policy.mojo), so nothing here branches on the mode.
Typed Mojo only; no Python, no allocation, no launch.
"""
from checks.numerics import ftz, identical_mul, identical_div, identical_exp, identical_log, identical_sqrt


@always_inline
def ml(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(a, b))


@always_inline
def ad(a: Float32, b: Float32) -> Float32:
    return ftz(a + b)


@always_inline
def sb(a: Float32, b: Float32) -> Float32:
    return ftz(a - b)


@always_inline
def dv(a: Float32, b: Float32) -> Float32:
    return identical_div(a, b)


@always_inline
def ex(x: Float32) -> Float32:
    return identical_exp(x)


@always_inline
def lg(x: Float32) -> Float32:
    return identical_log(x)


@always_inline
def sq(x: Float32) -> Float32:
    return identical_sqrt(x)


@always_inline
def sqr(a: Float32) -> Float32:
    return ml(a, a)


@always_inline
def is_finite32(x: Float32) -> Bool:
    """Neither NaN nor an infinity (x - x is 0 exactly for a finite x)."""
    return (x - x) == Float32(0.0)


@always_inline
def nan32() -> Float32:
    from std.memory import bitcast
    return bitcast[DType.float32](UInt32(0x7FC00000))


@fieldwise_init
struct CSum(ImplicitlyCopyable, Movable):
    """A compensated float32 sum (lane nlme-2): `hi` the running sum, `lo` the
    sum of every addition's exact rounding error (TwoSum, Knuth), so hi + lo
    carries the sum to about float32 precision squared."""
    var hi: Float32
    var lo: Float32


@always_inline
def two_sum_err(a: Float32, b: Float32, s: Float32) -> Float32:
    """The rounding error of s = ad(a, b): (a + b) - s exactly (TwoSum). The
    ops are the family's pinned ones, so nothing is reassociated."""
    var bb = sb(s, a)
    return ad(sb(a, sb(s, bb)), sb(b, bb))


@always_inline
def cadd(a: CSum, x: Float32) -> CSum:
    var s = ad(a.hi, x)
    return CSum(s, ad(a.lo, two_sum_err(a.hi, x, s)))
