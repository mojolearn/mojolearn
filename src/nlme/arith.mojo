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


@always_inline
def over32() -> Float32:
    """THE OVERFLOW WORD (lane w802): +infinity, the one value a subject's objective word, a pass's data term or
    SAEM's residual sums take when the dosing engine's queue overflowed for that subject at the parameters
    evaluated (pkpd/engine.mojo PK_ERR_QUEUE: an infusion's modelled duration or rate made more infusions overlap
    than the queue holds), where every other undefined evaluation is NaN. Nothing else writes +infinity there (a
    non-finite value of any other origin is made NaN where it is detected), so the cause survives the sum over
    subjects: +infinity plus finite words is +infinity on every column, and +infinity plus a NaN is the NaN of the
    other cause. The evaluation's caller reads it in the sum it already reads (nlme/host_backend.mojo,
    nlme/device_backend.mojo `evaluate`; nlme/saem_driver.mojo `_check_stats`): no word, column or wait is added."""
    from std.memory import bitcast
    return bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def is_over32(x: Float32) -> Bool:
    """x is the overflow word (`over32`)."""
    return x == over32()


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
