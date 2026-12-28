# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The float32 arithmetic of the sequential-models family (lane nf-particle-hmm, 2026-12-01).

Every product, quotient, exponential, logarithm, square root and trigonometric value the family computes goes through
these helpers, so the device kernels and the host column round each operation the same way (AGENTS.md "One body per
operation"; IDENTITY_PATHS rows 9, 10, 12, 49), the same construction as nlme/arith.mojo:

  ml(a, b)     the pinned product (checks/numerics.mojo identical_mul: never fused into a neighbouring add), flushed
  ad, sb       a + b, a - b, flushed
  dv(a, b)     identical_div (one correctly rounded division)
  ex, lg, sq   identical_exp, identical_log (the portable Cephes forms), identical_sqrt
  cs, sn       identical_cos, identical_sin (the portable Cephes forms)
  at2(y, x)    atan2 in this family's own arithmetic (Cephes atanf with its two range reductions, every step a
               helper above): no portable atan exists in checks/numerics.mojo, and the bearings model needs one

THE FIXED REDUCTION ORDER (`tree_sum`, `tree_max`): a sum of n values is the pairwise tree, bottom up, in place on a
scratch row: at step s = 1, 2, 4, ... the value at i (a multiple of 2s) takes the value at i + s when it exists. It
is the order a parallel reduction uses, it is the same in a device thread, on the host and across the level
launches of seqmc/reduce.mojo (`level_body`), and it does not depend on the thread or task count.

Typed Mojo only; no Python, no allocation, no launch.
"""
from std.memory import bitcast
from checks.numerics import (
    ftz, identical_mul, identical_div, identical_exp, identical_log, identical_sqrt, identical_cos, identical_sin,
)

comptime F32P = MutPointer[Float32, MutAnyOrigin]
comptime I32P = MutPointer[Int32, MutAnyOrigin]
comptime I64P = MutPointer[Int64, MutAnyOrigin]

#: log(2 pi), pi, pi / 2, pi / 4, 2 pi as float32 words
comptime LOG_2PI: Float32 = 1.8378770664093453
comptime PI32: Float32 = 3.1415927410125732
comptime PIO2: Float32 = 1.5707963705062866
comptime PIO4: Float32 = 0.7853981852531433
comptime TWO_PI32: Float32 = 6.2831854820251465


@always_inline
def f32p(addr: Int) -> F32P:
    """A float32 pointer at a host or device address."""
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def i32p(addr: Int) -> I32P:
    return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def i64p(addr: Int) -> I64P:
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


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
def cs(x: Float32) -> Float32:
    return identical_cos(x)


@always_inline
def sn(x: Float32) -> Float32:
    return identical_sin(x)


@always_inline
def nan32() -> Float32:
    """The canonical quiet NaN word (0x7FC00000): written where a result is undefined, so no vendor's NaN payload
    reaches an output."""
    return bitcast[DType.float32](UInt32(0x7FC00000))


@always_inline
def neg_inf32() -> Float32:
    return bitcast[DType.float32](UInt32(0xFF800000))


@always_inline
def is_neg_inf(x: Float32) -> Bool:
    return bitcast[DType.uint32](x) == UInt32(0xFF800000)


@always_inline
def is_finite32(x: Float32) -> Bool:
    """Neither NaN nor an infinity (x - x is 0 exactly for a finite x)."""
    return (x - x) == Float32(0.0)


@always_inline
def mx(a: Float32, b: Float32) -> Float32:
    """The larger of a and b; on equal words (and for a NaN b) the first, a. Exact."""
    return b if b > a else a


@always_inline
def atanf_body(x_in: Float32) -> Float32:
    """atan(x): Cephes atanf (single precision), its two range reductions and its degree-4 polynomial, every
    operation a pinned helper. The reduction thresholds are tan(3 pi / 8) and tan(pi / 8)."""
    var neg = x_in < Float32(0.0)
    var x = Float32(0.0) - x_in if neg else x_in
    var y = Float32(0.0)
    if x > Float32(2.414213562373095):
        y = PIO2
        x = dv(Float32(-1.0), x)
    elif x > Float32(0.4142135623730950):
        y = PIO4
        x = dv(sb(x, Float32(1.0)), ad(x, Float32(1.0)))
    var z = ml(x, x)
    var p = sb(ml(Float32(8.05374449538e-2), z), Float32(1.38776856032e-1))
    p = ad(ml(p, z), Float32(1.99777106478e-1))
    p = sb(ml(p, z), Float32(3.33329491539e-1))
    p = ad(ml(ml(p, z), x), x)
    y = ad(y, p)
    return Float32(0.0) - y if neg else y


@always_inline
def at2(y: Float32, x: Float32) -> Float32:
    """atan2(y, x) in (-pi, pi]. x == 0: pi/2 for y > 0, -pi/2 for y < 0, 0 for y == 0 (the sign of a zero is not
    kept: the bearings model never reads it). x < 0: atan(y / x) + pi when y >= 0, - pi when y < 0."""
    if x == Float32(0.0):
        if y > Float32(0.0):
            return PIO2
        if y < Float32(0.0):
            return Float32(0.0) - PIO2
        return Float32(0.0)
    var z = atanf_body(dv(y, x))
    if x < Float32(0.0):
        if y >= Float32(0.0):
            return ad(z, PI32)
        return sb(z, PI32)
    return z


@always_inline
def wrap_angle(d_in: Float32) -> Float32:
    """An angle difference brought into (-pi, pi]: one subtraction of 2 pi when d > pi, one addition when
    d <= -pi (PINNED: the two compares are on the float32 word; d == pi stays, d == -pi becomes pi)."""
    var d = d_in
    if d > PI32:
        d = sb(d, TWO_PI32)
    elif d <= Float32(0.0) - PI32:
        d = ad(d, TWO_PI32)
    return d


@always_inline
def tree_sum(s: F32P, n: Int) -> Float32:
    """The sum of s[0 .. n) in the family's pairwise tree order (module docstring), in place: s is a scratch row
    the caller owns (it is overwritten). n == 0 is 0."""
    if n <= 0:
        return Float32(0.0)
    var step = 1
    while step < n:  # small-loop(the tree's levels, log2 n)
        var i = 0
        while i + step < n:
            s[unsafe_offset=i] = ad(s[unsafe_offset=i], s[unsafe_offset=i + step])
            i += 2 * step
        step *= 2
    return s[unsafe_offset=0]


@always_inline
def tree_max(s: F32P, n: Int) -> Float32:
    """The largest of s[0 .. n) in the same tree order as `tree_sum` (`mx`: equal words keep the left one), in
    place on a scratch row. n == 0 is -inf."""
    if n <= 0:
        return neg_inf32()
    var step = 1
    while step < n:  # small-loop(the tree's levels, log2 n)
        var i = 0
        while i + step < n:
            s[unsafe_offset=i] = mx(s[unsafe_offset=i], s[unsafe_offset=i + step])
            i += 2 * step
        step *= 2
    return s[unsafe_offset=0]


@fieldwise_init
struct CSum(ImplicitlyCopyable, Movable):
    """A compensated float32 sum: `hi` the running sum, `lo` the sum of every addition's exact rounding error
    (TwoSum), so hi + lo carries the sum to about float32 precision squared (nlme/arith.mojo's construction)."""
    var hi: Float32
    var lo: Float32


@always_inline
def cadd(a: CSum, x: Float32) -> CSum:
    var s = ad(a.hi, x)
    var bb = sb(s, a.hi)
    var err = ad(sb(a.hi, sb(s, bb)), sb(x, bb))
    return CSum(s, ad(a.lo, err))


@always_inline
def cvalue(a: CSum) -> Float32:
    return ad(a.hi, a.lo)
