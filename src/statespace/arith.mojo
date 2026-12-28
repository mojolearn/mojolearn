# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The state-space family's one arithmetic (lane nf-kalman, 2026-12-01): float32 words, every operation pinned.

Every body of the family (statespace/kalman.mojo, statespace/nonlinear.mojo, statespace/structural.mojo) is written
ONCE over these operations and called by the device kernels (statespace/device.mojo) and by the host column
(statespace/host.mojo), so the two write the same words (AGENTS.md "One body per operation"). No GPU import: the
host binding compiles this file unchanged. No module state.

THE PINS (each a row of the family's hazards table, docs/families/statespace.md):
  * products: `identical_mul` (the pinned product, never fused into a neighbouring add on any vendor);
  * sums and differences: one IEEE add, then the flush;
  * every operand and every result flushed (`ftz`: a subnormal becomes its signed zero, Apple's behaviour, which the
    other columns copy), so an input subnormal never reaches a unit that would keep it on one column only;
  * divide, square root, log, exp, sin, cos: the tree's portable functions (`identical_div`, `identical_sqrt`,
    `identical_log`, `identical_exp`, `identical_sin`, `identical_cos`), one arithmetic on every column;
  * arctangent: `s_atan` / `s_atan2` below, Cephes `atanf` written over the pinned operations (the tree has no
    portable arctangent; this one is used by the bearing observation model only);
  * REDUCTIONS: `tdot[W]` sums its products as a fixed binary tree of width W (the call's dimension bucket, zero
    padded); `tree_sum` sums a vector by stride doubling. Neither depends on the thread or task that runs it.
"""
from std.memory import bitcast
from checks.numerics import (
    ftz, identical_mul, identical_div, identical_sqrt, identical_log, identical_exp, identical_sin, identical_cos,
)

#: One float32 word of an input, an output or a workspace, on the device kernels and the host tasks alike.
comptime SP = MutPointer[Float32, MutAnyOrigin]
#: One int32 word (the per-filter status).
comptime IP = MutPointer[Int32, MutAnyOrigin]


@always_inline
def ss_ptr(addr: Int) -> SP:
    """The float32 words at a host address (0 for an unused slot: never read)."""
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def ss_iptr(addr: Int) -> IP:
    return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


#: log(2 pi) rounded once to float32 at compile time (no transcendental is evaluated for it).
comptime SS_LOG_2PI = Float32(1.8378770664093454835606594728112)
comptime SS_PI = Float32(3.14159265358979323846264338327950)
comptime SS_HALF_PI = Float32(1.57079632679489661923132169163975)
comptime SS_QUARTER_PI = Float32(0.78539816339744830961566084581988)
comptime SS_TWO_PI = Float32(6.28318530717958647692528676655901)


@always_inline
def sadd(a: Float32, b: Float32) -> Float32:
    """a + b, operands and result flushed."""
    return ftz(ftz(a) + ftz(b))


@always_inline
def ssub(a: Float32, b: Float32) -> Float32:
    """a - b, operands and result flushed."""
    return ftz(ftz(a) - ftz(b))


@always_inline
def smul(a: Float32, b: Float32) -> Float32:
    """a * b through the pinned product, operands and result flushed."""
    return ftz(identical_mul(ftz(a), ftz(b)))


@always_inline
def sdiv(a: Float32, b: Float32) -> Float32:
    """a / b: one correctly rounded division under the flush model."""
    return identical_div(a, b)


@always_inline
def ssqrt(a: Float32) -> Float32:
    return ftz(identical_sqrt(ftz(a)))


@always_inline
def slog(a: Float32) -> Float32:
    return ftz(identical_log(ftz(a)))


@always_inline
def sexp(a: Float32) -> Float32:
    return ftz(identical_exp(ftz(a)))


@always_inline
def ssin(a: Float32) -> Float32:
    return ftz(identical_sin(ftz(a)))


@always_inline
def scos(a: Float32) -> Float32:
    return ftz(identical_cos(ftz(a)))


@always_inline
def sneg(a: Float32) -> Float32:
    return ftz(-a)


@always_inline
def sload(p: SP, at: Int) -> Float32:
    """An input word, flushed."""
    return ftz(p[unsafe_offset=at])


@always_inline
def is_missing(x: Float32) -> Bool:
    """PINNED DECISION (missing observation): the word is a NaN (`x != x` on the stored word, the same test on every
    column; no other value is treated as missing)."""
    return x != x


@always_inline
def s_atan(x_in: Float32) -> Float32:
    """atan(x): Cephes `atanf` (cephes/single/atanf.c) over the pinned operations. PINNED DECISIONS (range
    reduction): |x| > tan(3 pi / 8) takes pi/2 - atan(1/|x|), |x| > tan(pi / 8) takes pi/4 + atan((|x|-1)/(|x|+1)),
    both tested with strict > on the flushed word; the sign is the sign bit of the input."""
    var x = ftz(x_in)
    var negative = (bitcast[DType.uint32](x) & UInt32(0x80000000)) != UInt32(0)
    var ax = abs(x)
    var y = Float32(0.0)
    var t = ax
    if ax > Float32(2.414213562373095):
        y = SS_HALF_PI
        t = sneg(sdiv(Float32(1.0), ax))
    elif ax > Float32(0.4142135623730950):
        y = SS_QUARTER_PI
        t = sdiv(ssub(ax, Float32(1.0)), sadd(ax, Float32(1.0)))
    var z = smul(t, t)
    var poly = ssub(smul(Float32(8.05374449538e-2), z), Float32(1.38776856032e-1))
    poly = sadd(smul(poly, z), Float32(1.99777106478e-1))
    poly = ssub(smul(poly, z), Float32(3.33329491539e-1))
    poly = smul(smul(poly, z), t)
    var r = sadd(y, sadd(poly, t))
    return sneg(r) if negative else r


@always_inline
def s_atan2(yv: Float32, xv: Float32) -> Float32:
    """atan2(y, x) in [-pi, pi]. PINNED DECISIONS: x > 0 is atan(y/x); x < 0 adds pi when y >= 0 (+0 included) and
    subtracts pi when y < 0; x == 0 (either sign) is +pi/2 for y > 0, -pi/2 for y < 0 and 0 for y == 0. Every test is
    on the flushed word."""
    var y = ftz(yv)
    var x = ftz(xv)
    if x > Float32(0.0):
        return s_atan(sdiv(y, x))
    if x < Float32(0.0):
        var a = s_atan(sdiv(y, x))
        if y >= Float32(0.0):
            return sadd(a, SS_PI)
        return ssub(a, SS_PI)
    if y > Float32(0.0):
        return SS_HALF_PI
    if y < Float32(0.0):
        return sneg(SS_HALF_PI)
    return Float32(0.0)


@always_inline
def wrap_angle(a_in: Float32) -> Float32:
    """An angle difference wrapped into [-pi, pi). PINNED DECISION: while a >= pi subtract 2 pi, while a < -pi add
    2 pi (each test on the flushed word, at most four turns: a bearing difference is within (-2 pi, 2 pi))."""
    var a = ftz(a_in)
    for _ in range(4):  # at most four turns
        if a >= SS_PI:
            a = ssub(a, SS_TWO_PI)
        elif a < sneg(SS_PI):
            a = sadd(a, SS_TWO_PI)
    return a


@always_inline
def _levels[W: Int]() -> Int:
    comptime if W == 2:
        return 1
    elif W == 4:
        return 2
    elif W == 8:
        return 3
    elif W == 16:
        return 4
    elif W == 32:
        return 5
    else:
        return 6


@always_inline
def tdot[W: Int](a: SP, sa: Int, b: SP, sb: Int, k: Int) -> Float32:
    """sum_{i < k} a[i sa] * b[i sb] (k <= W, W a power of two up to 64). PINNED ORDER: the k products (pinned) fill
    lanes 0 .. k - 1 of a W-lane vector, the rest are +0; the vector is folded as a binary tree, lane i + W/2^(l+1)
    added into lane i at level l. The same tree on every column, whatever runs it."""
    comptime assert W == 2 or W == 4 or W == 8 or W == 16 or W == 32 or W == 64, (
        "tdot: the width is a power of two, 2 .. 64"
    )
    var v = Array[Float32, W](fill=Float32(0.0))
    comptime for i in range(W):
        if i < k:
            v[i] = smul(a[unsafe_offset=i * sa], b[unsafe_offset=i * sb])
    comptime LV = _levels[W]()
    comptime for lv in range(LV):
        comptime half = W >> (lv + 1)
        comptime for i in range(half):
            v[i] = sadd(v[i], v[i + half])
    return v[0]


@always_inline
def tree_sum(p: SP, count: Int) -> Float32:
    """sum of p[0 .. count - 1] IN PLACE (the words are overwritten). PINNED ORDER: stride doubling, p[i] += p[i + s]
    for i a multiple of 2 s, s = 1, 2, 4, ...; the result is p[0] (0 for count 0)."""
    if count <= 0:
        return Float32(0.0)
    var s = 1
    while s < count:
        var i = 0
        while i + s < count:
            p[unsafe_offset=i] = sadd(p[unsafe_offset=i], p[unsafe_offset=i + s])
            i += 2 * s
        s *= 2
    return p[unsafe_offset=0]
