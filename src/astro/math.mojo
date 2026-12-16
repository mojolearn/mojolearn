# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The astro family's arithmetic (lane nf-orbit, 2026-12-01): every body of astro/ calls these and nothing else for
a product, quotient, square root or transcendental, so the device kernels (astro/device.mojo) and the host column
(astro/host/host.mojo) compute the same words.

REUSE. The pinned products, quotients, sums, the fused multiply-add, `exp`, `pow`, `sqrt` and `acos` are the
pharmacometrics family's (pkpd/bodies.mojo `pk_*`, the same seams of checks/numerics.mojo with every word through
`ftz`); `sin` and `cos` are checks/numerics.mojo's `identical_sin` / `identical_cos` (Cephes over |x| < 8192; every
angle here is reduced first).

WRITTEN ONCE HERE, because the tree has no portable `atan`, `atan2` or `asin` (checked 2026-12-01: only
`pk_acos`, `x_neighbors/spatial_ripley.mojo` `_asin01` / `_acos01` on [0, 1], `pmx_asin_small`): Cephes
single-precision `atanf` and `asinf` and the Cephes `atan2f` quadrant rule, in the pinned operations above. If another
family needs them, the integrator moves this block to checks/numerics.mojo; it has no state.

Every fold is written out in a fixed order; nothing here reads the target.
"""
from std.memory import bitcast
from checks.numerics import ftz, identical_sin, identical_cos
from pkpd.bodies import (
    pk_m,
    pk_q,
    pk_a,
    pk_s,
    pk_fma,
    pk_sqrt,
    pk_exp,
    pk_pow,
    pk_abs,
    pk_max,
    pk_min,
    pk_finite,
    pk_acos,
)

# The pointer types every astro body takes (pkpd/bodies.mojo's spelling): a buffer is (pointer, base offset).
comptime FPtr = MutPointer[Float32, MutAnyOrigin]
comptime IPtr = MutPointer[Int32, MutAnyOrigin]

comptime AS_PI = Float32(3.14159265358979323846)
comptime AS_TWO_PI = Float32(6.28318530717958647692)
comptime AS_PIO2 = Float32(1.57079632679489661923)
comptime AS_PIO4 = Float32(0.78539816339744830962)
comptime AS_INV_TWO_PI = Float32(0.15915494309189533577)
# 2 pi in two words (Cody-Waite): HI = 201 / 32 has 8 significant bits, so k * HI is exact for |k| < 2^16 (an angle
# within 4e5 rad); LO = 2 pi - HI. Beyond that the reduction is still the same words everywhere, only less exact.
comptime AS_TWO_PI_HI = Float32(6.28125)
comptime AS_TWO_PI_LO = Float32(1.9353071795864769e-03)
comptime AS_DEG = Float32(0.01745329251994329577)  # pi / 180
comptime AS_RAD = Float32(57.2957795130823208768)  # 180 / pi


@always_inline
def as_m(a: Float32, b: Float32) -> Float32:
    return pk_m(a, b)


@always_inline
def as_q(a: Float32, b: Float32) -> Float32:
    return pk_q(a, b)


@always_inline
def as_a(a: Float32, b: Float32) -> Float32:
    return pk_a(a, b)


@always_inline
def as_s(a: Float32, b: Float32) -> Float32:
    return pk_s(a, b)


@always_inline
def as_fma(a: Float32, b: Float32, c: Float32) -> Float32:
    """a * b + c with one rounding."""
    return pk_fma(a, b, c)


@always_inline
def as_sqrt(x: Float32) -> Float32:
    return pk_sqrt(x)


@always_inline
def as_exp(x: Float32) -> Float32:
    return pk_exp(x)


@always_inline
def as_pow(x: Float32, p: Float32) -> Float32:
    return pk_pow(x, p)


@always_inline
def as_abs(x: Float32) -> Float32:
    return pk_abs(x)


@always_inline
def as_max(a: Float32, b: Float32) -> Float32:
    return pk_max(a, b)


@always_inline
def as_min(a: Float32, b: Float32) -> Float32:
    return pk_min(a, b)


@always_inline
def as_finite(x: Float32) -> Bool:
    return pk_finite(x)


@always_inline
def as_nan() -> Float32:
    return bitcast[DType.float32](UInt32(0x7FC00000))


@always_inline
def as_floor(x: Float32) -> Float32:
    """floor(x) for |x| < 2^31 (truncation, then one step down for a negative fraction: exact)."""
    var i = Int(x)
    if Float32(i) > x:
        i -= 1
    return Float32(i)


@always_inline
def as_ceil_int(x: Float32) -> Int:
    """ceil(x) as an integer, |x| < 2^31: exact."""
    var i = Int(x)
    if Float32(i) < x:
        i += 1
    return i


@always_inline
def as_wrap_2pi(x: Float32) -> Float32:
    """x reduced to [0, 2 pi): x - 2 pi floor(x / 2 pi), the multiple removed in two words. A result that rounds
    up to 2 pi is returned as 0 (RULE: the half-open interval, tie to 0)."""
    var k = as_floor(as_m(x, AS_INV_TWO_PI))
    var r = as_fma(-k, AS_TWO_PI_HI, x)
    r = as_fma(-k, AS_TWO_PI_LO, r)
    if r < Float32(0):
        r = as_a(r, AS_TWO_PI)
    if r >= AS_TWO_PI:
        r = Float32(0)
    return r


@always_inline
def as_wrap_pi(x: Float32) -> Float32:
    """x reduced to [-pi, pi) (`as_wrap_2pi(x + pi) - pi`); an x already inside is returned as it is. Lane oracle-3
    (2026-12-05): the sum x + pi rounded every small x to the spacing of pi (2.4e-7 rad), so a short Vincenty line's
    longitude difference of 5e-4 rad carried 2e-4 relative error (1.1 m in 5.6 km)."""
    if x >= -AS_PI and x < AS_PI:
        return x
    return as_s(as_wrap_2pi(as_a(x, AS_PI)), AS_PI)


@always_inline
def as_sin(x: Float32) -> Float32:
    """sin(x); callers pass |x| < 8192 (Cephes' reduction domain): every angle here is a reduced one."""
    return ftz(identical_sin(ftz(x)))


@always_inline
def as_cos(x: Float32) -> Float32:
    return ftz(identical_cos(ftz(x)))


@always_inline
def as_hypot2(a: Float32, b: Float32) -> Float32:
    """sqrt(a^2 + b^2), the fold b*b first, then a*a fused onto it."""
    return as_sqrt(as_fma(a, a, as_m(b, b)))


@always_inline
def as_norm3(x: Float32, y: Float32, z: Float32) -> Float32:
    """sqrt(x^2 + y^2 + z^2), folded x, y, z: fma(z, z, fma(y, y, x * x))."""
    return as_sqrt(as_fma(z, z, as_fma(y, y, as_m(x, x))))


@always_inline
def as_dot3(ax: Float32, ay: Float32, az: Float32, bx: Float32, by: Float32, bz: Float32) -> Float32:
    """a . b, folded x, y, z: fma(az, bz, fma(ay, by, ax * bx))."""
    return as_fma(az, bz, as_fma(ay, by, as_m(ax, bx)))


@always_inline
def as_diff2(a: Float32, b: Float32, c: Float32, d: Float32) -> Float32:
    """a * b - c * d: c * d rounded first, then a * b fused onto its negation (one fixed spelling for every cross
    product term)."""
    return as_fma(a, b, -as_m(c, d))


# ---------------------------------------------------------------------------------------------------- atan, atan2


@always_inline
def as_atan(x_in: Float32) -> Float32:
    """atan(x): Cephes `atanf` (single/atanf.c): the three ranges split at tan(3 pi / 8) and tan(pi / 8), then the
    degree-4 polynomial in x^2. RULE: the range tests are strict `>` on the absolute value, as Cephes."""
    if x_in != x_in:
        return x_in
    var x = as_abs(x_in)
    var y = Float32(0)
    if x > Float32(2.414213562373095):
        y = AS_PIO2
        x = -as_q(Float32(1.0), x)
    elif x > Float32(0.4142135623730950):
        y = AS_PIO4
        x = as_q(as_s(x, Float32(1.0)), as_a(x, Float32(1.0)))
    var z = as_m(x, x)
    var p = as_fma(Float32(8.05374449538e-2), z, Float32(-1.38776856032e-1))
    p = as_fma(p, z, Float32(1.99777106478e-1))
    p = as_fma(p, z, Float32(-3.33329491539e-1))
    y = as_a(y, as_fma(as_m(p, z), x, x))
    return -y if x_in < Float32(0) else y


@always_inline
def as_atan2(y: Float32, x: Float32) -> Float32:
    """atan2(y, x): Cephes `atan2f`'s quadrant rule over `as_atan(y / x)`. RULES: x == 0 gives +-pi/2 by the sign
    of y (0 when y == 0); y == 0 gives pi when x < 0 and 0 otherwise; x < 0 adds pi (y >= 0) or -pi (y < 0).
    A signed zero counts as zero (the sign bit of a zero is never read)."""
    if x != x or y != y:
        return as_nan()
    if x == Float32(0):
        if y < Float32(0):
            return -AS_PIO2
        if y == Float32(0):
            return Float32(0)
        return AS_PIO2
    if y == Float32(0):
        return AS_PI if x < Float32(0) else Float32(0)
    var w = Float32(0)
    if x < Float32(0):
        w = AS_PI if y >= Float32(0) else -AS_PI
    return as_a(w, as_atan(as_q(y, x)))


# ---------------------------------------------------------------------------------------------------- asin, acos


@always_inline
def as_asin(x_in: Float32) -> Float32:
    """asin(x), x clamped to [-1, 1]: Cephes `asinf` (above 0.5 through asin(sqrt((1 - |x|) / 2))). RULE: the split
    is `|x| > 0.5`, strict, as Cephes."""
    var x = as_max(Float32(-1.0), as_min(Float32(1.0), x_in))
    var a = as_abs(x)
    var big = a > Float32(0.5)
    var t = a
    var z = as_m(a, a)
    if big:
        z = as_m(Float32(0.5), as_s(Float32(1.0), a))
        t = as_sqrt(z)
    var p = as_fma(Float32(4.2163199048e-2), z, Float32(2.4181311049e-2))
    p = as_fma(p, z, Float32(4.5470025998e-2))
    p = as_fma(p, z, Float32(7.4953002686e-2))
    p = as_fma(p, z, Float32(1.6666752422e-1))
    var r = as_fma(as_m(t, z), p, t)
    if big:
        r = as_s(AS_PIO2, as_a(r, r))
    return -r if x < Float32(0) else r


@always_inline
def as_acos(x: Float32) -> Float32:
    """acos(x), x clamped to [-1, 1] (pkpd/bodies.mojo `pk_acos`, Cephes)."""
    return pk_acos(x)
