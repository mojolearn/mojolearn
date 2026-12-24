# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""COMPLEX ARITHMETIC over binary64 words (lane w766a, 2026-12-23): a number is its (real, imaginary) words. One body for the
special functions of core that take, answer or pass through complex numbers, on the host and in every kernel; each operation
is a fixed order of core/d64_words.mojo's. No state, no allocation, no launch."""
from core.atan_d64 import datan2_words
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dge, dlog, dlt, dmax, dmin, dmul, dneg, dsqrt, dsub,
)
from core.special_elem_d64 import sx_sincos

#: a complex number: (real, imaginary)
comptime Z64 = SIMD[DType.uint64, 2]


@always_inline
def z_of(x: D64) -> Z64:
    return Z64(x, D64_ZERO)


@always_inline
def z_add(a: Z64, b: Z64) -> Z64:
    return Z64(dadd(a[0], b[0]), dadd(a[1], b[1]))


@always_inline
def z_sub(a: Z64, b: Z64) -> Z64:
    return Z64(dsub(a[0], b[0]), dsub(a[1], b[1]))


@always_inline
def z_neg(a: Z64) -> Z64:
    return Z64(dneg(a[0]), dneg(a[1]))


@always_inline
def z_times(a: Z64, x: D64) -> Z64:
    """a times a real number."""
    return Z64(dmul(a[0], x), dmul(a[1], x))


@always_inline
def z_mul(a: Z64, b: Z64) -> Z64:
    return Z64(dsub(dmul(a[0], b[0]), dmul(a[1], b[1])), dadd(dmul(a[0], b[1]), dmul(a[1], b[0])))


@always_inline
def z_div(a: Z64, b: Z64) -> Z64:
    """a / b by Smith's scaling, so that no square leaves the range."""
    if dge(dabs(b[0]), dabs(b[1])):
        var r = ddiv(b[1], b[0])
        var d = dadd(b[0], dmul(b[1], r))
        return Z64(ddiv(dadd(a[0], dmul(a[1], r)), d), ddiv(dsub(a[1], dmul(a[0], r)), d))
    var r = ddiv(b[0], b[1])
    var d = dadd(dmul(b[0], r), b[1])
    return Z64(ddiv(dadd(dmul(a[0], r), a[1]), d), ddiv(dsub(dmul(a[1], r), a[0]), d))


@always_inline
def z_size(z: Z64) -> D64:
    """|z|, no square of it leaving the range."""
    var a = dmax(dabs(z[0]), dabs(z[1]))
    var b = dmin(dabs(z[0]), dabs(z[1]))
    if deq(a, D64_ZERO):
        return a
    var r = ddiv(b, a)
    return dmul(a, dsqrt(dadd(D64_ONE, dmul(r, r))))


@always_inline
def z_spread(z: Z64) -> D64:
    """|real| + |imaginary|: between |z| and sqrt(2) |z|, for a test of size."""
    return dadd(dabs(z[0]), dabs(z[1]))


@always_inline
def z_log(z: Z64) -> Z64:
    return Z64(dlog(z_size(z)), datan2_words(z[1], z[0]))


@always_inline
def z_exp(z: Z64) -> Z64:
    var e = dexp(z[0])
    var wave = sx_sincos(z[1])
    return Z64(dmul(e, wave[1]), dmul(e, wave[0]))


@always_inline
def z_is_below(z: Z64) -> Bool:
    """z is below the real axis, or on its lower side: the sign of the imaginary part, -0 below, as C's functions of a complex
    number read it on a branch cut."""
    return (z[1] >> UInt64(63)) != UInt64(0)


@always_inline
def z_sqrt(z: Z64) -> Z64:
    """The root of real part >= 0, its imaginary part of z's sign (that of a zero too: the cut's two sides); neither part
    cancels."""
    var size = z_size(z)
    if deq(size, D64_ZERO):
        return Z64(D64_ZERO, z[1])
    var great = dsqrt(dmul(D64_HALF, dadd(size, dabs(z[0]))))
    var small = ddiv(dmul(D64_HALF, dabs(z[1])), great)
    var re = small if dlt(z[0], D64_ZERO) else great
    var im = great if dlt(z[0], D64_ZERO) else small
    return Z64(re, dneg(im) if z_is_below(z) else im)
