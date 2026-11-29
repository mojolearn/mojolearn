# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Dense q x q algebra of one subject (q <= 5 random effects; lane nlme-1):
Cholesky, solves, inverse and log-determinant over a fixed 5 x 5 row-major
array, in the family's pinned float32 arithmetic and a fixed loop order, so
the device thread and the host task produce the same bits. No allocation."""
from nlme.arith import ml, ad, sb, dv, lg, sq, is_finite32
from nlme.layout import MQ

comptime Mat5 = InlineArray[Float32, MQ * MQ]
comptime Vec8 = SIMD[DType.float32, 8]


@always_inline
def mat5_zero() -> Mat5:
    return Mat5(fill=Float32(0.0))


@always_inline
def chol5(mut a: Mat5, q: Int) -> Bool:
    """In place: the lower Cholesky factor of the symmetric `a` (its lower
    triangle is read). False when a pivot is not positive and finite."""
    for j in range(q):
        var d = a[j * MQ + j]
        for k in range(j):
            d = sb(d, ml(a[j * MQ + k], a[j * MQ + k]))
        if not (d > Float32(0.0)) or not is_finite32(d):
            return False
        var ljj = sq(d)
        a[j * MQ + j] = ljj
        for i in range(j + 1, q):
            var s = a[i * MQ + j]
            for k in range(j):
                s = sb(s, ml(a[i * MQ + k], a[j * MQ + k]))
            a[i * MQ + j] = dv(s, ljj)
        for i in range(j):
            a[i * MQ + j] = Float32(0.0)
    return True


@always_inline
def chol_logdet(l: Mat5, q: Int) -> Float32:
    var s = Float32(0.0)
    for i in range(q):
        s = ad(s, lg(l[i * MQ + i]))
    return ad(s, s)


@always_inline
def chol_solve(l: Mat5, q: Int, b: Vec8) -> Vec8:
    """x with (L L') x = b."""
    var y = Vec8(0.0)
    for i in range(q):
        var s = b[i]
        for k in range(i):
            s = sb(s, ml(l[i * MQ + k], y[k]))
        y[i] = dv(s, l[i * MQ + i])
    var x = Vec8(0.0)
    for ii in range(q):
        var i = q - 1 - ii
        var s = y[i]
        for k in range(i + 1, q):
            s = sb(s, ml(l[k * MQ + i], x[k]))
        x[i] = dv(s, l[i * MQ + i])
    return x


@always_inline
def chol_inverse(l: Mat5, q: Int) -> Mat5:
    """(L L')^-1, column by column."""
    var inv = mat5_zero()
    for c in range(q):
        var e = Vec8(0.0)
        e[c] = Float32(1.0)
        var x = chol_solve(l, q, e)
        for r in range(q):
            inv[r * MQ + c] = x[r]
    return inv


@always_inline
def lower_inverse(l: Mat5, q: Int) -> Mat5:
    """L^-1 of a lower triangular L (forward substitution per column)."""
    var inv = mat5_zero()
    for c in range(q):
        for i in range(c, q):
            var s = Float32(1.0) if i == c else Float32(0.0)
            for k in range(c, i):
                s = sb(s, ml(l[i * MQ + k], inv[k * MQ + c]))
            inv[i * MQ + c] = dv(s, l[i * MQ + i])
    return inv


@always_inline
def matvec5(a: Mat5, q: Int, x: Vec8) -> Vec8:
    var y = Vec8(0.0)
    for i in range(q):
        var s = Float32(0.0)
        for k in range(q):
            s = ad(s, ml(a[i * MQ + k], x[k]))
        y[i] = s
    return y


@always_inline
def dot5(a: Vec8, b: Vec8, q: Int) -> Float32:
    var s = Float32(0.0)
    for i in range(q):
        s = ad(s, ml(a[i], b[i]))
    return s


@always_inline
def quad5(a: Mat5, q: Int, x: Vec8) -> Float32:
    """x' A x."""
    return dot5(x, matvec5(a, q, x), q)
