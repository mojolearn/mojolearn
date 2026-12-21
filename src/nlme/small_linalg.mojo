# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Dense q x q algebra of one subject (q <= 5 random effects; lane nlme-1):
Cholesky, solves, inverse and log-determinant over a fixed 5 x 5 row-major
array, in the family's pinned float32 arithmetic and a fixed loop order, so
the device thread and the host task produce the same bits. No allocation."""
from nlme.arith import ml, ad, sb, dv, lg, sq, is_finite32
from nlme.layout import MQ
from checks.numerics import ftz
# lane w530-t6: the one substitution cell (`chol_solve`)
from cholesky.trsm_cell import trsm_step, trsm_pivot

comptime Mat5 = Array[Float32, MQ * MQ]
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
    """x with (L L') x = b. Each step and each pivot is the one substitution cell (cholesky/trsm_cell.mojo; lane
    w530-t6: was `sb(s, ml(l, y))`, a rounded product then a rounded subtraction, and an unflushed quotient: bits
    change, the same on every column). y and x are the cell's flushed outputs, so a step flushes only L's entry: two
    flushes and one fused multiply-add per step, where the old step took two flushes, a multiply and a subtraction."""
    var y = Vec8(0.0)
    for i in range(q):
        var s = ftz(b[i])
        for k in range(i):
            s = trsm_step(ftz(l[i * MQ + k]), y[k], s)
        y[i] = trsm_pivot(s, l[i * MQ + i])
    var x = Vec8(0.0)
    for ii in range(q):
        var i = q - 1 - ii
        var s = y[i]
        for k in range(i + 1, q):
            s = trsm_step(ftz(l[k * MQ + i]), x[k], s)
        x[i] = trsm_pivot(s, l[i * MQ + i])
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
    return inv^


@always_inline
def lower_inverse(l: Mat5, q: Int) -> Mat5:
    """L^-1 of a lower triangular L (forward substitution per column). Each step and each pivot is the one
    substitution cell (cholesky/trsm_cell.mojo), as `chol_solve`'s (lane w612: lane w530-t6 converted `chol_solve`
    and left this copy of the step, `sb(s, ml(l, x))` and an unflushed quotient, so the subject's L^-1 (the OFV's
    Lambda, the gradient's linv) and its solves took two arithmetics of the same substitution; bits change, the same
    on every column). inv's entries are the cell's flushed outputs, so a step flushes only L's entry."""
    var inv = mat5_zero()
    for c in range(q):
        for i in range(c, q):
            var s = Float32(1.0) if i == c else Float32(0.0)
            for k in range(c, i):
                s = trsm_step(ftz(l[i * MQ + k]), inv[k * MQ + c], s)
            inv[i * MQ + c] = trsm_pivot(s, l[i * MQ + i])
    return inv^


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


@always_inline
def lu_solve5(a: Mat5, q: Int, b: Vec8, mut x: Vec8) -> Bool:
    """x with A x = b for a general (here: symmetric indefinite) q x q A, by
    Gaussian elimination with partial pivoting (the first row of largest
    |pivot| in row order, so the order of every operation depends on the
    values alone). False when a pivot is zero or not finite: A is singular to
    float32 (lane nlme-2: the eta Hessian's rule, nlme/subject.mojo)."""
    var m = a.copy()
    var r = b
    for c in range(q):
        var piv = c
        var best = abs(m[c * MQ + c])
        for i in range(c + 1, q):
            var v = abs(m[i * MQ + c])
            if v > best:
                best = v
                piv = i
        if not (best > Float32(0.0)) or not is_finite32(best):
            return False
        if piv != c:
            for k in range(q):
                var tmp = m[c * MQ + k]
                m[c * MQ + k] = m[piv * MQ + k]
                m[piv * MQ + k] = tmp
            var tb = r[c]
            r[c] = r[piv]
            r[piv] = tb
        var d = m[c * MQ + c]
        for i in range(c + 1, q):
            var f = dv(m[i * MQ + c], d)
            for k in range(c + 1, q):
                m[i * MQ + k] = sb(m[i * MQ + k], ml(f, m[c * MQ + k]))
            m[i * MQ + c] = Float32(0.0)
            r[i] = sb(r[i], ml(f, r[c]))
    # the back substitution through U: the one substitution cell's step and pivot (cholesky/trsm_cell.mojo; lane
    # w612, as `chol_solve` and `lower_inverse`: bits change, every column together). x's entries are the cell's
    # flushed outputs; r's are flushed as the row's start (`t = ftz(b_i)`)
    for ii in range(q):
        var i = q - 1 - ii
        var s = ftz(r[i])
        for k in range(i + 1, q):
            s = trsm_step(ftz(m[i * MQ + k]), x[k], s)
        x[i] = trsm_pivot(s, m[i * MQ + i])
    for i in range(q):
        if not is_finite32(x[i]):
            return False
    return True
