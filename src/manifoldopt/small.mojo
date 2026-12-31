# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SMALL DENSE FACTORIZATIONS OF ONE THREAD, in 64-bit words (core/d64_words.mojo): what a manifold's tape takes of a matrix of a few rows.
The library's `linalg` factorizations are launches over one large float32 matrix; here a batch of problems runs a thread a problem, and a
retraction inside a line search is a few hundred operations of that thread. The Cholesky factor is the library's own (cholesky/chol_cell.mojo).

  sm_eigen    a symmetric matrix, cyclic Jacobi, a pair at a time in the order (0, 1), (0, 2), ..: A <- J' A J, V <- V J. A pair whose
              element is within 2^-54 of the largest is left alone; a sweep that turns none is the last
  sm_columns  one-sided Jacobi (Hestenes): the columns of W made orthogonal, V the rotations: W = A V
  sm_qr       modified Gram-Schmidt, twice: Q orthonormal to rounding, R's diagonal positive, which makes both unique
  sm_function, sm_slope   the functions of a number and their derivatives (manifoldopt/words.mojo MF_*)

One thread; the caller's words only; no allocation, no state."""
from core.atan_d64 import datan_pos
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dexp, dfrom_int, dgt, dle, dlog, dlt, dmax, dmul, dneg, dsqrt, dsub,
)
from manifoldopt.words import (
    MF_ABS, MF_ATANC_ROOT, MF_COS_ROOT, MF_EXP, MF_LOG, MF_RECIP, MF_ROOT_BELOW, MF_SINC_ROOT, MF_SQRT, PW,
)
from usermodel.arith import ucos, usin

comptime SM_SWEEPS = 40
comptime _TINY = D64(0x3C90000000000000)   # 2^-54
comptime _NEAR = D64(0x3F50624DD2F1A9FC)   # 0.001: under it the series of the root functions
comptime _BESIDE = D64(0x3EE0000000000000)  # 2^-17: two eigenvalues this close take the derivative between them


@always_inline
def _rotation(own_p: D64, own_q: D64, off: D64, mut c: D64, mut s: D64):
    """The rotation that makes the element `off` of a symmetric pair 0 (the smaller of the two angles)."""
    var theta = ddiv(dsub(own_q, own_p), dmul(D64_TWO, off))
    var t = ddiv(D64_ONE, dadd(dabs(theta), dsqrt(dadd(dmul(theta, theta), D64_ONE))))
    if dlt(theta, D64_ZERO):
        t = dneg(t)
    c = ddiv(D64_ONE, dsqrt(dadd(dmul(t, t), D64_ONE)))
    s = dmul(t, c)


@always_inline
def _turn(w: PW, x: Int, y: Int, step: Int, count: Int, c: D64, s: D64):
    """(x, y) <- (c x - s y, s x + c y) over `count` numbers of each, `step` apart."""
    for i in range(count):  # small-loop(a row or a column of one small matrix)
        var a = w[unsafe_offset=x + i * step]
        var b = w[unsafe_offset=y + i * step]
        w[unsafe_offset=x + i * step] = dsub(dmul(c, a), dmul(s, b))
        w[unsafe_offset=y + i * step] = dadd(dmul(s, a), dmul(c, b))


@always_inline
def sm_eigen(w: PW, a: Int, v: Int, n: Int):
    """The eigenvalues of the symmetric n x n matrix at w[a] on its diagonal, its eigenvectors the columns of w[v]."""
    var largest = D64_ZERO
    for i in range(n * n):  # small-loop(one small matrix)
        largest = dmax(largest, dabs(w[unsafe_offset=a + i]))
        w[unsafe_offset=v + i] = D64_ZERO
    for i in range(n):  # small-loop(the diagonal)
        w[unsafe_offset=v + i * n + i] = D64_ONE
    var least = dmul(largest, _TINY)
    for _ in range(SM_SWEEPS):  # small-loop(the sweeps: a handful)
        var moved = False
        for p in range(n - 1):  # small-loop(the pairs)
            for q in range(p + 1, n):
                var off = w[unsafe_offset=a + p * n + q]
                if not dgt(dabs(off), least):
                    continue
                moved = True
                var c = D64_ONE
                var s = D64_ZERO
                _rotation(w[unsafe_offset=a + p * n + p], w[unsafe_offset=a + q * n + q], off, c, s)
                _turn(w, a + p, a + q, n, n, c, s)
                _turn(w, a + p * n, a + q * n, 1, n, c, s)
                _turn(w, v + p, v + q, n, n, c, s)
        if not moved:
            break


@always_inline
def sm_columns(w: PW, a: Int, v: Int, r: Int, n: Int):
    """The columns of the r x n matrix at w[a] made orthogonal by rotations gathered in the n x n matrix w[v]."""
    for i in range(n * n):  # small-loop(one small matrix)
        w[unsafe_offset=v + i] = D64_ZERO
    for i in range(n):  # small-loop(the diagonal)
        w[unsafe_offset=v + i * n + i] = D64_ONE
    for _ in range(SM_SWEEPS):  # small-loop(the sweeps: a handful)
        var moved = False
        for p in range(n - 1):  # small-loop(the pairs)
            for q in range(p + 1, n):
                var pp = D64_ZERO
                var qq = D64_ZERO
                var pq = D64_ZERO
                for i in range(r):  # small-loop(the rows)
                    var x = w[unsafe_offset=a + i * n + p]
                    var y = w[unsafe_offset=a + i * n + q]
                    pp = dadd(pp, dmul(x, x))
                    qq = dadd(qq, dmul(y, y))
                    pq = dadd(pq, dmul(x, y))
                if not dgt(dabs(pq), dmul(_TINY, dsqrt(dmul(pp, qq)))) or not dgt(dabs(pq), D64_ZERO):
                    continue
                moved = True
                var c = D64_ONE
                var s = D64_ZERO
                _rotation(pp, qq, pq, c, s)
                _turn(w, a + p, a + q, n, r, c, s)
                _turn(w, v + p, v + q, n, n, c, s)
        if not moved:
            break


@always_inline
def sm_qr(w: PW, a: Int, q: Int, up: Int, r: Int, n: Int):
    """The r x n matrix at w[a] = Q R: Q at w[q], R (n x n, its diagonal positive) at w[up]. a may be q."""
    for i in range(r * n):  # small-loop(one small matrix)
        w[unsafe_offset=q + i] = w[unsafe_offset=a + i]
    for i in range(n * n):  # small-loop(one small matrix)
        w[unsafe_offset=up + i] = D64_ZERO
    for j in range(n):  # small-loop(the columns)
        for _ in range(2):  # small-loop(twice: Giraud and Langou's "twice is enough")
            for k in range(j):  # small-loop(the columns before)
                var along = D64_ZERO
                for i in range(r):  # small-loop(the rows)
                    along = dadd(along, dmul(w[unsafe_offset=q + i * n + k], w[unsafe_offset=q + i * n + j]))
                for i in range(r):  # small-loop(the rows)
                    var at = q + i * n + j
                    w[unsafe_offset=at] = dsub(w[unsafe_offset=at], dmul(along, w[unsafe_offset=q + i * n + k]))
                w[unsafe_offset=up + k * n + j] = dadd(w[unsafe_offset=up + k * n + j], along)
        var square = D64_ZERO
        for i in range(r):  # small-loop(the rows)
            square = dadd(square, dmul(w[unsafe_offset=q + i * n + j], w[unsafe_offset=q + i * n + j]))
        var norm = dsqrt(square)
        w[unsafe_offset=up + j * n + j] = norm
        if not dgt(norm, D64_ZERO):
            continue  # (a column of zeros: Q's stays 0, and so does its product with R)
        for i in range(r):  # small-loop(the rows)
            w[unsafe_offset=q + i * n + j] = ddiv(w[unsafe_offset=q + i * n + j], norm)


# ---------------------------------------------------------------- the functions


@always_inline
def _series(x: D64, alternate: Bool, slope: Bool) -> D64:
    """Six terms of a root function under 0.001. sin(r) / r = sum (-x)^k / (2 k + 1)!, atan(r) / r = sum (-x)^k / (2 k + 1) (`alternate`),
    x = r^2; `slope`: the derivative in x. The seventh is under 1e-18."""
    var total = D64_ZERO
    var power = D64_ONE     # (-x)^k, or its derivative over -k
    var factorial = D64_ONE
    for k in range(7):  # small-loop(the terms)
        if k > 0:
            factorial = dmul(factorial, dfrom_int((2 * k) * (2 * k + 1)))
        var below = dfrom_int(2 * k + 1) if alternate else factorial
        if slope:
            if k > 0:
                total = dsub(total, ddiv(dmul(dfrom_int(k), power), below))
                power = dmul(power, dneg(x))
        else:
            total = dadd(total, ddiv(power, below))
            power = dmul(power, dneg(x))
    return total


@always_inline
def sm_function(which: Int, x_in: D64) -> D64:
    """The function MF_* at x. A root function takes a number below 0, which rounding leaves of a 0, as 0."""
    var x = x_in
    if which == MF_RECIP:
        return ddiv(D64_ONE, x)
    if which == MF_EXP:
        return dexp(x)
    if which == MF_LOG:
        return dlog(x)
    if which == MF_ABS:
        return dabs(x)
    if which == MF_COS_ROOT or which == MF_SINC_ROOT or which == MF_ATANC_ROOT:
        if dle(x, D64_ZERO):
            return D64_ONE
        if which != MF_COS_ROOT and dlt(x, _NEAR):
            return _series(x, which == MF_ATANC_ROOT, False)
    var root = dsqrt(x)
    if which == MF_SQRT:
        return root
    if which == MF_ROOT_BELOW:
        return ddiv(D64_ONE, root)
    if which == MF_COS_ROOT:
        return ucos(root)
    if which == MF_ATANC_ROOT:
        return ddiv(datan_pos(root), root)
    return ddiv(usin(root), root)


@always_inline
def sm_slope(which: Int, x_in: D64, y: D64) -> D64:
    """The derivative of `sm_function` at x, y its value there."""
    var x = x_in
    if which == MF_RECIP:
        return dneg(dmul(y, y))
    if which == MF_EXP:
        return y
    if which == MF_LOG:
        return ddiv(D64_ONE, x)
    if which == MF_ABS:
        return dneg(D64_ONE) if dlt(x, D64_ZERO) else D64_ONE
    if which == MF_SQRT:
        return ddiv(D64_HALF, y)
    if which == MF_ROOT_BELOW:
        return dneg(dmul(D64_HALF, ddiv(y, x)))
    if dlt(x, D64_ZERO):
        x = D64_ZERO
    if which == MF_COS_ROOT:
        return dneg(dmul(D64_HALF, sm_function(MF_SINC_ROOT, x)))
    if dlt(x, _NEAR):
        return _series(x, which == MF_ATANC_ROOT, True)
    var top = ucos(dsqrt(x)) if which == MF_SINC_ROOT else ddiv(D64_ONE, dadd(D64_ONE, x))
    return ddiv(dsub(top, y), dmul(D64_TWO, x))


@always_inline
def sm_divided(which: Int, x: D64, y: D64, fx: D64, fy: D64) -> D64:
    """(f(x) - f(y)) / (x - y), the derivative at the middle where the two are within 2^-17 of each other: the difference keeps about
    eleven digits there, and the middle's derivative errs by the square of their distance."""
    var apart = dsub(x, y)
    var size = dmax(dabs(x), dabs(y))
    if dle(dabs(apart), dmul(size, _BESIDE)):
        var middle = dmul(D64_HALF, dadd(x, y))
        return sm_slope(which, middle, dmul(D64_HALF, dadd(fx, fy)))
    return ddiv(dsub(fx, fy), apart)
