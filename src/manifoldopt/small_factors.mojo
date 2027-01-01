# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SMALL DENSE FACTORIZATIONS OF ONE THREAD, in 64-bit words (core/d64_words.mojo), a leaf: what a manifold's tape (tape_cells.mojo) and
the identifiability of a model's parameters (sensitivity/cells_identify.mojo) take of a matrix of a few rows. It imports core alone, so that an
edit of the manifolds' functions of a number (small.mojo) rebuilds no other family.
The library's `linalg` factorizations are launches over one large float32 matrix; here a batch of problems runs a thread a problem, and a
retraction inside a line search is a few hundred operations of that thread. The Cholesky factor is cholesky/chol_cell.mojo's, and the
rotation of a pair core/sym_jacobi64.mojo's.

  sm_eigen    a symmetric matrix, cyclic Jacobi, a pair at a time in the order (0, 1), (0, 2), ..: A <- J' A J, V <- V J. A pair whose
              element is within 2^-54 of the largest is left alone; a sweep that turns none is the last
  sm_columns  one-sided Jacobi (Hestenes): the columns of W made orthogonal, V the rotations: W = A V
  sm_qr       modified Gram-Schmidt, twice: Q orthonormal to rounding, R's diagonal positive, which makes both unique

One thread; the caller's words only; no allocation, no state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dabs, dadd, ddiv, dgt, dmax, dmul, dsqrt, dsub
from core.sym_jacobi64 import dsym_rotation
from core.words_up import TailsP

comptime SM_SWEEPS = 40
comptime _TINY = D64(0x3C90000000000000)   # 2^-54


@always_inline
def _turn(w: TailsP, x: Int, y: Int, step: Int, count: Int, c: D64, s: D64):
    """(x, y) <- (c x - s y, s x + c y) over `count` numbers of each, `step` apart."""
    for i in range(count):  # small-loop(a row or a column of one small matrix)
        var a = w[unsafe_offset=x + i * step]
        var b = w[unsafe_offset=y + i * step]
        w[unsafe_offset=x + i * step] = dsub(dmul(c, a), dmul(s, b))
        w[unsafe_offset=y + i * step] = dadd(dmul(s, a), dmul(c, b))


@always_inline
def sm_eigen(w: TailsP, a: Int, v: Int, n: Int):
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
                var turn = dsym_rotation(w[unsafe_offset=a + p * n + p], w[unsafe_offset=a + q * n + q], off)
                _turn(w, a + p, a + q, n, n, turn[0], turn[1])
                _turn(w, a + p * n, a + q * n, 1, n, turn[0], turn[1])
                _turn(w, v + p, v + q, n, n, turn[0], turn[1])
        if not moved:
            break


@always_inline
def sm_columns(w: TailsP, a: Int, v: Int, r: Int, n: Int):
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
                var turn = dsym_rotation(pp, qq, pq)
                _turn(w, a + p, a + q, n, r, turn[0], turn[1])
                _turn(w, v + p, v + q, n, n, turn[0], turn[1])
        if not moved:
            break


@always_inline
def sm_qr(w: TailsP, a: Int, q: Int, up: Int, r: Int, n: Int):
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
