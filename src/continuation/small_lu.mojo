# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ELIMINATION OF ONE SMALL SYSTEM BY ONE THREAD, in 64-bit words (core/d64_words.mojo): a leaf. core/lu_inverse.mojo is the float32 one; the
library's `linalg` solves are launches over one large float32 matrix. Here a batch of problems runs a thread a problem.

  lu_made        P A = L U in place, rows exchanged for the largest pivot (the first of equal ones), and the sign of the determinant
  lu_solved      A x = b in place
  lu_turned      A' x = b in place
  lu_size        the logarithm of the determinant's size
  lu_bordered    [A b; c' 0] in the place behind A (W. Govaerts, Numerical Methods for Bifurcations of Dynamical Equilibria, 2000, chapter 3): regular
                 where A has a null space of one dimension that c and, of A', b are not perpendicular to

Matrices are by rows. One thread; the caller's words only; no allocation, no state."""
from cholesky.trsm_cell import trsm_term_d64
from core.d64_words import D64, D64_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, dgt, dlog, dlt, dneg
from core.words_up import TailsP


@always_inline
def lu_made(w: TailsP, a: Int, piv: Int, n: Int) -> Int:
    """The factors of the n x n matrix at w[a] in its place, the exchanges at w[piv]. The determinant's sign; 0 where a pivot is 0 or a number
    is not finite: the factors are then not whole."""
    var sign = 1
    for j in range(n):  # small-loop(the columns)
        var best = j
        var most = dabs(w[unsafe_offset=a + j * n + j])
        for i in range(j + 1, n):  # small-loop(the rows below)
            var size = dabs(w[unsafe_offset=a + i * n + j])
            if dgt(size, most):
                most = size
                best = i
        w[unsafe_offset=piv + j] = UInt64(best)
        if not dgt(most, D64_ZERO) or not dlt(most, D64_INF):
            return 0
        if best != j:
            sign = -sign
            for k in range(n):  # small-loop(a row)
                var held = w[unsafe_offset=a + j * n + k]
                w[unsafe_offset=a + j * n + k] = w[unsafe_offset=a + best * n + k]
                w[unsafe_offset=a + best * n + k] = held
        var pivot = w[unsafe_offset=a + j * n + j]
        if dlt(pivot, D64_ZERO):
            sign = -sign
        for i in range(j + 1, n):  # small-loop(the rows below)
            var l = ddiv(w[unsafe_offset=a + i * n + j], pivot)
            w[unsafe_offset=a + i * n + j] = l
            for k in range(j + 1, n):  # small-loop(a row)
                w[unsafe_offset=a + i * n + k] = trsm_term_d64(l, w[unsafe_offset=a + j * n + k], w[unsafe_offset=a + i * n + k])
    return sign


@always_inline
def lu_solved(w: TailsP, a: Int, piv: Int, n: Int, x: Int):
    """w[x ..], n numbers, becomes the solution of A x = it."""
    for j in range(n):  # small-loop(the exchanges)
        var other = Int(w[unsafe_offset=piv + j])
        if other != j:
            var held = w[unsafe_offset=x + j]
            w[unsafe_offset=x + j] = w[unsafe_offset=x + other]
            w[unsafe_offset=x + other] = held
    for i in range(1, n):  # small-loop(forward)
        var t = w[unsafe_offset=x + i]
        for k in range(i):  # small-loop(a row)
            t = trsm_term_d64(w[unsafe_offset=a + i * n + k], w[unsafe_offset=x + k], t)
        w[unsafe_offset=x + i] = t
    for back in range(n):  # small-loop(backward)
        var i = n - 1 - back
        var t = w[unsafe_offset=x + i]
        for k in range(i + 1, n):  # small-loop(a row)
            t = trsm_term_d64(w[unsafe_offset=a + i * n + k], w[unsafe_offset=x + k], t)
        w[unsafe_offset=x + i] = ddiv(t, w[unsafe_offset=a + i * n + i])


@always_inline
def lu_turned(w: TailsP, a: Int, piv: Int, n: Int, x: Int):
    """w[x ..], n numbers, becomes the solution of A' x = it: U' y = it, L' z = y, and the exchanges undone from the last one."""
    for i in range(n):  # small-loop(forward)
        var t = w[unsafe_offset=x + i]
        for k in range(i):  # small-loop(a column)
            t = trsm_term_d64(w[unsafe_offset=a + k * n + i], w[unsafe_offset=x + k], t)
        w[unsafe_offset=x + i] = ddiv(t, w[unsafe_offset=a + i * n + i])
    for back in range(1, n):  # small-loop(backward)
        var i = n - 1 - back
        var t = w[unsafe_offset=x + i]
        for k in range(i + 1, n):  # small-loop(a column)
            t = trsm_term_d64(w[unsafe_offset=a + k * n + i], w[unsafe_offset=x + k], t)
        w[unsafe_offset=x + i] = t
    for back in range(n):  # small-loop(the exchanges)
        var j = n - 1 - back
        var other = Int(w[unsafe_offset=piv + j])
        if other != j:
            var held = w[unsafe_offset=x + j]
            w[unsafe_offset=x + j] = w[unsafe_offset=x + other]
            w[unsafe_offset=x + other] = held


@always_inline
def lu_size(w: TailsP, a: Int, n: Int) -> D64:
    """The logarithm of |det A| from its factors: the determinant itself may leave the range."""
    var sum = D64_ZERO
    for i in range(n):  # small-loop(the pivots)
        sum = dadd(sum, dlog(dabs(w[unsafe_offset=a + i * n + i])))
    return sum


@always_inline
def lu_bordered(w: TailsP, a: Int, n: Int, b: Int, c: Int, dst: Int):
    """[A b; c' 0], n + 1 wide, at w[dst] from the n x n matrix at w[a]."""
    var m = n + 1
    for i in range(n):  # small-loop(the rows)
        for j in range(n):  # small-loop(a row)
            w[unsafe_offset=dst + i * m + j] = w[unsafe_offset=a + i * n + j]
        w[unsafe_offset=dst + i * m + n] = w[unsafe_offset=b + i]
        w[unsafe_offset=dst + n * m + i] = w[unsafe_offset=c + i]
    w[unsafe_offset=dst + n * m + n] = D64_ZERO


@always_inline
def lu_unit(w: TailsP, x: Int, n: Int, at: Int):
    """w[x ..], n numbers: 1 at place `at`, 0 elsewhere."""
    for i in range(n):  # small-loop(the numbers)
        w[unsafe_offset=x + i] = D64_ONE if i == at else D64_ZERO


@always_inline
def lu_negated(w: TailsP, x: Int, n: Int):
    for i in range(n):  # small-loop(the numbers)
        w[unsafe_offset=x + i] = dneg(w[unsafe_offset=x + i])
