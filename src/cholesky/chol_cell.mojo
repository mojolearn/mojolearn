# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SMALL FLOAT64 CHOLESKY FACTORIZATION AND ITS SOLVES, WRITTEN ONCE (lane w886, 2026-12-25; AGENTS.md "One body per
operation"; docs/plans/SCIENTIFIC_COMPOSITION.md part (e)). Seven copies stood in Cox and AFT regression, NLME (three), the
mixed models, CSP and GBDT's leaf system. The public `linalg.cholesky` is float32 and blocked for large matrices
(cholesky/checks/potrf.mojo); these are the systems of a model's few parameters, in float64, one system a call.

  A = L L', L lower, column j ascending:   L_jj = sqrt(a_jj less the sum of L_ju^2),  L_ij = (a_ij less the sum of L_iu L_ju) / L_jj
  every sum ascends over u < j, one step t - l l' in ONE rounding, and the division, both the substitution cell's
  (cholesky/trsm_cell.mojo `trsm_term_d64`, `trsm_pivot_d64`): the order of LAPACK's unblocked factor, the words GBDT's
  copy wrote; the others rounded the product first (bits change for them, every column together).

TWO FORMS OF THE STORAGE, ONE STEP. `*_d64` over double words through a pointer (core/d64_words.mojo: a kernel's or a host
unit's workspace), `*64` over a List[Float64] a host driver owns, which so needs no address. IEEE 754 gives both the same words.

A system whose pivot has a rule of its own calls `chol_rest_d64` or the cell in its own loop: the interior-point method's
dependent rows (optimize/ipm_body.mojo), the covariances that may be semidefinite (neighbors/metric_space.mojo,
randstreams/stream_member.mojo, x_prep/stats_vectors.mojo), the filters' normal equations a row a thread
(signal/design_cells.mojo) and the banded matrix (decomposition/structured_cells.mojo).

Every one but `chol_inverse64` is inlined: a leaf's system, a Newton step and a group's covariance held these loops in their own
bodies, once a leaf, an iteration or a group, and take no call for them now.

No launch, no allocation but `chol_inverse64`'s answer and one line, no state."""
from core.d64_words import D64, D64_ZERO, dgt, dsqrt, dsqrt64
from cholesky.trsm_cell import trsm_term_d64, trsm_pivot_d64, trsm_term64, trsm_pivot64

comptime CholWords = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def chol_rest_d64(w: CholWords, i: Int, j: Int, count: Int, element: D64) -> D64:
    """`element` less the sum over u < count, ascending, of w[i + u] w[j + u]: what the columns before leave of it, i and j
    the places of two rows of the factor."""
    var rest = element
    for u in range(count):  # small-loop(the columns before)
        rest = trsm_term_d64(w[unsafe_offset=i + u], w[unsafe_offset=j + u], rest)
    return rest


@always_inline
def chol_factor_d64(w: CholWords, src: Int, at: Int, n: Int) -> Int:
    """The factor of the n x n matrix at w[src] (row-major, its lower triangle read) into w[at], its upper triangle zero;
    src may be at. 0, or the order of the first leading minor whose pivot is not above 0 (LAPACK's info)."""
    for j in range(n):  # small-loop(the columns of one small matrix)
        var row = at + j * n
        var pivot = chol_rest_d64(w, row, row, j, w[unsafe_offset=src + j * n + j])
        if not dgt(pivot, D64_ZERO):
            return j + 1
        var root = dsqrt(pivot)
        w[unsafe_offset=row + j] = root
        for i in range(j + 1, n):  # small-loop(the rows below the pivot)
            w[unsafe_offset=at + i * n + j] = trsm_pivot_d64(chol_rest_d64(w, at + i * n, row, j, w[unsafe_offset=src + i * n + j]), root)
        for i in range(j):  # small-loop(the upper triangle's part of the column)
            w[unsafe_offset=at + i * n + j] = D64_ZERO
    return 0


@always_inline
def chol_forward_d64(l: CholWords, at: Int, n: Int, b: CholWords, src: Int, src_step: Int, x: CholWords, dst: Int, dst_step: Int):
    """L x = b: b the n words from b[src], `src_step` apart, x those from x[dst], `dst_step` apart (the same ones: in place)."""
    for i in range(n):  # small-loop(the unknowns)
        var t = b[unsafe_offset=src + i * src_step]
        for k in range(i):  # small-loop(the solved ones)
            t = trsm_term_d64(l[unsafe_offset=at + i * n + k], x[unsafe_offset=dst + k * dst_step], t)
        x[unsafe_offset=dst + i * dst_step] = trsm_pivot_d64(t, l[unsafe_offset=at + i * n + i])


@always_inline
def chol_forward_d64(l: CholWords, at: Int, n: Int, b: CholWords, src: Int, src_step: Int, dst: Int, dst_step: Int):
    """The same with b and x in one buffer."""
    chol_forward_d64(l, at, n, b, src, src_step, b, dst, dst_step)


@always_inline
def chol_backward_d64(l: CholWords, at: Int, n: Int, b: CholWords, src: Int, src_step: Int, dst: Int, dst_step: Int):
    """L' x = b, the last unknown first; b and x in one buffer, as `chol_forward_d64`'s second form."""
    for back in range(n):  # small-loop(the unknowns)
        var i = n - 1 - back
        var t = b[unsafe_offset=src + i * src_step]
        for k in range(i + 1, n):  # small-loop(the solved ones, ascending)
            t = trsm_term_d64(l[unsafe_offset=at + k * n + i], b[unsafe_offset=dst + k * dst_step], t)
        b[unsafe_offset=dst + i * dst_step] = trsm_pivot_d64(t, l[unsafe_offset=at + i * n + i])


@always_inline
def chol_factor64(mut a: List[Float64], n: Int, stride: Int) -> Int:
    """The factor of the leading n x n block of a row-major matrix of rows of `stride` numbers, in place (the lower triangle
    read and written, the upper one left as it is). 0, or the order of the first leading minor whose pivot is not above 0."""
    for j in range(n):  # small-loop(the columns of one small matrix)
        var pivot = a[j * stride + j]
        for u in range(j):  # small-loop(the columns before)
            pivot = trsm_term64(a[j * stride + u], a[j * stride + u], pivot)
        if not (pivot > 0.0):
            return j + 1
        var root = dsqrt64(pivot)
        a[j * stride + j] = root
        for i in range(j + 1, n):  # small-loop(the rows below the pivot)
            var rest = a[i * stride + j]
            for u in range(j):  # small-loop(the columns before)
                rest = trsm_term64(a[i * stride + u], a[j * stride + u], rest)
            a[i * stride + j] = trsm_pivot64(rest, root)
    return 0


@always_inline
def chol_solve64(l: List[Float64], n: Int, stride: Int, mut b: List[Float64], first: Int = 0):
    """(L L') x = b in place over the first n numbers of b: forward, then backward. `first`: b is 0 before that place, where
    its half solution is 0 too, and x is wanted from there on; the numbers before it are not read or written."""
    for i in range(first, n):  # small-loop(the unknowns)
        var t = b[i]
        for k in range(first, i):  # small-loop(the solved ones)
            t = trsm_term64(l[i * stride + k], b[k], t)
        b[i] = trsm_pivot64(t, l[i * stride + i])
    for back in range(n - first):  # small-loop(the unknowns, the last first)
        var i = n - 1 - back
        var t = b[i]
        for k in range(i + 1, n):  # small-loop(the solved ones, ascending)
            t = trsm_term64(l[k * stride + i], b[k], t)
        b[i] = trsm_pivot64(t, l[i * stride + i])


def chol_inverse64(l: List[Float64], n: Int) -> List[Float64]:
    """(L L')^-1, n x n, one solve a column: from its unit's place down, and those numbers stand on both sides of the diagonal.
    So n^3 / 3 products, as many as the inverse of L and its square take (whole columns take n^3), and an answer that is
    symmetric word for word."""
    var inverse = List[Float64](length=n * n, fill=0.0)
    var column = List[Float64](length=n, fill=0.0)
    for c in range(n):  # small-loop(the columns of the inverse)
        column[c] = 1.0
        for i in range(c + 1, n):  # small-loop(the rest of one unit vector)
            column[i] = 0.0
        chol_solve64(l, n, n, column, c)
        for i in range(c, n):  # small-loop(one column, and the row that mirrors it)
            inverse[i * n + c] = column[i]
            inverse[c * n + i] = column[i]
    return inverse^
