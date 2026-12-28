# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The small dense linear algebra of the optimize family, written ONCE (AGENTS.md "One body per operation"): every
device kernel (optimize/device.mojo) and every host task (optimize/host/host.mojo) calls these bodies, so the host
column and every vendor run the same operations in the same order.

The Cholesky factor and the forward solve are the tree's small-matrix bodies (pmx/words.mojo `pmx_cholesky`,
`pmx_forward_solve`: column by column, every inner fold ascending); this file adds the transpose solve that pairs
with them and the vector folds the solvers read. Every arithmetic is a certified identity seam of checks/numerics.mojo
(`_nd_add` / `_nd_sub` one flushed IEEE add, `_nd_mul` the pinned product never fused into the following add,
`_nd_div`, `identical_sqrt`). Float32 only (the GPU rule: Apple has no float64).

THE FOLDS. A dot product or a matrix-vector row is folded in ascending index order from +0.0, one pinned product and
one flushed add per term; the same order in a kernel thread and on a host task.

THE MAX-NORM RULE (a hazard row). `opt_norm_inf` is exact in any order (a max), and a NaN element makes the norm NaN:
every stopping test compares a norm with `<` (a NaN is never below), so a NaN iterate is never reported converged.
"""
from std.memory import bitcast
from checks.numerics import ftz, identical_sqrt, _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_nan, _nd_inf
from pmx.words import pmx_cholesky, pmx_forward_solve, pmx_chol_pivot, pmx_chol_below
from cholesky.trsm_cell import trsm_term, trsm_pivot  # lane w530-t6: the one substitution cell (opt_backward_solve)

comptime PF = MutPointer[Float32, MutAnyOrigin]
comptime PI = MutPointer[Int32, MutAnyOrigin]


@always_inline
def opt_abs(x: Float32) -> Float32:
    """|x| by clearing the sign bit (exact; a NaN stays a NaN)."""
    return bitcast[DType.float32](bitcast[DType.uint32](x) & UInt32(0x7FFFFFFF))


@always_inline
def opt_is_nan(x: Float32) -> Bool:
    return (bitcast[DType.uint32](x) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000)


@always_inline
def opt_sqrt(x: Float32) -> Float32:
    return ftz(identical_sqrt(ftz(x)))


@always_inline
def opt_max(a: Float32, b: Float32) -> Float32:
    """The larger of two words; a tie keeps `a` (the same word either way); a NaN in `b` is not taken."""
    return b if b > a else a


@always_inline
def opt_min(a: Float32, b: Float32) -> Float32:
    return b if b < a else a


@always_inline
def opt_clamp(v: Float32, lo: Float32, hi: Float32) -> Float32:
    """`v` projected on [lo, hi]: hi above it, lo below it, else `v` (a NaN stays a NaN)."""
    if v > hi:
        return hi
    if v < lo:
        return lo
    return v


@always_inline
def opt_norm_inf(v: PF, n: Int) -> Float32:
    """max |v_i| over n words; NaN when any word is a NaN (the max-norm rule)."""
    var r = Float32(0)
    for i in range(n):  # small-loop(over the words of one small vector)
        var a = opt_abs(v[unsafe_offset=i])
        if opt_is_nan(a):
            return _nd_nan()
        if a > r:
            r = a
    return r


@always_inline
def opt_dot(a: PF, b: PF, n: Int) -> Float32:
    """sum_i a_i b_i, ascending."""
    var acc = Float32(0)
    for i in range(n):  # small-loop(over the words of one small vector)
        acc = _nd_add(acc, _nd_mul(a[unsafe_offset=i], b[unsafe_offset=i]))
    return acc


@always_inline
def opt_norm2(v: PF, n: Int) -> Float32:
    """sqrt(v . v)."""
    return opt_sqrt(opt_dot(v, v, n))


@always_inline
def opt_copy(dst: PF, src: PF, n: Int):
    """dst[0 : n] = src[0 : n]."""
    for j in range(n):  # small-loop(over the words of one small vector)
        dst[unsafe_offset=j] = src[unsafe_offset=j]


@always_inline
def opt_dot_strided(a: PF, sa: Int, b: PF, n: Int) -> Float32:
    """sum_i a_{i*sa} b_i, ascending (a column of a row-major matrix against a vector)."""
    var acc = Float32(0)
    for i in range(n):  # small-loop(over the words of one small vector)
        acc = _nd_add(acc, _nd_mul(a[unsafe_offset=i * sa], b[unsafe_offset=i]))
    return acc


@always_inline
def opt_sum_sq(v: PF, n: Int) -> Float32:
    """sum_i v_i^2, ascending."""
    var acc = Float32(0)
    for i in range(n):  # small-loop(over the words of one small vector)
        var x = v[unsafe_offset=i]
        acc = _nd_add(acc, _nd_mul(x, x))
    return acc


@always_inline
def opt_matvec(a: PF, rows: Int, cols: Int, x: PF, dst: PF):
    """dst = A x for the row-major rows x cols matrix at `a`, each row folded ascending."""
    for i in range(rows):  # small-loop(over the rows of one small matrix)
        dst[unsafe_offset=i] = opt_dot(a.unsafe_offset(i * cols), x, cols)


@always_inline
def opt_matvec_t(a: PF, rows: Int, cols: Int, y: PF, dst: PF):
    """dst = A^T y for the row-major rows x cols matrix at `a`: column j folded over the rows ascending."""
    for j in range(cols):  # small-loop(over the columns of one small matrix)
        dst[j] = opt_dot_strided(a + j, cols, y, rows)


@always_inline
def opt_cholesky(a: PF, n: Int) -> Bool:
    """In place: the lower triangle of the symmetric n x n row-major matrix at `a` becomes its Cholesky factor
    (pmx/words.mojo `pmx_cholesky`). False when a pivot is not positive."""
    return pmx_cholesky(a, n, n)


@always_inline
def opt_backward_solve(l: PF, n: Int, v: PF):
    """In place: v <- L^-T v, L the lower factor at `l` (row-major, leading dimension n). Row i from the last:
    v_i less sum over k > i (ascending) of L_ki v_k, divided by L_ii. Each step and pivot is the one substitution
    cell (cholesky/trsm_cell.mojo; lane w530-t6: was `_nd_sub(acc, _nd_mul(l, v))`: bits change, every column)."""
    opt_backward_solve_ld(l, n, n, v)


@always_inline
def opt_backward_solve_ld(l: PF, n: Int, ld: Int, v: PF):
    """`opt_backward_solve` for the leading n x n block of a factor stored with leading dimension `ld`."""
    var i = n - 1
    while i >= 0:  # small-loop(over the rows of one small system, last first)
        var acc = ftz(v[unsafe_offset=i])
        for k in range(i + 1, n):  # small-loop(over the solved components)
            acc = trsm_term(l[unsafe_offset=k * ld + i], v[unsafe_offset=k], acc)
        v[unsafe_offset=i] = trsm_pivot(acc, l[unsafe_offset=i * ld + i])
        i -= 1


@always_inline
def opt_cholesky_upto(a: PF, n: Int, mut pivot: Float32) -> Int:
    """`opt_cholesky` that says where it stopped (lane w730a): n, or the first column whose pivot is not positive,
    with that pivot in `pivot`. The columns before it hold their factor on every row. Its elements are
    pmx/words.mojo's cells, as `pmx_cholesky`'s."""
    for j in range(n):  # small-loop(over the columns of one small matrix)
        var d = pmx_chol_pivot(a, n, j)
        if not (d > Float32(0)) or not (d < _nd_inf()):
            pivot = d
            return j
        var s = opt_sqrt(d)
        a[unsafe_offset=j * n + j] = s
        for i in range(j + 1, n):  # small-loop(over the rows below the pivot)
            a[unsafe_offset=i * n + j] = pmx_chol_below(a, n, i, j, s)
    pivot = Float32(0)
    return n


@always_inline
def opt_cholesky_solve(l: PF, n: Int, v: PF):
    """In place: v <- (L L^T)^-1 v."""
    pmx_forward_solve(l, n, n, v)
    opt_backward_solve(l, n, v)
