# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Solve a small symmetric positive-definite system, by Cholesky.

Reference: `catboost/private/libs/lapack/linear_system.{h,cpp}` (CatBoost
`54a8143a`), `SolveLinearSystemCholesky` (`:34-49`). Do not
improve.

Its ONE caller in this implementation's reach is the walker's blocked-Hessian arm,
`UpdateMoveDirectionBlockedHessian` (`descent_helpers.cpp:91-117`), which
solves `Hessian * direction = gradient` per LEAF for MultiClass. The matrix
is `(numClasses - 1) x (numClasses - 1)` -- six by six for a seven-class
problem -- so this is a small dense solve run once per leaf on the host, not
a device kernel.

`SolveLinearSystem` (`:12-32`), the PACKED-storage sibling that goes through
`dppsv_`, has no caller here: its users are the pairwise leaves calculation
(`algo_helpers/pairwise_leaves_calculation.cpp:47`) and a pairwise unit test,
and the pairwise oracle is not implemented. It is in `gbdt/NOT_IMPLEMENTED.tsv`.

# =========================================================================
# DEVIATION 74: theirs is LAPACK's `dposv_` (`linear_system.cpp:46-47`),
# reached through the clapack vendored in `contrib/libs/clapack`.
#
# clapack is OPEN, so under CONTRIBUTING.md (Algorithms and references) it is a candidate to implement rather
# than a call to make -- the "call the platform's equivalent" exception is
# for CLOSED libraries (cuBLAS, cuSOLVER) where there is nothing to read.
# And the shape rules it out anyway: this runs on the HOST, once per leaf,
# on a matrix small enough to sit in registers. A device linalg call would
# be a round trip per leaf to solve a 6x6.
#
# `dposv` is factor-then-solve: Cholesky (`dpotrf`) followed by two
# triangular solves (`dpotrs`). Both are implemented below in their
# textbook form, which is what LAPACK's own reference implementation is.
#
# THEIR FAILURE BEHAVIOUR IS COPIED AND IT IS NOT WHAT IT LOOKS LIKE.
# `dposv` returns `info > 0` when the leading minor of order `info` is not
# positive definite; the factorization stops there and **the right-hand
# side is left UNMODIFIED**. Their check is
#
#     CB_ENSURE(info >= 0, "LAPACK dposv_ failed with status " << info);
#
# which PASSES for every positive `info`. So when the Hessian is not
# positive definite CatBoost does not raise and does not fall back -- it
# proceeds with `target` still holding the raw GRADIENT, and the walker
# steps along the gradient instead of the Newton direction for that leaf.
# This implementation does the same, and `solve_linear_system_cholesky` returns the
# `info` so a caller that wants to count it can.
#
# It is reachable in principle: the multinomial Hessian `diag(p) - p p^T`
# is positive SEMI-definite, and only the `+ lambda` on the diagonal
# (`pointwise_oracle.cpp:178`) makes it definite. At `l2_leaf_reg = 0` it
# is singular for EVERY leaf, so there the leaf solves leave out the last
# class's equation (`gauge_order`); the fallback stays for a block that a
# saturated probability leaves without a positive pivot.
# =========================================================================
"""

from std.math import fma, sqrt
from cholesky.trsm_cell import trsm_term64, trsm_pivot64  # lane w530-t6: the one substitution cell (float64)


#: a regularizer of 2^-40 or less (its double's bits), below what a float32 Hessian sum of any leaf can hold
comptime GAUGE_LAMBDA_BITS = UInt64(0x3D70000000000000)


@always_inline
def gauge_order(k: Int, pinned: Bool, lambda_bits: UInt64) -> Int:
    """The order of a leaf's `k x k` Newton system to solve, on every column (lane w722).

    MultiClass (`pinned`) without a regularizer has a SINGULAR system: `diag(p) - p p^T` sends the vector of ones to
    zero, because adding one number to every class's score changes no probability. The last Cholesky pivot is then 0
    but for rounding, and whether the leaf took its Newton step or, on a pivot of 0 or less, the raw gradient
    (DEVIATION 74) was decided by that rounding: of two leaves of one tree one took each. The model keeps only the
    differences to the last class, so the last component is 0 and the other `k - 1`, whose block is positive
    definite, are the Newton step exactly. With a regularizer the whole system is solved, as CatBoost does. The bits
    of non-negative doubles compare as integers. Once per leaf solve."""
    if pinned and k > 1 and lambda_bits <= GAUGE_LAMBDA_BITS:
        return k - 1
    return k


def solve_linear_system_cholesky(
    mut matrix: List[Float64], mut target: List[Float64], order: Int = -1
) raises -> Int:
    """`SolveLinearSystemCholesky(&matrix, &target)` (`:34-49`).

    `matrix` is `n x n` row-major and SYMMETRIC; only one triangle is read.
    `target` is the right-hand side in, the solution out.

    Returns LAPACK's `info`: 0 on success, or `k > 0` when the leading
    minor of order `k` is not positive definite -- in which case `target`
    is UNTOUCHED, exactly as `dposv` leaves it. See DEVIATION 74 for why
    that is not an error here.

    Their `target->size() == 1` shortcut (`:35-38`) is kept: a one-by-one
    system is a division, and taking the general path for it would divide
    by `sqrt(a)` twice and land a different last bit.

    `order` (`gauge_order`) below `n` solves the leading `order` equations
    only; the other components of the solution are 0.
    """
    var n = len(target)
    if n == 0:
        return 0
    if len(matrix) != n * n:
        raise Error(
            "solve_linear_system_cholesky: matrix is " + String(len(matrix))
            + " for a system of " + String(n)
        )

    # `if (target->size() == 1) { (*target)[0] /= (*matrix)[0]; return; }`
    if n == 1:
        target[0] = target[0] / matrix[0]
        return 0

    var m = n if order < 0 else order

    # Every `x -= a * b` below is written as ONE fma, the fusion the default
    # (contract=fast) build formed on every backend, so the bits do not
    # depend on the contraction mode (lane/explicit-fma-contract-proof).
    # ---- dpotrf: the Cholesky factorization, lower triangle -------------
    # `A = L L^T`, computed in place. Theirs asks for 'U' storage on a
    # COLUMN-major array, which for a symmetric matrix is the same
    # factorization as 'L' on a ROW-major one; the triangle that gets
    # written is the one that gets read back, and the solve below reads
    # what this writes.
    for j in range(m):
        var s = matrix[j * n + j]
        for k in range(j):
            var ljk = matrix[j * n + k]
            s = fma(-ljk, ljk, s)
        if s <= 0.0:
            # the leading minor of order j+1 is not positive definite:
            # `info = j + 1`, and `target` is left as it was
            return j + 1
        var ljj = sqrt(s)
        matrix[j * n + j] = ljj
        for i in range(j + 1, m):
            var t = matrix[i * n + j]
            for k in range(j):
                t = fma(-matrix[i * n + k], matrix[j * n + k], t)
            matrix[i * n + j] = t / ljj

    # ---- dpotrs: forward substitution, then back substitution -----------
    # Each step and pivot is the one substitution cell's float64 form (cholesky/trsm_cell.mojo `trsm_term64` /
    # `trsm_pivot64`: one fused multiply-add, then the division; lane w530-t6: the words this loop wrote, `fma(-l, y,
    # t)` and `t / d`, now from the cell; the device twin, gbdt/methods/leaves_estimation/device_walker.mojo, calls
    # the cell's integer-arithmetic form, sf64, the instructions it always ran on every vendor; the same words)
    # solve `L y = b`
    for i in range(m):
        var t = target[i]
        for k in range(i):
            t = trsm_term64(matrix[i * n + k], target[k], t)
        target[i] = trsm_pivot64(t, matrix[i * n + i])
    # solve `L^T x = y`
    for ii in range(m):
        var i = m - 1 - ii
        var t = target[i]
        for k in range(i + 1, m):
            t = trsm_term64(matrix[k * n + i], target[k], t)
        target[i] = trsm_pivot64(t, matrix[i * n + i])
    for i in range(m, n):  # small-loop(the components `order` leaves out: at most one)
        target[i] = 0.0

    return 0
