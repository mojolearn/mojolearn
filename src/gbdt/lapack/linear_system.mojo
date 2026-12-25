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

from cholesky.chol_cell import chol_factor64, chol_solve64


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

    # dpotrf then dpotrs: the one small float64 Cholesky (cholesky/chol_cell.mojo, lane w886; the words this function's own
    # loops wrote: every step one fused multiply-add, then the division). Theirs asks for 'U' storage on a COLUMN-major
    # array, which for a symmetric matrix is the same factorization as 'L' on a ROW-major one. A pivot not above 0 is
    # `info` = its order, and `target` is left as it was. The device twin (gbdt/methods/leaves_estimation/
    # device_walker.mojo) runs the same steps in the substitution cell's integer-arithmetic form: the same words.
    var info = chol_factor64(matrix, m, n)
    if info != 0:
        return info
    chol_solve64(matrix, m, n, target)
    for i in range(m, n):  # small-loop(the components `order` leaves out: at most one)
        target[i] = 0.0

    return 0
