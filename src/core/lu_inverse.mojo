# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One small matrix's LU inverse, per thread, over raw pointers: the body the ARIMA Kalman initialization (series,
`arima/impl/batched_kalman.mojo`) and the pharmacometrics matrix exponential and ODE solves (`pkpd/expm_bodies.mojo`,
`pkpd/ode_bodies.mojo`) call. It moved here unchanged from `arima/impl/linalg/batched/matrix.mojo` (lane audit-build,
2026-11-29), which still re-exports it, so pkpd and nlme no longer compile the series family's matrix module: an edit
to the Kronecker, GEMM or Lyapunov bodies there rebuilds the series family alone. The reference, the deviation
(cuBLAS getrf/getri are closed, so the solve is spelled out) and the measurements are in that module's docstring.

THE WORD W (lane S10c) is the matrix's: float32, whose statements are the ones they were, or a binary64 in 64 bits (core/d64_words.mojo; on
Apple integer arithmetic of the same results), for the implicit steps of an integration in float64. Inferred from the pointers; one body.
"""

from checks.numerics import ftz, identical_mul_add
from core.d64_words import ddiv, dfma, dneg
from core.width_words import uabs, ueq, uflush, ugt, unum


@always_inline
def _less[W: DType](l: Scalar[W], u: Scalar[W], cur: Scalar[W]) -> Scalar[W]:
    """cur - l u, one rounding."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dfma(dneg(rebind[UInt64](l)), rebind[UInt64](u), rebind[UInt64](cur)))
    else:
        return rebind[Scalar[W]](ftz(identical_mul_add(-rebind[Float32](l), rebind[Float32](u), rebind[Float32](cur))))


@always_inline
def _over[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](ddiv(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return rebind[Scalar[W]](ftz(rebind[Float32](a) / rebind[Float32](b)))


@always_inline
def lu_factor[W: DType, //](
    a: MutPointer[Scalar[W], MutAnyOrigin],
    a_base: Int,
    n: Int,
    piv: MutPointer[Int32, MutAnyOrigin],
    piv_base: Int,
) -> Int32:
    """getrf: the LU factors of the `n x n` column-major matrix at `a[a_base..]`, in place, pivots to
    `piv[piv_base..piv_base+n)`. Returns 0, or `j + 1` for the first zero pivot."""
    # getrf: LU with partial pivoting, column by column
    for j in range(n):
        var best = j
        var best_mag = uabs(uflush(a.unsafe_load(a_base + j + j * n)))
        for i in range(j + 1, n):
            var m = uabs(uflush(a.unsafe_load(a_base + i + j * n)))
            if ugt(m, best_mag):
                best_mag = m
                best = i
        piv.unsafe_store(piv_base + j, Int32(best))
        if best != j:
            for c in range(n):
                var t0 = a.unsafe_load(a_base + j + c * n)
                a.unsafe_store(a_base + j + c * n, a.unsafe_load(a_base + best + c * n))
                a.unsafe_store(a_base + best + c * n, t0)
        var pivot = uflush(a.unsafe_load(a_base + j + j * n))
        if ueq(pivot, unum[W, 0.0]()):
            return Int32(j + 1)
        for i in range(j + 1, n):
            var l = _over[W](uflush(a.unsafe_load(a_base + i + j * n)), pivot)
            a.unsafe_store(a_base + i + j * n, l)
            for c in range(j + 1, n):
                var u = uflush(a.unsafe_load(a_base + j + c * n))
                var cur = uflush(a.unsafe_load(a_base + i + c * n))
                a.unsafe_store(a_base + i + c * n, _less[W](l, u, cur))
    return Int32(0)


@always_inline
def lu_solve_columns[W: DType, //](
    a: MutPointer[Scalar[W], MutAnyOrigin],
    a_base: Int,
    inv: MutPointer[Scalar[W], MutAnyOrigin],
    inv_base: Int,
    n: Int,
    piv: MutPointer[Int32, MutAnyOrigin],
    piv_base: Int,
    cols: Int,
):
    """getrs over `lu_factor`'s factors: the `cols` right-hand columns at `inv[inv_base..]` (n words each,
    column-major) are replaced by the solutions of A X = B, column by column through P, L, U."""
    for col in range(cols):
        for j in range(n):
            var pj = Int(piv.unsafe_load(piv_base + j))
            if pj != j:
                var t0 = inv.unsafe_load(inv_base + j + col * n)
                inv.unsafe_store(inv_base + j + col * n, inv.unsafe_load(inv_base + pj + col * n))
                inv.unsafe_store(inv_base + pj + col * n, t0)
        # forward: L y = b (unit diagonal)
        for i in range(n):
            var acc = uflush(inv.unsafe_load(inv_base + i + col * n))
            for k in range(i):
                var l = uflush(a.unsafe_load(a_base + i + k * n))
                var yk = uflush(inv.unsafe_load(inv_base + k + col * n))
                acc = _less[W](l, yk, acc)
            inv.unsafe_store(inv_base + i + col * n, acc)
        # backward: U x = y
        var i = n - 1
        while i >= 0:
            var acc = uflush(inv.unsafe_load(inv_base + i + col * n))
            for k in range(i + 1, n):
                var u = uflush(a.unsafe_load(a_base + i + k * n))
                var xk = uflush(inv.unsafe_load(inv_base + k + col * n))
                acc = _less[W](u, xk, acc)
            var d = uflush(a.unsafe_load(a_base + i + i * n))
            inv.unsafe_store(inv_base + i + col * n, _over[W](acc, d))
            i -= 1


@always_inline
def lu_solve[W: DType, //](
    a: MutPointer[Scalar[W], MutAnyOrigin],
    a_base: Int,
    inv: MutPointer[Scalar[W], MutAnyOrigin],
    inv_base: Int,
    n: Int,
    piv: MutPointer[Int32, MutAnyOrigin],
    piv_base: Int,
    cols: Int,
) -> Int32:
    """A X = B for the `cols` columns at `inv[inv_base..]`, in place (B in, X out), A factored in place. The solve
    SciPy's `expm` takes for its Pade quotient (`solve(Q, P)`): more accurate than `lu_inverse` and a product."""
    var info = lu_factor(a, a_base, n, piv, piv_base)
    if info != Int32(0):
        return info
    lu_solve_columns(a, a_base, inv, inv_base, n, piv, piv_base, cols)
    return Int32(0)


@always_inline
def lu_inverse[W: DType, //](
    a: MutPointer[Scalar[W], MutAnyOrigin],
    a_base: Int,
    inv: MutPointer[Scalar[W], MutAnyOrigin],
    inv_base: Int,
    n: Int,
    piv: MutPointer[Int32, MutAnyOrigin],
    piv_base: Int,
) -> Int32:
    """`Matrix::inv(A, Ainv, P, info)` for one `n x n` column-major matrix at
    `a[a_base..]`, IN PLACE on `a` (getrf overwrites, as theirs), inverse to
    `inv[inv_base..]`, pivots to `piv[piv_base..piv_base+n)`. Returns
    `info`: 0, or `j + 1` for the first zero pivot (then `inv` is not
    written). The same factor and solve words as before `lu_factor` /
    `lu_solve_columns` were split out (the identity's columns)."""
    var info = lu_factor(a, a_base, n, piv, piv_base)
    if info != Int32(0):
        return info
    for col in range(n):
        for i in range(n):
            inv.unsafe_store(inv_base + i + col * n, unum[W, 1.0]() if i == col else unum[W, 0.0]())
    lu_solve_columns(a, a_base, inv, inv_base, n, piv, piv_base, n)
    return Int32(0)
