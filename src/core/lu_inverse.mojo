# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One small matrix's LU inverse, per thread, over raw pointers: the body the ARIMA Kalman initialization (series,
`arima/impl/batched_kalman.mojo`) and the pharmacometrics matrix exponential and ODE solves (`pkpd/expm_bodies.mojo`,
`pkpd/ode_bodies.mojo`) call. It moved here unchanged from `arima/impl/linalg/batched/matrix.mojo` (lane audit-build,
2026-11-29), which still re-exports it, so pkpd and nlme no longer compile the series family's matrix module: an edit
to the Kronecker, GEMM or Lyapunov bodies there rebuilds the series family alone. The reference, the deviation
(cuBLAS getrf/getri are closed, so the solve is spelled out) and the measurements are in that module's docstring.
"""

from checks.numerics import ftz, identical_mul_add


@always_inline
def lu_factor(
    a: MutPointer[Float32, MutAnyOrigin],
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
        var best_mag = abs(ftz(a.unsafe_load(a_base + j + j * n)))
        for i in range(j + 1, n):
            var m = abs(ftz(a.unsafe_load(a_base + i + j * n)))
            if m > best_mag:
                best_mag = m
                best = i
        piv.unsafe_store(piv_base + j, Int32(best))
        if best != j:
            for c in range(n):
                var t0 = a.unsafe_load(a_base + j + c * n)
                a.unsafe_store(a_base + j + c * n, a.unsafe_load(a_base + best + c * n))
                a.unsafe_store(a_base + best + c * n, t0)
        var pivot = ftz(a.unsafe_load(a_base + j + j * n))
        if pivot == Float32(0.0):
            return Int32(j + 1)
        for i in range(j + 1, n):
            var l = ftz(ftz(a.unsafe_load(a_base + i + j * n)) / pivot)
            a.unsafe_store(a_base + i + j * n, l)
            for c in range(j + 1, n):
                var u = ftz(a.unsafe_load(a_base + j + c * n))
                var cur = ftz(a.unsafe_load(a_base + i + c * n))
                a.unsafe_store(a_base + i + c * n, ftz(identical_mul_add(-l, u, cur)))
    return Int32(0)


@always_inline
def lu_solve_columns(
    a: MutPointer[Float32, MutAnyOrigin],
    a_base: Int,
    inv: MutPointer[Float32, MutAnyOrigin],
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
            var acc = ftz(inv.unsafe_load(inv_base + i + col * n))
            for k in range(i):
                var l = ftz(a.unsafe_load(a_base + i + k * n))
                var yk = ftz(inv.unsafe_load(inv_base + k + col * n))
                acc = ftz(identical_mul_add(-l, yk, acc))
            inv.unsafe_store(inv_base + i + col * n, acc)
        # backward: U x = y
        var i = n - 1
        while i >= 0:
            var acc = ftz(inv.unsafe_load(inv_base + i + col * n))
            for k in range(i + 1, n):
                var u = ftz(a.unsafe_load(a_base + i + k * n))
                var xk = ftz(inv.unsafe_load(inv_base + k + col * n))
                acc = ftz(identical_mul_add(-u, xk, acc))
            var d = ftz(a.unsafe_load(a_base + i + i * n))
            inv.unsafe_store(inv_base + i + col * n, ftz(acc / d))
            i -= 1


@always_inline
def lu_solve(
    a: MutPointer[Float32, MutAnyOrigin],
    a_base: Int,
    inv: MutPointer[Float32, MutAnyOrigin],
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
def lu_inverse(
    a: MutPointer[Float32, MutAnyOrigin],
    a_base: Int,
    inv: MutPointer[Float32, MutAnyOrigin],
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
            inv.unsafe_store(inv_base + i + col * n, Float32(1.0) if i == col else Float32(0.0))
    lu_solve_columns(a, a_base, inv, inv_base, n, piv, piv_base, n)
    return Int32(0)
