# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Small dense matrices of the state-space family (lane nf-kalman, 2026-12-01): row-major float32 words at a pointer,
one filter's matrices at a time (n, m <= 16). Every inner sum is `tdot[W]` (statespace/arith.mojo: the products
pinned, folded as a fixed tree of width W, the call's dimension bucket). Bodies only: no launch, no allocation.

PINNED DECISIONS (rows of the family's hazards table):
  * Cholesky (`chol_lower`): the pivot d_k = A_kk - sum_j L_kj^2 is accepted when d_k > 0 (strict, on the flushed
    word); otherwise the factor stops and returns k + 1 (the caller refuses by name: the matrix is not positive
    definite). No jitter, no pivoting, no clamping.
  * Gauss-Jordan inverse (`gj_inverse`): partial pivoting by the largest |a_rk| over rows r >= k, scanned in
    ascending row order with strict > (a tie keeps the lower row); a largest |a_rk| of 0 stops and returns k + 1
    (singular, refused by name).
  * Symmetric results (`mirror_lower`): only the lower triangle is computed; the upper is its copy, word for word.
"""
from statespace.arith import SP, sadd, ssub, smul, sdiv, ssqrt, sload, tdot


@always_inline
def mirror_lower(a: SP, n: Int):
    """Copy the strict lower triangle of the n x n matrix at `a` onto its upper triangle."""
    for i in range(n):
        for j in range(i):
            a[unsafe_offset=j * n + i] = a[unsafe_offset=i * n + j]


@always_inline
def copy_words(dst: SP, src: SP, count: Int):
    """dst[0 .. count) = src[0 .. count), each word flushed."""
    for i in range(count):
        dst[unsafe_offset=i] = sload(src, i)


@always_inline
def set_identity(a: SP, n: Int):
    for i in range(n):
        for j in range(n):
            a[i * n + j] = Float32(1.0) if i == j else Float32(0.0)


@always_inline
def chol_lower[W: Int](a: SP, n: Int) -> Int:
    """In place: the lower Cholesky factor L of the symmetric n x n matrix at `a` (its lower triangle is read; the
    strict upper triangle is set to 0). Returns 0, or k + 1 when pivot k is not positive (module docstring)."""
    for k in range(n):
        var d = ssub(a[unsafe_offset=k * n + k], tdot[W](a.unsafe_offset(k * n), 1, a.unsafe_offset(k * n), 1, k))
        if not (d > Float32(0.0)):
            return k + 1
        var lkk = ssqrt(d)
        a[unsafe_offset=k * n + k] = lkk
        for i in range(k + 1, n):
            a[unsafe_offset=i * n + k] = sdiv(ssub(a[unsafe_offset=i * n + k], tdot[W](a.unsafe_offset(i * n), 1, a.unsafe_offset(k * n), 1, k)), lkk)
    for i in range(n):
        for j in range(i + 1, n):
            a[unsafe_offset=i * n + j] = Float32(0.0)
    return 0


@always_inline
def chol_psd[W: Int](a: SP, n: Int) -> Int:
    """In place: a lower factor L with L L' = A of the symmetric positive SEMIdefinite n x n matrix at `a` (its lower
    triangle is read; the strict upper triangle is set to 0), for the linear square-root filter's Q, R and P0
    (statespace/kalman.mojo). Returns 0, or k + 1 when the diagonal word A_kk is negative (no covariance has one).
    PINNED DECISIONS: a pivot d_k = A_kk - sum_j L_kj^2 > 0 (strict, on the flushed word) gives the column exactly
    as `chol_lower` does (so a positive definite matrix gets `chol_lower`'s words); a pivot d_k <= 0 gives a zero
    column (L_kk = L_ik = 0: the matrix is singular there, as a structural model's Q is on its lagged seasonal
    states). No jitter, no pivoting."""
    for k in range(n):
        if a[unsafe_offset=k * n + k] < Float32(0.0):
            return k + 1
    for k in range(n):
        var d = ssub(a[unsafe_offset=k * n + k], tdot[W](a.unsafe_offset(k * n), 1, a.unsafe_offset(k * n), 1, k))
        if d > Float32(0.0):
            var lkk = ssqrt(d)
            a[unsafe_offset=k * n + k] = lkk
            for i in range(k + 1, n):
                a[unsafe_offset=i * n + k] = sdiv(ssub(a[unsafe_offset=i * n + k], tdot[W](a.unsafe_offset(i * n), 1, a.unsafe_offset(k * n), 1, k)), lkk)
        else:
            for i in range(k, n):
                a[unsafe_offset=i * n + k] = Float32(0.0)
    for i in range(n):
        for j in range(i + 1, n):
            a[unsafe_offset=i * n + j] = Float32(0.0)
    return 0


# THE ONE DEPARTURE FROM THE SUBSTITUTION CELL (lane w530-t6, AGENTS.md "One body per operation", its exception): the
# triangular solves of the state-space filters (`chol_solve_cols`, `chol_forward_vec`) depart from
# cholesky/trsm_cell.mojo (one fused step per solved row, in a chain): each row's sum of products is one `tdot`, the
# pinned W-lane tree of statespace/arith.mojo, then one subtraction and one division. They run once per time step of
# every filter, a thread per series on the device, and the tree takes log2 W dependent adds where the chain takes k,
# so the filters keep it; the order is pinned and the same on every column. statespace/checks/kalman_suite.mojo
# `check_solve_matches_trsm_cell` compares them with the cell's host solve to float32 tolerance.
@always_inline
def chol_solve_cols[W: Int](l: SP, n: Int, b: SP, cols: Int):
    """In place: b (n x cols, row-major) := A^{-1} b for A = L L' (L at `l`, lower). Column by column: the forward
    solve L y = b, then the backward solve L' x = y; each inner sum is a `tdot` over the solved rows."""
    for c in range(cols):
        for k in range(n):
            var s = tdot[W](l.unsafe_offset(k * n), 1, b.unsafe_offset(c), cols, k)
            b[unsafe_offset=k * cols + c] = sdiv(ssub(b[unsafe_offset=k * cols + c], s), l[unsafe_offset=k * n + k])
        var kb = n - 1
        while kb >= 0:
            var s = tdot[W](l.unsafe_offset((kb + 1) * n).unsafe_offset(kb), n, b.unsafe_offset((kb + 1) * cols).unsafe_offset(c), cols, n - 1 - kb)
            b[unsafe_offset=kb * cols + c] = sdiv(ssub(b[unsafe_offset=kb * cols + c], s), l[unsafe_offset=kb * n + kb])
            kb -= 1


@always_inline
def chol_forward_vec[W: Int](l: SP, n: Int, v: SP, dst: SP):
    """dst = L^{-1} v (forward solve, L lower at `l`)."""
    for k in range(n):
        var s = tdot[W](l.unsafe_offset(k * n), 1, dst, 1, k)
        dst[unsafe_offset=k] = sdiv(ssub(sload(v, k), s), l[unsafe_offset=k * n + k])


@always_inline
def gj_inverse[W: Int](a: SP, n: Int, aug: SP, dst: SP) -> Int:
    """dst = A^{-1} for the n x n matrix at `a`, by Gauss-Jordan elimination with partial pivoting over the
    n x 2n words at `aug` (workspace). Returns 0, or k + 1 when column k has no nonzero pivot (module docstring).
    Elimination: the pivot row is divided by the pivot (every word, one pinned division each); row r then loses
    a_rk times it, word by word, for every r != k in ascending order."""
    var w2 = 2 * n
    for i in range(n):
        for j in range(n):
            aug[unsafe_offset=i * w2 + j] = sload(a, i * n + j)
            aug[unsafe_offset=i * w2 + n + j] = Float32(1.0) if i == j else Float32(0.0)
    for k in range(n):
        var best = k
        var best_abs = abs(aug[unsafe_offset=k * w2 + k])
        for r in range(k + 1, n):
            var v = abs(aug[unsafe_offset=r * w2 + k])
            if v > best_abs:
                best = r
                best_abs = v
        if not (best_abs > Float32(0.0)):
            return k + 1
        if best != k:
            for j in range(w2):
                var t = aug[unsafe_offset=k * w2 + j]
                aug[unsafe_offset=k * w2 + j] = aug[unsafe_offset=best * w2 + j]
                aug[unsafe_offset=best * w2 + j] = t
        var piv = aug[unsafe_offset=k * w2 + k]
        for j in range(w2):
            aug[unsafe_offset=k * w2 + j] = sdiv(aug[unsafe_offset=k * w2 + j], piv)
        for r in range(n):
            if r == k:
                continue
            var f = aug[unsafe_offset=r * w2 + k]
            for j in range(w2):
                aug[unsafe_offset=r * w2 + j] = ssub(aug[unsafe_offset=r * w2 + j], smul(f, aug[unsafe_offset=k * w2 + j]))
    for i in range(n):
        for j in range(n):
            dst[unsafe_offset=i * n + j] = aug[unsafe_offset=i * w2 + n + j]
    return 0


@always_inline
def mat_mul[W: Int](a: SP, b: SP, dst: SP, rows: Int, inner: Int, cols: Int):
    """dst (rows x cols) = A (rows x inner) B (inner x cols); dst must not alias a or b."""
    for i in range(rows):
        for j in range(cols):
            dst[unsafe_offset=i * cols + j] = tdot[W](a.unsafe_offset(i * inner), 1, b.unsafe_offset(j), cols, inner)


@always_inline
def sym_mul_bt_add[W: Int](a: SP, b: SP, c: SP, dst: SP, n: Int, inner: Int):
    """dst (n x n, symmetric) = A B' + C for A, B (n x inner), C (n x n): the lower triangle computed, the upper
    mirrored."""
    for i in range(n):
        for j in range(i + 1):
            dst[unsafe_offset=i * n + j] = sadd(tdot[W](a.unsafe_offset(i * inner), 1, b.unsafe_offset(j * inner), 1, inner), sload(c, i * n + j))
    mirror_lower(dst, n)


@always_inline
def tria[WT: Int](a: SP, k: Int, c: Int, v: SP):
    """The triangularization of the square-root forms: for the k x c matrix A' at `a` (row-major, k >= c, the
    TRANSPOSE of the c x k compound A), IN PLACE: rows 0 .. c - 1 of `a` become L (c x c, lower, row stride c)
    with L L' = A A'. Householder QR of A' (A' = Q R), then L = R' with every diagonal word made nonnegative.
    `v` holds k words (the reflector).
    PINNED DECISIONS: the reflector of column j is v = a_j - alpha e_j with alpha = -sqrt(|a_j|^2) when a_jj >= 0
    (+0 included) and +sqrt(|a_j|^2) when a_jj < 0; a column whose norm is 0 is left as it is (its R_jj is 0);
    R_jj < 0 negates row j of R. Every sum over the k - j rows is a `tdot[WT]` (k <= WT)."""
    for j in range(c):
        var rows = k - j
        var col = a.unsafe_offset(j * c).unsafe_offset(j)
        var nrm2 = tdot[WT](col, c, col, c, rows)
        if not (nrm2 > Float32(0.0)):
            continue
        var nrm = ssqrt(nrm2)
        var alpha = nrm if a[unsafe_offset=j * c + j] < Float32(0.0) else -nrm
        for i in range(rows):
            v[unsafe_offset=i] = a[unsafe_offset=(j + i) * c + j]
        v[unsafe_offset=0] = ssub(v[unsafe_offset=0], alpha)
        var vv = tdot[WT](v, 1, v, 1, rows)
        if vv > Float32(0.0):
            for l in range(j + 1, c):
                var dotv = tdot[WT](v, 1, a.unsafe_offset(j * c).unsafe_offset(l), c, rows)
                var tau = sdiv(smul(Float32(2.0), dotv), vv)
                for i in range(rows):
                    a[unsafe_offset=(j + i) * c + l] = ssub(a[unsafe_offset=(j + i) * c + l], smul(tau, v[unsafe_offset=i]))
        a[unsafe_offset=j * c + j] = alpha
        for i in range(1, rows):
            a[unsafe_offset=(j + i) * c + j] = Float32(0.0)
    for i in range(c):
        if a[unsafe_offset=i * c + i] < Float32(0.0):
            for j in range(i, c):
                if a[unsafe_offset=i * c + j] != Float32(0.0):
                    a[unsafe_offset=i * c + j] = -a[unsafe_offset=i * c + j]
    for i in range(c):
        for j in range(i + 1, c):
            a[unsafe_offset=j * c + i] = a[unsafe_offset=i * c + j]
            a[unsafe_offset=i * c + j] = Float32(0.0)


@always_inline
def chol_rank1(l: SP, n: Int, u: SP, downdate: Bool) -> Int:
    """In place: the lower factor L (n x n) of L L' + u u' (update) or L L' - u u' (downdate); u is overwritten.
    PINNED DECISION: each new pivot r_k^2 = L_kk^2 +- u_k^2 must be > 0 and L_kk > 0 (strict, on the flushed word);
    otherwise it stops and returns k + 1 (the caller refuses by name)."""
    for k in range(n):
        var lkk = l[unsafe_offset=k * n + k]
        if not (lkk > Float32(0.0)):
            return k + 1
        var uk2 = smul(u[unsafe_offset=k], u[unsafe_offset=k])
        var r2 = ssub(smul(lkk, lkk), uk2) if downdate else sadd(smul(lkk, lkk), uk2)
        if not (r2 > Float32(0.0)):
            return k + 1
        var r = ssqrt(r2)
        var cc = sdiv(r, lkk)
        var s = sdiv(u[unsafe_offset=k], lkk)
        l[unsafe_offset=k * n + k] = r
        for i in range(k + 1, n):
            var su = smul(s, u[unsafe_offset=i])
            var num = ssub(l[unsafe_offset=i * n + k], su) if downdate else sadd(l[unsafe_offset=i * n + k], su)
            var lik = sdiv(num, cc)
            l[unsafe_offset=i * n + k] = lik
            u[unsafe_offset=i] = ssub(smul(cc, u[unsafe_offset=i]), smul(s, lik))
    return 0


@always_inline
def lower_times_upper[W: Int](l: SP, n: Int, dst: SP):
    """dst (symmetric) = L L' for the lower n x n factor at `l`: the lower triangle computed, the upper mirrored."""
    for i in range(n):
        for j in range(i + 1):
            dst[unsafe_offset=i * n + j] = tdot[W](l.unsafe_offset(i * n), 1, l.unsafe_offset(j * n), 1, n)
    mirror_lower(dst, n)
