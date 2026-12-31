# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two executors of the decomp lane's cells: `x_decomp/device.mojo`
(`DevExec`, one thread per output on the GPU) and `x_decomp/host.mojo`
(`HostExec`, the same cell in a host loop). Every pointer is a HOST address
the Python caller owns; the device executor uploads, launches and downloads."""
from x_decomp.cells import F32Ptr, I32Ptr


trait Exec:
    @staticmethod
    def classical_centered_gram(x: F32Ptr, means: F32Ptr, output: F32Ptr, n: Int, d: Int) raises:
        ...

    @staticmethod
    def classical_contrast(y: F32Ptr, gx: F32Ptr, gp: F32Ptr, count: Int, fun: Int, alpha: Float32) raises:
        ...

    @staticmethod
    def gemm(a: F32Ptr, b: F32Ptr, c: F32Ptr, m: Int, k: Int, n: Int, ta: Bool, tb: Bool) raises:
        ...

    @staticmethod
    def ew(
        op: Int, a: F32Ptr, b: F32Ptr, lb: Int, bm: Int, c: F32Ptr, lc: Int, cm: Int,
        dst: F32Ptr, count: Int, d: Int, s: Float32,
    ) raises:
        ...

    @staticmethod
    def colsum(a: F32Ptr, dst: F32Ptr, n: Int, d: Int) raises:
        ...

    @staticmethod
    def rowsum(a: F32Ptr, dst: F32Ptr, n: Int, d: Int) raises:
        ...

    @staticmethod
    def norm_reduce(x: F32Ptr, dst: F32Ptr, outer: Int, length: Int, inner: Int, kind: Int, p: Float32) raises:
        # lane w530-t13: XD_NORM, x_decomp/norm_cell.mojo (linalg.norm, linalg.cond)
        ...

    @staticmethod
    def pivot_order(x: F32Ptr, order: I32Ptr, m: Int, n: Int, parts: Int, steps: Int, tolerance: Float32) raises:
        # lane w844: XD_PIVOT_ORDER, x_decomp/pivot_order.mojo (linalg.qr's and qr_multiply's pivoting)
        ...

    @staticmethod
    def sqdist(a: F32Ptr, b: F32Ptr, dst: F32Ptr, na: Int, nb: Int, d: Int, kind: Int = 0, pw: Float32 = Float32(2)) raises:
        ...

    @staticmethod
    def rand(dst: F32Ptr, count: Int, seed: UInt32, stream: UInt32, kind: Int) raises:
        ...

    @staticmethod
    def lu(a: F32Ptr, piv: I32Ptr, info: F32Ptr, n: Int) raises:
        ...

    @staticmethod
    def lu_solve(lu: F32Ptr, piv: I32Ptr, b: F32Ptr, n: Int, nrhs: Int, trans: Int = 0) raises:
        ...

    @staticmethod
    def trisolve(lu: F32Ptr, idx: F32Ptr, src: F32Ptr, dst: F32Ptr, n: Int, nrhs: Int, trans: Int) raises:
        ...

    @staticmethod
    def knn_select(dmat: F32Ptr, dist: F32Ptr, idx: F32Ptr, n: Int, m: Int, k: Int, exclude_self: Int) raises:
        ...

    @staticmethod
    def chol(a: F32Ptr, info: F32Ptr, n: Int) raises:
        ...

    # TOMBSTONE: MOJOLEARN_IDN_MCD_CHOL (LOSER on quality, ab1 2026-11-18) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e. (Exec.chol_inv, its only reader)

    @staticmethod
    def eigh(a: F32Ptr, w: F32Ptr, v: F32Ptr, n: Int, uplo: Int) raises:
        ...

    @staticmethod
    def eigh_batch(a: F32Ptr, w: F32Ptr, v: F32Ptr, batch: Int, n: Int) raises:
        ...

    @staticmethod
    def lle_apply(wb: F32Ptr, idx: F32Ptr, emb: F32Ptr, dst: F32Ptr, nq: Int, nf: Int, nn: Int, nc: Int) raises:
        ...

    @staticmethod
    def lle_local(
        x: F32Ptr, idx: F32Ptr, bmat: F32Ptr, method: Int, n: Int, d: Int, nn: Int, nc: Int, tol: Float32
    ) raises:
        ...

    @staticmethod
    def cd_rows(w: F32Ptr, hht: F32Ptr, xht: F32Ptr, perm: I32Ptr, viol: F32Ptr, n: Int, k: Int) raises:
        ...

    @staticmethod
    def orth(a: F32Ptr, m: Int, l: Int) raises:
        ...

    @staticmethod
    def orth_diag(a: F32Ptr, m: Int, l: Int, diag: F32Ptr) raises:
        ...

    @staticmethod
    def svd(a: F32Ptr, m: Int, n: Int, s: F32Ptr, v: F32Ptr) raises:
        ...

    @staticmethod
    def lasso_rows(
        g: F32Ptr, q: F32Ptr, w: F32Ptr, h: F32Ptr, its: F32Ptr, n: Int, k: Int, alpha: Float32,
        max_iter: Int, tol: Float32, positive: Bool,
    ) raises:
        ...

    @staticmethod
    def lu_aux(
        lu: F32Ptr, piv: I32Ptr, pm: F32Ptr, im: F32Ptr, diag: F32Ptr, stats: F32Ptr, n: Int, clamp: Int
    ) raises:
        ...

    @staticmethod
    def lars_rows(g: F32Ptr, q: F32Ptr, w: F32Ptr, na: F32Ptr, n: Int, k: Int, m: Int, nnz: Int) raises:
        ...

    @staticmethod
    def omp_rows(g: F32Ptr, q: F32Ptr, w: F32Ptr, s: F32Ptr, na: F32Ptr, n: Int, k: Int, nnz: Int) raises:
        ...

    @staticmethod
    def rand_gamma(dst: F32Ptr, count: Int, seed: UInt32, stream: UInt32, shape: Float32) raises:
        ...

    @staticmethod
    def lda_rows(
        x: F32Ptr, ew: F32Ptr, d: F32Ptr, e: F32Ptr, s: F32Ptr, its: F32Ptr, n: Int, k: Int, v: Int,
        prior: Float32, max_iter: Int, tol: Float32,
    ) raises:
        ...

    @staticmethod
    def dijkstra_rows(w: F32Ptr, dist: F32Ptr, reached: F32Ptr, n: Int) raises:
        ...

    @staticmethod
    def barycenter_rows(
        x: F32Ptr, y: F32Ptr, nbr: F32Ptr, wt: F32Ptr, flags: F32Ptr, n: Int, ny: Int, d: Int, k: Int, reg: Float32
    ) raises:
        ...

    @staticmethod
    def als_rows(c: F32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, flags: F32Ptr, n: Int, m: Int, f: Int, reg: Float32) raises:
        ...

    @staticmethod
    def absmax_sign(a: F32Ptr, dst: F32Ptr, n: Int, d: Int, by_col: Bool) raises:
        ...

    @staticmethod
    def qr_r(a: F32Ptr, m: Int, n: Int, r: F32Ptr) raises:
        ...

    @staticmethod
    def geqrf(a: F32Ptr, tau: F32Ptr, m: Int, n: Int) raises:
        ...

    @staticmethod
    def orgqr(h: F32Ptr, tau: F32Ptr, q: F32Ptr, m: Int, n: Int, kk: Int, qc: Int) raises:
        ...

    @staticmethod
    def als_cg_rows(c: F32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, steps: F32Ptr, n: Int, m: Int, f: Int, reg: Float32, cg: Int) raises:
        ...

    @staticmethod
    def tsqr_factor(a: F32Ptr, b: F32Ptr, r: F32Ptr, m: Int, d: Int, nrhs: Int, keep: Bool) raises -> Int:
        """R (n x n, n = d + nrhs) of [a | b] by the blocked TSQR
        (x_decomp/tsqr_core.mojo). With `keep` the factorization moves into
        a native owner whose handle is returned for one `tsqr_apply`
        (0 without `keep`); no process-wide state holds it."""
        ...

    @staticmethod
    def tsqr_apply(handle: Int, c: F32Ptr, q: F32Ptr, m: Int, n: Int, k: Int) raises:
        """q (m x k) = Q c for the factorization `handle` owns, then the
        owner is freed (k == 0: only freed)."""
        ...

    @staticmethod
    def ols_tsqr_factor(
        a: F32Ptr, b: F32Ptr, r: F32Ptr, mu: F32Ptr, ymean: MutPointer[UInt64, MutAnyOrigin], m: Int, d: Int
    ) raises:
        """R ((d + 1) x (d + 1)) of the blocked TSQR of [a - mu | b - ymean]
        (a m x d, b m): mu (float32 [d]) the column means of a, each the exact
        column sum over m rounded once to binary64 then to float32; ymean
        (binary64 bits [1]) b's mean, subtracted as its float32 rounding;
        every difference `center_cell` (glm/impl/center_items.mojo)."""
        ...

    # TOMBSTONE: MOJOLEARN_IDN_OLS_R_TRISOLVE (loser: noise, ols taxi/istella avg ~0.98x, bits changed) deleted 2026-10-11 by c14beeda5; code recoverable at c14beeda5^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_OLS_R_TRISOLVE.patch

    @staticmethod
    def lu_gesv(a: F32Ptr, b: F32Ptr, info: F32Ptr, n: Int, nrhs: Int) raises:
        """b (n x nrhs) = `lu_solve(lu(a), b)` with trans 0; a is only read,
        info (1) as `lu` writes it."""
        ...

    @staticmethod
    def vendor() -> String:
        ...
