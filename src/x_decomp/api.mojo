# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The decomp lane's typed entries, written ONCE and instantiated for both
executors: the Python doors in the sibling shell module (`*_py[DevExec]` in
`bindings/_mojolearn_x_decomp.mojo`, `*_py[HostExec]` in
`bindings/_mojolearn_x_decomp_host.mojo`) unpack their arguments and call the
`*_run` entries here, so the GPU binding and the CPU host binding share the
address contract by construction. Every address is a host buffer the caller
owns. The IDENTICAL route flags (`IDN_*`) live here too."""
from std.memory import bitcast

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.exec_trait import Exec
from x_decomp.kit import mat_from
from x_decomp.mcd import fast_mcd, fast_mcd_groups, mcd_plan_check
from x_decomp.lda_online import lda_online_pass
from x_decomp.moves import (
    F64Ptr, accuracy, argmin_all, dsum_sq_host, gather, move_host, order_f, select_smallest,
    topn_desc,
)
from x_decomp.tsqr_core import TS_MAX_N
from x_decomp.pca_mle import mle_scratch_words, pca_mle_rank_host


def _fp(a: Int) raises -> F32Ptr:
    """A float32 host buffer from its address (the typed `_f`)."""
    if a == 0:
        raise Error("x_decomp: null float32 buffer address")
    return F32Ptr(unsafe_from_address=a)


def _ip(a: Int) raises -> I32Ptr:
    """An int32 host buffer from its address (the typed `_i`)."""
    if a == 0:
        raise Error("x_decomp: null int32 buffer address")
    return I32Ptr(unsafe_from_address=a)


def _dp(a: Int) raises -> F64Ptr:
    """A float64 host buffer from its address (the typed `_d`)."""
    if a == 0:
        raise Error("x_decomp: null float64 buffer address")
    return F64Ptr(unsafe_from_address=a)


def gemm_run[E: Exec](pa: F32Ptr, pb: F32Ptr, pc: F32Ptr, m: Int, k: Int, n: Int, ta: Bool, tb: Bool) raises -> Int:
    """`gemm_py`'s typed entry: the Int32 bound, then Exec.gemm; returns m n."""
    if m * n > 2147483647 or m * k > 2147483647 or k * n > 2147483647:
        raise Error("x_decomp: gemm exceeds the Int32 index bound")
    E.gemm(pa, pb, pc, m, k, n, ta, tb)
    return m * n


def ew_run[E: Exec](
    op: Int, pa: F32Ptr, pb: F32Ptr, lb: Int, bm: Int, pc: F32Ptr, lc: Int, cm: Int, po: F32Ptr, count: Int, d: Int,
    sv: Float32,
) raises:
    """`ew_py`'s typed entry: the row-width check, then Exec.ew."""
    if d <= 0:
        raise Error("x_decomp: ew needs a positive row width")
    E.ew(op, pa, pb, lb, bm, pc, lc, cm, po, count, d, sv)


def sqdist_run[E: Exec](
    pa: F32Ptr, pb: F32Ptr, po: F32Ptr, na: Int, nb: Int, d: Int, kind: Int, pw: Float32
) raises -> Int:
    """`sqdist_py`'s typed entry: the Int32 bound, then Exec.sqdist; returns na nb."""
    if na * nb > 2147483647:
        raise Error("x_decomp: sqdist exceeds the Int32 index bound")
    E.sqdist(pa, pb, po, na, nb, d, kind, pw)
    return na * nb


def rand_run[E: Exec](po: F32Ptr, count: Int, seed: Int, stream: Int, kind: Int) raises:
    """`rand_py`'s typed entry: seed and stream taken mod 2^32, then Exec.rand."""
    var s = UInt32(seed & 0xFFFFFFFF)
    var st = UInt32(stream & 0xFFFFFFFF)
    E.rand(po, count, s, st, kind)


def trisolve_run[E: Exec](pl: F32Ptr, pi: F32Ptr, ps: F32Ptr, pd: F32Ptr, n: Int, nrhs: Int, trans: Int) raises:
    """`trisolve_py`'s typed entry: `trisolve_serial` (x_decomp/cells.mojo)."""
    if n >= 1 << 24:
        raise Error("x_decomp: trisolve row numbers exceed float32's exact integers")
    E.trisolve(pl, pi, ps, pd, n, nrhs, trans)


# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_decomp.patch


def lu_solve_run[E: Exec](pl: F32Ptr, pp: I32Ptr, pb: F32Ptr, n: Int, nrhs: Int, trans: Int) raises:
    """`lu_solve_py`'s typed entry: the exact-integer check, then Exec.lu_solve."""
    if n >= 1 << 24:
        raise Error("x_decomp: lu_solve row numbers exceed float32's exact integers")
    E.lu_solve(pl, pp, pb, n, nrhs, trans)


def eigh_run[E: Exec](pa: F32Ptr, pw: F32Ptr, pv: F32Ptr, n: Int, uplo: Int) raises:
    """`eigh_py`'s typed entry. uplo: numpy's UPLO, 1 the lower triangle, 2
    the upper, 0 the whole matrix; mirrored by the executor (on the device)."""
    if n <= 0:
        raise Error("x_decomp: eigh needs n >= 1")
    if uplo < 0 or uplo > 2:
        raise Error("x_decomp: eigh uplo is 0, 1 (L) or 2 (U)")
    E.eigh(pa, pw, pv, n, uplo)


def lle_apply_run[E: Exec](
    pw: F32Ptr, pi: F32Ptr, pe: F32Ptr, po: F32Ptr, nq: Int, nf: Int, nn: Int, nc: Int
) raises:
    """`lle_apply_py`'s typed entry: LLE transform's out (nq x nc) = W E[idx]."""
    if nq * nc > 2147483647 or nf * nc > 2147483647 or nq * nn > 2147483647:
        raise Error("x_decomp: lle_apply exceeds the Int32 index bound")
    E.lle_apply(pw, pi, pe, po, nq, nf, nn, nc)


def lle_local_run[E: Exec](
    px: F32Ptr, pi: F32Ptr, pb: F32Ptr, method: Int, n: Int, d: Int, nn: Int, nc: Int, tol: Float32
) raises:
    """`lle_local_py`'s typed entry: LocallyLinearEmbedding's stacked factor
    (x_decomp/lle_local.mojo) after its shape checks."""
    if method < 0 or method > 2 or n < 1 or d < 1 or nn < 1 or nc < 1 or (method == 1 and nn - 1 - nc < 1):
        raise Error("x_decomp: lle_local needs method 0..2, n, d, n_neighbors, n_components >= 1 (hessian: n_neighbors > n_components + 1)")
    if n * nn * n > 2147483647 or n * nn * nn > 2147483647 or n >= 16777216:
        raise Error("x_decomp: lle_local exceeds the Int32 index bound")
    E.lle_local(px, pi, pb, method, n, d, nn, nc, tol)


def svd_run[E: Exec](pa: F32Ptr, ps: F32Ptr, pv: F32Ptr, m: Int, n: Int) raises:
    """`svd_py`'s typed entry: a tall matrix (m >= n >= 1), then Exec.svd."""
    if n <= 0 or m < n:
        raise Error("x_decomp: svd needs m >= n >= 1 (a tall matrix)")
    E.svd(pa, m, n, ps, pv)


def lasso_rows_run[E: Exec](
    pg: F32Ptr, pq: F32Ptr, pw: F32Ptr, pi: F32Ptr, n: Int, k: Int, max_iter: Int, positive: Bool, alpha: Float32,
    tol: Float32,
) raises:
    """`lasso_rows_py`'s typed entry: the n k scratch, then Exec.lasso_rows."""
    var h = List[Float32](length=n * k if n * k > 0 else 1, fill=Float32(0))
    var ph = F32Ptr(unsafe_from_address=Int(h.unsafe_ptr()))
    E.lasso_rows(pg, pq, pw, ph, pi, n, k, alpha, max_iter, tol, positive)
    _ = h^


def lu_aux_run[E: Exec](
    pl: F32Ptr, pv: I32Ptr, p1: F32Ptr, p2: F32Ptr, pd: F32Ptr, ps: F32Ptr, n: Int, clamp: Int
) raises:
    """`lu_aux_py`'s typed entry: 1 <= n < 2^24, then Exec.lu_aux."""
    if n < 1 or n >= 16777216:
        raise Error("x_decomp: lu_aux needs 1 <= n < 2^24")
    E.lu_aux(pl, pv, p1, p2, pd, ps, n, clamp)


def lars_rows_run[E: Exec](pg: F32Ptr, pq: F32Ptr, pw: F32Ptr, pn: F32Ptr, n: Int, k: Int, m: Int, nnz: Int) raises:
    """`lars_rows_py`'s typed entry: the Int32 bound, then Exec.lars_rows."""
    if n * (k * k + 7 * k) > 2147483647:
        raise Error("x_decomp: lars_rows exceeds the Int32 index bound")
    E.lars_rows(pg, pq, pw, pn, n, k, m, nnz)


def omp_rows_run[E: Exec](pg: F32Ptr, pq: F32Ptr, pw: F32Ptr, pn: F32Ptr, n: Int, k: Int, nnz: Int) raises:
    """`omp_rows_py`'s typed entry: the n (k^2 + 3 k) scratch, then Exec.omp_rows."""
    var per = k * k + 3 * k
    var s = List[Float32](length=n * per if n * per > 0 else 1, fill=Float32(0))
    var ps = F32Ptr(unsafe_from_address=Int(s.unsafe_ptr()))
    E.omp_rows(pg, pq, pw, ps, pn, n, k, nnz)
    _ = s^


def rand_gamma_run[E: Exec](po: F32Ptr, count: Int, seed: Int, stream: Int, a: Float32) raises:
    """`rand_gamma_py`'s typed entry: seed and stream mod 2^32, shape > 0 (randstreams' gamma sampler takes every
    positive shape; the bound >= 1 of the folded copy went with it, lane w530-t18)."""
    var s = UInt32(seed & 0xFFFFFFFF)
    var st = UInt32(stream & 0xFFFFFFFF)
    if not (a > Float32(0)):
        raise Error("x_decomp: the gamma sampler takes shape > 0")
    E.rand_gamma(po, count, s, st, a)


def lda_rows_run[E: Exec](
    px: F32Ptr, pw: F32Ptr, pd: F32Ptr, pe: F32Ptr, pi: F32Ptr, n: Int, k: Int, v: Int, max_iter: Int,
    prior: Float32, tol: Float32,
) raises:
    """`lda_rows_py`'s typed entry: the n (v + k) scratch, then Exec.lda_rows."""
    var s = List[Float32](length=n * (v + k) if n > 0 else 1, fill=Float32(0))
    var ps = F32Ptr(unsafe_from_address=Int(s.unsafe_ptr()))
    E.lda_rows(px, pw, pd, pe, ps, pi, n, k, v, prior, max_iter, tol)
    _ = s^


def absmax_sign_run[E: Exec](pa: F32Ptr, pd: F32Ptr, n: Int, d: Int, by_col: Bool) raises -> Int:
    """`absmax_sign_py`'s typed entry; returns d by column, else n."""
    E.absmax_sign(pa, pd, n, d, by_col)
    return d if by_col else n


def qr_r_run[E: Exec](pa: F32Ptr, pr: F32Ptr, m: Int, n: Int) raises:
    """`qr_r_py`'s typed entry: m >= n >= 1, then Exec.qr_r."""
    if n <= 0 or m < n:
        raise Error("x_decomp: qr_r needs m >= n >= 1")
    E.qr_r(pa, m, n, pr)


def tsqr_r_run[E: Exec](pa: F32Ptr, pb: F32Ptr, pr: F32Ptr, m: Int, d: Int, nrhs: Int, keep: Bool) raises -> Int:
    """`tsqr_r_py`'s typed entry: the shape checks, then Exec.tsqr_factor;
    returns the factorization's owner handle with `keep` (lane linalg-owner,
    2026-11-22: the caller carries it to XD_TSQR_Q; no process slot), else
    n = d + nrhs."""
    var n = d + nrhs
    if d < 1 or n > TS_MAX_N or m < n:
        raise Error("x_decomp: tsqr_r needs 1 <= d, d + nrhs <= " + String(TS_MAX_N) + " and m >= d + nrhs")
    if m * n > 2147483647:
        raise Error("x_decomp: tsqr_r exceeds the Int32 index bound")
    var handle = E.tsqr_factor(pa, pb, pr, m, d, nrhs, keep)
    return handle if keep else n


def r_signs_run(pr: F32Ptr, pc: F32Ptr, n: Int):
    """Lane py-runtime (2026-10-05): R's diagonal made non-negative for
    `linalg.qr` (it was Python in `_linalg_impl._qr_tsqr`). r is n x n row
    major and is rewritten: every row j whose R[j, j] < 0 is negated (an
    exact sign flip; -0.0 and NaN count as non-negative, as the Python `<`
    did). c (n x n) gets the diagonal of the signs, zeros elsewhere: Q C is
    then the matching Q. Host Mojo on every column: n^2 sign moves
    after the TSQR, no arithmetic."""
    for j in range(n):  # small-loop(n: R order, the feature count): one sign per R row
        var neg = pr[unsafe_offset=j * n + j] < 0.0
        for t in range(n):  # small-loop(n: R order, the feature count): one row of R and of C
            if neg:
                pr[unsafe_offset=j * n + t] = -pr[unsafe_offset=j * n + t]
            pc[unsafe_offset=j * n + t] = Float32(0.0)
        pc[unsafe_offset=j * n + j] = Float32(-1.0) if neg else Float32(1.0)


def rank_above_run(sv: Int, n: Int, rtol: Float64) raises -> Int:
    """Lane py-runtime round 2: how many of the n float32 singular values at
    address sv (descending, s[0] the largest) are > 0 and > s[0] * rtol, the
    product and the comparisons in binary64 as Python's
    `sum(1 for v in S.s if v > 0.0 and v > s0 * rtol)` made them
    (`_linalg_impl._svd_tall`). sv is read only when n > 0."""
    if n == 0:
        return 0
    var ps = _fp(sv)
    var t = Float64(ps[unsafe_offset=0]) * rtol
    var r = 0
    for i in range(n):  # small-loop(n: singular value count): one comparison per singular value
        var v = Float64(ps[unsafe_offset=i])
        if v > 0.0 and v > t:
            r += 1
    return r

# lane idn-dense-linalg (2026-10-04): the one-entry routes Python takes when
# `idn_flags_py` says so (both bindings; the same words as the calls they
# replace). IDENTICAL builds only: a FAST build's bits are 0
# and its routes are as they were.
# Tried 2026-10-08 (MOJOLEARN_IDN_OLS_ONE_ENTRY_OFF, the ols_one_entry "off" arm, run ge123e6f9): the old four-crossing
# OLS sequence (_column_means + _center + _ols_tsqr) is NV/AMD 2.97x/1.74x SLOWER istella, 6.17x/3.83x taxi, r2 SAME, so
# the one-entry route is the only IDENTICAL OLS route (MOJOLEARN_IDN_ALL_OFF no longer clears it); the _OFF define is
# refused. Recoverable at main 42d1e42c6; row in docs/apple-fast/EXPERIMENTS.md.
from checks.mode_policy import KERNEL_FORM_IDENTICAL as _API_IDN
comptime IDN_OLS_ONE_ENTRY = _API_IDN
# TOMBSTONE: MOJOLEARN_IDN_OLS_R_TRISOLVE (loser: noise, ols taxi/istella avg ~0.98x, bits changed) deleted 2026-10-11 by c14beeda5; code recoverable at c14beeda5^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_OLS_R_TRISOLVE.patch
# TOMBSTONE: MOJOLEARN_IDN_LU_GESV_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at c9e3c20372.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LU_GESV_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438; every IDENTICAL default kept) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at af37fc8403.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
comptime IDN_LU_GESV = _API_IDN
# lane fam-decomp (2026-10-04): LLE builds F0 = [F^ | u] in three cells and
# takes F^ X as F0 [X; 0] on every column of an IDENTICAL build (device and
# host binding alike, so the four agree), instead of downloading F, slicing
# its columns in Python and uploading F^ again.
# TOMBSTONE: MOJOLEARN_IDN_LLE_DEV_F0_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 79f4ad1e97.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LLE_DEV_F0_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438; every IDENTICAL default kept) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at af37fc8403.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
comptime IDN_LLE_DEV_F0 = _API_IDN
# lane fam-decomp (2026-10-04): the kit's `rand` draws into a device matrix
# on the GPU binding (`dev_rand_py`, the kernel `DevExec.rand` launches: the
# same Philox words) and downloads it only if Python reads it, instead of
# downloading every draw and uploading it again for the first product (NMF's
# n x k init, randomized_svd's d x l test matrix, ALS's factors, MDS's
# starts).
# TOMBSTONE: MOJOLEARN_IDN_RAND_RESIDENT_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at c47a9137eb.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_RAND_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438; every IDENTICAL default kept) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at af37fc8403.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
comptime IDN_RAND_RESIDENT = _API_IDN
# lane fam2-decomp (2026-10-04): a device-resident matrix's transpose, column
# selection and row range stay on the device (`x_decomp_dev_move`: TRANSPOSE,
# the new TAKE_COLS, TAKE_ROWS; one thread a moved value) when the result
# has at least 16,384 values, instead of downloading the operand (which then
# lives on the host) and uploading the result at its next product: NMF's
# W^T and H^T, FactorAnalysis, PLS, the svd tail's column selections, LLE.
# Copies only: the same words.
# TOMBSTONE: MOJOLEARN_IDN_RES_MOVES_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at d82ec62247.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_RES_MOVES_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438; every IDENTICAL default kept) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at af37fc8403.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
comptime IDN_RES_MOVES = _API_IDN
# lane fix-d1-decomp (2026-10-04, audit F7/B7): the decomp Python leftovers.
# IDN_NMF_L2_CELL (bit 5): NMF's coordinate descent adds l2 to H H^T's
# diagonal with one `axpy` cell against the identity mask on EVERY column of
# an IDENTICAL build (device and host binding alike), instead of a host copy
# of H H^T and a Python loop. Bits move on all four together: l2 is rounded
# to float32 and added in the cell's fused step, and an off-diagonal -0.0
# becomes +0.0.
# TOMBSTONE: MOJOLEARN_IDN_NMF_L2_CELL_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 87157c4174.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_NMF_L2_CELL_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438; every IDENTICAL default kept) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at af37fc8403.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
comptime IDN_NMF_L2_CELL = _API_IDN
# IDN_ICA_LIM_DEV (bit 6): FastICA's parallel convergence scalar
# max |abs(diag(W1 W^T)) - 1| is reduced on the device (`x_decomp_dev_maxabs`)
# and one word comes down, instead of k words and a Python max. A max is
# exact: the same value.
# TOMBSTONE: MOJOLEARN_IDN_ICA_LIM_DEV_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at b6300f1d85.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ICA_LIM_DEV_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438; every IDENTICAL default kept) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at af37fc8403.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
comptime IDN_ICA_LIM_DEV = _API_IDN
# IDN_POLAR_MAX_DEV (bit 7): varimax/quartimax `_polar`'s max |A| (it picks
# an exact power-of-two scale) is reduced on the device, one word down,
# instead of the k x k matrix and a Python max. The same value.
# TOMBSTONE: MOJOLEARN_IDN_POLAR_MAX_DEV_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 6278f49a67.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_POLAR_MAX_DEV_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438; every IDENTICAL default kept) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at af37fc8403.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
comptime IDN_POLAR_MAX_DEV = _API_IDN
# IDN_LLE_PAD_DEV (bit 8): LLE's shift-invert loop pads its resident X
# ((n - 1) x p) with a zero row on the device (PLACE_COLS + FILL0 moves),
# instead of downloading X and uploading [X; 0] twice per iteration. Copies
# only: the same words.
# TOMBSTONE: MOJOLEARN_IDN_LLE_PAD_DEV_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 4265e949c0.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LLE_PAD_DEV_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438; every IDENTICAL default kept) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at af37fc8403.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
comptime IDN_LLE_PAD_DEV = _API_IDN
#: the binding exports `x_decomp_dev_maxabs` (GPU binding) when a user is on
comptime IDN_DEV_MAXABS = IDN_ICA_LIM_DEV or IDN_POLAR_MAX_DEV


def idn_flags_run() -> Int:
    """Bit 0: LinearRegression takes `ols_tsqr_r_py`; bit 1: solve takes
    `lu_gesv_py`; bit 2: LLE builds F0 in cells (IDN_LLE_DEV_F0); bit 3: the
    kit's `rand` stays on the device (IDN_RAND_RESIDENT); bit 4: resident
    transpose / take_cols / rows (IDN_RES_MOVES); bit 5: NMF l2 by a cell
    (IDN_NMF_L2_CELL); bit 6: FastICA's limit on the device
    (IDN_ICA_LIM_DEV); bit 7: `_polar`'s max on the device
    (IDN_POLAR_MAX_DEV); bit 8: LLE's zero-row pad on the device
    (IDN_LLE_PAD_DEV); bit 9 was IDN_OLS_R_TRISOLVE (deleted 2026-10-11)."""
    var bits = 0
    comptime if IDN_NMF_L2_CELL:
        bits |= 32
    comptime if IDN_ICA_LIM_DEV:
        bits |= 64
    comptime if IDN_POLAR_MAX_DEV:
        bits |= 128
    comptime if IDN_LLE_PAD_DEV:
        bits |= 256
    comptime if IDN_RES_MOVES:
        bits |= 16
    comptime if IDN_RAND_RESIDENT:
        bits |= 8
    comptime if IDN_LLE_DEV_F0:
        bits |= 4
    comptime if IDN_OLS_ONE_ENTRY:
        bits |= 1
    comptime if IDN_LU_GESV:
        bits |= 2
    return bits


def ols_tsqr_r_run[E: Exec](
    pa: F32Ptr, pb: F32Ptr, pr: F32Ptr, pm: F32Ptr, ya: Int, m: Int, d: Int
) raises -> Int:
    """`ols_tsqr_r_py`'s typed entry: r ((d + 1) x (d + 1)) = R of the
    blocked TSQR of [a - mu | b - ymean], ymean (float64 [1]) at address ya;
    returns n = d + 1."""
    var n = d + 1
    if d < 1 or n > TS_MAX_N or m < n:
        raise Error("x_decomp: ols_tsqr_r needs 1 <= d, d + 1 <= " + String(TS_MAX_N) + " and m >= d + 1")
    if m * n > 2147483647:
        raise Error("x_decomp: ols_tsqr_r exceeds the Int32 index bound")
    if ya == 0:
        raise Error("x_decomp: null float64 buffer address")
    var py = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=ya)
    E.ols_tsqr_factor(pa, pb, pr, pm, py, m, d)
    return n


# TOMBSTONE: MOJOLEARN_IDN_OLS_R_TRISOLVE (loser: noise, ols taxi/istella avg ~0.98x, bits changed) deleted 2026-10-11 by c14beeda5; code recoverable at c14beeda5^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_OLS_R_TRISOLVE.patch


def lu_gesv_run[E: Exec](pa: F32Ptr, pb: F32Ptr, pi: F32Ptr, n: Int, nrhs: Int) raises:
    """`lu_gesv_py`'s typed entry: the exact-integer check, then Exec.lu_gesv."""
    if n >= 1 << 24:
        raise Error("x_decomp: lu_gesv row numbers exceed float32's exact integers")
    E.lu_gesv(pa, pb, pi, n, nrhs)


def tsqr_q_run[E: Exec](handle: Int, pc: F32Ptr, pq: F32Ptr, m: Int, n: Int, k: Int) raises:
    """`tsqr_q_py`'s typed entry: the Int32 bound, then Exec.tsqr_apply over
    the owner `handle` (XD_TSQR_R's keep result), which it frees."""
    if k > 0 and m * k > 2147483647:
        E.tsqr_apply(handle, pc, pq, m, n, 0)
        raise Error("x_decomp: tsqr_q exceeds the Int32 index bound")
    E.tsqr_apply(handle, pc, pq, m, n, k)


def geqrf_run[E: Exec](pa: F32Ptr, pt: F32Ptr, m: Int, n: Int) raises -> Int:
    """`geqrf_py`'s typed entry; returns min(m, n)."""
    if m <= 0 or n <= 0:
        raise Error("x_decomp: geqrf needs m, n >= 1")
    E.geqrf(pa, pt, m, n)
    return m if m < n else n


def orgqr_run[E: Exec](ph: F32Ptr, pt: F32Ptr, pq: F32Ptr, m: Int, n: Int, kk: Int, qc: Int) raises:
    """`orgqr_py`'s typed entry: the shape checks, then Exec.orgqr."""
    if m <= 0 or n <= 0 or kk > m or kk > n or qc > m or qc <= 0:
        raise Error("x_decomp: orgqr needs 1 <= qc <= m and kk <= min(m, n)")
    E.orgqr(ph, pt, pq, m, n, kk, qc)


def mcd_run[E: Exec](px: F32Ptr, pl: F32Ptr, pc: F32Ptr, ps: F32Ptr, pd: F32Ptr, q: List[Int]) raises -> Int:
    """`mcd_py`'s typed entry: MinCovDet's fast_mcd (x_decomp/mcd.mojo) after
    the plan check. Returns the searches whose determinant rose."""
    mcd_plan_check(q)
    return fast_mcd[E](mat_from(px, q[0], q[1]), q, pl, pc, ps, pd)


def mcd_groups_run[E: Exec](px: F32Ptr, pl: F32Ptr, pc: F32Ptr, q: List[Int], groups: Int) raises -> Int:
    """`fast_mcd_groups` after the plan check: the locations (groups x d) at
    pl, the covariances (groups x d x d) at pc. Returns as `mcd_run`."""
    mcd_plan_check(q)
    var d = q[1]
    var locs = List[Float32](length=groups * d, fill=Float32(0))
    var covs = List[Float32](length=groups * d * d, fill=Float32(0))
    var rose = fast_mcd_groups[E](px, q, groups, locs, covs)
    for i in range(len(locs)):  # small-loop(one location a run)
        pl.unsafe_store(i, locs[i])
    for i in range(len(covs)):  # small-loop(one d x d answer a run)
        pc.unsafe_store(i, covs[i])
    return rose


def lda_online_run[E: Exec](
    px: F32Ptr, pc: F32Ptr, pe: F32Ptr, n: Int, v: Int, nc: Int, bs: Int, mdi: Int, seed: Int, draw: Int, nbi: Int,
    fv: List[Float64],
) raises -> Tuple[Int, Int]:
    """`lda_online_py`'s typed entry: one online LDA pass
    (x_decomp/lda_online.mojo), comps and exp_dir (nc x v) written back;
    fv = [doc_topic_prior, topic_word_prior, learning_offset,
    learning_decay, mean_change_tol, total_samples]. Returns (draw,
    n_batch_iter)."""
    if bs < 1 or v < 1 or nc < 1 or n * v > 2147483647 or nc * v > 2147483647:
        raise Error("x_decomp: lda_online shape out of range")
    var dr = draw
    var nb = nbi
    var X = mat_from(px, n, v)
    var C = mat_from(pc, nc, v)
    var ED = mat_from(pe, nc, v)
    lda_online_pass[E](X, C, ED, bs, mdi, seed, dr, nb, fv[0], fv[1], fv[2], fv[3], fv[4], fv[5])
    for i in range(nc * v):
        pc.unsafe_store(i, C.d[i])
        pe.unsafe_store(i, ED.d[i])
    return (dr, nb)


def gather_run(ps: F32Ptr, pi: I32Ptr, n: Int, pd: F32Ptr) raises:
    """`gather_py`'s typed entry: dst[a] = src[idx[a]] for a < n."""
    if n < 0:
        raise Error("x_decomp: negative gather count")
    gather(ps, pi, n, pd)


def move_run(
    op: Int, ps: F32Ptr, pi: F32Ptr, pd: F32Ptr, count: Int, a1: Int, a2: Int, a3: Int, ist: Int, ioff: Int,
    nsrc: Int, ndst: Int, nidx: Int,
) raises:
    """`move_py`'s typed entry: take_rows' index-list bound, then `move_host`."""
    if op == 0 and count > 0 and (count - 1) // max(a1, 1) * ist + ioff >= nidx:
        raise Error("x_decomp: take_rows reads past its index list")
    move_host(op, ps, pi, pd, count, a1, a2, a3, ist, ioff, nsrc, ndst)


def dsum_sq_run(xa: Int, n: Int) raises -> Float64:
    """`dsum_sq_py`'s typed entry: the binary64 sum of squares of n float32
    values at address xa (read only when n > 0)."""
    if n <= 0:
        return Float64(0)
    var px = _fp(xa)
    var t = dsum_sq_host(px, n)
    return bitcast[DType.float64](t)


def order_f_run(xa: Int, n: Int, da: Int) raises:
    """`order_f_py`'s typed entry; the buffers are read only when n > 0."""
    if n > 0:
        order_f(_fp(xa), n, _fp(da))


def select_smallest_run(xa: Int, m: Int, h: Int, sa: Int, ma: Int) raises:
    """`select_smallest_py`'s typed entry; the buffers are read only when m > 0."""
    if m > 0:
        select_smallest(_fp(xa), m, h, _fp(sa), _ip(ma))


def argmin_all_run(xa: Int, n: Int, da: Int) raises -> Int:
    """`argmin_all_py`'s typed entry; 0 when n <= 0."""
    if n <= 0:
        return 0
    return argmin_all(_fp(xa), n, _fp(da))


def accuracy_run(ya: Int, pa: Int, wa: Int, n: Int) raises -> Tuple[Float64, Float64]:
    """`accuracy_py`'s typed entry: (matches, total); wa = 0 unweighted."""
    var weighted = wa != 0
    if n <= 0:
        return (Float64(0), Float64(0))
    var pw = _dp(wa) if weighted else _dp(ya)
    var r = accuracy(_dp(ya), _ip(pa), pw, weighted, n)
    return r


def pca_mle_rank_host_run(spa: Int, d: Int, n: Int) raises -> Int:
    """`pca_mle_rank_host_py`'s typed entry: the Minka MLE rank (0 when d < 2)."""
    if d < 2:
        return 0
    var scratch = List[Float32](length=mle_scratch_words(d), fill=Float32(0))
    var r = pca_mle_rank_host(_fp(spa), d, n, F32Ptr(unsafe_from_address=Int(scratch.unsafe_ptr())))
    _ = scratch^
    return r


def topn_desc_run(xa: Int, m: Int, ska: Int, n: Int, da: Int) raises -> Int:
    """`topn_desc_py`'s typed entry: the n best positions by (-x, index),
    skipping the nonzero entries of the row at ska (0: none); their count."""
    if m == 0 or n == 0:
        return 0
    var has = ska != 0
    var px = _fp(xa)
    var ps = _fp(ska) if has else px
    return topn_desc(px, m, ps, has, n, _ip(da))
