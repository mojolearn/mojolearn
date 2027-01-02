# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The math of the pharmacometric simulation diagnostics, written ONCE (AGENTS.md "One body per operation"):
every device kernel of pmx/device.mojo and every host task of pmx/host.mojo calls these bodies, so the host
column and every vendor run the same operations in the same order.

Every operation is one of the certified identity seams of checks/numerics.mojo: `_nd_add` / `_nd_sub` (one IEEE
add, flushed), `_nd_mul` (`identical_mul`, never fused into the following add), `_nd_div` (`identical_div`),
`identical_sqrt`, `identical_log`, `identical_exp`, `identical_ndtri` (AS 241 PPND7), `identical_ndtr`. Float32
only (the GPU rule; Apple has no float64), except the summary tests' t and chi-square tails, which are the one tail body
over binary64 words (core/tails_d64.mojo; soft binary64 in an Apple kernel). A NaN that is a RESULT (an empty bin, a censored quantile, a refused
statistic) is the stored canonical word 0x7FC00000 (`_nd_nan`), never a computed one.

THE QUANTILE is R's type 7 (NumPy's 'linear', the vpc R package's and PsN's default): over n sorted values,
h = (n - 1) p, j = floor(h), q = x[j] + (h - j) (x[j + 1] - x[j]); a censored value is -inf (below the LLOQ) or
+inf (above the ULOQ) and a quantile that touches one is NaN (the vpc package's `quantile_cens`).
"""
from std.memory import bitcast
from checks.numerics import (
    ftz, identical_ndtri, identical_ndtr, identical_log, identical_exp, identical_sqrt,
    _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_nan, _nd_inf,
)
from core.philox4x32 import philox4x32_10
from core.pinned_scalar import pk_finite as pmx_is_finite
from core.segmented_sort import float_to_sortable
from core.d64_words import dfrom_int, dfrom_f32
from core.special_d64 import sd_round_f32
from core.tails_d64 import d_student_sf2, d_chdtr  # lanes w530-t1 / w530-t2: the one tail body (the summary tests)
from core.width_words import uge, ult, uneg
from pkpd.width_steps import WPtr, oa, oint, om, oq, os, osqrt
from cholesky.trsm_cell import trsm_term, trsm_pivot  # lane w530-t6: the one substitution cell (pmx_forward_solve)

comptime PF = MutPointer[Float32, MutAnyOrigin]
comptime PI = MutPointer[Int32, MutAnyOrigin]
comptime PU = MutPointer[UInt32, MutAnyOrigin]

# The decorrelation methods of `npde` (the npde R package's `decorr.method`).
comptime PMX_DECORR_CHOLESKY = 0
comptime PMX_DECORR_INVERSE = 1

# The largest subject (observations) the per-subject decorrelation takes: its scratch is 2 n^2 + 3 n words.
comptime PMX_MAX_SUBJECT_OBS = 1024
# Cyclic Jacobi sweeps of the "inverse" decorrelation (it stops earlier when the off-diagonal mass is negligible).
comptime PMX_JACOBI_SWEEPS = 60

# Status words a kernel writes into its flag slot (0: fine). The door turns a nonzero word into the error text.
comptime PMX_OK = 0
comptime PMX_ERR_NONFINITE = 1
comptime PMX_ERR_NOT_PD = 2
comptime PMX_ERR_PRED_LB = 3
comptime PMX_ERR_SUBJECT_SIZE = 4
comptime PMX_ERR_STRATUM = 5


# THE ELEMENT BODIES (lane devices-gaps-a, 2026-11-29). Each loop of the decorrelation below whose iterations are
# independent computes its element through one of these bodies: the per-subject unit (`pmx_npde_subject`, one
# thread or one host task per subject) walks them in order, and the device's block form for a large subject
# (pmx/device.mojo `pmx_npde_subject_block`, the threads of one block over a subject's elements) calls the same
# bodies with the same folds inside, so both forms write the same words.


@always_inline
def pmx_chol_pivot(a: PF, ld: Int, j: Int) -> Float32:
    """Column j's pivot before its square root: a_jj less the squares of row j's finished columns, ascending."""
    var d = a.unsafe_load(j * ld + j)
    for k in range(j):  # small-loop(over the finished columns)
        var l = a.unsafe_load(j * ld + k)
        d = _nd_sub(d, _nd_mul(l, l))
    return d


@always_inline
def pmx_chol_below(a: PF, ld: Int, i: Int, j: Int, s: Float32) -> Float32:
    """L_ij (i > j) of column j with pivot s: (a_ij less the products of rows i and j's finished columns) / s: the
    factorization's triangular solve, on the one substitution cell (cholesky/trsm_cell.mojo, as the Cholesky
    estimator's panel solve; lane w530-t6: was `_nd_sub(v, _nd_mul(..))`: bits change, every column)."""
    var v = ftz(a.unsafe_load(i * ld + j))
    for k in range(j):  # small-loop(over the finished columns)
        v = trsm_term(a.unsafe_load(i * ld + k), a.unsafe_load(j * ld + k), v)
    return trsm_pivot(v, s)


@always_inline
def pmx_cholesky(a: PF, n: Int, ld: Int) -> Bool:
    """In place: the lower triangle of the symmetric n x n matrix at `a` (leading dimension `ld`) becomes its
    Cholesky factor L (A = L L^T), column by column, every inner fold ascending. False when a pivot is not
    positive (the matrix is not positive definite); the strict upper triangle is not read or written."""
    for j in range(n):  # small-loop(over the columns of one small matrix)
        var d = pmx_chol_pivot(a, ld, j)
        if not (d > Float32(0)) or not pmx_is_finite(d):
            return False
        var s = ftz(identical_sqrt(d))
        a.unsafe_store(j * ld + j, s)
        for i in range(j + 1, n):  # small-loop(over the rows below the pivot)
            a.unsafe_store(i * ld + j, pmx_chol_below(a, ld, i, j, s))
    return True


@always_inline
def pmx_forward_solve(l: PF, n: Int, ld: Int, v: PF):
    """In place: v <- L^-1 v, L the lower factor at `l` (leading dimension `ld`). Each step and pivot is the one
    substitution cell (cholesky/trsm_cell.mojo; lane w530-t6: was `_nd_sub(acc, _nd_mul(l, v))`, a rounded product
    then a rounded subtraction with five flushes: bits change, the same on every column)."""
    for i in range(n):  # small-loop(over the rows of one small system)
        var acc = ftz(v.unsafe_load(i))
        for k in range(i):  # small-loop(over the solved components)
            acc = trsm_term(l.unsafe_load(i * ld + k), v.unsafe_load(k), acc)
        v.unsafe_store(i, trsm_pivot(acc, l.unsafe_load(i * ld + i)))


@always_inline
def pmx_matvec_row(w: PF, n: Int, ld: Int, v: PF, i: Int) -> Float32:
    """Row i of W v, folded in ascending order."""
    var acc = Float32(0)
    for k in range(n):  # small-loop(over the columns)
        acc = _nd_add(acc, _nd_mul(w.unsafe_load(i * ld + k), v.unsafe_load(k)))
    return acc


@always_inline
def pmx_matvec(w: PF, n: Int, ld: Int, v: PF, dst: PF):
    """dst = W v for the full n x n matrix at `w`, each row folded in ascending order."""
    for i in range(n):  # small-loop(over the rows of one small matrix)
        dst.unsafe_store(i, pmx_matvec_row(w, n, ld, v, i))


# THE ROTATIONS ARE WRITTEN OVER THE WORD W (lane S10e, 2027-01-02): float32, whose operations are the seams named above, or a binary64 number in 64 bits
# (optimize/lsq_lsmr_body.mojo `plane_step`, whose 2 x 2 matrix is a float64 solve's there).


@always_inline
def pmx_jacobi_init[W: DType](a: WPtr[W], p: WPtr[W], ld: Int, i: Int, j: Int):
    """Element (i, j) of the Jacobi start: P = I, and the lower triangle of A mirrored from the upper."""
    p.unsafe_store(i * ld + j, oint[W](1) if i == j else oint[W](0))
    if j < i:
        a.unsafe_store(i * ld + j, a.unsafe_load(j * ld + i))


@always_inline
def pmx_jacobi_converged(a: PF, n: Int, ld: Int) -> Bool:
    """The sweep test: the off-diagonal sum of squares at most 1e-12 of the diagonal's (row order folds)."""
    var off = Float32(0)
    var diag = Float32(0)
    for i in range(n):  # small-loop(over the rows)
        var aii = a.unsafe_load(i * ld + i)
        diag = _nd_add(diag, _nd_mul(aii, aii))
        for j in range(i + 1, n):  # small-loop(over the upper row)
            var aij = a.unsafe_load(i * ld + j)
            off = _nd_add(off, _nd_mul(aij, aij))
    return not (off > _nd_mul(Float32(1e-12), diag))


@always_inline
def pmx_jacobi_cs[W: DType](app: Scalar[W], aqq: Scalar[W], apq: Scalar[W]) -> Tuple[Scalar[W], Scalar[W]]:
    """The rotation (c, s) that zeroes a_pq (apq != 0)."""
    var one = oint[W](1)
    var theta = oq(os(aqq, app), om(oint[W](2), apq))
    var at = theta if uge(theta, oint[W](0)) else uneg(theta)
    var t = oq(one, oa(at, osqrt(oa(om(theta, theta), one))))
    if ult(theta, oint[W](0)):
        t = uneg(t)
    var c = oq(one, osqrt(oa(om(t, t), one)))
    return (c, om(t, c))


@always_inline
def pmx_rotate_cols[W: DType](a: WPtr[W], ld: Int, k: Int, pp: Int, qq: Int, c: Scalar[W], s: Scalar[W]):
    """Row k's entries in columns pp and qq rotated (A's column update, and every eigenvector update)."""
    var akp = a.unsafe_load(k * ld + pp)
    var akq = a.unsafe_load(k * ld + qq)
    a.unsafe_store(k * ld + pp, os(om(c, akp), om(s, akq)))
    a.unsafe_store(k * ld + qq, oa(om(s, akp), om(c, akq)))


@always_inline
def pmx_rotate_rows[W: DType](a: WPtr[W], ld: Int, k: Int, pp: Int, qq: Int, c: Scalar[W], s: Scalar[W]):
    """Column k's entries in rows pp and qq rotated (A's row update, after its column update)."""
    var apk = a.unsafe_load(pp * ld + k)
    var aqk = a.unsafe_load(qq * ld + k)
    a.unsafe_store(pp * ld + k, os(om(c, apk), om(s, aqk)))
    a.unsafe_store(qq * ld + k, oa(om(s, apk), om(c, aqk)))


@always_inline
def pmx_isqrt_entry(p: PF, lam: PF, n: Int, ld: Int, i: Int, j: Int) -> Float32:
    """Entry (i, j) of P diag(lam) P^T, the eigenpairs folded ascending."""
    var acc = Float32(0)
    for k in range(n):  # small-loop(over the eigenpairs, ascending)
        acc = _nd_add(acc, _nd_mul(_nd_mul(p.unsafe_load(i * ld + k), lam.unsafe_load(k)), p.unsafe_load(j * ld + k)))
    return acc


@always_inline
def pmx_inverse_sqrt(a: PF, p: PF, lam: PF, n: Int, ld: Int) -> Bool:
    """In place: the symmetric positive definite n x n matrix at `a` becomes A^(-1/2) = P diag(l^-1/2) P^T, the
    eigen-decomposition by cyclic Jacobi rotations (pairs (p, q) in row order, at most PMX_JACOBI_SWEEPS sweeps,
    stopping when the off-diagonal sum of squares is at most 1e-12 of the diagonal's). `p` (n x n, ld) and `lam`
    (n) are scratch. False when an eigenvalue is not positive."""
    for i in range(n):  # small-loop(over the rows of one small matrix)
        for j in range(n):  # small-loop(over the columns)
            pmx_jacobi_init(a, p, ld, i, j)
    for _ in range(PMX_JACOBI_SWEEPS):  # small-loop(over a fixed cap of Jacobi sweeps)
        if pmx_jacobi_converged(a, n, ld):
            break
        for pp in range(n - 1):  # small-loop(over the rotation pairs, row order)
            for qq in range(pp + 1, n):  # small-loop(over the rotation pairs, row order)
                var apq = a.unsafe_load(pp * ld + qq)
                if apq == Float32(0):
                    continue
                var cs = pmx_jacobi_cs(a.unsafe_load(pp * ld + pp), a.unsafe_load(qq * ld + qq), apq)
                var c = cs[0]
                var s = cs[1]
                for k in range(n):  # small-loop(over one rotation's columns)
                    pmx_rotate_cols(a, ld, k, pp, qq, c, s)
                for k in range(n):  # small-loop(over one rotation's rows)
                    pmx_rotate_rows(a, ld, k, pp, qq, c, s)
                for k in range(n):  # small-loop(over one rotation of the eigenvectors)
                    pmx_rotate_cols(p, ld, k, pp, qq, c, s)
    for i in range(n):  # small-loop(over the eigenvalues)
        var l = a.unsafe_load(i * ld + i)
        if not (l > Float32(0)) or not pmx_is_finite(l):
            return False
        lam.unsafe_store(i, _nd_div(Float32(1), ftz(identical_sqrt(l))))
    for i in range(n):  # small-loop(over the rows of the result)
        for j in range(n):  # small-loop(over the columns)
            a.unsafe_store(i * ld + j, pmx_isqrt_entry(p, lam, n, ld, i, j))
    return True


# ---------------------------------------------------------------------------------------------- quantiles ----


@always_inline
def pmx_order_key(x: Float32) -> UInt32:
    """The ascending sort key of a float32 (CUB's twiddle; -inf first, +inf last, NaN after +inf)."""
    return float_to_sortable(bitcast[DType.uint32](x))


@always_inline
def pmx_type7_position(n: Int, prob: Float32) -> Tuple[Int, Float32]:
    """(j, h - j) of type 7 over n >= 1 sorted values."""
    var h = _nd_mul(Float32(n - 1), prob)
    var j = Int(h)
    if j > n - 1:
        j = n - 1
    if j < 0:
        j = 0
    return (j, _nd_sub(h, Float32(j)))


@always_inline
def pmx_type7_value(lo: Float32, hi: Float32, frac: Float32) -> Float32:
    """x[j] + frac (x[j + 1] - x[j]); NaN (the canonical word) when the result touches a censored value."""
    if not pmx_is_finite(lo) or (frac != Float32(0) and not pmx_is_finite(hi)):
        return _nd_nan()
    if frac == Float32(0) or lo == hi:
        return lo
    return _nd_add(lo, _nd_mul(frac, _nd_sub(hi, lo)))


@always_inline
def pmx_censor(y: Float32, lloq: Float32, uloq: Float32) -> Float32:
    """-inf below `lloq`, +inf above `uloq`, else y (pass -inf / +inf to censor nothing)."""
    if y < lloq:
        return -_nd_inf()
    if y > uloq:
        return _nd_inf()
    return y


@always_inline
def pmx_pred_correct(y: Float32, pred: Float32, pred_bin: Float32, lower: Float32) -> Float32:
    """Bergstrand's prediction correction: lb + (y - lb) (PRED_bin - lb) / (PRED - lb)."""
    return _nd_add(lower, _nd_div(_nd_mul(_nd_sub(y, lower), _nd_sub(pred_bin, lower)), _nd_sub(pred, lower)))


@always_inline
def pmx_bin_of(x: Float32, edges: PF, n_bins: Int) -> Int:
    """The bin of x over the ascending edges[0 .. n_bins]: bin b holds [e_b, e_b+1), the last bin is closed;
    -1 outside [e_0, e_n_bins] (and for NaN). Binary search."""
    if not (x >= edges.unsafe_load(0)) or not (x <= edges.unsafe_load(n_bins)):
        return -1
    var lo = 0
    var hi = n_bins
    while hi - lo > 1:  # small-loop(binary search over the bin edges)
        var mid = (lo + hi) // 2
        if x >= edges.unsafe_load(mid):
            lo = mid
        else:
            hi = mid
    return lo


@always_inline
def pmx_bin_mid(x: PF, order: PU, base: Int, c: Int, e_lo: Float32, e_hi: Float32, mode: Int) -> Float32:
    """A bin's x position: mode 0 the mean of its c observations' x, folded in the segment's sorted order
    order[base .. base + c) (vpc's bin_mid = 'mean'; NaN when empty), mode 1 the middle of its edges ('middle')."""
    if mode != 0:
        return _nd_mul(Float32(0.5), _nd_add(e_lo, e_hi))
    if c == 0:
        return _nd_nan()
    var acc = Float32(0)
    for i in range(c):  # small-loop(over one bin's observations, sorted order)
        acc = _nd_add(acc, x.unsafe_load(Int(order.unsafe_load(base + i))))
    return _nd_div(acc, Float32(c))


@always_inline
def pmx_lower_bound_u32(keys: PU, lo_in: Int, hi_in: Int, value: UInt32) -> Int:
    """The first index in [lo, hi) whose key is >= value (hi when none)."""
    var lo = lo_in
    var hi = hi_in
    while lo < hi:  # small-loop(binary search)
        var mid = (lo + hi) // 2
        if keys.unsafe_load(mid) < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


# ------------------------------------------------------------------------------------- npde of one subject ----


@always_inline
def pmx_pd_value(below: Int, k: Int) -> Float32:
    """below / K with the npde package's boundary rule (ties=TRUE): 0 becomes 1/(2K) and 1 becomes 1 - 1/(2K), so
    the normal quantile is finite (npde R compute_npde.R:98-99, compute_pd.R:88; lane final-pmx: was 1/K)."""
    var kf = Float32(k)
    if below <= 0:
        return _nd_div(Float32(1), _nd_mul(Float32(2), kf))
    if below >= k:
        return _nd_sub(Float32(1), _nd_div(Float32(1), _nd_mul(Float32(2), kf)))
    return _nd_div(Float32(below), kf)


@always_inline
def pmx_rep_mean(ysim: PF, n_obs: Int, k: Int, o: Int) -> Float32:
    """E_o: observation o's mean over the K replicates, folded ascending."""
    var acc = Float32(0)
    for r in range(k):  # small-loop(over the replicates, ascending)
        acc = _nd_add(acc, ysim.unsafe_load(r * n_obs + o))
    return _nd_div(acc, Float32(k))


@always_inline
def pmx_cov_store(ysim: PF, n_obs: Int, k: Int, idx: PI, mean: PF, vm: PF, m: Int, a: Int, b: Int):
    """V_ab = V_ba (b <= a) of the kept observations idx[a], idx[b]: the replicates' products of deviations from
    their means, folded ascending, over K - 1."""
    var oa = Int(idx.unsafe_load(a))
    var ob = Int(idx.unsafe_load(b))
    var ea = mean.unsafe_load(a)
    var eb = mean.unsafe_load(b)
    var acc = Float32(0)
    for r in range(k):  # small-loop(over the replicates, ascending)
        acc = _nd_add(acc, _nd_mul(_nd_sub(ysim.unsafe_load(r * n_obs + oa), ea),
                                   _nd_sub(ysim.unsafe_load(r * n_obs + ob), eb)))
    var c = _nd_div(acc, Float32(k - 1))
    vm.unsafe_store(a * m + b, c)
    vm.unsafe_store(b * m + a, c)


@always_inline
def pmx_subject_scratch(n_i: Int) -> Int:
    """Scratch words of one subject's decorrelation: two n x n matrices and four n vectors."""
    return 2 * n_i * n_i + 4 * n_i


@always_inline
def pmx_npde_subject(
    y: PF, ysim: PF, n_obs: Int, k: Int, start: Int, n_i: Int, keep: PI, method: Int,
    scratch: PF, idx: PI, pde: PF,
) -> Int:
    """The decorrelated prediction discrepancies of one subject (observations start .. start + n_i - 1 of the
    long arrays; replicate r of observation o at ysim[r * n_obs + o]).

    Only the observations with keep[o] != 0 take part (the others are censored and omitted, cens.method 'omit');
    with m kept: E = the mean of the K simulated vectors, V = their covariance (divisor K - 1, every fold over the
    replicates ascending), W = L^-1 (method 0, V = L L^T) or V^-1/2 (method 1); y* = W (y - E), y*_r = W (y_r - E);
    pde_o = pd(#{r : y*_r,o < y*_o}, K). pde of an omitted observation is left unwritten. `scratch` holds
    `pmx_subject_scratch(n_i)` words, `idx` n_i ints. Returns PMX_OK or PMX_ERR_NOT_PD."""
    var m = 0
    for o in range(start, start + n_i):  # small-loop(over one subject's observations)
        if keep.unsafe_load(o) != Int32(0):
            idx.unsafe_store(m, Int32(o))
            m += 1
    if m == 0:
        return PMX_OK
    var vm = scratch
    var pm = scratch.unsafe_offset(m * m)
    var mean = scratch.unsafe_offset(2 * m * m)
    var vec = mean.unsafe_offset(m)
    var tmp = vec.unsafe_offset(m)
    for a in range(m):  # small-loop(over the kept observations)
        mean.unsafe_store(a, pmx_rep_mean(ysim, n_obs, k, Int(idx.unsafe_load(a))))
    for a in range(m):  # small-loop(over the rows of the covariance)
        for b in range(a + 1):  # small-loop(over the lower row)
            pmx_cov_store(ysim, n_obs, k, idx, mean, vm, m, a, b)
    var ok: Bool
    if method == PMX_DECORR_CHOLESKY:
        ok = pmx_cholesky(vm, m, m)
    else:
        ok = pmx_inverse_sqrt(vm, pm, tmp, m, m)
    if not ok:
        return PMX_ERR_NOT_PD
    # the observed vector, decorrelated
    for a in range(m):  # small-loop(over the kept observations)
        tmp.unsafe_store(a, _nd_sub(y.unsafe_load(Int(idx.unsafe_load(a))), mean.unsafe_load(a)))
    var yobs = pm  # the second matrix block is free again (m <= m^2): y* lives in its first m words
    var counts = tmp.unsafe_offset(m)
    if method == PMX_DECORR_CHOLESKY:
        pmx_forward_solve(vm, m, m, tmp)
        for a in range(m):  # small-loop(over the kept observations)
            yobs.unsafe_store(a, tmp.unsafe_load(a))
    else:
        pmx_matvec(vm, m, m, tmp, yobs)
    for a in range(m):  # small-loop(over the kept observations)
        counts.unsafe_store(a, Float32(0))
    for r in range(k):  # small-loop(over the replicates)
        for a in range(m):  # small-loop(over the kept observations)
            tmp.unsafe_store(a, _nd_sub(ysim.unsafe_load(r * n_obs + Int(idx.unsafe_load(a))), mean.unsafe_load(a)))
        if method == PMX_DECORR_CHOLESKY:
            pmx_forward_solve(vm, m, m, tmp)
            for a in range(m):  # small-loop(over the kept observations)
                if tmp.unsafe_load(a) < yobs.unsafe_load(a):
                    counts.unsafe_store(a, counts.unsafe_load(a) + Float32(1))
        else:
            pmx_matvec(vm, m, m, tmp, vec)
            for a in range(m):  # small-loop(over the kept observations)
                if vec.unsafe_load(a) < yobs.unsafe_load(a):
                    counts.unsafe_store(a, counts.unsafe_load(a) + Float32(1))
    for a in range(m):  # small-loop(over the kept observations)
        pde.unsafe_store(Int(idx.unsafe_load(a)), pmx_pd_value(Int(counts.unsafe_load(a)), k))
    return PMX_OK


# ------------------------------------------------------------------- npde: censored values and smoothed ranks ----
#
# lane w1091. What a call that asks for them pays, before and after the decorrelation above, which reads only the filled
# vectors: an observation below the limit of quantification takes a value (PMX_CENS_*), and a rank of K replicates, a
# multiple of 1/K, takes a place in its step (ties=False). From the published method (Brendel et al. 2006, Comets et al.
# 2008; for the limit of quantification Nguyen, Comets and Mentre 2012), no source code of a package read:
#   IPRED, PPRED, LIMIT  the individual prediction the caller gives, the mean of the replicates, the limit itself
#   CDF    the prediction discrepancy of an observation known only to lie below the limit is uniform below the share of the
#          replicates under it; its value is that discrepancy's in the predictive distribution, one of those replicates at
#          random, and the replicates' own values under the limit are drawn the same way, so both sides know as much
# Every draw is a function of the seed, the stream and the element's index (core/philox4x32.mojo): the same on every column.

comptime PMX_CENS_OMIT = 0
comptime PMX_CENS_CDF = 1
comptime PMX_CENS_IPRED = 2
comptime PMX_CENS_PPRED = 3
comptime PMX_CENS_LIMIT = 4

comptime PMX_DRAW_PDE: UInt32 = 1
comptime PMX_DRAW_PD: UInt32 = 2
comptime PMX_DRAW_OBSERVED: UInt32 = 3
comptime PMX_DRAW_SIMULATED: UInt32 = 4


@always_inline
def pmx_draw(seed_lo: UInt32, seed_hi: UInt32, stream: UInt32, index: Int) -> Float32:
    """Element `index`'s draw between 0 and 1, neither of them: the middle of one of 2^23 equal steps."""
    var words = philox4x32_10(SIMD[DType.uint32, 4](UInt32(index & 0xFFFFFFFF), UInt32((index >> 32) & 0xFFFFFFFF), stream, UInt32(0)),
                              SIMD[DType.uint32, 2](seed_lo, seed_hi))
    return _nd_mul(_nd_add(Float32(Int(words[0] >> 9)), Float32(0.5)), bitcast[DType.float32](UInt32(0x34000000)))


@always_inline
def pmx_smooth_value(p: Float32, k: Int, u: Float32) -> Float32:
    """The place u of its step for the rank p = `pmx_pd_value`(below, k): (min(below, k - 1) + u) / k, below 1."""
    var kf = Float32(k)
    var below = min(Int(_nd_add(_nd_mul(p, kf), Float32(0.25))), k - 1)
    var q = _nd_div(_nd_add(Float32(below), u), kf)
    var top = bitcast[DType.float32](UInt32(0x3F7FFFFF))
    return top if q > top else q


@always_inline
def pmx_below_list(ysim: PF, n_obs: Int, k: Int, o: Int, lloq: Float32, rows: PI) -> Int:
    """The replicates of observation o under the limit, ascending, into rows[i n_obs + o]; their count."""
    var b = 0
    for r in range(k):  # small-loop(over the replicates of one observation)
        if ysim.unsafe_load(r * n_obs + o) < lloq:
            rows.unsafe_store(b * n_obs + o, Int32(r))
            b += 1
    return b


@always_inline
def pmx_below_drawn(ysim: PF, n_obs: Int, o: Int, rows: PI, b: Int, u: Float32) -> Float32:
    """The value of one of observation o's b >= 1 replicates under the limit, the one u picks."""
    var i = min(Int(_nd_mul(u, Float32(b))), b - 1)
    return ysim.unsafe_load(Int(rows.unsafe_load(i * n_obs + o)) * n_obs + o)


@always_inline
def pmx_simulated_value(ysim: PF, n_obs: Int, t: Int, lloq: Float32, rows: PI, count: PI, seed_lo: UInt32,
                        seed_hi: UInt32) -> Float32:
    """Simulated value t (observation t % n_obs) as PMX_CENS_CDF reads it: under the limit, one of the observation's
    replicates there."""
    var v = ysim.unsafe_load(t)
    if not (v < lloq):
        return v
    var o = t % n_obs
    return pmx_below_drawn(ysim, n_obs, o, rows, Int(count.unsafe_load(o)), pmx_draw(seed_lo, seed_hi, PMX_DRAW_SIMULATED, t))


@always_inline
def pmx_least(ysim: PF, n_obs: Int, k: Int, o: Int) -> Float32:
    var least = ysim.unsafe_load(o)
    for r in range(1, k):  # small-loop(over the replicates of one observation)
        var v = ysim.unsafe_load(r * n_obs + o)
        if v < least:
            least = v
    return least


@always_inline
def pmx_censored_value[CENS: Int](ysim: PF, n_obs: Int, k: Int, o: Int, lloq: Float32, ipred: PF, rows: PI, count: PI,
                                  seed_lo: UInt32, seed_hi: UInt32) -> Float32:
    """The value observation o, under the limit, takes. CDF with no replicate under the limit: the least of them."""
    comptime if CENS == PMX_CENS_IPRED:
        return ipred.unsafe_load(o)
    elif CENS == PMX_CENS_PPRED:
        return pmx_rep_mean(ysim, n_obs, k, o)
    elif CENS == PMX_CENS_LIMIT:
        return lloq
    else:
        var b = Int(count.unsafe_load(o))
        if b == 0:
            return pmx_least(ysim, n_obs, k, o)
        return pmx_below_drawn(ysim, n_obs, o, rows, b, pmx_draw(seed_lo, seed_hi, PMX_DRAW_OBSERVED, o))


# ------------------------------------------------------------------------------- the summary tests (npde) ----


# ONE BODY (lanes w530-t1 and w530-t2, 2026-12-20): the t and chi-square tails of the summary tests are the tree's one
# tail body, core/tails_d64.mojo (the public `special.stdtr` / `chdtr`, every statistics test), on the arguments
# widened exactly, rounded ONCE to float32 and flushed (core/special_d64.mojo `sd_round_f32`: the same word on the host
# and in a kernel). This file's float32 copies (`pmx_lgamma`, `_pmx_betacf`, `pmx_betainc`, `pmx_gammainc`, 200 / 500
# terms at relative 3e-7) and the normal approximations they needed above 100 degrees of freedom (A&S 26.7.8,
# Wilson-Hilferty, about 1e-4, which existed because the float32 log-gamma differences lost digits there) are deleted:
# the tails keep their digits at every df (AGENTS.md "remove what a change made unnecessary"). Once per summary call,
# never per observation. BITS CHANGE (every column together) for npde's summary tests.


@always_inline
def pmx_t_two_sided(t: Float32, df: Int) -> Float32:
    """P(|T_df| >= |t|): core/tails_d64.mojo `d_student_sf2`."""
    return sd_round_f32(d_student_sf2(dfrom_int(df), dfrom_f32(t)))


@always_inline
def pmx_chi2_cdf(c: Float32, df: Int) -> Float32:
    """P(X <= c), X ~ chi-square with df degrees of freedom: core/tails_d64.mojo `d_chdtr` (0 for c <= 0)."""
    if c <= Float32(0):
        return Float32(0)
    return sd_round_f32(d_chdtr(dfrom_int(df), dfrom_f32(c)))


@always_inline
def pmx_poly(c0: Float32, c1: Float32, c2: Float32, c3: Float32, u: Float32) -> Float32:
    """c0 + c1 u + c2 u^2 + c3 u^3 by Horner."""
    return _nd_add(c0, _nd_mul(u, _nd_add(c1, _nd_mul(u, _nd_add(c2, _nd_mul(u, c3))))))


@always_inline
def pmx_asin_small(t: Float32) -> Float32:
    """asin(t) for 0 <= t <= 0.26 (its odd series to t^15; error below 1e-9 there)."""
    var t2 = _nd_mul(t, t)
    var s = Float32(0)
    # coefficients (2k)! / (4^k (k!)^2 (2k + 1)), k = 7 .. 0, by Horner in t^2
    s = _nd_add(_nd_mul(s, t2), Float32(0.01396484375))
    s = _nd_add(_nd_mul(s, t2), Float32(0.017352764423076924))
    s = _nd_add(_nd_mul(s, t2), Float32(0.022372159090909092))
    s = _nd_add(_nd_mul(s, t2), Float32(0.030381944444444444))
    s = _nd_add(_nd_mul(s, t2), Float32(0.044642857142857144))
    s = _nd_add(_nd_mul(s, t2), Float32(0.075))
    s = _nd_add(_nd_mul(s, t2), Float32(0.16666666666666666))
    s = _nd_add(_nd_mul(s, t2), Float32(1))
    return _nd_mul(s, t)


@always_inline
def pmx_sw_coefficient_m(i: Int, n: Int) -> Float32:
    """m_i = Phi^-1((i - 3/8) / (n + 1/4)), i = 1 .. n (Royston's approximation of the normal order scores)."""
    return identical_ndtri(_nd_div(_nd_sub(Float32(i), Float32(0.375)), _nd_add(Float32(n), Float32(0.25))))


@always_inline
def pmx_sw_end_coefficients(n: Int, mtm: Float32) -> Tuple[Float32, Float32, Float32]:
    """(a_n, a_n-1, phi^-1/2) of Royston (1992) / SciPy's `_swilk`: c = m / sqrt(m'm), a_n and a_n-1 corrected by
    the polynomials in u = n^-1/2, the other a_i = m_i phi^-1/2."""
    var mn = pmx_sw_coefficient_m(n, n)
    var mnm1 = pmx_sw_coefficient_m(n - 1, n)
    var rs = _nd_div(Float32(1), ftz(identical_sqrt(mtm)))
    var cn = _nd_mul(mn, rs)
    var cnm1 = _nd_mul(mnm1, rs)
    var u = _nd_div(Float32(1), ftz(identical_sqrt(Float32(n))))
    # a_n = c_n + 0.221157 u - 0.147981 u^2 - 2.071190 u^3 + 4.434685 u^4 - 2.706056 u^5
    var pn = _nd_mul(u, _nd_add(Float32(0.221157), _nd_mul(u, _nd_add(Float32(-0.147981), _nd_mul(u, _nd_add(Float32(-2.071190), _nd_mul(u, _nd_add(Float32(4.434685), _nd_mul(u, Float32(-2.706056))))))))))
    var an = _nd_add(cn, pn)
    var pnm1 = _nd_mul(u, _nd_add(Float32(0.042981), _nd_mul(u, _nd_add(Float32(-0.293762), _nd_mul(u, _nd_add(Float32(-1.752461), _nd_mul(u, _nd_add(Float32(5.682633), _nd_mul(u, Float32(-3.582633))))))))))
    var anm1 = _nd_add(cnm1, pnm1)
    var phi: Float32
    if n <= 5:
        phi = _nd_div(_nd_sub(mtm, _nd_mul(Float32(2), _nd_mul(mn, mn))),
                      _nd_sub(Float32(1), _nd_mul(Float32(2), _nd_mul(an, an))))
    else:
        phi = _nd_div(_nd_sub(_nd_sub(mtm, _nd_mul(Float32(2), _nd_mul(mn, mn))), _nd_mul(Float32(2), _nd_mul(mnm1, mnm1))),
                      _nd_sub(_nd_sub(Float32(1), _nd_mul(Float32(2), _nd_mul(an, an))), _nd_mul(Float32(2), _nd_mul(anm1, anm1))))
    return (an, anm1, _nd_div(Float32(1), ftz(identical_sqrt(phi))))


@always_inline
def pmx_sw_coefficient(i: Int, n: Int, an: Float32, anm1: Float32, scale: Float32) -> Float32:
    """a_i (i = 1 .. n) of the Shapiro-Wilk statistic: antisymmetric, the two end pairs corrected."""
    if i == n:
        return an
    if i == 1:
        return -an
    if n > 5 and i == n - 1:
        return anm1
    if n > 5 and i == 2:
        return -anm1
    return _nd_mul(pmx_sw_coefficient_m(i, n), scale)


@always_inline
def pmx_sw_pvalue(w_in: Float32, n: Int) -> Float32:
    """Royston's (1995) p-value of W (SciPy `_swilk`): n == 3 exact, n <= 11 the gamma transform, else log(1 - W)."""
    var w = w_in
    if n == 3:
        if w < Float32(0.75):
            w = Float32(0.75)
        if w > Float32(1):
            w = Float32(1)
        # 1 - 6/pi acos(sqrt(W)), acos(s) = 2 asin(sqrt((1 - s) / 2))
        var s = ftz(identical_sqrt(w))
        var ac = _nd_mul(Float32(2), pmx_asin_small(ftz(identical_sqrt(_nd_mul(Float32(0.5), _nd_sub(Float32(1), s))))))
        var p = _nd_sub(Float32(1), _nd_mul(Float32(1.909859317102744), ac))
        if p < Float32(0):
            return Float32(0)
        if p > Float32(1):
            return Float32(1)
        return p
    var z: Float32
    if n <= 11:
        var u = Float32(n)
        var gamma = _nd_add(Float32(-2.273), _nd_mul(Float32(0.459), u))
        var mu = pmx_poly(Float32(0.5440), Float32(-0.39978), Float32(0.025054), Float32(-0.0006714), u)
        var sigma = ftz(identical_exp(pmx_poly(Float32(1.3822), Float32(-0.77857), Float32(0.062767), Float32(-0.0020322), u)))
        var gw = -ftz(identical_log(_nd_sub(gamma, ftz(identical_log(_nd_sub(Float32(1), w))))))
        z = _nd_div(_nd_sub(gw, mu), sigma)
    else:
        var u = ftz(identical_log(Float32(n)))
        var mu = pmx_poly(Float32(-1.5861), Float32(-0.31082), Float32(-0.083751), Float32(0.0038915), u)
        var sigma = ftz(identical_exp(pmx_poly(Float32(-0.4803), Float32(-0.082676), Float32(0.0030302), Float32(0), u)))
        var gw = ftz(identical_log(_nd_sub(Float32(1), w)))
        z = _nd_div(_nd_sub(gw, mu), sigma)
    return identical_ndtr(-z)


# The slots of one test block (`npde` returns two: npde then npd). The door reads them back by these indices.
comptime PMX_TEST_N = 0
comptime PMX_TEST_MEAN = 1
comptime PMX_TEST_VARIANCE = 2
comptime PMX_TEST_SKEWNESS = 3
comptime PMX_TEST_KURTOSIS = 4
comptime PMX_TEST_T = 5
comptime PMX_TEST_P_MEAN = 6
comptime PMX_TEST_P_VARIANCE = 7
comptime PMX_TEST_W = 8
comptime PMX_TEST_P_NORMALITY = 9
comptime PMX_TEST_P_GLOBAL = 10
comptime PMX_TEST_SLOTS = 11
# The fold sums a test block is computed from, written before `pmx_tests_finish` runs.
comptime PMX_SUM_X = 0
comptime PMX_SUM_D2 = 1
comptime PMX_SUM_D3 = 2
comptime PMX_SUM_D4 = 3
comptime PMX_SUM_MTM = 4
comptime PMX_SUM_AY = 5
comptime PMX_SUM_SLOTS = 6


@always_inline
def pmx_moment_terms(x: Float32, sum_x: Float32, nf: Int) -> Tuple[Float32, Float32, Float32, Float32]:
    """(d, d^2, d^3, d^4), d = x - sum_x / nf: the terms the moment folds add."""
    var d = _nd_sub(x, _nd_div(sum_x, Float32(nf)))
    var sq = _nd_mul(d, d)
    return (d, sq, _nd_mul(sq, d), _nd_mul(sq, sq))


@always_inline
def pmx_sw_term(i: Int, nf: Int, mode: Int, mtm: Float32, d: Float32) -> Float32:
    """The i-th (0-based) term of the Shapiro-Wilk folds over nf sorted values: mode 0 m_i^2, mode 1 a_i d_i
    (d_i the centred i-th smallest value); 0 when nf < 3."""
    if nf < 3:
        return Float32(0)
    if nf == 3 and mode != 0:
        # n = 3 has the exact weights -sqrt(1/2), 0, sqrt(1/2) (Shapiro and Wilk 1965, Table 5; SciPy `_swilk`)
        if i == 1:
            return Float32(0)
        return _nd_mul(Float32(-0.70710678118654752) if i == 0 else Float32(0.70710678118654752), d)
    if mode == 0:
        var m = pmx_sw_coefficient_m(i + 1, nf)
        return _nd_mul(m, m)
    var ends = pmx_sw_end_coefficients(nf, mtm)
    return _nd_mul(pmx_sw_coefficient(i + 1, nf, ends[0], ends[1], ends[2]), d)


@always_inline
def pmx_tests_finish(n: Int, sums: PF, dst: PF):
    """The npde package's `gof.test` from the fold sums of n finite values: mean, variance (n - 1), skewness
    m3 / m2^1.5 and excess kurtosis m4 / m2^2 - 3 (moments about the mean, divisor n); the Student t test of mean
    0, the two-sided chi-square (Fisher) test of variance 1, Shapiro-Wilk, and the global p = min(1, 3 min p)
    (Bonferroni); each test's own p is stored corrected, min(1, 3 p), as gof.test reports it. Statistics that n
    does not support are NaN."""
    var nan = _nd_nan()
    dst.unsafe_store(PMX_TEST_N, Float32(n))
    for s in range(1, PMX_TEST_SLOTS):  # small-loop(over the fixed result slots)
        dst.unsafe_store(s, nan)
    if n < 1:
        return
    var nf = Float32(n)
    var mean = _nd_div(sums.unsafe_load(PMX_SUM_X), nf)
    dst.unsafe_store(PMX_TEST_MEAN, mean)
    if n < 2:
        return
    var d2 = sums.unsafe_load(PMX_SUM_D2)
    var var_ = _nd_div(d2, Float32(n - 1))
    dst.unsafe_store(PMX_TEST_VARIANCE, var_)
    var m2 = _nd_div(d2, nf)
    var m3 = _nd_div(sums.unsafe_load(PMX_SUM_D3), nf)
    var m4 = _nd_div(sums.unsafe_load(PMX_SUM_D4), nf)
    var p_mean = nan
    var p_var = nan
    if m2 > Float32(0):
        dst.unsafe_store(PMX_TEST_SKEWNESS, _nd_div(m3, _nd_mul(m2, ftz(identical_sqrt(m2)))))
        dst.unsafe_store(PMX_TEST_KURTOSIS, _nd_sub(_nd_div(m4, _nd_mul(m2, m2)), Float32(3)))
        var t = _nd_div(mean, ftz(identical_sqrt(_nd_div(var_, nf))))
        dst.unsafe_store(PMX_TEST_T, t)
        p_mean = pmx_t_two_sided(t, n - 1)
        dst.unsafe_store(PMX_TEST_P_MEAN, p_mean)
    var chi = d2
    var lower = pmx_chi2_cdf(chi, n - 1)
    var upper = _nd_sub(Float32(1), lower)
    p_var = _nd_mul(Float32(2), lower if lower < upper else upper)
    dst.unsafe_store(PMX_TEST_P_VARIANCE, p_var)
    var p_sw = nan
    if n >= 3 and d2 > Float32(0):
        var ay = sums.unsafe_load(PMX_SUM_AY)
        var w = _nd_div(_nd_mul(ay, ay), d2)
        if w > Float32(1):
            w = Float32(1)
        dst.unsafe_store(PMX_TEST_W, w)
        p_sw = pmx_sw_pvalue(w, n)
        dst.unsafe_store(PMX_TEST_P_NORMALITY, p_sw)
    if p_mean == p_mean and p_var == p_var and p_sw == p_sw:
        var pmin = p_mean
        if p_var < pmin:
            pmin = p_var
        if p_sw < pmin:
            pmin = p_sw
        var g = _nd_mul(Float32(3), pmin)
        dst.unsafe_store(PMX_TEST_P_GLOBAL, g if g < Float32(1) else Float32(1))
    # lane final-pmx: the three tests' p-values as gof.test reports them, Bonferroni-corrected min(1, 3 p) (npde R
    # NpdeRes-methods.R gof.test.numeric: `for(i in 1:3) myres[i]<-min(3*myres[i],1)`); each one alone was raw before
    var three = Float32(3)
    if p_mean == p_mean:
        var c = _nd_mul(three, p_mean)
        dst.unsafe_store(PMX_TEST_P_MEAN, c if c < Float32(1) else Float32(1))
    if p_var == p_var:
        var c = _nd_mul(three, p_var)
        dst.unsafe_store(PMX_TEST_P_VARIANCE, c if c < Float32(1) else Float32(1))
    if p_sw == p_sw:
        var c = _nd_mul(three, p_sw)
        dst.unsafe_store(PMX_TEST_P_NORMALITY, c if c < Float32(1) else Float32(1))
