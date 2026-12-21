# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host-safe half of x_decomp/eigh_tridiag.mojo (lane
apple-neighbors-gpu-cpu, 2026-10-13): the route switch and constants, the
double-float helpers, the per-cell / per-row helpers and the per-thread items
of the bisection, gap test, twisted vectors and larft rows. No GPU import, so
the CPU column (x_decomp/eigh_tridiag_host.mojo) runs the same statements as
the device kernels (x_decomp/eigh_tridiag.mojo, which imports everything
here). Moved verbatim; no arithmetic changed."""
from std.math import fma
from std.memory import bitcast
from std.sys.compile import is_defined

from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    ftz,
    NUMERIC_IDENTICAL,
    identical_div,
    identical_mul,
    identical_mul_add,
    identical_sqrt,
)
from x_decomp.cells import F32Ptr

#: The IDENTICAL tridiagonal route (x_decomp/eigh_tridiag.mojo's module note):
#: the device's `DevExec._eigh_on` and, since 2026-10-13, the host column's
#: `HostExec.eigh` (x_decomp/eigh_tridiag_host.mojo) read it.
# TOMBSTONE: MOJOLEARN_IDN_EIGH_TRIDIAG_OFF (old path, EXP:476 KEEP default: AMD 8620.1 -> 353.7, NV 21119.9 -> 367.2 ms) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 8e83b98cee.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_EIGH_TRIDIAG_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438; every IDENTICAL default kept) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at af37fc8403.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
comptime EIGH_TD_IDN = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL

#: Panel width (reflectors per WY block). TD_TPB == 8 TD_NB is assumed by
#: the tile loads below.
comptime TD_NB = 32

#: Smallest n routed here. Was 512 ("below it main's Jacobi is cheap"; it
#: split the board's 11- and 220-wide matrices from 4096); removed as
#: benchmark-tuned on 2026-10-04, replacement UNMEASURED. The rule is now
#: the kernel's: one full TD_NB panel plus a trailing matrix for its rank-2
#: update, n >= 2 TD_NB. A refusal still falls back to the Jacobi. `-D
#: MOJOLEARN_LEGACY_NARROW_EIGH_TD` restores 512.
comptime TD_MIN_N = 512 if is_defined[
    "MOJOLEARN_LEGACY_NARROW_EIGH_TD"
]() else 2 * TD_NB

comptime TD_TPB = 256

#: Bisection stops at this relative width (df64 carries ~48 bits).
comptime TD_EPS_DF = Float32(1.4210855e-14)
comptime TD_BISECT_MAX = 64
#: Refuse when two eigenvalues are closer than this times max |lambda|.
comptime TD_GAP_MIN_REL = Float32(1.0e-7)
#: Pivot floor of the scaled Sturm / twisted recurrences.
comptime TD_PIVMIN = Float32(1.0e-30)

comptime DF = SIMD[DType.float32, 2]


# ===========================================================================
# The denormal policy (lane apple-neighbors-gpu-cpu-2, 2026-10-13): every
# arithmetic result of the route is flushed (`ftz`, IDENTITY_PATHS row 10),
# and the input matrix is flushed before the solve (`td_copy_kernel`, the
# host's `host_eigh_td`). The Apple GPU flushes float32 subnormals in
# hardware and the host CPU does not, so without these seams the `denormal`
# and `dupes` fixtures of x-decomp-eigh-wide-linalg split the Apple and CPU
# columns (Apple's `denormal` cell equalled its own `denormal_ftz` cell; the
# CPU's did not). With every value flushed no subnormal reaches an
# operation, so NVIDIA, AMD, Apple and the host compute one function. Bits
# move only where a subnormal arose.
# ===========================================================================


@always_inline
def tf_add(a: Float32, b: Float32) -> Float32:
    return ftz(a + b)


@always_inline
def tf_sub(a: Float32, b: Float32) -> Float32:
    return ftz(a - b)


@always_inline
def tf_mul(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(a, b))


@always_inline
def tf_fma(a: Float32, b: Float32, c: Float32) -> Float32:
    """The pinned multiply-add (`identical_mul_add`), flushed."""
    return ftz(identical_mul_add(a, b, c))


@always_inline
def tf_fmae(a: Float32, b: Float32, c: Float32) -> Float32:
    """The double-float error term's raw `fma`, flushed."""
    return ftz(fma(a, b, c))


@always_inline
def tf_div(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(a, b))


@always_inline
def tf_sqrt(x: Float32) -> Float32:
    return ftz(identical_sqrt(x))

# ===========================================================================
# double-float arithmetic (hi, lo), every helper inlined (Metal pointer rule)
# ===========================================================================


@always_inline
def _two_sum(a: Float32, b: Float32) -> DF:
    var s = tf_add(a, b)
    var bb = tf_sub(s, a)
    var e = tf_add(tf_sub(a, tf_sub(s, bb)), tf_sub(b, bb))
    return DF(s, e)


@always_inline
def _quick(a: Float32, b: Float32) -> DF:
    var s = tf_add(a, b)
    return DF(s, tf_sub(b, tf_sub(s, a)))


@always_inline
def df_add(a: DF, b: DF) -> DF:
    var s = _two_sum(a[0], b[0])
    var t = _two_sum(a[1], b[1])
    var e = tf_add(s[1], t[0])
    var u = _quick(s[0], e)
    e = tf_add(t[1], u[1])
    return _quick(u[0], e)


@always_inline
def df_neg(a: DF) -> DF:
    return DF(-a[0], -a[1])


@always_inline
def df_sub(a: DF, b: DF) -> DF:
    return df_add(a, df_neg(b))


@always_inline
def df_mul(a: DF, b: DF) -> DF:
    # the product pinned so the two-product's error term is exact (a
    # contracted `p + e` would fold the correction away)
    var p = tf_mul(a[0], b[0])
    var e = tf_fmae(a[0], b[0], -p)
    e = tf_fmae(a[0], b[1], e)
    e = tf_fmae(a[1], b[0], e)
    return _quick(p, e)


@always_inline
def df_div(a: DF, b: DF) -> DF:
    var q1 = tf_div(a[0], b[0])
    var r = df_sub(a, df_mul(b, DF(q1, Float32(0.0))))
    var q2 = tf_div(r[0], b[0])
    r = df_sub(r, df_mul(b, DF(q2, Float32(0.0))))
    var q3 = tf_div(r[0], b[0])
    return df_add(_quick(q1, q2), DF(q3, Float32(0.0)))


@always_inline
def df_sq(x: Float32) -> DF:
    var p = tf_mul(x, x)
    return DF(p, tf_fmae(x, x, -p))


@always_inline
def df_guard(x: DF) -> DF:
    """LAPACK's pivot floor: a pivot below TD_PIVMIN becomes -TD_PIVMIN."""
    if abs(x[0]) < TD_PIVMIN:
        return DF(-TD_PIVMIN, Float32(0.0))
    return x


@always_inline
def td_finite(x: Float32) -> Bool:
    return abs(x) <= Float32(3.0e38)


@always_inline
def td_sturm_kern(dd: F32Ptr, ee: F32Ptr, n: Int, sc: Float32, x: DF) -> Int:
    """Eigenvalues of the scaled T below x (negative pivots of T - x)."""
    var q = df_guard(df_sub(DF(tf_mul(dd.unsafe_load(0), sc), Float32(0.0)), x))
    var cnt = 0
    if q[0] < Float32(0.0):
        cnt += 1
    for i in range(1, n):
        var e = tf_mul(ee.unsafe_load(i - 1), sc)
        var dl = df_sub(DF(tf_mul(dd.unsafe_load(i), sc), Float32(0.0)), x)
        q = df_guard(df_sub(dl, df_div(df_sq(e), q)))
        if q[0] < Float32(0.0):
            cnt += 1
    return cnt


@always_inline
def _td_cell_kern(a: F32Ptr, vp: F32Ptr, wp: F32Ptr, n: Int, i: Int, c: Int, jj: Int) -> Float32:
    """A_cur[i, c] = A[i, c] - sum_p (V[i, p] W[c, p] + W[i, p] V[c, p]) over
    the panel's first jj reflectors (A is stale by exactly those)."""
    var x = a.unsafe_load(i * n + c)
    for p in range(jj):
        # the V W^T term, then the W V^T term, one fused multiply-add each
        x = tf_fma(-vp.unsafe_load(i * TD_NB + p), wp.unsafe_load(c * TD_NB + p), x)
        x = tf_fma(-wp.unsafe_load(i * TD_NB + p), vp.unsafe_load(c * TD_NB + p), x)
    return x


@always_inline
def _td_house(alpha: Float32, xn2: Float32) -> SIMD[DType.float32, 4]:
    """slarfg from alpha = x[0] and xn2 = ||x[1:]||^2: (beta, tau,
    scale = 1 / (alpha - beta), 0); xn2 = 0 is the identity (tau 0)."""
    var t = Float32(0.0)
    var beta = alpha
    var scale = Float32(0.0)
    if xn2 > Float32(0.0):
        var nrm = tf_sqrt(tf_fma(alpha, alpha, xn2))
        beta = -nrm if alpha >= Float32(0.0) else nrm
        t = tf_div(tf_sub(beta, alpha), beta)
        scale = tf_div(Float32(1.0), tf_sub(alpha, beta))
    return SIMD[DType.float32, 4](beta, t, scale, Float32(0.0))


@always_inline
def _td_v(xcol: F32Ptr, j: Int, scale: Float32, c: Int) -> Float32:
    """v[c] for c > j: 1 at j + 1, xcol[c] scale below."""
    if c == j + 1:
        return Float32(1.0)
    return tf_mul(xcol.unsafe_load(c), scale)


@always_inline
def td_scale_kern(dd: F32Ptr, ee: F32Ptr, n: Int) -> SIMD[DType.float32, 2]:
    """(sc, bad): sc the power of two bringing max(|d|, |e|) into [0.5, 2)
    (exact scaling), bad = 1 when T is nonfinite or max outside
    [1e-30, 1e30]. Every thread computes it (O(n), the same everywhere)."""
    var m = Float32(0.0)
    var bad = Float32(0.0)
    for i in range(n):
        var x = dd.unsafe_load(i)
        if not td_finite(x):
            bad = Float32(1.0)
        else:
            m = max(m, abs(x))
        if i < n - 1:
            var e = ee.unsafe_load(i)
            if not td_finite(e):
                bad = Float32(1.0)
            else:
                m = max(m, abs(e))
    var sc = Float32(1.0)
    if bad > Float32(0.0) or not (m <= Float32(1.0e30)) or not (m >= Float32(1.0e-30)):
        return SIMD[DType.float32, 2](sc, Float32(1.0))
    while m >= Float32(2.0):
        m = m * Float32(0.5)
        sc = sc * Float32(0.5)
    while m < Float32(0.5):
        m = m * Float32(2.0)
        sc = sc * Float32(2.0)
    return SIMD[DType.float32, 2](sc, Float32(0.0))


@always_inline
def _td_y(a: F32Ptr, n: Int, k: Int, cnt: Int, i: Int, q: Int) -> Float32:
    """Y[i, q]: reflector k + q (stored in A's column k + q, rows > k + q)."""
    if q < cnt and i >= k + q + 1 and i < n:
        return a.unsafe_load(i * n + k + q)
    return Float32(0.0)



@always_inline
def td_bisect_item(dd: F32Ptr, ee: F32Ptr, info: F32Ptr, wh: F32Ptr, wl: F32Ptr, n: Int, k: Int):
    """`td_bisect_kernel`'s thread k (k < n): the k-th smallest eigenvalue of
    the scaled T by Sturm-count bisection in df64. The host column
    (x_decomp/eigh_tridiag_host.mojo) runs the same item."""
    var sb = td_scale_kern(dd, ee, n)
    var sc = sb[0]
    if sb[1] != Float32(0.0):
        info.unsafe_store(2, Float32(1.0))
    if k == 0:
        info.unsafe_store(0, sc)  # read by td_gap_kernel / td_vec_kernel
    var glo = Float32(3.0e38)
    var ghi = Float32(-3.0e38)
    for i in range(n):
        var r = Float32(0.0)
        if i > 0:
            r = tf_add(r, abs(tf_mul(ee.unsafe_load(i - 1), sc)))
        if i < n - 1:
            r = tf_add(r, abs(tf_mul(ee.unsafe_load(i), sc)))
        var d = tf_mul(dd.unsafe_load(i), sc)
        glo = min(glo, tf_sub(d, r))
        ghi = max(ghi, tf_add(d, r))
    var pad = tf_fma(Float32(1.0e-4), max(tf_sub(ghi, glo), max(abs(glo), abs(ghi))), Float32(1.0e-20))
    var lo = DF(tf_sub(glo, pad), Float32(0.0))
    var hi = DF(tf_add(ghi, pad), Float32(0.0))
    for _ in range(TD_BISECT_MAX):
        var wd = df_sub(hi, lo)
        if wd[0] <= tf_fma(TD_EPS_DF, max(abs(lo[0]), abs(hi[0])), TD_PIVMIN):
            break
        var mid = df_add(lo, DF(tf_mul(wd[0], Float32(0.5)), tf_mul(wd[1], Float32(0.5))))
        if td_sturm_kern(dd, ee, n, sc, mid) > k:
            hi = mid
        else:
            lo = mid
    var wf = df_sub(hi, lo)
    var lam = df_add(lo, DF(tf_mul(wf[0], Float32(0.5)), tf_mul(wf[1], Float32(0.5))))
    wh.unsafe_store(k, lam[0])
    wl.unsafe_store(k, lam[1])


@always_inline
def td_gap_item(wh: F32Ptr, wl: F32Ptr, info: F32Ptr, w_out: F32Ptr, n: Int, k: Int):
    """`td_gap_kernel`'s thread k (k < n): w_out[k] unscaled, the gap refusal."""
    var sc = info.unsafe_load(0)
    var wk = DF(wh.unsafe_load(k), wl.unsafe_load(k))
    var g = Float32(3.0e38)
    if k > 0:
        g = min(g, df_sub(wk, DF(wh.unsafe_load(k - 1), wl.unsafe_load(k - 1)))[0])
    if k < n - 1:
        g = min(g, df_sub(DF(wh.unsafe_load(k + 1), wl.unsafe_load(k + 1)), wk)[0])
    var scale = max(abs(wh.unsafe_load(0)), abs(wh.unsafe_load(n - 1)))
    if not (g >= tf_mul(TD_GAP_MIN_REL, scale)) or not td_finite(wk[0]):
        info.unsafe_store(2, Float32(1.0))
    w_out.unsafe_store(k, tf_div(tf_add(wk[0], wk[1]), sc))


@always_inline
def td_vec_item(
    dd: F32Ptr, ee: F32Ptr, info: F32Ptr, wh: F32Ptr, wl: F32Ptr,
    dph: F32Ptr, dpl: F32Ptr, dmh: F32Ptr, dml: F32Ptr, z: F32Ptr, n: Int, k: Int, col: Int, ld: Int,
):
    """`td_vec_kernel`'s thread k (k < n): T's unit eigenvector for lambda_k
    into column `col` of z (row stride `ld`; D+ / D- scratch at [i ld + col]) by the twisted factorization in
    df64. The decompositions' solves pass col = k, ld = n; linalg.eigh_tridiagonal's selected columns col = k - il,
    ld = the selected count (lane w530-t8: the indices only; no arithmetic changed)."""
    var sc = info.unsafe_load(0)
    var lam = DF(wh.unsafe_load(k), wl.unsafe_load(k))
    # D+ (top down)
    var dp = df_guard(df_sub(DF(tf_mul(dd.unsafe_load(0), sc), Float32(0.0)), lam))
    dph.unsafe_store(col, dp[0])
    dpl.unsafe_store(col, dp[1])
    for i in range(1, n):
        var e = tf_mul(ee.unsafe_load(i - 1), sc)
        var dl = df_sub(DF(tf_mul(dd.unsafe_load(i), sc), Float32(0.0)), lam)
        dp = df_guard(df_sub(dl, df_div(df_sq(e), dp)))
        dph.unsafe_store(i * ld + col, dp[0])
        dpl.unsafe_store(i * ld + col, dp[1])
    # D- (bottom up) and the twist index r = argmin |gamma|
    var dl0 = df_sub(DF(tf_mul(dd.unsafe_load(n - 1), sc), Float32(0.0)), lam)
    var dm = df_guard(dl0)
    dmh.unsafe_store((n - 1) * ld + col, dm[0])
    dml.unsafe_store((n - 1) * ld + col, dm[1])
    var g0 = df_sub(df_add(dp, dm), dl0)
    var best = abs(g0[0])
    var r = n - 1
    for tb in range(n - 1):
        var ib = n - 2 - tb
        var e = tf_mul(ee.unsafe_load(ib), sc)
        var dl = df_sub(DF(tf_mul(dd.unsafe_load(ib), sc), Float32(0.0)), lam)
        dm = df_guard(df_sub(dl, df_div(df_sq(e), dm)))
        dmh.unsafe_store(ib * ld + col, dm[0])
        dml.unsafe_store(ib * ld + col, dm[1])
        var dpi = DF(dph.unsafe_load(ib * ld + col), dpl.unsafe_load(ib * ld + col))
        var g = df_sub(df_add(dpi, dm), dl)
        if abs(g[0]) < best:
            best = abs(g[0])
            r = ib
    # z_r = 1, then out from r in both directions (df64 running values)
    z.unsafe_store(r * ld + col, Float32(1.0))
    var nrm = Float32(1.0)
    var zc = DF(Float32(1.0), Float32(0.0))
    var zp = DF(Float32(0.0), Float32(0.0))
    var ii = r - 1
    while ii >= 0:
        var e = tf_mul(ee.unsafe_load(ii), sc)
        var zn = DF(Float32(0.0), Float32(0.0))
        if zc[0] != Float32(0.0):
            var dpi = DF(dph.unsafe_load(ii * ld + col), dpl.unsafe_load(ii * ld + col))
            zn = df_neg(df_mul(df_div(DF(e, Float32(0.0)), dpi), zc))
        elif e != Float32(0.0):
            # z_{i+1} = 0: row i + 1 gives z_i = -(e_{i+1} / e_i) z_{i+2}
            var e1 = tf_mul(ee.unsafe_load(ii + 1), sc)
            zn = df_neg(df_mul(df_div(DF(e1, Float32(0.0)), DF(e, Float32(0.0))), zp))
        var zf = tf_add(zn[0], zn[1])
        z.unsafe_store(ii * ld + col, zf)
        nrm = tf_fma(zf, zf, nrm)
        zp = zc
        zc = zn
        ii -= 1
    zc = DF(Float32(1.0), Float32(0.0))
    zp = DF(Float32(0.0), Float32(0.0))
    ii = r
    while ii < n - 1:
        var e = tf_mul(ee.unsafe_load(ii), sc)
        var zn = DF(Float32(0.0), Float32(0.0))
        if zc[0] != Float32(0.0):
            var dmi = DF(dmh.unsafe_load((ii + 1) * ld + col), dml.unsafe_load((ii + 1) * ld + col))
            zn = df_neg(df_mul(df_div(DF(e, Float32(0.0)), dmi), zc))
        elif ii >= 1 and e != Float32(0.0):
            # z_i = 0: row i gives z_{i+1} = -(e_{i-1} / e_i) z_{i-1}
            var e1 = tf_mul(ee.unsafe_load(ii - 1), sc)
            zn = df_neg(df_mul(df_div(DF(e1, Float32(0.0)), DF(e, Float32(0.0))), zp))
        var zf = tf_add(zn[0], zn[1])
        z.unsafe_store((ii + 1) * ld + col, zf)
        nrm = tf_fma(zf, zf, nrm)
        zp = zc
        zc = zn
        ii += 1
    if not td_finite(nrm) or not (nrm > Float32(0.0)):
        info.unsafe_store(2, Float32(1.0))
        return
    var inv = tf_div(Float32(1.0), tf_sqrt(nrm))
    for t in range(n):
        z.unsafe_store(t * ld + col, tf_mul(z.unsafe_load(t * ld + col), inv))


@always_inline
def td_tfac_item(gm: F32Ptr, tau: F32Ptr, tf: F32Ptr, n_in: Int, panel: Int, r: Int):
    """`td_tfac_kernel`'s thread r of block `panel`: row r of the panel's
    larft T (forward, columnwise)."""
    var k = panel * TD_NB
    var cnt = min(TD_NB, Int(n_in) - 1 - k)
    var offset = panel * TD_NB * TD_NB
    var row = Array[Float32, TD_NB](fill=Float32(0.0))
    for i in range(TD_NB):
        if i < cnt:
            var ti = tau.unsafe_load(k + i)
            if r == i:
                row[i] = ti
            elif r < i:
                var s = Float32(0.0)
                for q in range(r, i):
                    s = tf_fma(row[q], gm.unsafe_load(offset + q * TD_NB + i), s)
                row[i] = tf_mul(-ti, s)
    for i in range(TD_NB):
        tf.unsafe_store(offset + r * TD_NB + i, row[i])


# ===========================================================================
# linalg.eigh_tridiagonal / eigvalsh_tridiagonal on float32 input (lane w530-t8, 2026-12-20): the selection, the
# power-of-two scale and the sign rule around the items above, so the public functions run THIS body (the dense
# eigh's and the Lanczos T solve's bisection, gap test and twisted vectors). Run by decomposition/tridiag_fn_run.mojo
# on the host column and in its kernels, one item per index; none of these is read by the decompositions' solves.
#
# THE SECOND BODY OF THIS OPERATION, AND WHY (audit w530-t8a; AGENTS.md "No duplicates": the reason at both sites;
# its twin is core/tridiag64.mojo's module note). The float64 precision of the symmetric tridiagonal eigenproblem is
# core/tridiag64.mojo (scipy.signal.windows.dpss's tapers and these functions on float64 input). The two share the
# method of the eigenvalues (Sturm-count bisection from the widened Gershgorin interval, LAPACK dlaebz's pivot floor,
# the count of an eigenvalue equal to x included), the selection, the power-of-two scale and the sign rule, at two
# widths: double-float (about 48 bits) words here, float64 words there. They differ in the eigenvectors: here the
# twisted factorization with the Jacobi of the dense T for a refused problem (the dense eigh's measured tridiagonal
# route, EXP:476 KEEP: AMD 8620.1 -> 353.7 ms, NV 21119.9 -> 367.2 ms; a measured winner is not replaced without a
# measurement, AGENTS.md "When a removal needs a measurement"), there inverse iteration with LAPACK dstein's clusters
# (DPSS's own statements before the fold, SciPy's stebz + stein, float64 words that the Apple GPU runs as soft
# binary64). One float32 body and one float64 body, as the special functions keep; neither precision has a copy.
# ===========================================================================


@always_inline
def tf_ldexp(x: Float32, k: Int) -> Float32:
    """x 2^k through the exponent field: exact for a normal result; a signed zero where the result would be subnormal
    (the route's flush, as `tf_mul` by the power of two gives); an infinity past the largest float32. Zero, an
    infinity and NaN are returned as they are (the inputs are flushed before, so a zero exponent field is a zero)."""
    var bits = bitcast[DType.uint32](x)
    var ex = Int((bits >> 23) & UInt32(0xFF))
    if ex == 0:
        return ftz(x)
    if ex == 255:
        return x
    var e2 = ex + k
    var sign = bits & UInt32(0x80000000)
    if e2 <= 0:
        return bitcast[DType.float32](sign)
    if e2 >= 255:
        return bitcast[DType.float32](sign | UInt32(0x7F800000))
    return bitcast[DType.float32]((bits & UInt32(0x807FFFFF)) | (UInt32(e2) << 23))


@always_inline
def td_tmax(dd: F32Ptr, ee: F32Ptr, n: Int) -> Float32:
    """max(|d|, |e|) of a (flushed) T: `td_scale_kern`'s maximum."""
    var m = Float32(0.0)
    for i in range(n):  # the diagonal and off-diagonal, ascending
        m = max(m, abs(dd.unsafe_load(i)))
        if i < n - 1:
            m = max(m, abs(ee.unsafe_load(i)))
    return m


@always_inline
def td_pow2_exponent(m: Float32) -> Int:
    """k with m 2^k in [1, 2) for a positive normal m (so `td_scale_kern` of the scaled T answers 1: the scale the
    items would take, applied before them, exactly; any finite T is then in their range); 0 for m == 0."""
    if not (m > Float32(0.0)):
        return 0
    var ex = Int((bitcast[DType.uint32](m) >> 23) & UInt32(0xFF))
    return 127 - ex


@always_inline
def td_bounds(dd: F32Ptr, ee: F32Ptr, n: Int) -> SIMD[DType.float32, 2]:
    """(lo, hi): `td_bisect_item`'s widened Gershgorin interval of the scaled T (its sc = 1): every eigenvalue lies
    strictly inside."""
    var glo = Float32(3.0e38)
    var ghi = Float32(-3.0e38)
    for i in range(n):  # the rows' discs, ascending
        var r = Float32(0.0)
        if i > 0:
            r = tf_add(r, abs(ee.unsafe_load(i - 1)))
        if i < n - 1:
            r = tf_add(r, abs(ee.unsafe_load(i)))
        var d = dd.unsafe_load(i)
        glo = min(glo, tf_sub(d, r))
        ghi = max(ghi, tf_add(d, r))
    var pad = tf_fma(Float32(1.0e-4), max(tf_sub(ghi, glo), max(abs(glo), abs(ghi))), Float32(1.0e-20))
    return SIMD[DType.float32, 2](tf_sub(glo, pad), tf_add(ghi, pad))


@always_inline
def td_count_item(dd: F32Ptr, ee: F32Ptr, n: Int, xh: Float32, xl: Float32, k: Int) -> Int:
    """The eigenvalues of the scaled T at or below x = (xh + xl) 2^k (select='v''s bound, given as a float32 pair so
    a float64 bound keeps 48 bits): 0 below the widened Gershgorin interval, n above it, else `td_sturm_kern` (an
    eigenvalue equal to x counts: its pivot becomes -TD_PIVMIN)."""
    var x0 = tf_ldexp(xh, k)
    var b = td_bounds(dd, ee, n)
    if x0 < b[0]:
        return 0
    if x0 > b[1]:
        return n
    return td_sturm_kern(dd, ee, n, Float32(1.0), DF(x0, tf_ldexp(xl, k)))


@always_inline
def td_sel_bisect_index(u: Int, il: Int, count: Int, n: Int, vectors: Bool) -> Int:
    """Bisection unit u's eigenvalue index for the selection [il, il + count): eigenvalues only, units 0 .. count - 1
    are il .. il + count - 1; with vectors, units 0 .. count + 1 are il - 1 .. il + count (`td_gap_item` reads the
    neighbours) and units count + 2, count + 3 are 0 and n - 1 (its scale and `info[0]`) when the units before do not
    already hold them; -1: no index (so no index is bisected twice)."""
    if not vectors:
        return il + u if u < count else -1
    if u < count + 2:
        var k = il - 1 + u
        return k if (k >= 0 and k < n) else -1
    if u == count + 2:
        return 0 if il - 1 > 0 else -1
    if u == count + 3:
        return n - 1 if il + count < n - 1 else -1
    return -1


@always_inline
def td_value(wh: F32Ptr, wl: F32Ptr, info: F32Ptr, k: Int) -> Float32:
    """`td_gap_item`'s value of lambda_k (unscaled by info[0]) without its gap test: the eigenvalues-only output."""
    return tf_div(tf_add(wh.unsafe_load(k), wl.unsafe_load(k)), info.unsafe_load(0))


@always_inline
def td_sign_col_item(z: F32Ptr, n: Int, ld: Int, col: Int):
    """`sign_flip_kernel`'s rule (x_decomp/pca_oracle.mojo `host_sign_flip`) on column `col` of z (row stride ld):
    negated when its first entry of largest magnitude is negative. The same words as the decompositions' flip."""
    var biggest = Float32(0.0)
    var first = -1
    for f in range(n):  # the column's rows, ascending (the first maximum is kept)
        var m = abs(z.unsafe_load(f * ld + col))
        if m > biggest:
            biggest = m
            first = f
    if first >= 0 and z.unsafe_load(first * ld + col) < Float32(0.0):
        for f in range(n):  # the negation
            z.unsafe_store(f * ld + col, -z.unsafe_load(f * ld + col))
