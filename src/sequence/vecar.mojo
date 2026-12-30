# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""VAR(p) by ordinary least squares, one regression per equation sharing one
design, as statsmodels `statsmodels/tsa/vector_ar/var_model.py`
(`VAR._estimate_var`, `util.get_var_endog`): the design row of time t is
[1 (trend 'c'), t ('ct'), t^2 ('ctt'), y_{t-1}, ..., y_{t-p}], the lag-1 block first.

The solve is ours (statsmodels calls LAPACK's lstsq in float64): every design
column is scaled by a power of two chosen from its largest magnitude (exact:
it moves only the exponent), the normal equations Z'Z B = Z'Y are formed by
the lane's fixed-order GEMM, and one thread factors Z'Z by Cholesky and solves
every equation's column; the coefficients are scaled back by the same powers
of two. A non-positive pivot (a rank-deficient design) is reported through a
status word, never as a NaN.
"""
from std.memory import bitcast

from cholesky.logdet_fold import logdet_serial
from sequence.ops import FP, Args, add, div, fma3, gemm_dot, ld, mul, st, sub
from checks.numerics import ftz, identical_sqrt


def op_var_design(t: Int, a: Args):
    """Row r = t // i5, column c = t % i5 of Z [R, m] and, for c < K, of the
    target Ys [R, K]. p0 y [n, K], p1 Z, p2 Ys; i0 K, i1 p, i2 k_trend, i3 m. Exogenous regressors (statsmodels' order:
    trend, exog, lags): i4 their count, p3 exog [n, i4], the row of the target's own time. i5: a row's elements, the
    larger of m and K (a target row is longer than the design's with few or no lags). i6: the first lag's column, i5 where
    there is no lag: resolved once a fit, so an element of a lag takes the one test of its column's kind."""
    var K = a.i0
    var p = a.i1
    var kt = a.i2
    var m = a.i3
    var kx = a.i4
    var w = a.i5
    var r = t // w
    var c = t - r * w
    if c >= a.i6:
        var j = c - a.i6
        var lag = j // K + 1
        var var_ = j - (lag - 1) * K
        st(a.p1, t, ld(a.p0, (p + r - lag) * K + var_))  # (with a lag m >= K, so i5 is m and t is r m + c)
    elif c < kt + kx:
        var v: Float32
        if c < kt:
            # trend 'c', 'ct', 'ctt': 1, t and t t, t counting the observations from 1 (statsmodels')
            v = Float32(1.0)
            if c > 0:
                v = Float32(p + r + 1)
                if c > 1:
                    v = mul(v, v)
        else:
            v = ld(a.p3, (p + r) * kx + c - kt)
        st(a.p1, r * m + c, v)
    if c < K:
        st(a.p2, r * K + c, ld(a.p0, (p + r) * K + c))


def pow2_scale(maxabs: Float32) -> Float32:
    """2^-e with e the unbiased exponent of maxabs (1 for 0 or a subnormal):
    maxabs * scale lies in [1, 2)."""
    var bits = bitcast[DType.uint32](maxabs)
    var e = Int((bits >> 23) & 0xFF)
    if e == 0:
        return Float32(1.0)
    var se = 254 - e   # biased exponent of 2^-(e-127)
    if se < 1:
        return Float32(1.0)
    return bitcast[DType.float32](UInt32(se) << 23)


def op_colscale(t: Int, a: Args):
    """Column t of p0 [R, m] scaled by a power of two into [1, 2) at its
    largest magnitude; p1[t] = the scale. i0 R, i1 m."""
    var R = a.i0
    var m = a.i1
    var mx = Float32(0.0)
    for r in range(R):
        var v = abs(ld(a.p0, r * m + t))
        if v > mx:
            mx = v
    var s = pow2_scale(mx)
    for r in range(R):
        st(a.p0, r * m + t, mul(ld(a.p0, r * m + t), s))
    st(a.p1, t, s)


@always_inline
def var_pivot_tolerance(diagonal: Float32, m: Int) -> Float32:
    # A dependent column can leave a small positive residual after rounded
    # sqrt/divide/multiply steps. Use the original Gram diagonal and the
    # m-term float32 error budget on both the serial and threadgroup routes.
    return mul(abs(diagonal), mul(Float32(m), Float32(1.1920928955078125e-7)))


def op_cholsolve(t: Int, a: Args):
    """One thread: G [m, m] (in place, lower Cholesky factor) and B [m, K]
    (in place, the solution of G X = B). p0 G, p1 B, p2 status [1]
    (0 ok, 1 + column of the first non-positive pivot); i0 m, i1 K."""
    var m = a.i0
    var K = a.i1
    for j in range(m):
        var diagonal = ld(a.p0, j * m + j)
        var d = diagonal
        for k in range(j):
            var l = ld(a.p0, j * m + k)
            d = sub(d, mul(l, l))
        var rank_tol = var_pivot_tolerance(diagonal, m)
        if not (d > rank_tol):
            st(a.p2, 0, Float32(1 + j))
            return
        var ljj = ftz(identical_sqrt(d))
        st(a.p0, j * m + j, ljj)
        for i in range(j + 1, m):
            var v = ld(a.p0, i * m + j)
            for k in range(j):
                v = sub(v, mul(ld(a.p0, i * m + k), ld(a.p0, j * m + k)))
            st(a.p0, i * m + j, div(v, ljj))
    for c in range(K):
        # forward: L z = b
        for i in range(m):
            var v = ld(a.p1, i * K + c)
            for k in range(i):
                v = sub(v, mul(ld(a.p0, i * m + k), ld(a.p1, k * K + c)))
            st(a.p1, i * K + c, div(v, ld(a.p0, i * m + i)))
        # backward: L' x = z
        var i = m - 1
        while i >= 0:
            var v = ld(a.p1, i * K + c)
            for k in range(i + 1, m):
                v = sub(v, mul(ld(a.p0, k * m + i), ld(a.p1, k * K + c)))
            st(a.p1, i * K + c, div(v, ld(a.p0, i * m + i)))
            i -= 1
    st(a.p2, 0, Float32(0.0))


def op_var_logdet(t: Int, a: Args):
    """One thread: p2[0] = log |S| from the lower factor p0 [K, K] that op_cholsolve left (cholesky/logdet_fold.mojo's
    order, the library's), -inf where that op's status word p3[0] says a pivot was not positive: a singular
    covariance, whose log-determinant is that. p1 scratch [K], the diagonal; i0 K."""
    var K = a.i0
    if ld(a.p3, 0) != Float32(0.0):
        st(a.p2, 0, bitcast[DType.float32](UInt32(0xFF800000)))
        return
    for j in range(K):  # the model's variables
        st(a.p1, j, ld(a.p0, j * K + j))
    # (first compile check, 2026-12-30) the fold takes a pointer of any origin; a.p1 is the kernel's untracked one
    st(a.p2, 0, logdet_serial(MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(a.p1)), K))


def op_rowscale(t: Int, a: Args):
    """p0[r, :] *= p1[r] for element t of p0 [m, K]; i1 K."""
    var r = t // a.i1
    st(a.p0, t, mul(ld(a.p0, t), ld(a.p1, r)))


def op_var_forecast(t: Int, a: Args):
    """One thread: p2 [h, K] = the VAR recursion from the last p rows of
    p0 [p, K] under params p1 [m, K] (statsmodels' layout: trend row first,
    then the exogenous rows, then lag 1's K rows, ...). i0 K, i1 p, i2 k_trend,
    i3 h, i4 the exogenous regressors, p3 their future values [h, i4]. The sum for
    y_t[j] runs trend, exog, then lag 1 variables 0..K-1, then lag 2, ..."""
    var K = a.i0
    var p = a.i1
    var kt = a.i2
    var h = a.i3
    var kx = a.i4
    for s in range(h):
        for j in range(K):
            var acc = Float32(0.0)
            if kt == 1:
                acc = ld(a.p1, j)
            for e in range(kx):
                acc = fma3(ld(a.p1, (kt + e) * K + j), ld(a.p3, s * kx + e), acc)
            for lag in range(1, p + 1):
                for v in range(K):
                    var idx = s - lag
                    var x: Float32
                    if idx >= 0:
                        x = ld(a.p2, idx * K + v)
                    else:
                        x = ld(a.p0, (p + idx) * K + v)
                    acc = fma3(ld(a.p1, (kt + kx + (lag - 1) * K + v) * K + j), x, acc)
            st(a.p2, s * K + j, acc)


def op_sub(t: Int, a: Args):
    """p2[t] = p0[t] - p1[t]."""
    st(a.p2, t, sub(ld(a.p0, t), ld(a.p1, t)))


def op_scale(t: Int, a: Args):
    """p0[t] *= f0."""
    st(a.p0, t, mul(ld(a.p0, t), a.f0))


# The two fused epilogue ops of the Apple `fast` VAR fit (op_var_resid, op_var_sigma; TSA2_VAR) are in
# sequence/vecar_fast.mojo (fast-only): the dispatch imports each inside its TSA2_VAR op branch.
