# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The forecast of a GARCH model's mean, and the variance of the forecast series (arch's `HARX.forecast`: `_ar_forecast`,
`_ar_to_impulse` and the sums over the impulse's squares): one element a series. The executor body that stages it:
sequence/garch_sim_impl.mojo `garch_mean_impl`.

The windows of the mean (sequence/garch_spec.mojo) are one autoregression: the coefficient of y[t - l] is
a_l = sum of b_j / (hi_j - lo_j) over the windows with lo_j < l <= hi_j. The mean of step k is
mu + sum_l a_l y[n + k - l] + sum_i c_i x[k, i], the steps already forecast standing for the values not seen, l
ascending; the variance of step k is sum_{i <= k} v_i w_{k - i}^2, v the residual variances, w_0 = 1 and
w_i = sum_{l <= i} a_l w_{i - l}. With no window it is the residual variance itself. A series' steps are a recursion;
the series run in parallel."""
from sequence.garch import GarchGen, garch_fit_resid, garch_gram_entry, garch_mean_start, garch_regressor
from sequence.ops import Args, add, fma3, ld, mul, st, sub
from checks.numerics import ftz, identical_div

#: the powers of ten a float32 variance can be moved by
comptime GARCH_SCALE_MOST = 19
#: the words of a series' mean start in `op_garch_scale`'s scratch: at most 16 coefficients
comptime GARCH_SCALE_COEFS = 16


def op_garch_scale(t: Int, a: Args):
    """Series t's scale and the scaled series (arch's `_check_scale`, `rescale=True`): the power of ten that brings the
    variance of the residuals at the mean's starting values into [0.1, 10000); 1 when it is there, or is 0 or not
    finite. p0 y [B, n], p1 the scales [B] out, p3 the scaled series [B, n] out, p5 scratch [B, i6], p8 the windows, p9
    the regressors; i0 n, i5 constant mean, f3 the held-back observations, f4 nl, f5 kx: `op_garch`'s arguments."""
    var hold = Int(a.f3)
    var nl = Int(a.f4)
    var kx = Int(a.f5)
    var kr = nl + kx
    var n = a.i0 - hold
    var whole = a.p0.unsafe_offset(t * a.i0)
    var y = whole.unsafe_offset(hold)
    var x = a.p5.unsafe_offset(t * a.i6)
    var r = x.unsafe_offset(GARCH_SCALE_COEFS)
    var ge = GarchGen(Float32(2.0), kr, r.unsafe_offset(n))
    st(x, 0, Float32(0.0))
    if kr > 0:
        for i in range(n * kr):
            st(ge.X, i, garch_regressor(whole, a.p9, a.p8, nl, kx, hold + i // kr, i % kr))
        var table = ge.X.unsafe_offset(n * kr)
        for e in range((kr + 1) * (kr + 2)):  # small-loop(the least squares table)
            st(table, e, garch_gram_entry(y, ge, n, e))
        garch_mean_start(table, kr, x)
    elif a.i5 != 0:
        var total = Float32(0.0)
        for i in range(n):
            total = add(total, ld(y, i))
        st(x, 0, ftz(identical_div(total, Float32(n))))
    var mean = Float32(0.0)
    for i in range(n):
        var e = garch_fit_resid(ld(y, i), ld(x, 0), x.unsafe_offset(1), ge, i)
        st(r, i, e)
        mean = add(mean, e)
    mean = ftz(identical_div(mean, Float32(n)))
    var square = Float32(0.0)
    for i in range(n):
        var d = sub(ld(r, i), mean)
        square = fma3(d, d, square)
    var variance = ftz(identical_div(square, Float32(n)))
    var ten = Float32(1.0)  # the scale, or one over it when the series is made smaller
    var smaller = variance >= Float32(10000.0)
    if variance > Float32(0.0) and variance <= Float32(3.0e38):
        for _ in range(GARCH_SCALE_MOST):  # small-loop(the powers of ten)
            var scaled = mul(mul(variance, ten), ten)
            if smaller:
                scaled = ftz(identical_div(ftz(identical_div(variance, ten)), ten))
            if scaled >= Float32(0.1) and scaled < Float32(10000.0):
                break
            ten = mul(ten, Float32(10.0))
    st(a.p1, t, ftz(identical_div(Float32(1.0), ten)) if smaller else ten)
    var dst = a.p3.unsafe_offset(t * a.i0)
    for i in range(a.i0):
        var v = ld(whole, i)
        st(dst, i, ftz(identical_div(v, ten)) if smaller else mul(v, ten))


def op_garch_mean(t: Int, a: Args):
    """Series t. p0 y, p1 params, p2 residual variances, p3 mean out, p4 variance out, p5 scratch [B, i5], p8 the
    windows, p9 the regressors; i0 n, i1 h, i2 nl, i3 kx, i4 width, i5 the scratch's stride 2 M + 2 h, i6 M the longest
    lag."""
    var n = a.i0
    var h = a.i1
    var nl = a.i2
    var kx = a.i3
    var longest = a.i6
    var row = a.p1.unsafe_offset(t * a.i4)
    var weights = a.p5.unsafe_offset(t * a.i5)
    var path = weights.unsafe_offset(longest)
    var impulse = path.unsafe_offset(longest + h)
    for l in range(longest):  # small-loop(the mean's lags)
        st(weights, l, Float32(0.0))
    for j in range(nl):  # small-loop(the lag windows)
        var lo = Int(ld(a.p8, j))
        var hi = Int(ld(a.p8, nl + j))
        var share = ftz(identical_div(ld(row, 1 + j), Float32(hi - lo)))
        for l in range(lo, hi):  # small-loop(one lag window)
            st(weights, l, add(ld(weights, l), share))
    var y = a.p0.unsafe_offset(t * n)
    for l in range(longest):  # small-loop(the mean's lags)
        st(path, l, ld(y, n - longest + l))
    for k in range(h):  # small-loop(the horizon: a recursion, serial by nature)
        var m = ld(row, 0)
        for l in range(longest):  # small-loop(the mean's lags)
            m = fma3(ld(weights, l), ld(path, longest + k - 1 - l), m)
        for i in range(kx):  # small-loop(the regressors)
            m = fma3(ld(row, 1 + nl + i), ld(a.p9, k * kx + i), m)
        st(path, longest + k, m)
        st(a.p3, t * h + k, m)
        var w = Float32(1.0) if k == 0 else Float32(0.0)
        for l in range(min(longest, k)):  # small-loop(the mean's lags)
            w = fma3(ld(weights, l), ld(impulse, k - 1 - l), w)
        st(impulse, k, w)
        var v = Float32(0.0)
        for i in range(k + 1):  # small-loop(the steps before)
            var gain = ld(impulse, k - i)
            v = fma3(mul(gain, gain), ld(a.p2, t * h + i), v)
        st(a.p4, t * h + k, v)
