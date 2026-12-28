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
from sequence.ops import Args, add, fma3, ld, mul, st
from checks.numerics import ftz, identical_div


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
