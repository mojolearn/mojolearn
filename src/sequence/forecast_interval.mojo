# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Prediction intervals and in-sample fitted values of the theta, ETS and Croston forecasters: the element bodies
(no launch, no allocation). Float32; one series an element for theta and ETS, one (series, prefix) or one (series,
step, level) for Croston. Nothing here runs unless a caller asks for an interval or for the fitted values.

Provenance: the public behaviour of statsforecast (`forecast_theta`, `forecast_ets`, `_croston_classic`,
`ConformalIntervals`) and the variance formulas of Hyndman, Koehler, Ord and Snyder, "Forecasting with Exponential
Smoothing" (2008), chapter 6.

THETA. sigma is the standard deviation (n - 1) of the residuals y - fitted from the fourth on. statsforecast draws 200
Gaussian paths of the model's own recursion with a seed and reports their quantiles. The recursion is linear in the
draws, so the distribution those paths sample is Gaussian about the point forecast; its standard deviation is computed
here exactly (`op_theta_interval`: the 3 x 3 covariance of level, mean and drift carried from step to step), so no seed
and no sampling error enters. A multiplicative season scales the half width, as it scales the paths there.

ETS. sigma2 is the sum of the squared errors over n - k - 2, k the estimated smoothing parameters and initial states
(the reference counts the error's variance as one parameter more: n - n_params - 1); the fitted values' intervals take
the residuals' sum of squares over n - k - 1 (its n - n_params). Additive error: 1 + the sum
of c_j^2, c_j = alpha + beta phi_j + gamma [m divides j]. Multiplicative error without a multiplicative season: the
theta recursion of the book's class 2. Multiplicative error and season: class 3, the mean and covariance of the state
(`_ets_mm_bounds`). A multiplicative trend: simulated paths, as there (sequence/ets_paths.mojo). Additive error with a
multiplicative season is no model of the reference (ets_f: "Forbidden model combination"); the caller refuses its
interval.

CROSTON. The fitted value of step i is the forecast from the first i observations: NaN for the first, the observation
before while there was no demand, and for the optimized variant smoothings optimized on those observations alone. The
intervals are conformal: the absolute errors of the forecasts of the last n_windows windows of h steps, and at each step
a quantile (numpy's linear one) of point - errors and point + errors.

Read against statsforecast 2.1.1 (lane w1007). Its rules that are not followed (what a user sees of them is in
docs-site/notes/reference_differences.md): its theta paths move the mean and the drift of the static models too and take
each step's drift from the mean after the draw, where the models' own recursion (its theta.cpp `update`) does neither;
its class 1 seasonal terms count the seasons of the whole horizon at every step, its class 2 with a trend and an additive
season multiplies alpha and beta, and its class 3 keeps the state's first mean at every step and adds the trend to the
level undamped. The book's formulas are used in each case. Its Croston fitted values before the first positive
observation divide the last one by the intervals once the series has a demand later, and do not when it has none: a
fitted value there follows what comes after it; here it is the forecast from the observations before it."""
from std.math import inf
from std.memory import bitcast

from sequence.croston import croston_compact, croston_ratio, croston_scan
from sequence.ets import ERR_A, ERR_M, ETS_FINAL_HEAD, SEAS_M, SEAS_N, ets_final_width, ets_fitted
from sequence.ops import FP, Args, add, fma3, ld, mul, st, sub
from sequence.theta import DOTM, DSTM, theta_deseason, theta_run
from sequence.vecar import op_var_logdet
from checks.numerics import ftz, identical_div, identical_sqrt


@always_inline
def _div(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(a, b))


@always_inline
def _sqrt(a: Float32) -> Float32:
    return ftz(identical_sqrt(a))


@always_inline
def _nan() -> Float32:
    return bitcast[DType.float32](UInt32(0x7FC00000))


@always_inline
def _bounds(center: Float32, half: Float32, z: FP, levels: Int, lo: FP, hi: FP):
    """center -/+ z_k half for each level k."""
    for k in range(levels):  # small-loop(the asked levels)
        var w = mul(ld(z, k), half)
        st(lo, k, sub(center, w))
        st(hi, k, add(center, w))


# ---------------------------------------------------------------- theta


@always_inline
def theta_interval_stride(n: Int, m: Int) -> Int:
    """Floats of scratch one series needs: the deseasonalized series, the trend, the season, the states and errors."""
    return 8 * n + (m if m > 1 else 1)


def op_theta_interval(t: Int, a: Args):
    """Series t. p0 y [B, n]; p1 the fit's info rows [B, 8]; p2 the point forecasts [B, h]; p3 scratch [B, i6]; p4 the
    levels' normal quantiles [L]; p5 / p6 lower and upper bounds [B, h, L] out; p7 fitted [B, n] out; p8 / p9 the
    fitted values' bounds [B, n, L] out. i0 n, i1 h, i2 m, i3 L, i4 write p7, p8, p9 (0 or 1), i6 the scratch stride."""
    var n = a.i0
    var h = a.i1
    var m = a.i2
    var levels = a.i3
    var yd = a.p3.unsafe_offset(t * a.i6)
    var trend = yd.unsafe_offset(n)
    var seas = trend.unsafe_offset(n)
    var states = seas.unsafe_offset(m if m > 1 else 1)
    var e = states.unsafe_offset(5 * n)
    var y = a.p0.unsafe_offset(t * n)
    var info = a.p1.unsafe_offset(t * 8)
    var alpha = ld(info, 1)
    var theta = ld(info, 2)
    var model = Int(ld(info, 4))
    var decompose = ld(info, 5) != Float32(0.0)
    var mult = ld(info, 6) != Float32(0.0)
    theta_deseason(y, n, m, decompose, mult, trend, seas, yd)
    _ = theta_run(yd, n, model, ld(info, 0), alpha, theta, states, e)
    for i in range(n):  # the residuals on the scale of y
        var v = ld(states, 5 * i + 4)
        if decompose:
            var s = ld(seas, i % m)
            v = mul(v, s) if mult else add(v, s)
        st(states, 5 * i + 4, v)
        st(e, i, sub(ld(y, i), v))
    # the first three are the burn-in the fit's own objective leaves out; a series of four has one left: all are read
    var first = 3 if n >= 5 else 0
    var count = n - first
    var mean = Float32(0.0)
    for i in range(first, n):
        mean = add(mean, ld(e, i))
    mean = _div(mean, Float32(count))
    var ss = Float32(0.0)
    for i in range(first, n):
        var d = sub(ld(e, i), mean)
        ss = fma3(d, d, ss)
    var sigma = _sqrt(_div(ss, Float32(count - 1)))
    if a.i4 != 0:
        for i in range(n):
            var v = ld(states, 5 * i + 4)
            st(a.p7, t * n + i, v)
            _bounds(v, sigma, a.p4, levels, a.p8.unsafe_offset((t * n + i) * levels),
                    a.p9.unsafe_offset((t * n + i) * levels))
    if levels == 0:
        return
    # THE STEPS' STANDARD DEVIATIONS in units of sigma. s = (level, mean of y, drift B) after observation i - 1; the
    # forecast of step i is c . s plus a constant and its error eps, and s moves to D s + g (c . s + eps):
    #   level' = (1 - alpha) level + alpha y,  mean' = (i mean + y) / (i + 1),
    #   B' = ((i - 1) B + 6 (y - mean) / (i + 1)) / (i + 2)
    # (sequence/theta.mojo `theta_forecast`). The static models read no mean and no B of the steps ahead: c = (1, 0, 0)
    var dyn = model == DSTM or model == DOTM
    var k = sub(Float32(1.0), _div(Float32(1.0), theta))
    var oma = sub(Float32(1.0), alpha)
    var pw = Float32(1.0)
    for _ in range(n):
        pw = mul(pw, oma)
    var p_ll = Float32(0.0)
    var p_lm = Float32(0.0)
    var p_lb = Float32(0.0)
    var p_mm = Float32(0.0)
    var p_mb = Float32(0.0)
    var p_bb = Float32(0.0)
    for j in range(h):  # the steps ahead (each reads the previous step's covariance)
        var i = n + j
        var pw1 = mul(pw, oma)
        var c_m = Float32(0.0)
        var c_b = Float32(0.0)
        if dyn:
            c_m = mul(k, pw)
            c_b = mul(k, sub(_div(sub(Float32(1.0), pw1), alpha), mul(pw, _div(Float32(i + 1), Float32(2.0)))))
        var q_l = fma3(c_b, p_lb, fma3(c_m, p_lm, p_ll))
        var q_m = fma3(c_b, p_mb, fma3(c_m, p_mm, p_lm))
        var q_b = fma3(c_b, p_bb, fma3(c_m, p_mb, p_lb))
        var v = add(fma3(c_b, q_b, fma3(c_m, q_m, q_l)), Float32(1.0))
        var half = mul(sigma, _sqrt(v))
        if decompose and mult:
            half = mul(half, ld(seas, (n - m + (j % m)) % m))
        var at = (t * h + j) * levels
        _bounds(ld(a.p2, t * h + j), half, a.p4, levels, a.p5.unsafe_offset(at), a.p6.unsafe_offset(at))
        var g_m = _div(Float32(1.0), Float32(i + 1))
        var g_b = _div(mul(Float32(6.0), g_m), Float32(i + 2))
        var r_m = _div(Float32(i), Float32(i + 1))
        var r_b = _div(Float32(i - 1), Float32(i + 2))
        var hv = mul(Float32(0.5), v)
        # u = D q + (v / 2) g: the new covariance is D P D' + u g' + g u'
        var u_l = fma3(hv, alpha, mul(oma, q_l))
        var u_m = fma3(hv, g_m, mul(r_m, q_m))
        var u_b = fma3(hv, g_b, sub(mul(r_b, q_b), mul(g_b, q_m)))
        var d_lm = sub(mul(r_b, p_lb), mul(g_b, p_lm))
        var d_mm = sub(mul(r_b, p_mb), mul(g_b, p_mm))
        var d_mb = sub(mul(r_b, p_bb), mul(g_b, p_mb))
        var n_ll = fma3(Float32(2.0), mul(u_l, alpha), mul(mul(oma, oma), p_ll))
        var n_lm = add(add(mul(mul(oma, r_m), p_lm), mul(u_l, g_m)), mul(alpha, u_m))
        var n_lb = add(add(mul(oma, d_lm), mul(u_l, g_b)), mul(alpha, u_b))
        var n_mm = fma3(Float32(2.0), mul(u_m, g_m), mul(mul(r_m, r_m), p_mm))
        var n_mb = add(add(mul(r_m, d_mm), mul(u_m, g_b)), mul(g_m, u_b))
        var n_bb = fma3(Float32(2.0), mul(u_b, g_b), sub(mul(r_b, d_mb), mul(g_b, d_mm)))
        p_ll = n_ll
        p_lm = n_lm
        p_lb = n_lb
        p_mm = n_mm
        p_mb = n_mb
        p_bb = n_bb
        pw = pw1


# ---------------------------------------------------------------- ETS


@always_inline
def ets_interval_stride(n: Int, h: Int, m: Int) -> Int:
    """Floats of scratch one series needs: the season's ring, the fitted values, two rows of the class 2 recursion."""
    return m + n + 2 * h


@always_inline
def _ets_mm_bounds(point: FP, z: FP, levels: Int, lo: FP, hi: FP, fin: FP, h: Int, m: Int, trend: Bool, alpha: Float32,
                   beta: Float32, gamma: Float32, phi: Float32, s2: Float32):
    """The bounds of the h steps of ETS(M, N | A | Ad, M) about their forecasts `point`, by the variance of each. Step
    `steps` reads the season state its own position last
    updated, s0 times (1 + gamma eps_k) for every k = steps - m, steps - 2 m, .. >= 1, and the level and trend x moved
    by x_k = (F + eps_k g w') x_{k-1}, w = (1, phi), g = (alpha, beta), F x = (l + phi b, phi b). u = x times those
    factors is a linear recursion in independent errors, so its mean m and covariance C are carried exactly for
    Gaussian errors (book, class 3): with G = g w' + gamma F and A = F + gamma s2 g w' at the steps that touch the
    season (gamma 0 at the others),
      m <- A m,   C <- A C A' + s2 G (C + m m') G' + 2 s2^2 gamma^2 g w' (C + m m') w g'
    and the variance is s0^2 ((1 + s2) w' C w + s2 (w' m)^2). The errors that touch step steps' season are at its earlier
    turns, so the steps of one position r + 1, r + 1 + m, .. are places of one recursion, run once a position."""
    var be = beta if trend else Float32(0.0)
    var ph = phi if trend else Float32(0.0)
    for r in range(min(m, h)):  # the positions of the season among the steps
        var ml = ld(fin, 0)
        var mb = ld(fin, 1) if trend else Float32(0.0)
        var cll = Float32(0.0)
        var clb = Float32(0.0)
        var cbb = Float32(0.0)
        var s0 = ld(fin, ETS_FINAL_HEAD + m - 1 - r)
        var due = r + 1  # the position's next step
        for k in range(1, h + 1):  # the steps (the error of each moves the state the last one left)
            var gk = Float32(0.0)
            if k == due:
                var wm = fma3(ph, mb, ml)
                var wcw = fma3(ph, fma3(ph, cbb, mul(Float32(2.0), clb)), cll)
                var v = mul(mul(s0, s0), fma3(s2, mul(wm, wm), mul(add(Float32(1.0), s2), wcw)))
                var at = (k - 1) * levels
                _bounds(ld(point, k - 1), _sqrt(v), z, levels, lo.unsafe_offset(at), hi.unsafe_offset(at))
                due += m
                if due > h:
                    break
                gk = gamma
            var ka = mul(gk, s2)
            # C w, F C w, w' C w; F C F'
            var al = fma3(ph, clb, cll)
            var ab = fma3(ph, cbb, clb)
            var ct = fma3(ph, ab, al)
            var fal = fma3(ph, ab, al)
            var fab = mul(ph, ab)
            var f_ll = fma3(ph, fma3(ph, cbb, mul(Float32(2.0), clb)), cll)
            var f_lb = mul(ph, fma3(ph, cbb, clb))
            var f_bb = mul(mul(ph, ph), cbb)
            # the same of the second moment C + m m'
            var q = fma3(ph, mb, ml)
            var fm_b = mul(ph, mb)
            var tt = fma3(q, q, ct)
            var sal = fma3(q, q, fal)
            var sab = fma3(fm_b, q, fab)
            var s_ll = fma3(q, q, f_ll)
            var s_lb = fma3(q, fm_b, f_lb)
            var s_bb = fma3(fm_b, fm_b, f_bb)
            # the coefficient of g g', and the vector whose product with g (both ways) is the cross term
            var gg = fma3(mul(ka, ka), ct, mul(s2, mul(tt, fma3(Float32(2.0), mul(ka, gk), Float32(1.0)))))
            var xl = fma3(ka, fal, mul(ka, sal))
            var xb = fma3(ka, fab, mul(ka, sab))
            var gk2 = mul(ka, gk)
            cll = fma3(gk2, s_ll, add(f_ll, fma3(gg, mul(alpha, alpha), mul(Float32(2.0), mul(xl, alpha)))))
            clb = fma3(gk2, s_lb, add(f_lb, fma3(gg, mul(alpha, be), add(mul(xl, be), mul(xb, alpha)))))
            cbb = fma3(gk2, s_bb, add(f_bb, fma3(gg, mul(be, be), mul(Float32(2.0), mul(xb, be)))))
            var kq = mul(ka, q)
            ml = fma3(alpha, kq, q)
            mb = fma3(be, kq, fm_b)


def op_ets_interval(t: Int, a: Args):
    """`ets_interval_series` of a fit whose series share one model without a multiplicative trend."""
    var m = a.i2 if a.i9 != SEAS_N else 1
    ets_interval_series[False](t, a, a.i7, a.i8, a.i9, a.p10.unsafe_offset(t * m),
                               a.p11.unsafe_offset(t * ets_final_width(m)))


@always_inline
def ets_interval_series[MT: Bool](t: Int, a: Args, err: Int, trend_form: Int, season: Int, states: FP, fin: FP):
    """Series t (MT: a multiplicative trend, whose bounds have no closed form: its error variance is left in the scratch
    instead, at the season's and the fitted values' end). p0 y [B, n]; p1 the fit's info
    rows [B, 10]; p2 the point forecasts [B, h]; p3 scratch [B, i6]; p4 the levels' normal quantiles [L]; p5 / p6
    lower and upper bounds [B, h, L] out; p7 fitted [B, n] out; p8 / p9 the fitted values' bounds [B, n, L] out;
    the series' own rows: `states` the initial seasonal states [m], `fin` the final states [ets_final_width(m)]. The
    series' model: `err` (0 A, 1 M), `trend_form` (0 N, 1 A), `season` (0 N, 1 A, 2 M). i0 n, i1 h, i2 m, i3 L, i4 write
    p7, p8, p9 (0 or 1), i6 the scratch stride."""
    var n = a.i0
    var h = a.i1
    var levels = a.i3
    var trend = MT or trend_form == 1
    var m = a.i2 if season != SEAS_N else 1
    var y = a.p0.unsafe_offset(t * n)
    var info = a.p1.unsafe_offset(t * 10)
    var ring = a.p3.unsafe_offset(t * a.i6)
    var fit = ring.unsafe_offset(m)
    var th = fit.unsafe_offset(n)
    var c2 = th.unsafe_offset(h)
    var alpha = ld(info, 0)
    var beta = ld(info, 1)
    var phi = ld(info, 2)
    var gamma = ld(info, 8) if season != SEAS_N else Float32(0.0)
    for j in range(m):  # small-loop(one series' seasonal states)
        st(ring, j, ld(states, j) if season != SEAS_N else Float32(0.0))
    ets_fitted[MT](y, n, err, trend, season, m, ring, alpha, beta, gamma, phi, ld(info, 3), ld(info, 4), fit)
    var ssa = Float32(0.0)
    var sse = Float32(0.0)
    for i in range(n):
        var f0 = ld(fit, i)
        var r = sub(ld(y, i), f0)
        ssa = fma3(r, r, ssa)
        if err == ERR_M:
            r = _div(r, add(f0, Float32(1e-10)) if abs(f0) < Float32(1e-10) else f0)  # (`ets_calc`'s relative error)
            sse = fma3(r, r, sse)
    if err == ERR_A:
        sse = ssa
    var free = n - 2 - Int(ld(info, 7))  # (at least 1: the shortest series the fit takes leaves none)
    var s2 = _div(sse, Float32(max(free, 1)))
    if a.i4 != 0:
        var se = _sqrt(_div(ssa, Float32(max(free + 1, 1))))
        for i in range(n):
            var v = ld(fit, i)
            st(a.p7, t * n + i, v)
            _bounds(v, se, a.p4, levels, a.p8.unsafe_offset((t * n + i) * levels),
                    a.p9.unsafe_offset((t * n + i) * levels))
    if levels == 0:
        return
    comptime if MT:
        st(th, 0, s2)  # the bounds are the paths' (sequence/ets_paths.mojo), which read the error's variance here
        return
    if err != ERR_A and season == SEAS_M:
        var first = t * h * levels
        _ets_mm_bounds(a.p2.unsafe_offset(t * h), a.p4, levels, a.p5.unsafe_offset(first), a.p6.unsafe_offset(first), fin, h,
                       m, trend, alpha, beta, gamma, phi, s2)
        return
    var acc = Float32(1.0)  # class 1's running 1 + the sum of c_j^2
    var pk = phi
    var phistar = phi
    for i in range(h):  # the steps ahead
        var f0 = ld(a.p2, t * h + i)
        var v: Float32
        if err == ERR_A:
            v = mul(s2, acc)
        else:
            # class 2: theta_i = f_i^2 + s2 sum_j c_j^2 theta_{i - j}; the variance (1 + s2) theta_i - f_i^2
            var s = Float32(0.0)
            for j in range(1, i + 1):
                s = fma3(ld(c2, j), ld(th, i - j), s)
            var w = fma3(s2, s, mul(f0, f0))
            st(th, i, w)
            v = mul(s2, add(s, w))
        var at = (t * h + i) * levels
        _bounds(f0, _sqrt(v), a.p4, levels, a.p5.unsafe_offset(at), a.p6.unsafe_offset(at))
        # c_{i + 1}
        var c = fma3(beta, phistar, alpha) if trend else alpha
        if season != SEAS_N and (i + 1) % m == 0:
            c = add(c, gamma)
        c = mul(c, c)
        if i + 1 < h:
            st(c2, i + 1, c)
        acc = add(acc, c)
        pk = mul(pk, phi)
        phistar = add(phistar, pk)


# ---------------------------------------------------------------- Croston


def op_croston_compact(t: Int, a: Args):
    """Series t's positive demands and the intervals between its nonzero observations, in order (p2 [B, 2 n] out, the
    layout of sequence/croston.mojo op_croston). A prefix of the series has a prefix of each. p0 y [B, n]; i0 n."""
    var dem = a.p2.unsafe_offset(t * 2 * a.i0)
    _ = croston_compact(a.p0.unsafe_offset(t * a.i0), a.i0, dem, dem.unsafe_offset(a.i0))


def op_croston_fitted(t: Int, a: Args):
    """Series t's fitted values under the fixed smoothings (classic, SBA), in one pass: p0 y [B, n]; p1 out [B, n];
    i0 n, i1 variant. The optimized variant's are `op_croston_prefix`'s: each has smoothings of its own."""
    _ = croston_scan[True](a.p0.unsafe_offset(t * a.i0), a.i0, a.i1, a.p1.unsafe_offset(t * a.i0))


def op_croston_prefix(t: Int, a: Args):
    """The Croston forecast from a prefix of a series: element t = series b x i2 + q. p0 y [B, n]; p1 out [B, i2]; p2
    `op_croston_compact`'s rows. i0 n, i1 variant, i2 the prefixes of a series; i3 0: prefix q has q observations (the
    fitted value of step q), 1: n - i4 + q i5 (the training part of window q; i4 the windows' steps, i5 a window's).
    From no observation at all it is NaN."""
    var n = a.i0
    var b = t // a.i2
    var q = t % a.i2
    var y = a.p0.unsafe_offset(b * n)
    var dem = a.p2.unsafe_offset(b * 2 * n)
    var length = q if a.i3 == 0 else n - a.i4 + q * a.i5
    if length == 0:
        st(a.p1, t, _nan())
        return
    var nd = 0
    var ni = 0
    for i in range(length):
        var v = ld(y, i)
        if v > Float32(0.0):
            nd += 1
        if v != Float32(0.0):
            ni += 1
    st(a.p1, t, croston_ratio(y, length, dem, nd, dem.unsafe_offset(n), ni, a.i1))


def op_croston_scores(t: Int, a: Args):
    """The conformity score of element t = (series, window, step): the absolute error of the window's flat forecast.
    p0 y [B, n]; p1 the windows' forecasts [B, W]; p2 out [B, W, H]. i0 n, i1 W, i2 H."""
    var wh = a.i1 * a.i2
    var b = t // wh
    var r = t % wh
    st(a.p2, t, abs(sub(ld(a.p0, b * a.i0 + a.i0 - wh + r), ld(a.p1, b * a.i1 + r // a.i2))))


@always_inline
def _score_rank(cs: FP, windows: Int, step: Int, rank: Int) -> Float32:
    """The rank-th smallest (from 1) of one step's scores, equal scores in window order."""
    for w in range(windows):  # small-loop(the calibration windows)
        var v = ld(cs, w * step)
        var below = 0
        for o in range(windows):  # small-loop(the calibration windows)
            var x = ld(cs, o * step)
            if x < v or (x == v and o < w):
                below += 1
        if below == rank - 1:
            return v
    return _nan()  # (a NaN score has no rank)


def op_croston_conformal(t: Int, a: Args):
    """The conformal bounds of element t = (series, step, level). p0 the point forecasts [B]; p1 the scores [B, W, H];
    p2 / p3 lower and upper bounds [B, h, L] out; p4 [L, 4], for each bound its place among the 2 W ascending values
    point - score and point + score: the rank below it, from 1, and the share of the way to the next (0: the rank
    itself). i0 W, i1 H (the scores' steps), i2 h (the steps asked, at most H), i3 L."""
    var windows = a.i0
    var level = t % a.i3
    var j = (t // a.i3) % a.i2
    var b = t // (a.i3 * a.i2)
    var cs = a.p1.unsafe_offset(b * windows * a.i1 + j)
    var point = ld(a.p0, b)
    for side in range(2):  # small-loop(the two bounds)
        var place = 4 * level + 2 * side
        var share = ld(a.p4, place + 1)
        var v = Float32(0.0)
        for up in range(2 if share > Float32(0.0) else 1):  # small-loop(the rank, and the next where it has a share)
            var r = Int(ld(a.p4, place)) + up
            # ascending, the values are point - the scores from the largest, then point + the scores from the smallest
            var s = _score_rank(cs, windows, a.i1, windows - r + 1 if r <= windows else r - windows)
            var x = sub(point, s) if r <= windows else add(point, s)
            v = x if up == 0 else fma3(share, sub(x, v), v)
        if side == 0:
            st(a.p2, t, v)
        else:
            st(a.p3, t, v)


def op_croston_bounds(t: Int, a: Args):
    """Series t's fitted values -/+ z sigma, sigma^2 the sum of the squared residuals (a NaN one left out) over n. p0 y
    [B, n]; p1 fitted [B, n]; p2 / p3 bounds [B, n, L] out; p4 the levels' normal quantiles [L]. i0 n, i1 L. The
    bounds of a NaN fitted value are the one NaN word: a GPU's subtraction makes a NaN of its own bits."""
    var n = a.i0
    var levels = a.i1
    var ss = Float32(0.0)
    for i in range(n):
        var f = ld(a.p1, t * n + i)
        if f == f:
            var r = sub(ld(a.p0, t * n + i), f)
            ss = fma3(r, r, ss)
    var sigma = _sqrt(_div(ss, Float32(n)))
    for i in range(n):
        var at = (t * n + i) * levels
        var f = ld(a.p1, t * n + i)
        if f == f:
            _bounds(f, sigma, a.p4, levels, a.p2.unsafe_offset(at), a.p3.unsafe_offset(at))
        else:
            for k in range(levels):  # small-loop(the asked levels)
                st(a.p2, at + k, _nan())
                st(a.p3, at + k, _nan())


# ---------------------------------------------------------------- ARIMA


@always_inline
def arima_interval_stride(p: Int, d: Int, q: Int, sp: Int, sd: Int, sq: Int, s: Int, h: Int) -> Int:
    """Floats of scratch one series needs: the two expanded polynomials and the h psi weights."""
    return (p + d + s * (sp + sd) + 1) + (q + s * sq + 1) + h


@always_inline
def _times_lags(poly: FP, degree: Int, c: FP, count: Int, lag: Int, sign: Float32) -> Int:
    """The polynomial in place times 1 + sign (c_1 B^lag + .. + c_count B^(count lag)); its new degree. The words past
    `degree` are zero."""
    var top = degree + count * lag
    var i = top
    while i > 0:  # from the highest power down, so every word read is still the old one
        var v = ld(poly, i)
        for k in range(1, count + 1):
            if i >= k * lag:
                v = fma3(mul(sign, ld(c, k - 1)), ld(poly, i - k * lag), v)
        st(poly, i, v)
        i -= 1
    return top


@always_inline
def _times_difference(poly: FP, degree: Int, lag: Int) -> Int:
    """The polynomial in place times 1 - B^lag; its new degree."""
    var i = degree + lag
    while i >= lag:
        st(poly, i, sub(ld(poly, i), ld(poly, i - lag)))
        i -= 1
    return degree + lag


def op_arima_interval(t: Int, a: Args):
    """Series t's bounds point -/+ z sd over i1 consecutive steps from step i0 of n observations (i2): p0 the point
    predictions [B, i1]; p1 / p2 bounds [B, i1] out; p3 scratch [B, i11]; p4 the fitted parameters [B, N] (mu when k,
    then i10 - k regression coefficients, ar, ma, sar, sma, sigma2). i3 p, i4 d, i5 q, i6 P, i7 D, i8 Q, i9 s, i10 the
    parameters before ar; f0 z.
    A step inside the sample is one step ahead: sd = sigma, every step alike. Derivation: write the model a(B) y_i =
    theta(B) e_i as y_i = e_i + (terms of y and e before i); given the observations before i the bracket is known, so the
    prediction is it, the error is e_i, and its variance is sigma2 = sigma2 psi_0^2, the sum below at j = 0. (The
    Kalman filter's own variance sigma2 F_i starts above that, while its starting state is still uncertain, and falls to
    it; statsforecast's predict_in_sample takes sqrt(sigma2) at every step, and so does this.)
    Step j past it (from 0) has the variance sigma2 (psi_0^2 + .. + psi_j^2), psi the moving-average form of the
    whole model, its differences included: psi_j = theta_j - a_1 psi_{j-1} - .. with
    a = phi(B) Phi(B^s) (1 - B)^d (1 - B^s)^D (Box and Jenkins).
    f1 not 0: the steps' variances are given, p5 [B, i1], the filter's own of a series with gaps or of kept differences
    (arima/impl/wide_body.mojo), where no step runs at the steady state above; an infinite one has infinite bounds."""
    var first = a.i0
    var steps = a.i1
    if a.f1 != Float32(0.0):
        for i in range(steps):  # the steps asked
            var at = t * steps + i
            var given = ld(a.p5, at)
            if given > Float32.MAX_FINITE:
                st(a.p1, at, -inf[DType.float32]())
                st(a.p2, at, inf[DType.float32]())
                continue
            var half = mul(a.f0, _sqrt(given))
            st(a.p1, at, sub(ld(a.p0, at), half))
            st(a.p2, at, add(ld(a.p0, at), half))
        return
    var n = a.i2
    var p = a.i3
    var q = a.i5
    var s = a.i9
    var width = a.i10 + p + q + a.i6 + a.i8 + 1
    var c = a.p4.unsafe_offset(t * width).unsafe_offset(a.i10)
    var ar_degree = p + a.i4 + s * (a.i6 + a.i7)
    var ma_degree = q + s * a.i8
    var phi = a.p3.unsafe_offset(t * a.i11)
    var the = phi.unsafe_offset(ar_degree + 1)
    var psi = the.unsafe_offset(ma_degree + 1)
    for i in range(ar_degree + ma_degree + 2):
        st(phi, i, Float32(0.0))
    st(phi, 0, Float32(1.0))
    st(the, 0, Float32(1.0))
    var deg = _times_lags(phi, 0, c, p, 1, Float32(-1.0))
    deg = _times_lags(phi, deg, c.unsafe_offset(p + q), a.i6, s, Float32(-1.0))
    for _ in range(a.i4):  # small-loop(the differences)
        deg = _times_difference(phi, deg, 1)
    for _ in range(a.i7):  # small-loop(the seasonal differences)
        deg = _times_difference(phi, deg, s)
    var degm = _times_lags(the, 0, c.unsafe_offset(p), q, 1, Float32(1.0))
    _ = _times_lags(the, degm, c.unsafe_offset(p + q + a.i6), a.i8, s, Float32(1.0))
    var sigma2 = ld(c, p + q + a.i6 + a.i8)
    var acc = Float32(0.0)
    var ahead = 0
    for i in range(steps):  # the steps asked
        var j = first + i - n
        while ahead <= j:  # the psi weights up to this step
            var v = ld(the, ahead) if ahead <= ma_degree else Float32(0.0)
            var last = ahead if ahead < ar_degree else ar_degree
            for k in range(1, last + 1):
                v = fma3(sub(Float32(0.0), ld(phi, k)), ld(psi, ahead - k), v)
            st(psi, ahead, v)
            acc = fma3(v, v, acc)
            ahead += 1
        var half = mul(a.f0, _sqrt(mul(sigma2, acc if j >= 0 else Float32(1.0))))
        var point = ld(a.p0, t * steps + i)
        st(a.p1, t * steps + i, sub(point, half))
        st(a.p2, t * steps + i, add(point, half))


# ---------------------------------------------------------------- the dispatch's family

comptime OP_THETA_INTERVAL = 7770
comptime OP_ETS_INTERVAL = 7771
comptime OP_CROSTON_COMPACT = 7772
comptime OP_CROSTON_PREFIX = 7773
comptime OP_CROSTON_SCORES = 7774
comptime OP_CROSTON_CONFORMAL = 7775
comptime OP_CROSTON_BOUNDS = 7776
comptime OP_ARIMA_INTERVAL = 7777
comptime OP_CROSTON_FITTED = 7778
#: VAR's order search (sequence/vecar.mojo): the log-determinant of the residuals' cross products
comptime OP_VAR_LOGDET = 7779
comptime OP_FCI_FIRST = 7770
comptime OP_FCI_LAST = 7779


@always_inline
def apply_forecast_interval[OP: Int](t: Int, a: Args):
    comptime if OP == OP_THETA_INTERVAL:
        op_theta_interval(t, a)
    elif OP == OP_ETS_INTERVAL:
        op_ets_interval(t, a)
    elif OP == OP_CROSTON_COMPACT:
        op_croston_compact(t, a)
    elif OP == OP_CROSTON_PREFIX:
        op_croston_prefix(t, a)
    elif OP == OP_CROSTON_SCORES:
        op_croston_scores(t, a)
    elif OP == OP_CROSTON_CONFORMAL:
        op_croston_conformal(t, a)
    elif OP == OP_CROSTON_BOUNDS:
        op_croston_bounds(t, a)
    elif OP == OP_ARIMA_INTERVAL:
        op_arima_interval(t, a)
    elif OP == OP_CROSTON_FITTED:
        op_croston_fitted(t, a)
    elif OP == OP_VAR_LOGDET:
        op_var_logdet(t, a)
