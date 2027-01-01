# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The exact Gaussian filter of one ARIMA series of ANY order, with missing observations and with the differences kept in the
state: ONE BODY for the device kernel (arima/impl/batched_kalman.mojo `wide_kalman_kernel`) and the host column
(arima/host/arima_oracle.mojo `_kalman_into`). No GPU import.

WHO TAKES IT (`arima_takes_wide`): an order whose ARMA state is wider than the 5 that
arima/impl/kalman_init_body.mojo's start covariance solves for, a series with a missing value (NaN),
simple_differencing=False, and FREE and CONCENTRATED below. Every other fit runs the kernels, the statements and the bits it ran before this file.

THE MODEL is the one of arima/impl/batched_kalman.mojo (Harvey's form): the state holds n_diff = d + s D differencing
states and r = max(p + s P, q + s Q + 1) ARMA states; y_t = x_t b + Z a_t, a_(t+1) = T a_t + c + R e_t. T is never formed:
`_advance` applies it in O(m), m = n_diff + r, so a step costs O(m^2) and not O(m^3).

A STEP. g = P Z', F = Z g, v = y - Z a. An observed value updates a by g v / F and P by - g g' / F; a missing one (NaN)
updates nothing and adds no term to the likelihood (statsmodels' filter does the same). Then a and P go through T. When
nothing is differenced the updated P has a zero first row and column, so T P T' is P shifted by one place along its
diagonal: that step runs in place over the lower triangle.

THE START COVARIANCE of the ARMA states solves P = T P T' + s2 R R'. Written along the diagonals of T's shift, every entry
follows from the first column, and the first column solves r equations in r unknowns (Gauss, the first largest pivot of a
column): r^2 words, where the Kronecker system has r^4.

THE DIFFERENCING STATES START DIFFUSE, EXACTLY (Koopman 1997): their infinite variance is a matrix of its own, P_inf, never
a large number added to P, which float32 could not hold beside it. An observation that still sees it (F_inf > 0) updates
    a by g_inf v / F_inf,   P by g_inf g_inf' F / F_inf^2 - (g g_inf' + g_inf g') / F_inf,   P_inf by - g_inf g_inf' / F_inf
and adds no term to the likelihood; after n_diff of them P_inf is 0. In a series with no gap those are its first n_diff
values, the ones statsmodels leaves out (loglikelihood_burn), and what is left is the likelihood of the differenced series.

FREE (enforce_stationarity=False; lane w1289d): autoregressive terms with no stationary covariance to start from. The r ARMA
states are then unknown too, from the first difference on: once the differencing states are found (at the start, where
nothing is differenced) each has the variance 1 in P_inf, and the next r observations find them. So r more values add no
term, the whole state's number as in statsmodels, and the likelihood is the same whichever way the series is differenced.
Behind a gap a state is seen through the autoregressive terms, and one is unknown as long as it is seen at all, however
small the term: `_least_seen` tells such an F_inf from rounding by the rounding error it can have.

CONCENTRATED (concentrate_scale=True; lane w1289d): sigma2 is no parameter of the likelihood. The filter runs at sigma2 = 1;
with S the sum of the n counted v^2 / F, sigma2 = S / n is the best at the other parameters, the word written in sigma2's
place (held to the fit's floor), and log L = -(n (log(2 pi) + log(S / n) + 1) + sum log F) / 2.

THE ORDER OF THE ARITHMETIC: serial within a series, each product fused into its sum, each result flushed. No allocation:
the words of a series are `arima_wide_words` of the caller's."""
from std.math import inf

from arima.impl.css_body import CSS_LOG_2PI, CSS_MIN_SIGMA2, _reduced
from checks.numerics import ftz, identical_div, identical_log, identical_mul_add
from core.pinned_scalar import pk_is_nan as arima_missing  # a missing value is a NaN

comptime _FP = MutPointer[Float32, MutAnyOrigin]
comptime _IP = MutPointer[Int32, MutAnyOrigin]
#: The widest ARMA state of the filter before this one.
comptime ARIMA_NARROW_R = 5
#: An observation sees the diffuse part while F_inf is above this: P_inf holds sums of products of the numbers 0 and 1
#: and quotients of small whole numbers, whose rounding stays far below it.
comptime _DIFFUSE_SEEN = Float32(1e-3)
#: FREE's unknown ARMA states are measured by `_least_seen` instead: behind a gap F_inf holds products of the autoregressive
#: terms, of any size. 16 u, u = 2^-24 float32's rounding.
comptime _DIFFUSE_ROUNDED = Float32(9.5367431640625e-07)
#: and no less than this, so that the quotients by F_inf stay in float32: a state seen through less than 1e-15 of its size is
#: taken for found.
comptime _DIFFUSE_LEAST = Float32(1e-30)


def arima_takes_wide(r: Int, missing: Bool, integrated: Bool) -> Bool:
    """The module note's rule, once a workspace."""
    return r > ARIMA_NARROW_R or missing or integrated


def arima_wide_words(r: Int, n_diff: Int, free: Bool = False) -> Int:
    """The words of one series: P, P_inf when something is differenced or the ARMA states start unknown (free), four vectors
    of m, three of r, the solve's r + 1 columns; free, `_least_seen`'s matrix and the sizes of the r autoregressive terms."""
    var m = n_diff + r
    return m * m * (2 if n_diff > 0 or free else 1) + 4 * m + 3 * r + r * (r + 1) + (m * m + r if free else 0)


@always_inline
def _seen(w: _FP, at: Int, step: Int, d: Int, D: Int, s: Int) -> Float32:
    """Z x of the vector x at word `at`, `step` apart: its ARMA state 0, its d plain differences, the last word of each
    seasonal one."""
    var acc = w.unsafe_load(at + (d + s * D) * step)
    for i in range(d):
        acc = ftz(acc + w.unsafe_load(at + i * step))
    for i in range(1, D + 1):
        acc = ftz(acc + w.unsafe_load(at + (d + s * i - 1) * step))
    return acc


@always_inline
def _advance(w: _FP, at: Int, step: Int, scratch: Int, phi: Int, r: Int, d: Int, D: Int, s: Int):
    """x = T x in place (T: arima/impl/kalman_init_body.mojo `init_kalman_matrices_body`)."""
    var n_diff = d + s * D
    var head = w.unsafe_load(at + n_diff * step)
    if d > 0:
        var acc = head
        for i in range(1, D + 1):
            acc = ftz(acc + w.unsafe_load(at + (d + s * i - 1) * step))
        for back in range(d):
            var i = d - 1 - back
            acc = ftz(acc + w.unsafe_load(at + i * step))
            w.unsafe_store(scratch + i, acc)
    for block in range(D):
        var first = d + block * s
        var v = ftz(w.unsafe_load(at + (first + s - 1) * step) + head)
        if D == 2 and block == 0:
            v = ftz(v + w.unsafe_load(at + (n_diff - 1) * step))
        w.unsafe_store(scratch + first, v)
        for i in range(s - 1):
            w.unsafe_store(scratch + first + i + 1, w.unsafe_load(at + (first + i) * step))
    for i in range(r):
        var next = w.unsafe_load(at + (n_diff + i + 1) * step) if i + 1 < r else Float32(0.0)
        w.unsafe_store(scratch + n_diff + i, ftz(identical_mul_add(w.unsafe_load(phi + i), head, next)))
    for i in range(n_diff + r):
        w.unsafe_store(at + i * step, w.unsafe_load(scratch + i))


@always_inline
def _advance_both(w: _FP, at: Int, m: Int, scratch: Int, phi: Int, r: Int, d: Int, D: Int, s: Int):
    """M = T M T' in place, M m x m."""
    for c in range(m):
        _advance(w, at + c * m, 1, scratch, phi, r, d, D, s)
    for i in range(m):
        _advance(w, at + i, m, scratch, phi, r, d, D, s)


@always_inline
def _advance_unknown[FREE: Bool](
    w: _FP, cov_inf: Int, err: Int, m: Int, scratch: Int, phi: Int, sizes: Int, r: Int, d: Int, D: Int, s: Int, waiting: Bool,
):
    """P_inf = T P_inf T', and with it the matrix of `_least_seen`: the entries T multiplies or adds join it in size (the
    rows and columns of the levels and of the first ARMA state; the others only move up a place, which rounds nothing),
    then it goes through T with the sizes of T's entries."""
    comptime if FREE:
        if not waiting:
            var n_diff = d + s * D
            for c in range(m):
                for i in range(m):
                    if i <= n_diff or c <= n_diff:
                        var at = i + c * m
                        w.unsafe_store(err + at, ftz(w.unsafe_load(err + at) + abs(w.unsafe_load(cov_inf + at))))
            _advance_both(w, err, m, scratch, sizes, r, d, D, s)
    _advance_both(w, cov_inf, m, scratch, phi, r, d, D, s)


@always_inline
def _least_seen[FREE: Bool](w: _FP, err: Int, m: Int, scratch: Int, d: Int, D: Int, s: Int, waiting: Bool) -> Float32:
    """What F_inf must exceed for the observation to see an unknown state. The differencing states: _DIFFUSE_SEEN.

    FREE's ARMA states: the rounding error F_inf = Z P_inf Z' can have. Behind a gap an entry of P_inf is a sum of products
    of autoregressive terms, as small as they are, so no fixed number tells it from 0. Let E hold, entry by entry, the sizes
    of everything a rounded operation has added into P_inf since these states were declared unknown: |h_i h_c| / F_inf at
    an update, |P_inf| where T multiplies or adds (`_advance_unknown`). An entry goes through at most 3 roundings in its
    update and 3 in each of T's two sides, each of at most u = 2^-24 of a size in E, and an error once made is carried
    by T as E is carried by |T|; so |error of P_inf| <= 9 u E entry by entry, and that of F_inf, its own sums of at most 4
    terms a side included (Z holds 0 and 1), stays under 16 u Z E Z'. An F_inf above it is not rounding: a state is unseen;
    at or below it nothing tells it from 0. In a series without a gap nothing rounds (h is a unit vector, T only moves
    places up), E is 0, and every F_inf is 1 until the states are found."""
    comptime if FREE:
        if not waiting:
            for i in range(m):
                w.unsafe_store(scratch + i, _seen(w, err + i, m, d, D, s))
            return max(ftz(_DIFFUSE_ROUNDED * _seen(w, scratch, 1, d, D, s)), _DIFFUSE_LEAST)
    return _DIFFUSE_SEEN


@always_inline
def _start_column(w: _FP, a: Int, r: Int, phi: Int, theta: Int, scaled: Int) -> Int:
    """The first column of the ARMA states' stationary covariance into the last column (word a + r r on) of the r x (r + 1)
    system at word `a` (row i, column c at a + i + c r); 0, or the 1-based column without a pivot."""
    var rhs = a + r * r
    for c in range(r):
        for i in range(r):
            w.unsafe_store(a + i + c * r, Float32(1.0) if i == c else Float32(0.0))
    for i in range(r):
        var acc = Float32(0.0)
        for k in range(r - i):
            var far = w.unsafe_load(phi + i + k)
            var near = w.unsafe_load(phi + k)
            w.unsafe_store(a + i, ftz(identical_mul_add(-far, near, w.unsafe_load(a + i))))
            if k + 1 < r:
                var c = a + i + (k + 1) * r
                w.unsafe_store(c, ftz(w.unsafe_load(c) - far))
            if i + k + 1 < r:
                var c = a + i + (i + k + 1) * r
                w.unsafe_store(c, ftz(w.unsafe_load(c) - near))
            acc = ftz(identical_mul_add(w.unsafe_load(scaled + i + k), w.unsafe_load(theta + k), acc))
        w.unsafe_store(rhs + i, acc)
    for j in range(r):
        var best = abs(w.unsafe_load(a + j + j * r))
        var row = j
        for i in range(j + 1, r):
            var v = abs(w.unsafe_load(a + i + j * r))
            if v > best:
                best = v
                row = i
        if not (best > Float32(0.0)):
            return j + 1
        if row != j:
            for c in range(j, r + 1):
                var held = w.unsafe_load(a + j + c * r)
                w.unsafe_store(a + j + c * r, w.unsafe_load(a + row + c * r))
                w.unsafe_store(a + row + c * r, held)
        var pivot = w.unsafe_load(a + j + j * r)
        for i in range(j + 1, r):
            var l = ftz(w.unsafe_load(a + i + j * r) / pivot)
            for c in range(j + 1, r + 1):
                var at = a + i + c * r
                w.unsafe_store(at, ftz(identical_mul_add(-l, w.unsafe_load(a + j + c * r), w.unsafe_load(at))))
    for back in range(r):
        var i = r - 1 - back
        var acc = w.unsafe_load(rhs + i)
        for c in range(i + 1, r):
            acc = ftz(identical_mul_add(-w.unsafe_load(a + i + c * r), w.unsafe_load(rhs + c), acc))
        w.unsafe_store(rhs + i, ftz(acc / w.unsafe_load(a + i + i * r)))
    return 0


@always_inline
def _advance_cov(
    w: _FP, cov: Int, m: Int, scratch: Int, phi: Int, theta: Int, scaled: Int, r: Int, d: Int, D: Int, s: Int,
):
    """P = T P T' + s2 R R' in place, then the mean of it and its transpose."""
    var block = cov + (d + s * D) * (m + 1)
    _advance_both(w, cov, m, scratch, phi, r, d, D, s)
    for c in range(r):
        var tc = w.unsafe_load(theta + c)
        for i in range(r):
            var at = block + i + c * m
            w.unsafe_store(at, ftz(identical_mul_add(w.unsafe_load(scaled + i), tc, w.unsafe_load(at))))
    for c in range(m):
        for i in range(c + 1, m):
            var x = ftz(Float32(0.5) * ftz(w.unsafe_load(cov + i + c * m) + w.unsafe_load(cov + c + i * m)))
            w.unsafe_store(cov + i + c * m, x)
            w.unsafe_store(cov + c + i * m, x)


@always_inline
def _variance(
    w: _FP, cov: Int, cov_inf: Int, g: Int, m: Int, d: Int, D: Int, s: Int, diffuse: Bool, least: Float32,
) -> Float32:
    """The variance of the next prediction's error, Z P Z', in the m words at g: infinite while a state it reads is still
    unknown (`least`: `_least_seen`'s)."""
    if diffuse:
        for i in range(m):
            w.unsafe_store(g + i, _seen(w, cov_inf + i, m, d, D, s))
        if _seen(w, g, 1, d, D, s) > least:
            return inf[DType.float32]()
    for i in range(m):
        w.unsafe_store(g + i, _seen(w, cov + i, m, d, D, s))
    return _seen(w, g, 1, d, D, s)


@always_inline
def wide_kalman_body[VARIANCE: Bool = False, FREE: Bool = False, CONCENTRATED: Bool = False](
    bid: Int, work: _FP, y: _FP, obs: _FP, obs_fut: _FP, mu: _FP, ar: _FP, ma: _FP, sar: _FP, sma: _FP, sigma2: _FP,
    pred: _FP, loglike: _FP, fc: _FP, info_init: _IP, info_loop: _IP,
    nobs: Int, fc_steps: Int, p: Int, q: Int, P: Int, Q: Int, s: Int, d: Int, D: Int, intercept: Bool, has_exog: Bool,
    keep_pred: Bool,
):
    """Series `bid`: its start, its nobs steps, its fc_steps forecasts (module note). The parameters are the transformed
    ones. `info_init` and `info_loop` hold what batched_kalman.mojo's kernels put there: 0, the column of a singular start,
    or the 1-based step of an innovation variance that is not positive. `pred` is written when keep_pred. VARIANCE: `pred`
    and `fc` take the variances of the predictions' errors (`_variance`) in the predictions' place. FREE, CONCENTRATED: the
    module note's; CONCENTRATED reads no sigma2 and writes the best one."""
    var n_phi = p + s * P
    var n_theta = q + s * Q
    var r = n_phi if n_phi > n_theta + 1 else n_theta + 1
    var n_diff = d + s * D
    var m = n_diff + r
    var cov = bid * arima_wide_words(r, n_diff, FREE)
    var cov_inf = cov + m * m
    var a = cov_inf + (m * m if n_diff > 0 or FREE else 0)
    var g = a + m
    var h = g + m
    var scratch = h + m
    var phi = scratch + m
    var theta = phi + r
    var scaled = theta + r  # theta sigma2
    var system = scaled + r
    var err = system + r * (r + 1)  # FREE alone, as the next (`_least_seen`)
    var sizes = err + m * m
    var w = work

    var s2 = Float32(1.0)
    comptime if not CONCENTRATED:
        s2 = ftz(sigma2.unsafe_load(bid))
    for i in range(r):
        w.unsafe_store(phi + i, ftz(_reduced(True, ar, sar, bid, i + 1, p, P, s)) if i < n_phi else Float32(0.0))
        var t = Float32(1.0) if i == 0 else (
            ftz(_reduced(False, ma, sma, bid, i, q, Q, s)) if i <= n_theta else Float32(0.0))
        w.unsafe_store(theta + i, t)
        w.unsafe_store(scaled + i, ftz(t * s2))
        comptime if FREE:
            w.unsafe_store(sizes + i, abs(w.unsafe_load(phi + i)))
    comptime if FREE:
        for i in range(m * m):
            w.unsafe_store(err + i, Float32(0.0))

    # the start: P's stationary block, the diffuse states' unit variance in P_inf, the mean of the ARMA states
    for i in range(m * m):
        w.unsafe_store(cov + i, Float32(0.0))
    if n_diff > 0 or FREE:
        for i in range(m * m):
            w.unsafe_store(cov_inf + i, Float32(0.0))
        for i in range(n_diff if n_diff > 0 else m):  # (FREE with nothing differenced: the ARMA states at once)
            w.unsafe_store(cov_inf + i * (m + 1), Float32(1.0))
    var info = 0
    comptime if not FREE:
        info = _start_column(w, system, r, phi, theta, scaled)
    var column = system + r * r
    comptime if not FREE:
        if info == 0 and not (w.unsafe_load(column) > Float32(0.0)):
            info = 1
    var block = cov + n_diff * (m + 1)
    if info == 0 and not FREE:
        var head = w.unsafe_load(column)
        for i in range(r):
            w.unsafe_store(block + i, w.unsafe_load(column + i))
            w.unsafe_store(block + i * m, w.unsafe_load(column + i))
        for back in range(r - 1):
            var i = r - 1 - back
            var phi_i = w.unsafe_load(phi + i)
            var next_i = w.unsafe_load(column + i + 1) if i + 1 < r else Float32(0.0)
            for j in range(1, i + 1):
                var phi_j = w.unsafe_load(phi + j)
                var acc = Float32(0.0)
                if i + 1 < r:
                    acc = w.unsafe_load(block + (i + 1) + (j + 1) * m)
                acc = ftz(identical_mul_add(w.unsafe_load(scaled + i), w.unsafe_load(theta + j), acc))
                if j + 1 < r:
                    acc = ftz(identical_mul_add(phi_i, w.unsafe_load(column + j + 1), acc))
                acc = ftz(identical_mul_add(phi_j, next_i, acc))
                acc = ftz(identical_mul_add(ftz(phi_i * phi_j), head, acc))
                w.unsafe_store(block + i + j * m, acc)
                w.unsafe_store(block + j + i * m, acc)
    var level = ftz(mu.unsafe_load(bid)) if intercept else Float32(0.0)
    for i in range(m):
        w.unsafe_store(a + i, Float32(0.0))
    if intercept and not FREE:
        var rest = Float32(1.0)
        for i in range(r):
            rest = ftz(rest - w.unsafe_load(phi + i))
        if rest == Float32(0.0):
            info = 1 if info == 0 else info
        else:
            var mean = ftz(level / rest)
            var tail = Float32(0.0)
            for back in range(r - 1):
                var i = r - 1 - back
                tail = ftz(tail + w.unsafe_load(phi + i))
                w.unsafe_store(a + n_diff + i, ftz(tail * mean))
            w.unsafe_store(a + n_diff, mean)
    info_init.unsafe_store(bid, Int32(info))

    var sum_log = Float32(0.0)
    var sum_sq = Float32(0.0)
    var counted = 0
    var diffuse = n_diff  # how many more observations see the diffuse part
    var waiting = False  # FREE: the ARMA states are still to be declared unknown
    comptime if FREE:
        waiting = n_diff > 0
        if not waiting:
            diffuse = r
    var bad = Int32(0)
    for t in range(nobs):
        var least = _least_seen[FREE](w, err, m, scratch, d, D, s, waiting) if diffuse > 0 else _DIFFUSE_SEEN
        var told = _seen(w, a, 1, d, D, s)
        if has_exog:
            told = ftz(ftz(obs.unsafe_load(bid * nobs + t)) + told)
        if keep_pred:
            comptime if VARIANCE:
                pred.unsafe_store(bid * nobs + t, _variance(w, cov, cov_inf, g, m, d, D, s, diffuse > 0, least))
            else:
                pred.unsafe_store(bid * nobs + t, told)
        var yt = y.unsafe_load(bid * nobs + t)
        var observed = not arima_missing(yt)
        if observed:
            var v = ftz(ftz(yt) - told)
            for i in range(m):
                w.unsafe_store(g + i, _seen(w, cov + i, m, d, D, s))
            var F = _seen(w, g, 1, d, D, s)
            var F_inf = Float32(0.0)
            if diffuse > 0:
                for i in range(m):
                    w.unsafe_store(h + i, _seen(w, cov_inf + i, m, d, D, s))
                F_inf = _seen(w, h, 1, d, D, s)
            if F_inf > least:
                var gain = ftz(v / F_inf)
                var share = ftz(F / F_inf)
                diffuse -= 1
                for i in range(m):
                    w.unsafe_store(a + i, ftz(identical_mul_add(w.unsafe_load(h + i), gain, w.unsafe_load(a + i))))
                for c in range(m):
                    var hc = ftz(w.unsafe_load(h + c) / F_inf)
                    var gc = ftz(w.unsafe_load(g + c) / F_inf)
                    var mixed = ftz(identical_mul_add(share, hc, -gc))  # column c: h (share hc - gc) - g hc
                    for i in range(m):
                        var at = i + c * m
                        var hi = w.unsafe_load(h + i)
                        var x = ftz(identical_mul_add(hi, mixed, w.unsafe_load(cov + at)))
                        w.unsafe_store(cov + at, ftz(identical_mul_add(-w.unsafe_load(g + i), hc, x)))
                        w.unsafe_store(cov_inf + at, Float32(0.0) if diffuse == 0 else ftz(
                            identical_mul_add(-hi, hc, w.unsafe_load(cov_inf + at))))
                        comptime if FREE:
                            # (hc 0 or 1: nothing was divided or multiplied)
                            if not waiting and hc != Float32(0.0) and hc != Float32(1.0):
                                w.unsafe_store(err + at, ftz(identical_mul_add(abs(hi), abs(hc), w.unsafe_load(err + at))))
            elif F > Float32(0.0):
                sum_log = ftz(sum_log + ftz(identical_log(F)))
                sum_sq = ftz(sum_sq + ftz(ftz(v * v) / F))
                counted += 1
                var gain = ftz(v / F)
                for i in range(m):
                    w.unsafe_store(a + i, ftz(identical_mul_add(w.unsafe_load(g + i), gain, w.unsafe_load(a + i))))
                    w.unsafe_store(h + i, ftz(w.unsafe_load(g + i) / F))
                if n_diff == 0 and not (FREE and diffuse > 0):
                    # the update and the shift in one pass over the lower triangle (module note)
                    for c in range(r):
                        var hc = w.unsafe_load(h + c + 1) if c + 1 < r else Float32(0.0)
                        var tc = w.unsafe_load(theta + c)
                        for i in range(c, r):
                            var x = Float32(0.0)
                            if i + 1 < r:
                                x = ftz(identical_mul_add(-w.unsafe_load(g + i + 1), hc,
                                                          w.unsafe_load(cov + (i + 1) + (c + 1) * m)))
                            x = ftz(identical_mul_add(w.unsafe_load(scaled + i), tc, x))
                            w.unsafe_store(cov + i + c * m, x)
                            w.unsafe_store(cov + c + i * m, x)
                    _advance(w, a, 1, scratch, phi, r, d, D, s)
                    w.unsafe_store(a, ftz(w.unsafe_load(a) + level))
                    continue
                for c in range(m):
                    var hc = w.unsafe_load(h + c)
                    for i in range(m):
                        var at = cov + i + c * m
                        w.unsafe_store(at, ftz(identical_mul_add(-w.unsafe_load(g + i), hc, w.unsafe_load(at))))
            elif bad == Int32(0):
                bad = Int32(t + 1)
        _advance(w, a, 1, scratch, phi, r, d, D, s)
        w.unsafe_store(a + n_diff, ftz(w.unsafe_load(a + n_diff) + level))
        _advance_cov(w, cov, m, scratch, phi, theta, scaled, r, d, D, s)
        if diffuse > 0:
            _advance_unknown[FREE](w, cov_inf, err, m, scratch, phi, sizes, r, d, D, s, waiting)
        comptime if FREE:
            if waiting and diffuse == 0:  # the levels are found: the ARMA states of the next step are unknown (once)
                waiting = False
                diffuse = r
                for i in range(n_diff, m):
                    w.unsafe_store(cov_inf + i * (m + 1), Float32(1.0))
    info_loop.unsafe_store(bid, bad)

    comptime if FREE or CONCENTRATED:
        # a point whose innovations leave float32 (terms past the unit circle) is infeasible, as css_body's is
        if not (sum_sq <= Float32.MAX_FINITE and abs(sum_log) <= Float32.MAX_FINITE):
            counted = 0
    if counted == 0:
        loglike.unsafe_store(bid, -inf[DType.float32]())
        comptime if CONCENTRATED:
            sigma2.unsafe_store(bid, CSS_MIN_SIGMA2)
    elif CONCENTRATED:
        var n = Float32(counted)
        var best = max(ftz(identical_div(sum_sq, n)), CSS_MIN_SIGMA2)
        sigma2.unsafe_store(bid, best)
        # (S / best is n, but where the floor holds sigma2 above S / n)
        var inner = ftz(ftz(identical_log(best)) + CSS_LOG_2PI)
        var total = ftz(identical_mul_add(n, inner, ftz(identical_div(sum_sq, best))))
        loglike.unsafe_store(bid, ftz(Float32(-0.5) * ftz(total + sum_log)))
    else:
        var n = Float32(counted)
        var inner = ftz(ftz(sum_sq / n) + CSS_LOG_2PI)
        loglike.unsafe_store(bid, ftz(Float32(-0.5) * ftz(identical_mul_add(n, inner, sum_log))))

    for t in range(fc_steps):
        var told = _seen(w, a, 1, d, D, s)
        if has_exog:
            told = ftz(ftz(obs_fut.unsafe_load(bid * fc_steps + t)) + told)
        comptime if VARIANCE:
            var least = _least_seen[FREE](w, err, m, scratch, d, D, s, waiting) if diffuse > 0 else _DIFFUSE_SEEN
            fc.unsafe_store(bid * fc_steps + t, _variance(w, cov, cov_inf, g, m, d, D, s, diffuse > 0, least))
            _advance_cov(w, cov, m, scratch, phi, theta, scaled, r, d, D, s)
            if diffuse > 0:
                _advance_unknown[FREE](w, cov_inf, err, m, scratch, phi, sizes, r, d, D, s, waiting)
        else:
            fc.unsafe_store(bid * fc_steps + t, told)
            _advance(w, a, 1, scratch, phi, r, d, D, s)
            w.unsafe_store(a + n_diff, ftz(w.unsafe_load(a + n_diff) + level))


@always_inline
def fill_missing_body(bid: Int, y: _FP, filled: _FP, n: Int):
    """Series `bid` with each gap bridged by the straight line between its neighbours, the ends by the nearest value, a
    series of no observation by zeros. What the starting values' least squares reads; the filter reads y itself."""
    var base = bid * n
    var last = -1
    for t in range(n):
        var v = y.unsafe_load(base + t)
        if arima_missing(v):
            continue
        v = ftz(v)
        if last < 0:
            for i in range(t):
                filled.unsafe_store(base + i, v)
        elif t - last > 1:
            var from_v = filled.unsafe_load(base + last)
            var slope = ftz(ftz(v - from_v) / Float32(t - last))
            for i in range(last + 1, t):
                filled.unsafe_store(base + i, ftz(identical_mul_add(slope, Float32(i - last), from_v)))
        filled.unsafe_store(base + t, v)
        last = t
    var end_v = filled.unsafe_load(base + last) if last >= 0 else Float32(0.0)
    for i in range(last + 1, n):
        filled.unsafe_store(base + i, end_v)
