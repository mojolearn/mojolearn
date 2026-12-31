# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A Prophet-style forecaster: the linear-growth model of Prophet
(`prophet/forecaster.py`, `stan/prophet.stan`): the piecewise-linear trend
(k + A delta) t + (m - A (t_change delta)) with the changepoint matrix A of
`get_changepoint_matrix`, Fourier seasonality and holiday indicator features
X with coefficients beta, additive or multiplicative
(`trend (1 + X_sm beta) + X_sa beta`), and the MAP estimate under Prophet's
priors (k, m ~ N(0, 5), delta ~ Laplace(0, tau), sigma_obs ~ N(0, 0.5),
beta ~ N(0, sigmas)) with Prophet's scaling (y / max|y|, t to [0, 1]) and
initialisation (the line through the first and last points).

The fit is ours: Stan optimises by its L-BFGS; here an L-BFGS (memory 5,
two-loop recursion, backtracking Armijo line search, the subgradient
sign(delta)/tau of the Laplace prior) in float32, the log of sigma as the
free coordinate, one series per GPU thread over shared t and X. Parity with
the prophet package is at a tolerance (brief).

Features: sin(2 pi (i+1) frac), cos(...) with frac = (t mod P) / P computed
by the caller in float64 (exact fmod, one rounding) and the trigonometry by
the portable float32 seams, so the features are the same bits everywhere."""
from sequence.ops import FP, Args, add, div, fma3, ld, mul, st, sub
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_cos, identical_exp, identical_log, identical_mul, identical_sin, identical_sqrt
from std.memory import bitcast
from core.soft_f64 import SF64_NAN, SF64_ONE, SF64_SIGN, SF64_ZERO, sf64_add, sf64_div, sf64_lt, sf64_sub, sf64_to_f32
from core.soft_f64 import sf64_is_nan  # lane w1180: `op_prophet_day_marks`

comptime TWO_PI: Float32 = 6.283185307179586
comptime MEM = 5

#: lane/fam2-timeseries (2026-10-04), IDENTICAL ON EVERY VENDOR AND THE HOST
#: COLUMN: the fit is the block-cooperative one (`sequence/prophet_coop.mojo`,
#: one block of COOP_NT threads per series: every likelihood accumulator a
#: strided fold per thread, a 32-lane butterfly, then the simdgroups'
#: partials ascending; every L-BFGS dot product a lane-strided fold and a
#: butterfly). It was FAST + Apple only because its fold orders differ from
#: the one-thread chain; old bits do not bind a new version, so the ORDER
#: CHANGES EVERYWHERE TOGETHER: NVIDIA, AMD and Apple run the cooperative
#: kernel (PROPHET_COOP, which reads this switch) and the host column's
#: `op_prophet_fit` replays the same folds in the same order one after
#: another (`_coop_fg`, `_dot_coop` below). Same model, priors, start, line
#: search and stopping rules (the one-thread-chain rollback defines were
#: deleted 2026-11-15).
# TOMBSTONE: MOJOLEARN_IDN_PROPHET_COOP_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_PROPHET_COOP_OFF.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, EXP:2438) read folded here (non-owner) 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-30-neural.patch
comptime PROPHET_COOP_IDN = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
#: the cooperative block's threads and simdgroup width, restated for the
#: host replay; prophet_coop.mojo's PROPHET_COOP_TPB and PW are these
comptime COOP_NT = 256
comptime COOP_PW = 32
#: accumulators the host replay folds per pass over the points
comptime COOP_JB = 128
#: A CONSTANT SERIES IS NOT OPTIMISED (lane w699c, 2026-12-22; Prophet's `fit`, forecaster.py: when the history's y.min()
#: equals its y.max(), the parameters are the initial ones, sigma_obs = 1e-9, and Stan never runs: the posterior has no
#: maximum there, log sigma falls without bound). Every fit body (op_prophet_fit, prophet_coop.prophet_fit_coop,
#: fit_team.prophet_fit_team, prophet_fast.op_prophet_lb_init) tests y[i] == y[0] in the pass that finds max |y|, once per
#: fit, keeps the start (k 0, m y / max |y|, delta and beta 0; info's objective the start's, 0 iterations) and stores this
#: log(1e-9) as log sigma
comptime PROPHET_CONSTANT_LOG_SIGMA: Float32 = -20.72326583694641


def op_prophet_features(t: Int, a: Args):
    """Row t of X [N, K]: for each seasonality s (i0 of them, p1[s] its
    order) sin / cos pairs of 2 pi (i+1) frac[t, s] (p0 [N, ns]), then the
    i1 holiday columns of p2 [N, nh]; p3 X out; i2 K."""
    var ns = a.i0
    var nh = a.i1
    var K = a.i2
    var col = 0
    for s in range(ns):
        var order = Int(a.p1.unsafe_load(s))
        var f = ld(a.p0, t * ns + s)
        for i in range(order):
            var c = mul(mul(TWO_PI, Float32(i + 1)), f)
            st(a.p3, t * K + col, ftz(identical_sin(c)))
            st(a.p3, t * K + col + 1, ftz(identical_cos(c)))
            col += 2
    for h in range(nh):
        st(a.p3, t * K + col + h, ld(a.p2, t * nh + h))


struct ProphetData(ImplicitlyCopyable, Movable):
    var t: FP        # [N] scaled time
    var X: FP        # [N, K]
    var cp: FP       # [S] changepoint times (scaled)
    var sig: FP      # [K] prior scales
    var N: Int
    var K: Int
    var S: Int
    var tau: Float32
    var mult: Bool
    # the growth bodies' (GROW) alone: PROPHET_LOGISTIC or PROPHET_FLAT, and the scaled capacity [N] of a logistic one
    var growth: Int
    var cap: FP

    # Metal: pointer-taking callees on a kernel path must inline (an
    # out-of-line call can mis-read the t/X/cp/sig pointers; lane
    # apple-fast-prophetfix, prophet_fit_team quit L-BFGS at iteration 1)
    @always_inline
    def __init__(out self, t: FP, X: FP, cp: FP, sig: FP, N: Int, K: Int, S: Int, tau: Float32, mult: Bool):
        self.t = t
        self.X = X
        self.cp = cp
        self.sig = sig
        self.N = N
        self.K = K
        self.S = S
        self.tau = tau
        self.mult = mult
        self.growth = 0
        self.cap = t


#: the growth words of a fit whose trend is not linear (0 linear: the bodies' GROW False form)
comptime PROPHET_LOGISTIC = 1
comptime PROPHET_FLAT = 2
#: the growth forms of op_prophet_fit and op_prophet_predict, 7780..7789 (sequence/dispatch.mojo)
comptime OP_PROPHET_GROWTH_FIT = 7780
comptime OP_PROPHET_GROWTH_PREDICT = 7781
#: lane w1116: the objective's gradient at given parameters (`op_prophet_slope`), a linear trend's and the growth form
comptime OP_PROPHET_SLOPE = 7782
comptime OP_PROPHET_GROWTH_SLOPE = 7783
#: lane w1180: what a fit asks of times that lie on the device, a block of points a thread, and the fold of those words
comptime OP_PROPHET_DAY_MARKS = 7784
comptime OP_PROPHET_MARKS_FOLD = 7785
#: a block's points, and the words one word of a fold holds
comptime PROPHET_MARK_TILE = 256
#: a block's marks: a NaN; a time below the one before it; a spacing below 7 days; one below 1
comptime DAY_MARK_NAN = 1
comptime DAY_MARK_FALLS = 2
comptime DAY_MARK_WEEK = 4
comptime DAY_MARK_DAY = 8
comptime OP_PGR_FIRST = 7780
comptime OP_PGR_LAST = 7789

# GROWTH (Prophet's `growth`). Linear: the trend is k t + m + sum_j delta_j (t - c_j)+. Logistic: Prophet's
# cap / (1 + exp(-k(t) (t - m(t)))), whose offsets gamma make the exponent continuous at every changepoint, so the
# exponent IS k (t - m) + sum_j delta_j (t - c_j)+ : the linear trend's sum with -k m in the place of m. The bodies
# below therefore keep their loops, take `prophet_grown` of the sum, weight its gradient by the slope, and turn the two
# sums over (t, 1) into the gradient of (k, m) at the end (`prophet_grown_k`, `prophet_grown_m`). Flat: the trend is m;
# k and the deltas enter no point, and their priors keep them at 0.


@always_inline
def prophet_inner(growth: Int, k: Float32, m: Float32) -> Tuple[Float32, Float32]:
    """The sum's slope and constant at (k, m)."""
    if growth == PROPHET_LOGISTIC:
        return (k, -mul(k, m))
    return (Float32(0.0), m)


@always_inline
def prophet_grown(growth: Int, inner: Float32, cap: Float32) -> Tuple[Float32, Float32]:
    """(the trend, its derivative by the sum) at the sum `inner`."""
    if growth != PROPHET_LOGISTIC:
        return (inner, Float32(1.0))
    var x = inner
    if x > Float32(80.0):
        x = Float32(80.0)
    elif x < Float32(-80.0):
        x = Float32(-80.0)
    var s = div(Float32(1.0), add(Float32(1.0), ftz(identical_exp(-x))))
    var tr = mul(cap, s)
    return (tr, mul(tr, sub(Float32(1.0), s)))


@always_inline
def prophet_grown_k(growth: Int, m: Float32, sum_t: Float32, sum_1: Float32) -> Float32:
    """The likelihood's gradient by k from the weights' sums over t and over 1."""
    return sub(sum_t, mul(m, sum_1)) if growth == PROPHET_LOGISTIC else Float32(0.0)


@always_inline
def prophet_grown_m(growth: Int, k: Float32, sum_1: Float32) -> Float32:
    """The likelihood's gradient by m."""
    return -mul(k, sum_1) if growth == PROPHET_LOGISTIC else sum_1


@always_inline
def prophet_growth_start(growth: Int, y0: Float32, y1: Float32, c0: Float32, c1: Float32, span: Float32
                         ) -> Tuple[Float32, Float32]:
    """The start (k, m) of a growth fit from the first and last scaled values and capacities (Prophet's
    logistic_growth_init: the curve through the two, each kept inside [0.01, 0.99] of its capacity). A flat one starts
    at y0, for which its callers give the mean of the scaled values (Prophet's flat_growth_init): the search ends within
    a tolerance of the maximum, so where it starts is part of the answer."""
    if growth != PROPHET_LOGISTIC:
        return (Float32(0.0), y0)
    if not (span > Float32(0.0)):
        return (Float32(0.0), Float32(0.0))
    var r = Array[Float32, 2](fill=Float32(0.0))
    for i in range(2):  # small-loop(the two end points)
        var c = c0 if i == 0 else c1
        var v = y0 if i == 0 else y1
        var low = mul(Float32(0.01), c)
        var high = mul(Float32(0.99), c)
        v = low if v < low else (high if v > high else v)
        r[i] = div(c, v)
    var r0 = r[0]
    if abs(sub(r0, r[1])) <= Float32(0.01):
        r0 = mul(Float32(1.05), r0)
    var l0 = ftz(identical_log(sub(r0, Float32(1.0))))
    var l1 = ftz(identical_log(sub(r[1], Float32(1.0))))
    var gap = sub(l0, l1)
    if gap == Float32(0.0):
        return (Float32(0.0), Float32(0.0))
    return (div(gap, span), div(mul(l0, span), gap))


@always_inline
def _fg_data[GROW: Bool = False](d: ProphetData, y: FP, th: FP, g: FP, lo: Int, hi: Int) -> Float32:
    """The likelihood's points lo .. hi - 1 (ascending): their gradient terms
    folded into g (the caller zeroes it) and their sum of squared residuals
    (returned, from zero)."""
    var S = d.S
    var K = d.K
    var k = ld(th, 0)
    var m = ld(th, 1)
    var u = ld(th, 2 + S)
    var sigma = ftz(identical_exp(u))
    var s2 = mul(sigma, sigma)
    var sse = Float32(0.0)
    var bends = S  # the changepoints that enter the trend
    comptime if GROW:
        var line = prophet_inner(d.growth, k, m)
        k = line[0]
        m = line[1]
        if d.growth == PROPHET_FLAT:
            bends = 0
    for i in range(lo, hi):
        var ti = ld(d.t, i)
        var tr = fma3(k, ti, m)
        for j in range(bends):
            var c = ld(d.cp, j)
            if ti >= c:
                tr = fma3(ld(th, 2 + j), sub(ti, c), tr)
        var slope = Float32(1.0)
        comptime if GROW:
            var grown = prophet_grown(d.growth, tr, ld(d.cap, i))
            tr = grown[0]
            slope = grown[1]
        var se = Float32(0.0)
        for q in range(K):
            se = fma3(ld(d.X, i * K + q), ld(th, 3 + S + q), se)
        var yhat: Float32
        if d.mult:
            yhat = fma3(tr, se, tr)
        else:
            yhat = add(tr, se)
        var r = sub(ld(y, i), yhat)
        sse = fma3(r, r, sse)
        var w = div(-r, s2)
        var wt = mul(w, add(Float32(1.0), se)) if d.mult else w
        comptime if GROW:
            wt = mul(wt, slope)
        st(g, 0, fma3(wt, ti, ld(g, 0)))
        st(g, 1, add(ld(g, 1), wt))
        for j in range(bends):
            var c = ld(d.cp, j)
            if ti >= c:
                st(g, 2 + j, fma3(wt, sub(ti, c), ld(g, 2 + j)))
        var wb = mul(w, tr) if d.mult else w
        for q in range(K):
            st(g, 3 + S + q, fma3(wb, ld(d.X, i * K + q), ld(g, 3 + S + q)))
    return sse


@always_inline
def _fg_prior_v(sig: FP, tau: Float32, N: Int, S: Int, K: Int, th: FP, g: FP, sse: Float32) -> Float32:
    """The priors and the sigma terms on top of the likelihood's gradient in
    g and its sse; returns the objective. The scalars and the prior-scale
    pointer by value (no struct on the Metal team path, lane
    apple-fast-prophetfix)."""
    var k = ld(th, 0)
    var m = ld(th, 1)
    var u = ld(th, 2 + S)
    var sigma = ftz(identical_exp(u))
    var s2 = mul(sigma, sigma)
    var f = add(div(mul(k, k), Float32(50.0)), div(mul(m, m), Float32(50.0)))
    st(g, 0, add(ld(g, 0), div(k, Float32(25.0))))
    st(g, 1, add(ld(g, 1), div(m, Float32(25.0))))
    for j in range(S):
        var dl = ld(th, 2 + j)
        f = add(f, div(abs(dl), tau))
        var sg = Float32(0.0)
        if dl > Float32(0.0):
            sg = Float32(1.0)
        elif dl < Float32(0.0):
            sg = Float32(-1.0)
        st(g, 2 + j, add(ld(g, 2 + j), div(sg, tau)))
    for q in range(K):
        var b = ld(th, 3 + S + q)
        var sq = mul(ld(sig, q), ld(sig, q))
        f = add(f, div(mul(b, b), mul(Float32(2.0), sq)))
        st(g, 3 + S + q, add(ld(g, 3 + S + q), div(b, sq)))
    # sigma: prior N(0, 0.5), likelihood N log sigma + sse / (2 sigma^2)
    f = add(f, div(s2, Float32(0.5)))
    f = fma3(Float32(N), u, f)
    f = add(f, div(sse, mul(Float32(2.0), s2)))
    st(g, 2 + S, add(sub(add(div(s2, Float32(0.25)), Float32(N)), div(sse, s2)), Float32(0.0)))
    return f


@always_inline
def _fg_prior(d: ProphetData, th: FP, g: FP, sse: Float32) -> Float32:
    """The priors and the sigma terms on top of the likelihood's gradient in
    g and its sse; returns the objective (`_fg_prior_v` on d's fields)."""
    return _fg_prior_v(d.sig, d.tau, d.N, d.S, d.K, th, g, sse)


@always_inline
def prophet_fg[GROW: Bool = False](d: ProphetData, y: FP, th: FP, g: FP) -> Float32:
    """-log posterior (up to a constant) at th and its gradient into g.
    th = [k, m, delta (S), log sigma, beta (K)]. (apple2: the likelihood
    loop and the priors are two inlined helpers, the same operations in the
    same order, so FAST's parallel likelihood can share them.)"""
    var P = 3 + d.S + d.K
    for j in range(P):
        st(g, j, Float32(0.0))
    var sse = _fg_data[GROW](d, y, th, g, 0, d.N)
    comptime if GROW:
        var sum_1 = ld(g, 1)
        st(g, 0, prophet_grown_k(d.growth, ld(th, 1), ld(g, 0), sum_1))
        st(g, 1, prophet_grown_m(d.growth, ld(th, 0), sum_1))
    return _fg_prior(d, th, g, sse)


# ------------------------------------------------------------------ FAST
# The device L-BFGS of the `fast` long-series fit (the LB_* workspace words, `prophet_lb_stride`, the op bodies
# op_prophet_lb_* and op_prophet_fg_part / _sum, their helpers) is in sequence/prophet_fast.mojo (fast-only): the
# dispatch imports each body inside its fast-gated op branch, and the driver that launches them is fast-only too
# (sequence/ops_impl_fast.mojo). `_fg_data`, `_fg_prior_v`, `_dot`, `div`, `ProphetData` and `MEM` here are what it
# shares with the identical fit.


@always_inline
def _dot(a: FP, b: FP, n: Int) -> Float32:
    var s = Float32(0.0)
    for i in range(n):
        s = fma3(ld(a, i), ld(b, i), s)
    return s


@always_inline
def _bitrev5(c: Int) -> Int:
    """The 5-bit reversal: leaf c of the butterfly's sum tree is lane
    _bitrev5(c) (pairs 16 apart first, then 8, 4, 2, 1)."""
    return ((c & 1) << 4) | ((c & 2) << 2) | (c & 4) | ((c & 8) >> 2) | ((c & 16) >> 4)


@always_inline
def _dot_coop(a: FP, b: FP, n: Int) -> Float32:
    """prophet_coop's `LaneVectors.dot` replayed by one thread: each lane's strided
    fma chain from 0 (coordinates lane, lane + 32, ...), then `_wsum`'s
    butterfly, whose value in every lane is the pairwise tree over the
    lanes taken in bit-reversed order (float addition commutes)."""
    var stack = Array[Float32, 5](fill=Float32(0.0))
    var out = Float32(0.0)
    for c in range(COOP_PW):
        var s = Float32(0.0)
        var i = _bitrev5(c)
        while i < n:
            s = fma3(ld(a, i), ld(b, i), s)
            i += COOP_PW
        var level = 0
        while level < 5 and ((c >> level) & 1) == 1:
            s = add(stack[level], s)
            level += 1
        if level < 5:
            stack[level] = s
        else:
            out = s
    return out


@always_inline
def _mean_coop(y: FP, n: Int) -> Float32:
    """The mean of y's n values in the block's order (`_coop_fg`'s sum over 1; prophet_coop.mojo `prophet_fit_coop`
    folds the same): thread tid's chain over the values tid, tid + COOP_NT, ... from 0, the butterfly's tree over a
    simdgroup's 32 chains, the simdgroups' partials ascending from 0. Of equal values 1 or -1 it is that value."""
    var total = Float32(0.0)
    var stack = Array[Float32, 5](fill=Float32(0.0))
    for wid in range(COOP_NT // COOP_PW):
        for c in range(COOP_PW):
            var v = Float32(0.0)
            var i = wid * COOP_PW + _bitrev5(c)
            while i < n:
                v = add(v, ld(y, i))
                i += COOP_NT
            var level = 0
            while level < 5 and ((c >> level) & 1) == 1:
                v = add(stack[level], v)
                level += 1
            if level < 5:
                stack[level] = v
            else:
                total = add(total, v)
    return div(total, Float32(n))


@always_inline
def _coop_fg[GROW: Bool = False](d: ProphetData, y: FP, th: FP, g: FP) -> Float32:
    """`CoopFG.fg` (sequence/prophet_coop.mojo) replayed by one thread, the
    host column of the cooperative fit: accumulator j of thread tid is its
    chain over points tid, tid + COOP_NT, ... from 0; a simdgroup's 32 chains
    are summed by the butterfly's tree; the COOP_NT / 32 partials are added
    ascending from 0; then the priors per coordinate and the objective's
    prior terms folded per lane and summed by the butterfly. The point
    values (residual, weights) are pass A's, recomputed per block of COOP_JB
    accumulators so no scratch beyond the stack is needed."""
    var S = d.S
    var K = d.K
    var N = d.N
    var P = 3 + S + K
    var nw = COOP_NT // COOP_PW
    var k = ld(th, 0)
    var m = ld(th, 1)
    var u = ld(th, 2 + S)
    var sigma = ftz(identical_exp(u))
    var s2 = mul(sigma, sigma)
    var bends = S
    comptime if GROW:
        var line = prophet_inner(d.growth, k, m)
        k = line[0]
        m = line[1]
        if d.growth == PROPHET_FLAT:
            bends = 0
    for j in range(P):
        st(g, j, Float32(0.0))
    var sse = Float32(0.0)
    var acc = Array[Float32, COOP_JB](fill=Float32(0.0))
    var stack = Array[Float32, 5 * COOP_JB](fill=Float32(0.0))
    var j0 = 0
    while j0 < P + 1:
        var jn = P + 1 - j0
        if jn > COOP_JB:
            jn = COOP_JB
        for wid in range(nw):
            for c in range(COOP_PW):
                var tid = wid * COOP_PW + _bitrev5(c)
                for jj in range(jn):
                    acc[jj] = Float32(0.0)
                var i = tid
                while i < N:
                    var ti = ld(d.t, i)
                    var tr = fma3(k, ti, m)
                    for j in range(bends):
                        var cj = ld(d.cp, j)
                        if ti >= cj:
                            tr = fma3(ld(th, 2 + j), sub(ti, cj), tr)
                    var slope = Float32(1.0)
                    comptime if GROW:
                        var grown = prophet_grown(d.growth, tr, ld(d.cap, i))
                        tr = grown[0]
                        slope = grown[1]
                    var se = Float32(0.0)
                    for q in range(K):
                        se = fma3(ld(d.X, i * K + q), ld(th, 3 + S + q), se)
                    var yhat: Float32
                    if d.mult:
                        yhat = fma3(tr, se, tr)
                    else:
                        yhat = add(tr, se)
                    var r = sub(ld(y, i), yhat)
                    var w = div(-r, s2)
                    var wt = mul(w, add(Float32(1.0), se)) if d.mult else w
                    var wb = mul(w, tr) if d.mult else w
                    comptime if GROW:
                        wt = mul(wt, slope)
                    for jj in range(jn):
                        var j = j0 + jj
                        if j == 0:
                            acc[jj] = fma3(wt, ti, acc[jj])
                        elif j == 1:
                            acc[jj] = add(acc[jj], wt)
                        elif j < 2 + S:
                            var cj = ld(d.cp, j - 2)
                            if ti >= cj:
                                acc[jj] = fma3(wt, sub(ti, cj), acc[jj])
                        elif j == 2 + S:
                            pass
                        elif j < P:
                            acc[jj] = fma3(wb, ld(d.X, i * K + (j - 3 - S)), acc[jj])
                        else:
                            acc[jj] = fma3(r, r, acc[jj])
                    i += COOP_NT
                # the butterfly's tree, one leaf (lane) at a time
                for jj in range(jn):
                    var v = acc[jj]
                    var level = 0
                    while level < 5 and ((c >> level) & 1) == 1:
                        v = add(stack[level * COOP_JB + jj], v)
                        level += 1
                    if level < 5:
                        stack[level * COOP_JB + jj] = v
                    else:
                        # the simdgroup's partial, folded ascending over wid
                        var j = j0 + jj
                        if j < P:
                            st(g, j, add(ld(g, j), v))
                        else:
                            sse = add(sse, v)
        j0 += jn
    comptime if GROW:
        var sum_1 = ld(g, 1)
        st(g, 0, prophet_grown_k(d.growth, ld(th, 1), ld(g, 0), sum_1))
        st(g, 1, prophet_grown_m(d.growth, ld(th, 0), sum_1))
        if d.growth == PROPHET_FLAT:
            for j in range(S):
                st(g, 2 + j, Float32(0.0))
    # the priors: each lane folds its own coordinates' terms, then the butterfly
    var fstack = Array[Float32, 5](fill=Float32(0.0))
    var f = Float32(0.0)
    for c in range(COOP_PW):
        var fc = Float32(0.0)
        var i = _bitrev5(c)
        while i < P:
            var gi = ld(g, i)
            var x = ld(th, i)
            if i == 0 or i == 1:
                fc = add(fc, div(mul(x, x), Float32(50.0)))
                gi = add(gi, div(x, Float32(25.0)))
            elif i < 2 + S:
                fc = add(fc, div(abs(x), d.tau))
                var sg = Float32(0.0)
                if x > Float32(0.0):
                    sg = Float32(1.0)
                elif x < Float32(0.0):
                    sg = Float32(-1.0)
                gi = add(gi, div(sg, d.tau))
            elif i == 2 + S:
                gi = sub(add(div(s2, Float32(0.25)), Float32(N)), div(sse, s2))
            else:
                var sq = mul(ld(d.sig, i - 3 - S), ld(d.sig, i - 3 - S))
                fc = add(fc, div(mul(x, x), mul(Float32(2.0), sq)))
                gi = add(gi, div(x, sq))
            st(g, i, gi)
            i += COOP_PW
        var level = 0
        while level < 5 and ((c >> level) & 1) == 1:
            fc = add(fstack[level], fc)
            level += 1
        if level < 5:
            fstack[level] = fc
        else:
            f = fc
    # sigma: prior N(0, 0.5), likelihood N log sigma + sse / (2 sigma^2)
    f = add(f, div(s2, Float32(0.5)))
    f = fma3(Float32(N), u, f)
    f = add(f, div(sse, mul(Float32(2.0), s2)))
    return f


trait ProphetFG:
    """The objective `lbfgs_steps` minimises: -log posterior at th and its
    gradient into g (`prophet_fg`, or the block-cooperative form of
    sequence/fit_team.mojo)."""

    @always_inline
    def fg(mut self, th: FP, g: FP) -> Float32:
        ...


struct PlainFG[GROW: Bool = False](ProphetFG):
    """prophet_fg over one series, in one thread."""
    var d: ProphetData
    var y: FP

    @always_inline
    def __init__(out self, d: ProphetData, y: FP):
        self.d = d
        self.y = y

    @always_inline
    def fg(mut self, th: FP, g: FP) -> Float32:
        return prophet_fg[Self.GROW](self.d, self.y, th, g)


struct LBState(ImplicitlyCopyable, Movable):
    """`lbfgs_prophet`'s loop state between iterations (lane neural-pass143);
    with th, g and the pairs in w, everything the next iteration reads."""
    var f: Float32
    var npairs: Int
    var head: Int
    var small: Int
    var it: Int
    var done: Bool

    @always_inline
    def __init__(out self, f: Float32):
        self.f = f
        self.npairs = 0
        self.head = 0
        self.small = 0
        self.it = 0
        self.done = False


struct CoopOrderFG[GROW: Bool = False](ProphetFG):
    """The cooperative fit's objective replayed by one thread (`_coop_fg`):
    the host column under PROPHET_COOP_IDN."""
    var d: ProphetData
    var y: FP

    @always_inline
    def __init__(out self, d: ProphetData, y: FP):
        self.d = d
        self.y = y

    @always_inline
    def fg(mut self, th: FP, g: FP) -> Float32:
        return _coop_fg[Self.GROW](self.d, self.y, th, g)


@always_inline
def lbfgs_start[F: ProphetFG](mut fg: F, th: FP, w: FP) -> LBState:
    """The objective at the start point (gradient into w's g)."""
    return LBState(fg.fg(th, w))


trait LBVectors:
    """How the vectors of `lbfgs_steps` are held: a thread's coordinates are `first`, `first + STRIDE`, ...; the pairs'
    two scalars have STRIDE slots each, one a thread. Chosen at compile time."""
    comptime STRIDE: Int

    @always_inline
    def first(self) -> Int:
        ...

    @always_inline
    def dot(self, a: FP, b: FP, P: Int) -> Float32:
        """The dot product over all P coordinates, the same word in every thread."""
        ...

    @always_inline
    def largest(self, mine: Float32) -> Float32:
        """The maximum of the threads' `mine`."""
        ...


struct WholeVectors[COOP: Bool = False](ImplicitlyCopyable, LBVectors, Movable):
    """The whole vectors in one thread. COOP (lane/fam2-timeseries): every dot product is the cooperative block's order,
    replayed (`_dot_coop`)."""
    comptime STRIDE: Int = 1

    @always_inline
    def __init__(out self):
        pass

    @always_inline
    def first(self) -> Int:
        return 0

    @always_inline
    def dot(self, a: FP, b: FP, P: Int) -> Float32:
        comptime if Self.COOP:
            return _dot_coop(a, b, P)
        return _dot(a, b, P)

    @always_inline
    def largest(self, mine: Float32) -> Float32:
        return mine


@always_inline
def lbfgs_steps[F: ProphetFG, V: LBVectors, //](mut fg: F, vec: V, mut s: LBState, P: Int, th: FP, w: FP,
                                               max_iter: Int, budget: Int = -1) -> Int:
    """`lbfgs_prophet`'s iterations from state `s`: at most `budget` of them
    (all when budget < 0); `s.done` says whether the loop ended. Returns the
    number run here. The one driver of the fit in one thread, in a thread team
    (sequence/fit_team.mojo) and over a simdgroup's vector row
    (sequence/prophet_coop.mojo), which differ in `vec` and in `fg`."""
    comptime W = V.STRIDE
    var lane = vec.first()
    var g = w
    var dvec = g.unsafe_offset(P)
    var thn = dvec.unsafe_offset(P)
    var gn = thn.unsafe_offset(P)
    var q = gn.unsafe_offset(P)
    var sm = q.unsafe_offset(P)
    var ym = sm.unsafe_offset(MEM * P)
    var rho = ym.unsafe_offset(MEM * P)
    var al = rho.unsafe_offset(MEM * W)
    var f = s.f
    var npairs = s.npairs
    var head = s.head
    var small = s.small
    var it = s.it
    var steps = 0
    var finished = True
    while it < max_iter:
        # the slice boundary (lane neural-pass143): the state is exactly
        # what `s` and w hold here, so a later call resumes with the same
        # iteration
        if budget >= 0 and steps >= budget:
            finished = False
            break
        steps += 1
        # two-loop recursion: q = g; newest to oldest, then oldest to newest
        for i in range(lane, P, W):
            st(q, i, ld(g, i))
        var idx = head
        for _ in range(npairs):
            idx = (idx - 1 + MEM) % MEM
            var aa = mul(ld(rho, idx * W + lane), vec.dot(sm.unsafe_offset(idx * P), q, P))
            st(al, idx * W + lane, aa)
            for i in range(lane, P, W):
                st(q, i, sub(ld(q, i), mul(aa, ld(ym.unsafe_offset(idx * P), i))))
        var gamma = Float32(1.0)
        if npairs > 0:
            var last = (head - 1 + MEM) % MEM
            var yy = vec.dot(ym.unsafe_offset(last * P), ym.unsafe_offset(last * P), P)
            if yy > Float32(0.0):
                gamma = div(vec.dot(sm.unsafe_offset(last * P), ym.unsafe_offset(last * P), P), yy)
        else:
            var gg = ftz(identical_sqrt(vec.dot(g, g, P)))
            if gg > Float32(1.0):
                gamma = div(Float32(1.0), gg)
        for i in range(lane, P, W):
            st(q, i, mul(gamma, ld(q, i)))
        idx = (head - npairs + MEM) % MEM
        for _ in range(npairs):
            var bb = mul(ld(rho, idx * W + lane), vec.dot(ym.unsafe_offset(idx * P), q, P))
            var coef = sub(ld(al, idx * W + lane), bb)
            for i in range(lane, P, W):
                st(q, i, fma3(coef, ld(sm.unsafe_offset(idx * P), i), ld(q, i)))
            idx = (idx + 1) % MEM
        for i in range(lane, P, W):
            st(dvec, i, -ld(q, i))
        var gd = vec.dot(g, dvec, P)
        if not (gd < Float32(0.0)):
            for i in range(lane, P, W):
                st(dvec, i, -ld(g, i))
            gd = -vec.dot(g, g, P)
            npairs = 0
        # backtracking Armijo
        var step = Float32(1.0)
        var fnew = Float32(0.0)
        var ok = False
        for _ in range(40):
            for i in range(lane, P, W):
                st(thn, i, fma3(step, ld(dvec, i), ld(th, i)))
            fnew = fg.fg(thn, gn)
            if fnew <= fma3(mul(Float32(1e-4), step), gd, f):
                ok = True
                break
            step = mul(step, Float32(0.5))
        it += 1
        if not ok:
            break
        # the new pair, kept only with positive curvature (q and dvec are
        # free here; the slot is written only when the pair is kept)
        for i in range(lane, P, W):
            st(q, i, sub(ld(thn, i), ld(th, i)))
            st(dvec, i, sub(ld(gn, i), ld(g, i)))
        var sy = vec.dot(q, dvec, P)
        if sy > Float32(1e-12):
            var slot = head
            for i in range(lane, P, W):
                st(sm.unsafe_offset(slot * P), i, ld(q, i))
                st(ym.unsafe_offset(slot * P), i, ld(dvec, i))
            st(rho, slot * W + lane, div(Float32(1.0), sy))
            head = (head + 1) % MEM
            if npairs < MEM:
                npairs += 1
        var fscale = abs(f)
        if abs(fnew) > fscale:
            fscale = abs(fnew)
        if fscale < Float32(1.0):
            fscale = Float32(1.0)
        var df = sub(f, fnew)
        var mine = Float32(0.0)
        for i in range(lane, P, W):
            st(th, i, ld(thn, i))
            var gv = ld(gn, i)
            st(g, i, gv)
            if abs(gv) > mine:
                mine = abs(gv)
        f = fnew
        if vec.largest(mine) < Float32(1e-5):
            break
        if df <= mul(Float32(1e-7), fscale):
            small += 1
            if small >= 3:
                break
        else:
            small = 0
    s.f = f
    s.npairs = npairs
    s.head = head
    s.small = small
    s.it = it
    s.done = finished
    return steps


@always_inline
def lbfgs_prophet[GROW: Bool = False](d: ProphetData, y: FP, th: FP, w: FP, max_iter: Int) -> Tuple[Float32, Int]:
    """Minimise prophet_fg from th (in place). w: scratch of
    (6 + 2 MEM) P + 2 MEM floats. Returns (f, iterations)."""
    var P = 3 + d.S + d.K
    comptime if PROPHET_COOP_IDN:
        # the cooperative fit's fold orders, replayed (the host column)
        var cfg = CoopOrderFG[GROW](d, y)
        var cs = lbfgs_start(cfg, th, w)
        _ = lbfgs_steps(cfg, WholeVectors[True](), cs, P, th, w, max_iter)
        return (cs.f, cs.it)
    var fg = PlainFG[GROW](d, y)
    var s = lbfgs_start(fg, th, w)
    _ = lbfgs_steps(fg, WholeVectors(), s, P, th, w, max_iter)
    return (s.f, s.it)


def op_prophet_growth_fit(t: Int, a: Args):
    """`op_prophet_fit` of a logistic or flat trend: the same arguments and outputs, with i6 the growth
    (PROPHET_LOGISTIC, PROPHET_FLAT), p10 the capacity and p11 the floor [N], in the units of y (Prophet's `cap` and
    `floor` columns; read by a logistic fit), and N scratch words more at the end of the series' row: y scaled is
    (y - floor) / max |y - floor|, the capacity (cap - floor) over the same. A constant series is not optimised when
    the trend is flat, as a linear one is not; a logistic fit of one runs (Prophet's `fit`)."""
    var N = a.i0
    var K = a.i1
    var S = a.i2
    var P = 3 + S + K
    var growth = a.i6
    var logistic = growth == PROPHET_LOGISTIC
    var ys = a.p7.unsafe_offset(t * a.i4)
    var th = ys.unsafe_offset(N)
    var w = th.unsafe_offset(P)
    var cap = ys.unsafe_offset(a.i4 - N)
    var y = a.p0.unsafe_offset(t * N)
    var scale = Float32(0.0)
    var constant = not logistic
    var y_first = ld(y, 0)
    for i in range(N):
        var yi = ld(y, i)
        if yi != y_first:
            constant = False
        if logistic:
            yi = sub(yi, ld(a.p11, i))
        st(ys, i, yi)
        var v = abs(yi)
        if v > scale:
            scale = v
    if scale == Float32(0.0):
        scale = Float32(1.0)
    for i in range(N):
        st(ys, i, div(ld(ys, i), scale))
        st(cap, i, div(sub(ld(a.p10, i), ld(a.p11, i)), scale) if logistic else Float32(0.0))
    var d = ProphetData(a.p1, a.p2, a.p3, a.p4, N, K, S, a.f0, a.i3 != 0)
    d.growth = growth
    d.cap = cap
    var y0 = ld(ys, 0) if logistic else _mean_coop(ys, N)
    var start = prophet_growth_start(growth, y0, ld(ys, N - 1), ld(cap, 0), ld(cap, N - 1),
                                     sub(ld(a.p1, N - 1), ld(a.p1, 0)))
    st(th, 0, start[0])
    st(th, 1, start[1])
    for j in range(S + 1 + K):
        st(th, 2 + j, Float32(0.0))
    var r = lbfgs_prophet[True](d, ys, th, w, 0 if constant else a.i5)
    if constant:
        st(th, 2 + S, PROPHET_CONSTANT_LOG_SIGMA)
    for j in range(P):
        st(a.p5, t * P + j, ld(th, j))
    var info = a.p6.unsafe_offset(t * 4)
    st(info, 0, scale)
    st(info, 1, r[0])
    st(info, 2, Float32(r[1]))
    st(info, 3, Float32(0.0))


@always_inline
def _prophet_slope[GROW: Bool](t: Int, a: Args):
    """Series t: the gradient of the fit's objective (`prophet_fg`, minus the log posterior) at GIVEN parameters, for
    the stationarity of a fit (lane w1116; asked by ProphetForecaster.objective_gradient, never by a fit). p0 y
    [B, N]; p1 t [N]; p2 X [N, K]; p3 changepoints [S]; p4 prior scales [K]; p5 params [B, P] and p6 info [B, 4],
    both READ (the fit's answer and its y scale, info's word 0); p7 scratch [B, stride], stride N, with GROW 2 N; p8
    the gradient out [B, P], in params' order (growth, offset, each changepoint's delta, log sigma, each seasonal and
    holiday coefficient). i0 N, i1 K, i2 S, i3 multiplicative, i4 stride; f0 tau; GROW: i6 the growth, p10 the
    capacity and p11 the floor, as `op_prophet_growth_fit` reads them. y is scaled by the fit's own statements. The
    Laplace prior's term is the fit's subgradient, sign(delta) / tau, 0 at a delta that is exactly 0. The points are
    folded in their order by this one thread (`prophet_fg`): the same words on every column; the cooperative fit's
    own folds differ from it in the last bits, which a stationarity measure does not read."""
    var N = a.i0
    var K = a.i1
    var S = a.i2
    var P = 3 + S + K
    var ys = a.p7.unsafe_offset(t * a.i4)
    var y = a.p0.unsafe_offset(t * N)
    var scale = ld(a.p6, t * 4)
    var d = ProphetData(a.p1, a.p2, a.p3, a.p4, N, K, S, a.f0, a.i3 != 0)
    comptime if GROW:
        var logistic = a.i6 == PROPHET_LOGISTIC
        var cap = ys.unsafe_offset(a.i4 - N)
        for i in range(N):
            var yi = ld(y, i)
            if logistic:
                yi = sub(yi, ld(a.p11, i))
            st(ys, i, div(yi, scale))
            st(cap, i, div(sub(ld(a.p10, i), ld(a.p11, i)), scale) if logistic else Float32(0.0))
        d.growth = a.i6
        d.cap = cap
    else:
        for i in range(N):
            st(ys, i, div(ld(y, i), scale))
    _ = prophet_fg[GROW](d, ys, a.p5.unsafe_offset(t * P), a.p8.unsafe_offset(t * P))


def op_prophet_slope(t: Int, a: Args):
    """`_prophet_slope` of a linear trend."""
    _prophet_slope[False](t, a)


def op_prophet_growth_slope(t: Int, a: Args):
    """`_prophet_slope` of a logistic or flat trend."""
    _prophet_slope[True](t, a)


def op_prophet_growth_predict(t: Int, a: Args):
    """`op_prophet_predict` of a logistic or flat trend: the same arguments and outputs, with i6 the growth and p10 /
    p11 the capacity and floor at the times asked [M]. Prophet's prediction: the trend in the units of y is the scaled
    one times the scale, plus the floor; multiplicative terms multiply it whole, additive ones are scaled and added."""
    var M = a.i0
    var K = a.i1
    var S = a.i2
    var P = 3 + S + K
    var b = t // M
    var i = t - b * M
    var th = a.p0.unsafe_offset(b * P)
    var scale = ld(a.p1, b * 4)
    var ti = ld(a.p2, i)
    var line = prophet_inner(a.i6, ld(th, 0), ld(th, 1))
    var tr = fma3(line[0], ti, line[1])
    var low = Float32(0.0)
    if a.i6 == PROPHET_LOGISTIC:
        for j in range(S):
            var c = ld(a.p4, j)
            if ti >= c:
                tr = fma3(ld(th, 2 + j), sub(ti, c), tr)
        low = ld(a.p11, i)
        tr = prophet_grown(a.i6, tr, div(sub(ld(a.p10, i), low), scale))[0]
    var trend = fma3(tr, scale, low)
    var se = Float32(0.0)
    for q in range(K):
        se = fma3(ld(a.p3, i * K + q), ld(th, 3 + S + q), se)
    st(a.p5, t, fma3(trend, se, trend) if a.i3 != 0 else fma3(se, scale, trend))
    st(a.p6, t, trend)


def op_prophet_fit(t: Int, a: Args):
    """Series t. p0 y [B, N]; p1 t [N]; p2 X [N, K]; p3 changepoints [S];
    p4 prior scales [K]; p5 params out [B, P]; p6 info out [B, 4]
    (y_scale, objective, iterations, 0); p7 scratch [B, stride].
    i0 N, i1 K, i2 S, i3 multiplicative, i4 stride, i5 max_iter; f0 tau."""
    var N = a.i0
    var K = a.i1
    var S = a.i2
    var P = 3 + S + K
    var sc = a.p7.unsafe_offset(t * a.i4)
    var ys = sc
    var th = ys.unsafe_offset(N)
    var w = th.unsafe_offset(P)
    var y = a.p0.unsafe_offset(t * N)
    var scale = Float32(0.0)
    var constant = True  # PROPHET_CONSTANT_LOG_SIGMA
    var y_first = ld(y, 0)
    for i in range(N):
        var yi = ld(y, i)
        if yi != y_first:
            constant = False
        var v = abs(yi)
        if v > scale:
            scale = v
    if scale == Float32(0.0):
        scale = Float32(1.0)
    for i in range(N):
        st(ys, i, div(ld(y, i), scale))
    var d = ProphetData(a.p1, a.p2, a.p3, a.p4, N, K, S, a.f0, a.i3 != 0)
    # linear_growth_init: through the first and last points
    var t0 = ld(a.p1, 0)
    var t1 = ld(a.p1, N - 1)
    var k = div(sub(ld(ys, N - 1), ld(ys, 0)), sub(t1, t0)) if t1 != t0 else Float32(0.0)
    st(th, 0, k)
    st(th, 1, sub(ld(ys, 0), mul(k, t0)))
    for j in range(S + 1 + K):
        st(th, 2 + j, Float32(0.0))
    # a constant series runs 0 iterations: the start and its objective
    var r = lbfgs_prophet(d, ys, th, w, 0 if constant else a.i5)
    if constant:
        st(th, 2 + S, PROPHET_CONSTANT_LOG_SIGMA)
    for j in range(P):
        st(a.p5, t * P + j, ld(th, j))
    var info = a.p6.unsafe_offset(t * 4)
    st(info, 0, scale)
    st(info, 1, r[0])
    st(info, 2, Float32(r[1]))
    st(info, 3, Float32(0.0))


def op_prophet_predict(t: Int, a: Args):
    """Element t = b * M + i: p0 params [B, P]; p1 info [B, 4] (y_scale);
    p2 t [M]; p3 X [M, K]; p4 changepoints [S]; p5 yhat out [B, M];
    p6 trend out [B, M] (unscaled). i0 M, i1 K, i2 S, i3 multiplicative."""
    var M = a.i0
    var K = a.i1
    var S = a.i2
    var P = 3 + S + K
    var b = t // M
    var i = t - b * M
    var th = a.p0.unsafe_offset(b * P)
    var ti = ld(a.p2, i)
    var tr = fma3(ld(th, 0), ti, ld(th, 1))
    for j in range(S):
        var c = ld(a.p4, j)
        if ti >= c:
            tr = fma3(ld(th, 2 + j), sub(ti, c), tr)
    var se = Float32(0.0)
    for q in range(K):
        se = fma3(ld(a.p3, i * K + q), ld(th, 3 + S + q), se)
    var yh = fma3(tr, se, tr) if a.i3 != 0 else add(tr, se)
    var scale = ld(a.p1, b * 4)
    st(a.p5, t, mul(yh, scale))
    st(a.p6, t, mul(tr, scale))


# ---- input preparation on the executor (lane cpu4-python) ------------------
# `prophet_features` computed t = (days - start) / t_scale and the seasonal
# phases fmod(days, P) / P (+ 1 when negative) in float64 on the host, one
# rounding to float32 each. Here every float64 step is soft binary64 over the
# IEEE words (core/soft_f64.mojo: correctly rounded, integer instructions
# only, so Apple without float64 too) and the fmod is the exact integer long
# division it was: the IEEE results the host float64 unit gave, the same
# bits, on every column.


@always_inline
def _words64(a: FP, i: Int) -> UInt64:
    """Float64 i of a buffer holding float64 words as float32 pairs (low
    word first: the little-endian layout of the caller's float64 array)."""
    var lo = UInt64(bitcast[DType.uint32](a.unsafe_load(2 * i)))
    var hi = UInt64(bitcast[DType.uint32](a.unsafe_load(2 * i + 1)))
    return (hi << 32) | lo


@always_inline
def _arg64(a: Args, at: Int) -> UInt64:
    """A 64-bit word carried as four 16-bit Int slots i[at..at+3], low first."""
    var w0: Int
    var w1: Int
    var w2: Int
    var w3: Int
    if at == 2:
        w0 = a.i2; w1 = a.i3; w2 = a.i4; w3 = a.i5
    else:
        w0 = a.i6; w1 = a.i7; w2 = a.i8; w3 = a.i9
    return (UInt64(w0 & 0xFFFF) | (UInt64(w1 & 0xFFFF) << 16)
            | (UInt64(w2 & 0xFFFF) << 32) | (UInt64(w3 & 0xFFFF) << 48))


def fmod_exact64_bits(ua: UInt64, ub: UInt64) -> UInt64:
    """C fmod(a, b) on IEEE words for a finite b > 0, exact (the sign of a),
    by integer long division of the significands; a NaN or infinite a gives
    the canonical NaN."""
    var ea = Int((ua >> 52) & UInt64(0x7FF))
    var eb = Int((ub >> 52) & UInt64(0x7FF))
    if ea == 0x7FF:
        return SF64_NAN
    if (ua & ~SF64_SIGN) < ub:
        return ua
    var ma = ua & UInt64(0xFFFFFFFFFFFFF)
    var mb = ub & UInt64(0xFFFFFFFFFFFFF)
    if ea == 0:
        ea = 1
    else:
        ma |= UInt64(1) << 52
    if eb == 0:
        eb = 1
    else:
        mb |= UInt64(1) << 52
    var r = ma % mb
    for _ in range(ea - eb):
        r = (r << 1) % mb
    var bits = UInt64(0)
    if r != 0:
        var sh = 0
        while (r << UInt64(sh)) < (UInt64(1) << 52):
            sh += 1
        var m = r << UInt64(sh)
        var E = eb - sh
        if E >= 1:
            bits = (UInt64(E) << 52) | (m & UInt64(0xFFFFFFFFFFFFF))
        else:
            bits = m >> UInt64(1 - E)
    return bits | (ua & SF64_SIGN)


def op_prophet_prep(t: Int, a: Args):
    """Element t of an (N, W) grid, W = 1 + max(ns, 1): column 0 writes
    p2[r] = f32((days[r] - start) / t_scale); column 1 + s writes
    p3[r, s] = f32(fmod(days[r], P_s) / P_s, + 1 when negative), or 0 when
    ns == 0. p0: days (N float64 as float32 pairs), p1: periods (ns float64
    as pairs); i0 = N, i1 = ns; start in i2..i5, t_scale in i6..i9 (16-bit
    words, low first)."""
    var ns = a.i1
    var W = 1 + (ns if ns > 0 else 1)
    var r = t // W
    var c = t - r * W
    var d = _words64(a.p0, r)
    if c == 0:
        var v = sf64_div(sf64_sub(d, _arg64(a, 2)), _arg64(a, 6))
        a.p2.unsafe_store(r, sf64_to_f32(v))
        return
    var s = c - 1
    if ns == 0:
        a.p3.unsafe_store(r, Float32(0.0))
        return
    var P = _words64(a.p1, s)
    var q = sf64_div(fmod_exact64_bits(d, P), P)
    if sf64_lt(q, SF64_ZERO):
        q = sf64_add(q, SF64_ONE)
    a.p3.unsafe_store(r * ns + s, sf64_to_f32(q))


#: 7 days as a float64 word
comptime _SF64_WEEK = UInt64(0x401C000000000000)


def op_prophet_day_marks(t: Int, a: Args):
    """p1[t] = the DAY_MARK_* of the points [256 t, 256 t + 256) of p0 (i0 float64 days as pairs), each compared with the
    point before it (the first with none), or-ed: the tests of `prophet_days` (sequence/prophet_prep.mojo), in the same
    float64 arithmetic. A whole number below 16, exact in float32."""
    var N = a.i0
    var first = t * PROPHET_MARK_TILE
    var last = min(first + PROPHET_MARK_TILE, N)
    var before = _words64(a.p0, max(first - 1, 0))
    var marks = 0
    for i in range(first, last):
        var d = _words64(a.p0, i)
        if sf64_is_nan(d):
            marks |= DAY_MARK_NAN
        elif i > 0:
            var g = sf64_sub(d, before)
            if sf64_is_nan(g) or sf64_lt(g, SF64_ZERO):  # (a NaN: two infinite times, or a NaN before this one)
                marks |= DAY_MARK_FALLS
            elif sf64_lt(g, SF64_ONE):
                marks |= DAY_MARK_WEEK | DAY_MARK_DAY
            elif sf64_lt(g, _SF64_WEEK):
                marks |= DAY_MARK_WEEK
        before = d
    a.p1.unsafe_store(t, Float32(marks))


def op_prophet_marks_fold(t: Int, a: Args):
    """p1[t] = the or of the words [256 t, 256 t + 256) of p0 (i0 words of `op_prophet_day_marks`)."""
    var first = t * PROPHET_MARK_TILE
    var marks = 0
    for i in range(first, min(first + PROPHET_MARK_TILE, a.i0)):
        marks |= Int(a.p0.unsafe_load(i))
    a.p1.unsafe_store(t, Float32(marks))
