# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Propensity scores, trimming and overlap diagnostics (lane nf-causal, 2026-12-01).

PROPENSITY. e(x) = P(T = 1 | x) from the tree's LogisticRegression (causal/nuisance.mojo `logit_fit`,
`logit_proba`), then clipped to [lo, hi] (causalml's `clip_bounds`, default (1e-3, 1 - 1e-3)). THE CLIP RULE: a
probability below lo becomes lo, above hi becomes hi; a probability equal to a bound is kept as it is.

TRIMMING. A row is kept when lower <= e <= upper (both bounds inclusive: THE TRIM TIE RULE).
  "bounds"  the caller's (lower, upper).
  "crump"   Crump, Hotz, Imbens and Mitnik (2009, Biometrika 96(1)): with g = 1 / (e (1 - e)), no trimming when
            max g <= 2 mean g; otherwise gamma solves gamma = 2 E[g | g <= gamma] and alpha = 1/2 - sqrt(1/4 - 1/gamma),
            the kept band [alpha, 1 - alpha]. THE CRUMP RULE (pinned): the g are sorted ascending, ties by row
            (core/host_sort64.mojo); S_k is the fixed prefix sum of the first k sorted values (causal/common.mojo
            `fixed_prefix`); k* is the largest k with g_(k) <= 2 S_k / k (the comparison is on the float64 words:
            equality counts as inside); gamma = 2 S_k* / k*.

OVERLAP. Per arm (control first, then treated) the minimum, maximum and fixed-fold mean of e; the common support
[max of the minima, min of the maxima]; the rows outside it (strictly below or above); the effective sample size of
each arm under the ATE weights 1 / e and 1 / (1 - e), (sum w)^2 / sum w^2; and per covariate the standardized mean
difference (m1 - m0) / sqrt((v1 + v0) / 2) unweighted and under the ATE weights. The denominator is the unweighted
pooled standard deviation in both (Austin and Stuart 2015, Statistics in Medicine 34(28)), variances with ddof 1.

THE DEVICE COLUMN (lane cov-nf-c-gpu-causal, 2026-12-01): causal/device.mojo runs the scores, the clip, the Crump
search, the trimming and the overlap diagnostics from the bodies of causal/bodies.mojo, which the host loops here call
too (the arithmetic of this file is word for word what it was: host bits unchanged).

No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_sort64 import host_sort_ids64
from causal.common import (
    F32P, F64P, U8P, WP, mul, fixed_sum, fixed_prefix, tasks_for, ptr32, ptr64, ptri, to_f32, nan_word,
    gather_f64, rows_where, canon_nan,
)
from causal.causal_words import LogitSpec
from causal.nuisance import logit_fit, logit_proba
from causal.bodies import (
    w64, clip_word, crump_term, crump_inside, crump_trims, crump_alpha_word, trim_keep, arm_weight, smd_word,
)
from std.memory import bitcast

# TRIM_NONE / TRIM_BOUNDS / TRIM_CRUMP moved unchanged to causal/causal_words.mojo (lane layer-rest, 2026-12-10)


struct PropensityFit(Movable):
    """The fitted propensity model: d coefficients then the intercept (word d), and the solver's iterations."""
    var coef: List[Float32]
    var iterations: Int

    def __init__(out self, var coef: List[Float32], iterations: Int):
        self.coef = coef^
        self.iterations = iterations


def propensity_fit(x: F32P, t: F64P, n: Int, d: Int, spec: LogitSpec) raises -> PropensityFit:
    """The tree's LogisticRegression of the 0/1 treatment t on the n x d float32 rows x."""
    var t32 = List[Float32](length=n, fill=0.0)
    to_f32(t, n, ptr32(t32))
    var coef = List[Float32](length=d + 1, fill=0.0)
    var iterations = logit_fit(x, ptr32(t32), n, d, spec, ptr32(coef))
    _ = len(t32)
    return PropensityFit(coef^, iterations)


def clip_into(p: F64P, n: Int, lo: Float64, hi: Float64):
    """THE CLIP RULE (module docstring), in place, rows split across the host cores."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    var pw = w64(Int(p))
    var low = bitcast[DType.uint64](lo)
    var high = bitcast[DType.uint64](hi)

    def run(unit: Int) {imm chunk, imm n, imm pw, imm low, imm high}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            pw[unsafe_offset=i] = clip_word(pw[unsafe_offset=i], low, high)  # THE ONE BODY (causal/bodies.mojo), the device's k_clip too

    host_parallelize(run, units)


def propensity_predict(x: F32P, coef: F32P, n: Int, d: Int, intercept: Bool, lo: Float64, hi: Float64, dst: F64P):
    """The clipped propensity of each of the n rows."""
    logit_proba(x, coef, n, d, intercept, dst)
    clip_into(dst, n, lo, hi)


def crump_alpha(p: F64P, n: Int) -> Float64:
    """THE CRUMP RULE (module docstring): alpha (0 when no trimming). Every p must lie in (0, 1) (the door refuses
    otherwise)."""
    if n <= 0:
        return 0.0
    var g = List[Float64](length=n, fill=0.0)
    var gp = ptr64(g)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    var pw = w64(Int(p))
    var gw = w64(Int(gp))

    def terms(unit: Int) {imm chunk, imm n, imm pw, imm gw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            gw[unsafe_offset=i] = crump_term(pw[unsafe_offset=i])

    host_parallelize(terms, units)
    var total = fixed_sum(gp, n)
    var mean = total / Float64(n)
    var maxes = List[Float64](length=units, fill=0.0)
    var mp = ptr64(maxes)

    def top(unit: Int) {imm chunk, imm n, imm gp, imm mp}:
        var m = Float64(0.0)
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if gp[unsafe_offset=i] > m:
                m = gp[unsafe_offset=i]
        mp[unsafe_offset=unit] = m

    host_parallelize(top, units)
    var gmax = Float64(0.0)
    for u in range(units):  # small-loop(one maximum per task; a selection, order-free)
        if maxes[u] > gmax:
            gmax = maxes[u]
    _ = mean
    if not crump_trims(bitcast[DType.uint64](gmax), bitcast[DType.uint64](total), n):
        return 0.0
    var order = host_sort_ids64(gp, n)
    var sorted = List[Float64](length=n, fill=0.0)
    gather_f64(gp, order, ptr64(sorted))
    var prefix = List[Float64](length=n, fill=0.0)
    fixed_prefix(ptr64(sorted), n, ptr64(prefix))
    var sp = w64(Int(sorted.unsafe_ptr()))
    var pp = w64(Int(prefix.unsafe_ptr()))
    var best = List[Int](length=units, fill=0)
    var bp = ptri(best)

    def search(unit: Int) {imm chunk, imm n, imm sp, imm pp, imm bp}:
        var found = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            if crump_inside(sp[unsafe_offset=i], pp[unsafe_offset=i], i + 1):
                found = i + 1
        bp[unsafe_offset=unit] = found

    host_parallelize(search, units)
    var kstar = 0
    for u in range(units):  # small-loop(one candidate per task; the largest wins)
        if best[u] > kstar:
            kstar = best[u]
    if kstar < 1:
        kstar = 1
    var alpha = bitcast[DType.float64](crump_alpha_word(pp[unsafe_offset=kstar - 1], kstar))
    _ = len(g)
    _ = len(sorted)
    _ = len(prefix)
    _ = len(order)
    return alpha


def trim_mask(p: F64P, n: Int, lower: Float64, upper: Float64, dst: U8P) -> Int:
    """THE TRIM TIE RULE: dst[i] = 1 when lower <= p[i] <= upper, else 0. Returns the kept count."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units, fill=0)
    var cp = ptri(counts)

    var pw = w64(Int(p))
    var low = bitcast[DType.uint64](lower)
    var high = bitcast[DType.uint64](upper)

    def run(unit: Int) {imm chunk, imm n, imm pw, imm low, imm high, imm dst, imm cp}:
        var c = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var keep = trim_keep(pw[unsafe_offset=i], low, high)  # THE ONE BODY, the device's k_trim too
            dst[unsafe_offset=i] = UInt8(1) if keep else UInt8(0)
            if keep:
                c += 1
        cp[unsafe_offset=unit] = c

    host_parallelize(run, units)
    var kept = 0
    for u in range(units):  # small-loop(one count per task)
        kept += counts[u]
    return kept


struct Overlap(Movable):
    """The overlap diagnostics (module docstring). Arm vectors are [control, treated]; smd vectors have d words."""
    var p_min: List[Float64]
    var p_max: List[Float64]
    var p_mean: List[Float64]
    var support: List[Float64]
    var outside: Int
    var ess: List[Float64]
    var smd: List[Float64]
    var smd_weighted: List[Float64]

    def __init__(out self, d: Int):
        self.p_min = List[Float64](length=2, fill=0.0)
        self.p_max = List[Float64](length=2, fill=0.0)
        self.p_mean = List[Float64](length=2, fill=0.0)
        self.support = List[Float64](length=2, fill=0.0)
        self.outside = 0
        self.ess = List[Float64](length=2, fill=0.0)
        self.smd = List[Float64](length=d, fill=0.0)
        self.smd_weighted = List[Float64](length=d, fill=0.0)


def _arm_stats(p: F64P, rows: List[Int], treated: Bool, mut o: Overlap):
    """The arm's minimum, maximum, mean and effective sample size of the propensity (rows: the arm's rows)."""
    var m = len(rows)
    var a = 1 if treated else 0
    if m == 0:
        o.p_min[a] = nan_word()
        o.p_max[a] = nan_word()
        o.p_mean[a] = nan_word()
        o.ess[a] = 0.0
        return
    var v = List[Float64](length=m, fill=0.0)
    gather_f64(p, rows, ptr64(v))
    var w = List[Float64](length=m, fill=0.0)
    var w2 = List[Float64](length=m, fill=0.0)
    var vp = ptr64(v)
    var wp = ptr64(w)
    var w2p = ptr64(w2)
    var units = tasks_for(m, m)
    var chunk = host_predict_chunk(m, units)
    var lo = List[Float64](length=units, fill=0.0)
    var hi = List[Float64](length=units, fill=0.0)
    var lop = ptr64(lo)
    var hip = ptr64(hi)

    def run(unit: Int) {imm chunk, imm m, imm vp, imm wp, imm w2p, imm lop, imm hip, imm treated}:
        var mn = Float64(2.0)
        var mx = Float64(-1.0)
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows of the arm
            var e = vp[unsafe_offset=i]
            if e < mn:
                mn = e
            if e > mx:
                mx = e
            var weight = bitcast[DType.float64](arm_weight(bitcast[DType.uint64](e), treated))  # the device's body
            wp[unsafe_offset=i] = weight
            w2p[unsafe_offset=i] = mul(weight, weight)
        lop[unsafe_offset=unit] = mn
        hip[unsafe_offset=unit] = mx

    host_parallelize(run, units)
    var mn = lo[0]
    var mx = hi[0]
    for u in range(units):  # small-loop(one extreme per task; a selection, order-free)
        if lo[u] < mn and (u * chunk) < m:
            mn = lo[u]
        if hi[u] > mx and (u * chunk) < m:
            mx = hi[u]
    o.p_min[a] = mn
    o.p_max[a] = mx
    o.p_mean[a] = fixed_sum(vp, m) / Float64(m)
    var sw = fixed_sum(wp, m)
    var sw2 = fixed_sum(w2p, m)
    o.ess[a] = mul(sw, sw) / sw2
    _ = len(v)
    _ = len(w)
    _ = len(w2)
    _ = len(lo)
    _ = len(hi)


@fieldwise_init
struct _Moments(Copyable, Movable):
    var mean: Float64
    var var1: Float64
    var wmean: Float64


def _column_moments(x: F32P, d: Int, j: Int, rows: List[Int], p: F64P, treated: Bool) -> _Moments:
    """Column j over the arm's rows: the mean, the variance (ddof 1) and the ATE-weighted mean."""
    var m = len(rows)
    if m == 0:
        return _Moments(nan_word(), nan_word(), nan_word())
    var v = List[Float64](length=m, fill=0.0)
    var wv = List[Float64](length=m, fill=0.0)
    var w = List[Float64](length=m, fill=0.0)
    var vp = ptr64(v)
    var wvp = ptr64(wv)
    var wp = ptr64(w)
    var rp = ptri(rows)
    var units = tasks_for(m, m)
    var chunk = host_predict_chunk(m, units)

    def load(unit: Int) {imm chunk, imm m, imm rp, imm x, imm d, imm j, imm p, imm vp, imm wvp, imm wp, imm treated}:
        for r in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows of the arm
            var i = rp[unsafe_offset=r]
            var value = Float64(x[unsafe_offset=i * d + j])
            var e = p[unsafe_offset=i]
            var weight = bitcast[DType.float64](arm_weight(bitcast[DType.uint64](e), treated))  # the device's body
            vp[unsafe_offset=r] = value
            wp[unsafe_offset=r] = weight
            wvp[unsafe_offset=r] = mul(weight, value)

    host_parallelize(load, units)
    var mean = fixed_sum(vp, m) / Float64(m)
    var wmean = fixed_sum(wvp, m) / fixed_sum(wp, m)
    var var1 = nan_word()
    if m > 1:
        var sq = List[Float64](length=m, fill=0.0)
        var sqp = ptr64(sq)

        def dev(unit: Int) {imm chunk, imm m, imm vp, imm sqp, imm mean}:
            for r in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows of the arm
                var e = vp[unsafe_offset=r] - mean
                sqp[unsafe_offset=r] = mul(e, e)

        host_parallelize(dev, units)
        var1 = fixed_sum(sqp, m) / Float64(m - 1)
        _ = len(sq)
    _ = len(v)
    _ = len(wv)
    _ = len(w)
    return _Moments(mean, var1, wmean)


def overlap(x: F32P, d: Int, t: F64P, p: F64P, n: Int) -> Overlap:
    """The overlap diagnostics (module docstring) of the n rows; x may be absent (d = 0: no smd)."""
    var o = Overlap(d)
    var r0 = rows_where(t, n, 0.0)
    var r1 = rows_where(t, n, 1.0)
    _arm_stats(p, r0, False, o)
    _arm_stats(p, r1, True, o)
    var lo = o.p_min[0] if o.p_min[0] > o.p_min[1] else o.p_min[1]
    var hi = o.p_max[0] if o.p_max[0] < o.p_max[1] else o.p_max[1]
    o.support[0] = lo
    o.support[1] = hi
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units, fill=0)
    var cp = ptri(counts)

    def beyond(unit: Int) {imm chunk, imm n, imm p, imm lo, imm hi, imm cp}:
        var c = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if p[unsafe_offset=i] < lo or p[unsafe_offset=i] > hi:
                c += 1
        cp[unsafe_offset=unit] = c

    host_parallelize(beyond, units)
    for u in range(units):  # small-loop(one count per task)
        o.outside += counts[u]
    for j in range(d):  # driver-loop: over the covariates (each a fixed fold over the rows)
        var a = _column_moments(x, d, j, r1, p, True)
        var b = _column_moments(x, d, j, r0, p, False)
        var v1 = bitcast[DType.uint64](a.var1)
        var v0 = bitcast[DType.uint64](b.var1)
        o.smd[j] = bitcast[DType.float64](smd_word(bitcast[DType.uint64](a.mean), bitcast[DType.uint64](b.mean), v1, v0))
        o.smd_weighted[j] = bitcast[DType.float64](smd_word(bitcast[DType.uint64](a.wmean),
                                                            bitcast[DType.uint64](b.wmean), v1, v0))
    _ = len(counts)
    return o^
