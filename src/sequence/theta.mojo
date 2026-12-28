# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Theta forecasters of statsforecast (`python/statsforecast/theta.py`
`auto_theta` / `thetamodel` / `forecast_theta`, `src/theta.cpp` `init_state`,
`update`, `calc`, `optimize`): the standard (STM), optimised (OTM), dynamic
standard (DSTM) and dynamic optimised (DOTM) theta models of Fiorucci et al.
(2016), their MSE objective minimised by statsforecast's Nelder-Mead
(`sequence/nm.mojo`), and auto_theta's seasonal handling: the ACF test at lag
m against the 95% normal quantile, statsmodels' classical `seasonal_decompose`
(centred moving average, phase means normalised), multiplicative unless the
data or the seasonal indices forbid it, the forecast reseasonalised by the
last season. Float32, one series per element.

Differences, all value-level: (1 - alpha)^i is a running product rather than
std::pow; the objective's 1-step forecast is the state update's mu (the
reference computes nmse-step forecasts and uses only the first for the
objective); the ACF, the decomposition and the objective are float32."""
from sequence.nm import Objective, nelder_mead
# TOMBSTONE: MOJOLEARN_IDN_SEQ_FMA (loser: noise, theta 1.00x, damped-ets ~1.0x, bits changed) deleted 2026-10-11 by 0c8ea9eeb; code recoverable at 0c8ea9eeb^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SEQ_FMA.patch (the theta level/trend updates go back to seq_madd).
from sequence.ops import FP, Args, add, fma3, ld, mul, st, sub
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL, ftz, identical_div, identical_sqrt
from core.accelerator_target import TARGET_HAS_APPLE_GPU

#: lane/apple-fast-tier (2026-10-02). `theta_run` writes five state words
#: and one error per step to the thread's device scratch and reads the
#: previous row back, on a kernel of one thread per series (64 series on
#: taxi-hourly): every step is a round trip to device memory with no other
#: threads to hide it behind, inside Nelder-Mead's up to 1000 evaluations
#: (board: theta taxi-hourly FAST 1,747 ms, IDENTICAL 388). Only row n - 1
#: is ever read after the run (by the forecast) and the error sum is a
#: running fma, so THETA_REG keeps the recurrence in registers: the same
#: operations in the same order, four words written. Default on FAST + Apple
#: since the M3 A/B (lane/apple-fast-tier 78d5b99d1, theta taxi-hourly, n=1):
#: alone 1,770 -> 1,326 ms; with MOJOLEARN_SEQ_FAST_FMA 1,769 -> 220 ms,
#: forecast_rmse 49.28 -> 49.02. -D MOJOLEARN_SEQ_THETA_REG_OFF (deleted 2026-11-15) restored the
#: stored-row code; the old -D MOJOLEARN_SEQ_THETA_REG=1 is harmless.
#: IDENTICAL compiles the register form by default (MOJOLEARN_IDN_SEQ_REG,
#: lane/seq-reg 2026-10-11, PROMOTED 2026-10-11 by lane/i17-decide-linalg-seq;
#: A/B main b2657cc89, one run per arm, NV v0037/v0038, AMD a1620/a1621,
#: digests equal NV == AMD, quality equal: theta synthetic NV 93.4 -> 56.2 ms
#: / AMD 189.2 -> 122.4 (avg 0.62x); theta taxi-hourly 294.6 -> 173.5 /
#: 596.8 -> 397.6 (0.63x); dynamic-optimized-theta synthetic 476.5 -> 340.4
#: / 1117.1 -> 792.2 (0.71x), taxi-hourly 2161.6 -> 1807.9 / 6295.8 ->
#: 4603.4 (0.78x); damped-ets 1.00x). The IDN_ALL_OFF rollback to the
#: stored-row code was deleted 2026-11-15. The same register form on
#: NVIDIA/AMD and the host binding. Structural reason: the stored-row run
#: makes ~1.4M dependent device-memory round trips per thread (five state
#: words and one error per step, the previous row read back) on a kernel of
#: one thread per series, nothing to hide the latency behind; the register
#: form performs the same operations in the same order (bit-identical by
#: construction, host column unchanged). Expected 2-4x on AMD theta
#: (latency bound; Apple's twin -25%). THETA_REG_FAST keeps the FAST-only
#: followers (THETA_SPEC) off IDENTICAL.
# TOMBSTONE: MOJOLEARN_SEQ_THETA_REG_OFF (old path; FAST+Apple default, EXP:548 KEPT on Apple M3 only; NVIDIA/AMD A/B owed) deleted 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_THETA_REG_OFF.patch
comptime THETA_REG_FAST = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and TARGET_HAS_APPLE_GPU
)
# TOMBSTONE: MOJOLEARN_IDN_SEQ_REG_OFF (superseded: IDN_SEQ_REG PROMOTED 2026-10-11, NV v0037/v0038 + AMD a1620/a1621,
# theta 0.62x, dynamic-optimized-theta 0.71x-0.78x, digests NV == AMD) deleted 2026-11-15 by lane/expdel-04-neural;
# code recoverable at 38664dbf45.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SEQ_REG_OFF.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, EXP:2438) read folded here (non-owner) 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-30-neural.patch
comptime THETA_REG = THETA_REG_FAST or GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL

#: lane apple-fast-regress (2026-10-03; docs/apple-fast/notes/regress-oct3.md@d1c4050591).
#: Since SEQ_FAST_FMA became the FAST + Apple default (95a09d1fd), the
#: board's dynamic-optimized-theta taxi-hourly row went 727 -> 2,087 ms
#: while synthetic went 485 -> 377: the fused fmas move the objective's
#: last bits; the likely cause (the -D MOJOLEARN_SEQ_FAST_FMA_OFF arm
#: confirms it) is that on taxi-hourly Nelder-Mead's simplex no longer
#: settles on a fixed point and a series runs on toward the 1,000-iteration
#: cap, cycling.
#: MOJOLEARN_SEQ_FAST_THETA_SNAP hands the theta fits the cycle watch GARCH
#: already uses (sequence/nm.mojo, `snap`): a state that returns bit for bit
#: to an earlier one runs only the iterations left of its last lap, the
#: same final state, best vertex and iteration count as running them all
#: (no result moves). The snapshot is 16 floats of the 64 the row reserves
#: for Nelder-Mead (k <= 3 coordinates use at most 28). Default on FAST +
#: Apple since the M3 A/B (n=3, digests identical): dynamic-optimized-theta
#: taxi-hourly 2,087.7 -> 561.9 ms, rmse the same. SEQ_FAST_FMA stays on.
#: The old -D MOJOLEARN_SEQ_FAST_THETA_SNAP=1 is harmless; every other build
#: keeps the plain run.
# TOMBSTONE: MOJOLEARN_SEQ_FAST_THETA_SNAP_OFF (superseded: SEQ_FAST_THETA_SNAP KEPT f6a9e7c04, M3 regress-dotm-snap
# dynamic-optimized-theta taxi-hourly 2,088 -> 562 ms, same bits) deleted 2026-11-15 by lane/expdel-04-neural; code
# recoverable at e382ce0c14.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_THETA_SNAP_OFF.patch
comptime THETA_SNAP = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
#: the snapshot's offset in the Nelder-Mead scratch (after the (k + 1) k +
#: (k + 1) + 4 k <= 28 floats of k <= 3; (k + 1) k + (k + 1) <= 16 floats)
comptime THETA_SNAP_OFF = 32

#: lane/apple-fast-gap-tsa: the opt-in THETA_HOIST arm of this file
#: (`theta_invariants` + `theta_sse_hoisted` in the Nelder-Mead objective,
#: -D MOJOLEARN_SEQ_FAST_THETA_HOIST) was DROPPED-noise on top of THETA_SPEC
#: (lane/apple-fast-gap-tsa @ e9da47064); both helpers stay for theta_spec.

comptime STM = 0
comptime OTM = 1
comptime DSTM = 2
comptime DOTM = 3


@always_inline
def div(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(a, b))


@always_inline
def theta_run(
    y: FP, n: Int, model: Int, level0: Float32, alpha: Float32, theta: Float32, states: FP, e: FP,
) -> Float32:
    """`calc` with the states [n + h, 5] (level, meany, A, B, mu) written;
    returns sum(e[3:]^2) / max(mean|y|, 1e-10)."""
    var dyn = model == DSTM or model == DOTM
    var A: Float32
    var B: Float32
    var mu: Float32
    var y0 = ld(y, 0)
    var k = sub(Float32(1.0), div(Float32(1.0), theta))
    if dyn:
        A = y0
        B = Float32(0.0)
        mu = y0
    else:
        var s = Float32(0.0)
        var w = Float32(0.0)
        for i in range(n):
            var v = ld(y, i)
            s = add(s, v)
            w = fma3(v, Float32(i + 1), w)
        var ym = div(s, Float32(n))
        var wa = div(w, Float32(n))
        B = div(mul(Float32(6.0), sub(mul(Float32(2.0), wa), mul(Float32(n + 1), ym))),
                Float32(n * n - 1))
        A = sub(ym, div(mul(Float32(n + 1), B), Float32(2.0)))
        mu = fma3(k, add(A, B), level0)
    var oma = sub(Float32(1.0), alpha)
    st(states, 0, fma3(alpha, y0, mul(oma, level0)))
    st(states, 1, y0)
    st(states, 2, A)
    st(states, 3, B)
    st(states, 4, mu)
    st(e, 0, sub(y0, mu))
    var pw = oma          # (1 - alpha)^i at i = 1
    for i in range(1, n):
        var r0 = (i - 1) * 5
        var r = i * 5
        var lev = ld(states, r0)
        var my = ld(states, r0 + 1)
        var An = ld(states, r0 + 2)
        var Bn = ld(states, r0 + 3)
        var pw1 = mul(pw, oma)
        var m = fma3(k, add(mul(An, pw), div(mul(Bn, sub(Float32(1.0), pw1)), alpha)), lev)
        var yi = ld(y, i)
        st(e, i, sub(yi, m))
        st(states, r + 4, m)
        st(states, r, fma3(alpha, yi, mul(oma, lev)))
        var my2 = div(fma3(Float32(i), my, yi), Float32(i + 1))
        st(states, r + 1, my2)
        if dyn:
            var b2 = div(add(mul(Float32(i - 1), Bn), div(mul(Float32(6.0), sub(yi, my)), Float32(i + 1))),
                         Float32(i + 2))
            st(states, r + 3, b2)
            st(states, r + 2, sub(my2, div(mul(b2, Float32(i + 2)), Float32(2.0))))
        else:
            st(states, r + 2, An)
            st(states, r + 3, Bn)
        pw = pw1
    var sa = Float32(0.0)
    for i in range(n):
        sa = add(sa, abs(ld(y, i)))
    var mean_y = div(sa, Float32(n))
    if mean_y < Float32(1e-10):
        mean_y = Float32(1e-10)
    var sse = Float32(0.0)
    for i in range(3, n):
        var v = ld(e, i)
        sse = fma3(v, v, sse)
    return div(sse, mean_y)


@always_inline
def theta_run_reg(
    y: FP, n: Int, model: Int, level0: Float32, alpha: Float32, theta: Float32, last: FP,
) -> Float32:
    """`theta_run` with the state rows in registers (MOJOLEARN_SEQ_THETA_REG):
    writes row n - 1 (level, meany, A, B) to `last[0:4]` and returns
    sum(e[3:]^2) / max(mean|y|, 1e-10), the error sum accumulated as each
    error is formed, in the same order as the stored-row code."""
    var dyn = model == DSTM or model == DOTM
    var A: Float32
    var B: Float32
    var mu: Float32
    var y0 = ld(y, 0)
    var k = sub(Float32(1.0), div(Float32(1.0), theta))
    if dyn:
        A = y0
        B = Float32(0.0)
        mu = y0
    else:
        var s = Float32(0.0)
        var w = Float32(0.0)
        for i in range(n):
            var v = ld(y, i)
            s = add(s, v)
            w = fma3(v, Float32(i + 1), w)
        var ym = div(s, Float32(n))
        var wa = div(w, Float32(n))
        B = div(mul(Float32(6.0), sub(mul(Float32(2.0), wa), mul(Float32(n + 1), ym))),
                Float32(n * n - 1))
        A = sub(ym, div(mul(Float32(n + 1), B), Float32(2.0)))
        mu = fma3(k, add(A, B), level0)
    var oma = sub(Float32(1.0), alpha)
    var lev = fma3(alpha, y0, mul(oma, level0))
    var my = y0
    var An = A
    var Bn = B
    _ = sub(y0, mu)   # e[0]: outside the error sum (i >= 3)
    var sse = Float32(0.0)
    var pw = oma          # (1 - alpha)^i at i = 1
    for i in range(1, n):
        var pw1 = mul(pw, oma)
        var m = fma3(k, add(mul(An, pw), div(mul(Bn, sub(Float32(1.0), pw1)), alpha)), lev)
        var yi = ld(y, i)
        var ei = sub(yi, m)
        if i >= 3:
            sse = fma3(ei, ei, sse)
        var lev2 = fma3(alpha, yi, mul(oma, lev))
        var my2 = div(fma3(Float32(i), my, yi), Float32(i + 1))
        if dyn:
            var b2 = div(add(mul(Float32(i - 1), Bn), div(mul(Float32(6.0), sub(yi, my)), Float32(i + 1))),
                         Float32(i + 2))
            Bn = b2
            An = sub(my2, div(mul(b2, Float32(i + 2)), Float32(2.0)))
        lev = lev2
        my = my2
        pw = pw1
    st(last, 0, lev)
    st(last, 1, my)
    st(last, 2, An)
    st(last, 3, Bn)
    var sa = Float32(0.0)
    for i in range(n):
        sa = add(sa, abs(ld(y, i)))
    var mean_y = div(sa, Float32(n))
    if mean_y < Float32(1e-10):
        mean_y = Float32(1e-10)
    return div(sse, mean_y)


@always_inline
def theta_invariants(y: FP, n: Int) -> Tuple[Float32, Float32, Float32]:
    """(A, B, mean_y): `theta_run_reg`'s static-model A and B and its
    max(mean|y|, 1e-10), the same chains in the same order."""
    var s = Float32(0.0)
    var w = Float32(0.0)
    for i in range(n):
        var v = ld(y, i)
        s = add(s, v)
        w = fma3(v, Float32(i + 1), w)
    var ym = div(s, Float32(n))
    var wa = div(w, Float32(n))
    var B = div(mul(Float32(6.0), sub(mul(Float32(2.0), wa), mul(Float32(n + 1), ym))),
                Float32(n * n - 1))
    var A = sub(ym, div(mul(Float32(n + 1), B), Float32(2.0)))
    var sa = Float32(0.0)
    for i in range(n):
        sa = add(sa, abs(ld(y, i)))
    var mean_y = div(sa, Float32(n))
    if mean_y < Float32(1e-10):
        mean_y = Float32(1e-10)
    return (A, B, mean_y)


@always_inline
def theta_sse_hoisted[DYN: Bool](
    y: FP, n: Int, level0: Float32, alpha: Float32, theta: Float32, A0: Float32, B0: Float32, mean_y: Float32,
) -> Float32:
    """`theta_run_reg`'s return value from `theta_invariants`' words: the
    error chain of the same operations in the same order, nothing stored,
    the running mean only for the dynamic models (DYN) that read it."""
    var y0 = ld(y, 0)
    var k = sub(Float32(1.0), div(Float32(1.0), theta))
    var An: Float32
    var Bn: Float32
    comptime if DYN:
        An = y0
        Bn = Float32(0.0)
    else:
        An = A0
        Bn = B0
    var oma = sub(Float32(1.0), alpha)
    var lev = fma3(alpha, y0, mul(oma, level0))
    var my = y0
    var sse = Float32(0.0)
    var pw = oma
    for i in range(1, n):
        var pw1 = mul(pw, oma)
        var m = fma3(k, add(mul(An, pw), div(mul(Bn, sub(Float32(1.0), pw1)), alpha)), lev)
        var yi = ld(y, i)
        var ei = sub(yi, m)
        if i >= 3:
            sse = fma3(ei, ei, sse)
        var lev2 = fma3(alpha, yi, mul(oma, lev))
        comptime if DYN:
            var my2 = div(fma3(Float32(i), my, yi), Float32(i + 1))
            var b2 = div(add(mul(Float32(i - 1), Bn), div(mul(Float32(6.0), sub(yi, my)), Float32(i + 1))),
                         Float32(i + 2))
            Bn = b2
            An = sub(my2, div(mul(b2, Float32(i + 2)), Float32(2.0)))
            my = my2
        lev = lev2
        pw = pw1
    return div(sse, mean_y)


@always_inline
def theta_forecast_reg(n: Int, h: Int, model: Int, alpha: Float32, theta: Float32, last: FP, f: FP):
    """`theta_forecast` from `theta_run_reg`'s last row, the h rows in registers."""
    var dyn = model == DSTM or model == DOTM
    var k = sub(Float32(1.0), div(Float32(1.0), theta))
    var oma = sub(Float32(1.0), alpha)
    var pw = Float32(1.0)
    for _ in range(n):
        pw = mul(pw, oma)
    var lev = ld(last, 0)
    var my = ld(last, 1)
    var An = ld(last, 2)
    var Bn = ld(last, 3)
    for j in range(h):
        var i = n + j
        var pw1 = mul(pw, oma)
        var m = fma3(k, add(mul(An, pw), div(mul(Bn, sub(Float32(1.0), pw1)), alpha)), lev)
        var lev2 = fma3(alpha, m, mul(oma, lev))
        var my2 = div(fma3(Float32(i), my, m), Float32(i + 1))
        if dyn:
            var b2 = div(add(mul(Float32(i - 1), Bn), div(mul(Float32(6.0), sub(m, my)), Float32(i + 1))),
                         Float32(i + 2))
            Bn = b2
            An = sub(my2, div(mul(b2, Float32(i + 2)), Float32(2.0)))
        lev = lev2
        my = my2
        st(f, j, m)
        pw = pw1


@always_inline
def theta_forecast(n: Int, h: Int, model: Int, alpha: Float32, theta: Float32, states: FP, f: FP):
    """`forecast`: h updates past row n - 1 with y = mu."""
    var dyn = model == DSTM or model == DOTM
    var k = sub(Float32(1.0), div(Float32(1.0), theta))
    var oma = sub(Float32(1.0), alpha)
    var pw = Float32(1.0)
    for _ in range(n):
        pw = mul(pw, oma)
    for j in range(h):
        var i = n + j
        var r0 = (i - 1) * 5
        var r = i * 5
        var lev = ld(states, r0)
        var my = ld(states, r0 + 1)
        var An = ld(states, r0 + 2)
        var Bn = ld(states, r0 + 3)
        var pw1 = mul(pw, oma)
        var m = fma3(k, add(mul(An, pw), div(mul(Bn, sub(Float32(1.0), pw1)), alpha)), lev)
        st(states, r + 4, m)
        st(states, r, fma3(alpha, m, mul(oma, lev)))
        var my2 = div(fma3(Float32(i), my, m), Float32(i + 1))
        st(states, r + 1, my2)
        if dyn:
            var b2 = div(add(mul(Float32(i - 1), Bn), div(mul(Float32(6.0), sub(m, my)), Float32(i + 1))),
                         Float32(i + 2))
            st(states, r + 3, b2)
            st(states, r + 2, sub(my2, div(mul(b2, Float32(i + 2)), Float32(2.0))))
        else:
            st(states, r + 2, An)
            st(states, r + 3, Bn)
        st(f, j, m)
        pw = pw1


struct ThetaObj(Objective):
    var y: FP
    var n: Int
    var model: Int
    var opt_level: Bool
    var opt_alpha: Bool
    var opt_theta: Bool
    var level: Float32
    var alpha: Float32
    var theta: Float32
    var states: FP
    var e: FP

    @always_inline
    def __init__(out self, y: FP, n: Int, model: Int, ol: Bool, oa: Bool, ot: Bool,
                 level: Float32, alpha: Float32, theta: Float32, states: FP, e: FP):
        self.y = y
        self.n = n
        self.model = model
        self.opt_level = ol
        self.opt_alpha = oa
        self.opt_theta = ot
        self.level = level
        self.alpha = alpha
        self.theta = theta
        self.states = states
        self.e = e

    @always_inline
    def params(self, x: FP) -> Tuple[Float32, Float32, Float32]:
        var j = 0
        var l = self.level
        var a = self.alpha
        var t = self.theta
        if self.opt_level:
            l = ld(x, j)
            j += 1
        if self.opt_alpha:
            a = ld(x, j)
            j += 1
        if self.opt_theta:
            t = ld(x, j)
        return (l, a, t)

    @always_inline
    def eval(mut self, x: FP) -> Float32:
        var p = self.params(x)
        var mse = Float32(0.0)
        comptime if THETA_REG:
            mse = theta_run_reg(self.y, self.n, self.model, p[0], p[1], p[2], self.states)
        else:
            mse = theta_run(self.y, self.n, self.model, p[0], p[1], p[2], self.states, self.e)
        return mse if mse > Float32(-1e10) else Float32(-1e10)


@always_inline
def _acf_decide(y: FP, n: Int, m: Int) -> Bool:
    """auto_theta's seasonal test: statsmodels acf (demeaned, / n, no FFT)
    at lags 1..m; |r_m| / sqrt((1 + 2 sum_{k<m} r_k^2) / n) > 1.6448536."""
    var s = Float32(0.0)
    for i in range(n):
        s = add(s, ld(y, i))
    var mean = div(s, Float32(n))
    var c0 = Float32(0.0)
    for i in range(n):
        var d = sub(ld(y, i), mean)
        c0 = fma3(d, d, c0)
    if c0 == Float32(0.0):
        return False
    var acc = Float32(0.0)
    var rm = Float32(0.0)
    for k in range(1, m + 1):
        var c = Float32(0.0)
        for i in range(n - k):
            c = fma3(sub(ld(y, i), mean), sub(ld(y, i + k), mean), c)
        var r = div(c, c0)
        if k < m:
            acc = fma3(r, r, acc)
        else:
            rm = r
    var stat = ftz(identical_sqrt(div(fma3(Float32(2.0), acc, Float32(1.0)), Float32(n))))
    return div(abs(rm), stat) > Float32(1.6448536269514722)


@always_inline
def _decompose(y: FP, n: Int, m: Int, mult: Bool, trend: FP, seas: FP):
    """statsmodels seasonal_decompose(model, period=m), two-sided filter
    ([.5, 1, ..., 1, .5] / m for even m, ones / m for odd): seas[0:m] is the
    normalised phase mean of the detrended series (defined points only)."""
    var even = m % 2 == 0
    var L = m + 1 if even else m
    var half = L // 2
    for t in range(n):
        st(trend, t, Float32(0.0))
    for t in range(half, n - half):
        var s = Float32(0.0)
        for j in range(L):
            var w = Float32(1.0)
            if even and (j == 0 or j == L - 1):
                w = Float32(0.5)
            s = fma3(w, ld(y, t - half + j), s)
        st(trend, t, div(s, Float32(m)))
    var tot = Float32(0.0)
    for p in range(m):
        var s = Float32(0.0)
        var c = 0
        var t = p
        while t < n:
            if t >= half and t < n - half:
                var d = div(ld(y, t), ld(trend, t)) if mult else sub(ld(y, t), ld(trend, t))
                s = add(s, d)
                c += 1
            t += m
        var v = div(s, Float32(c)) if c > 0 else Float32(0.0)
        st(seas, p, v)
        tot = add(tot, v)
    var mean = div(tot, Float32(m))
    for p in range(m):
        st(seas, p, div(ld(seas, p), mean) if mult else sub(ld(seas, p), mean))


@always_inline
def theta_deseason(y: FP, n: Int, m: Int, decompose: Bool, mult: Bool, trend: FP, seas: FP, yd: FP):
    """The series a theta fit ran on, from the decomposition words of its info row: y, or y without the seasonal
    indices, which `seas` [m] receives."""
    if not decompose:
        for i in range(n):
            st(yd, i, ld(y, i))
        return
    _decompose(y, n, m, mult, trend, seas)
    for i in range(n):
        var s = ld(seas, i % m)
        st(yd, i, div(ld(y, i), s) if mult else sub(ld(y, i), s))


def op_theta(t: Int, a: Args):
    """Series t. p0 y [B, n]; p1 forecast [B, h] out; p2 info [B, 8] out
    (level, alpha, theta, mse, model, decomposed, multiplicative, iters);
    p3 scratch [B, stride]. i0 n, i1 h, i2 m, i3 model (-1 auto), i4
    decomposition (0 multiplicative, 1 additive), i5 fixed mask
    (1 level, 2 alpha, 4 theta), i6 scratch stride; f0 level, f1 alpha,
    f2 theta (the fixed values)."""
    var n = a.i0
    var h = a.i1
    var m = a.i2
    var sc = a.p3.unsafe_offset(t * a.i6)
    var y = a.p0.unsafe_offset(t * n)
    var yd = sc
    var trend = yd.unsafe_offset(n)
    var seas = trend.unsafe_offset(n)
    var states = seas.unsafe_offset(m if m > 0 else 1)
    var e = states.unsafe_offset(5 * (n + h))
    var nm_scr = e.unsafe_offset(n)
    var x = nm_scr.unsafe_offset(64)
    var lo = x.unsafe_offset(4)
    var hi = lo.unsafe_offset(4)
    var f = hi.unsafe_offset(4)
    var decompose = False
    var mult = a.i4 == 0
    if m >= 4 and n >= 2 * m:
        decompose = _acf_decide(y, n, m)
    for i in range(n):
        st(yd, i, ld(y, i))
    if decompose:
        var pos = True
        for i in range(n):
            if not (ld(y, i) > Float32(0.0)):
                pos = False
        if mult and not pos:
            mult = False
        _decompose(y, n, m, mult, trend, seas)
        if mult:
            for p in range(m):
                if ld(seas, p) < Float32(0.01):
                    mult = False
            if not mult:
                _decompose(y, n, m, False, trend, seas)
        for i in range(n):
            var s = ld(seas, i % m)
            st(yd, i, div(ld(y, i), s) if mult else sub(ld(y, i), s))
    var best_mse = Float32(3.0e38)
    var best_model = 0
    var bl = Float32(0.0)
    var ba = Float32(0.0)
    var bt = Float32(0.0)
    var iters = 0
    var m_lo = 0 if a.i3 < 0 else a.i3
    var m_hi = 3 if a.i3 < 0 else a.i3
    for model in range(m_lo, m_hi + 1):
        var fixed = a.i5
        var ol = (fixed & 1) == 0
        var oa = (fixed & 2) == 0
        var ot = (fixed & 4) == 0 and (model == OTM or model == DOTM)
        var l0 = div(ld(yd, 0), Float32(2.0)) if ol else a.f0
        var a0 = Float32(0.5) if oa else a.f1
        var t0 = Float32(2.0) if ((fixed & 4) == 0 or model == STM or model == DSTM) else a.f2
        var obj = ThetaObj(yd, n, model, ol, oa, ot, l0, a0, t0, states, e)
        var k = 0
        if ol:
            st(x, k, l0)
            st(lo, k, Float32(-1e10))
            st(hi, k, Float32(1e10))
            k += 1
        if oa:
            st(x, k, a0)
            st(lo, k, Float32(0.1))
            st(hi, k, Float32(0.99))
            k += 1
        if ot:
            st(x, k, t0)
            st(lo, k, Float32(1.0))
            st(hi, k, Float32(1e10))
            k += 1
        var it = 0
        if k > 0:
            comptime if THETA_SNAP:
                it = nelder_mead(obj, x, lo, hi, k, nm_scr, Float32(0.05), Float32(1e-4), 1000, Float32(1e-4),
                                 nm_scr.unsafe_offset(THETA_SNAP_OFF))
            else:
                it = nelder_mead(obj, x, lo, hi, k, nm_scr, Float32(0.05), Float32(1e-4), 1000, Float32(1e-4))
        var p = obj.params(x)
        var mse = Float32(0.0)
        comptime if THETA_REG:
            mse = theta_run_reg(yd, n, model, p[0], p[1], p[2], states)
        else:
            mse = theta_run(yd, n, model, p[0], p[1], p[2], states, e)
        if mse < best_mse:
            best_mse = mse
            best_model = model
            bl = p[0]
            ba = p[1]
            bt = p[2]
            iters = it
    comptime if THETA_REG:
        _ = theta_run_reg(yd, n, best_model, bl, ba, bt, states)
        theta_forecast_reg(n, h, best_model, ba, bt, states, f)
    else:
        _ = theta_run(yd, n, best_model, bl, ba, bt, states, e)
        theta_forecast(n, h, best_model, ba, bt, states, f)
    for j in range(h):
        var v = ld(f, j)
        if decompose:
            var s = ld(seas, (n - m + (j % m)) % m)
            v = mul(v, s) if mult else add(v, s)
        st(a.p1, t * h + j, v)
    var info = a.p2.unsafe_offset(t * 8)
    st(info, 0, bl)
    st(info, 1, ba)
    st(info, 2, bt)
    st(info, 3, best_mse)
    st(info, 4, Float32(best_model))
    st(info, 5, Float32(1.0) if decompose else Float32(0.0))
    st(info, 6, Float32(1.0) if (decompose and mult) else Float32(0.0))
    st(info, 7, Float32(iters))


def op_theta_forecast(t: Int, a: Args):
    """The forecast-only tail of `op_theta` for series t (lane
    ne1-a-decomp-tsa, plan section A, row N031): the fitted level, alpha,
    theta, model and decomposition words come from op_theta's own info row,
    so a later `predict` with another horizon runs no Nelder-Mead. p0 y
    [B, n]; p1 forecast [B, h] out; p2 info [B, 8] in (op_theta's: level,
    alpha, theta, mse, model, decomposed, multiplicative, iters); p3
    scratch [B, stride]. i0 n, i1 h, i2 m, i6 scratch stride (op_theta's
    layout).

    WHAT DOES NOT CHANGE. The fit does not read h (the horizon only sizes
    scratch), the decomposition is recomputed by the same `_decompose` with
    the multiplicative flag the fit settled on (it overwrites trend and
    season in full, so its last call in op_theta is the one that counts),
    and the run and the forecast are op_theta's final two calls with the
    same arguments in the same comptime form (`theta_run_reg` is
    bit-identical to `theta_run` by construction, the THETA_SPEC tail is the
    register form): the forecast words are op_theta's."""
    var n = a.i0
    var h = a.i1
    var m = a.i2
    var sc = a.p3.unsafe_offset(t * a.i6)
    var y = a.p0.unsafe_offset(t * n)
    var yd = sc
    var trend = yd.unsafe_offset(n)
    var seas = trend.unsafe_offset(n)
    var states = seas.unsafe_offset(m if m > 0 else 1)
    var e = states.unsafe_offset(5 * (n + h))
    var nm_scr = e.unsafe_offset(n)
    var x = nm_scr.unsafe_offset(64)
    var lo = x.unsafe_offset(4)
    var hi = lo.unsafe_offset(4)
    var f = hi.unsafe_offset(4)
    var info = a.p2.unsafe_offset(t * 8)
    var decompose = ld(info, 5) != Float32(0.0)
    var mult = ld(info, 6) != Float32(0.0)
    theta_deseason(y, n, m, decompose, mult, trend, seas, yd)
    var bl = ld(info, 0)
    var ba = ld(info, 1)
    var bt = ld(info, 2)
    var best_model = Int(ld(info, 4))
    comptime if THETA_REG:
        _ = theta_run_reg(yd, n, best_model, bl, ba, bt, states)
        theta_forecast_reg(n, h, best_model, ba, bt, states, f)
    else:
        _ = theta_run(yd, n, best_model, bl, ba, bt, states, e)
        theta_forecast(n, h, best_model, ba, bt, states, f)
    for j in range(h):
        var v = ld(f, j)
        if decompose:
            var s = ld(seas, (n - m + (j % m)) % m)
            v = mul(v, s) if mult else add(v, s)
        st(a.p1, t * h + j, v)
