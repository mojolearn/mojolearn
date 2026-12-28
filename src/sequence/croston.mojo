# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Croston's intermittent-demand forecasts, statsforecast's
(`python/statsforecast/models.py` `_croston_classic`, `_croston_optimized`,
`_croston_sba`; `src/ses.cpp` `ses_forecast`, `ses_sse`,
`golden_section_ses`): simple exponential smoothing of the positive demands
and of the intervals between non-zero observations (alpha 0.1, or the
golden-section optimum on [0.1, 0.3]), their ratio, times 0.95 for SBA;
a series with no positive demand forecasts its last value (`_naive`).
Float32, one series per element.

Difference: the golden section also stops after 200 iterations (the
reference's |b - a| >= 1e-12 is below float32 resolution near alpha, so the
float32 loop ends at the fc == fd exit or the cap)."""
from std.memory import bitcast

from sequence.ops import FP, Args, add, fma3, ld, mul, st, sub
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL, ftz, identical_div, identical_sqrt
from core.accelerator_target import TARGET_HAS_APPLE_GPU

#: lane/apple-fast-seq (2026-10-02). `op_croston` compacts the positive
#: demands and the intervals into the thread's device scratch (2 n floats
#: written, `sequence/croston.mojo` op_croston's first loop) and
#: `ses_forecast` reads them back, on a kernel of one thread per series
#: (64 series on taxi-hourly): every element is a round trip to device
#: memory with nothing to hide the latency behind. The classic and SBA
#: variants read each compacted value exactly once, in order, and the
#: smoothing is a running recurrence, so `-D MOJOLEARN_SEQ_CROSTON_REG=1`
#: folds the smoothing into the scan over y: the same operations in the
#: same order, nothing stored. The optimized variant (golden section,
#: repeated passes) keeps the stored path. FAST only; IDENTICAL compiles
#: the stored code. Default on FAST + Apple since the M3 A/B
#: (lane/apple-fast-seq 8b3f1d90e, n=1, quality identical): croston taxi-hourly
#: 3.0 -> 2.4 ms, synthetic 2.7 -> 1.8 ms. The old -D MOJOLEARN_SEQ_CROSTON_REG=1
#: is harmless.
# TOMBSTONE: MOJOLEARN_SEQ_CROSTON_REG_OFF (old path of the FAST Apple register Croston, EXP:539 KEPT 2dcdd949f; promoted on Apple (M3) only, FAST is Apple only so no other-vendor A/B is owed) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at a2b075952e.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_CROSTON_REG_OFF.patch; record in docs/TOMBSTONES.md.
comptime CROSTON_REG = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and TARGET_HAS_APPLE_GPU
)

comptime CROSTON_OPTIMIZED = 1
comptime CROSTON_SBA = 2


@always_inline
def div(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(a, b))


def ses_forecast(x: FP, n: Int, alpha: Float32) -> Float32:
    if n == 1:
        return ld(x, 0)
    var c = sub(Float32(1.0), alpha)
    var f = ld(x, 0)
    for i in range(1, n):
        f = fma3(alpha, ld(x, i - 1), mul(c, f))
    return fma3(alpha, ld(x, n - 1), mul(c, f))


def ses_sse(alpha: Float32, x: FP, n: Int) -> Float32:
    if n < 2:
        return Float32(0.0)
    var c = sub(Float32(1.0), alpha)
    var f = ld(x, 0)
    var sse = Float32(0.0)
    for i in range(1, n):
        f = fma3(alpha, ld(x, i - 1), mul(c, f))
        var e = sub(ld(x, i), f)
        sse = fma3(e, e, sse)
    return sse


def golden_section_ses(x: FP, n: Int, lower: Float32, upper: Float32) -> Float32:
    var gr = div(add(ftz(identical_sqrt(Float32(5.0))), Float32(1.0)), Float32(2.0))
    var a = lower
    var b = upper
    var c = sub(b, div(sub(b, a), gr))
    var d = add(a, div(sub(b, a), gr))
    var fc = ses_sse(c, x, n)
    var fd = ses_sse(d, x, n)
    var it = 0
    while abs(sub(b, a)) >= Float32(1e-12) and it < 200:
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = sub(b, div(sub(b, a), gr))
            fc = ses_sse(c, x, n)
        elif fd < fc:
            a = c
            c = d
            fc = fd
            d = add(a, div(sub(b, a), gr))
            fd = ses_sse(d, x, n)
        else:
            break
        it += 1
    return div(add(b, a), Float32(2.0))


@always_inline
def croston_scan[KEEP: Bool](y: FP, n: Int, variant: Int, fitted: FP) -> Float32:
    """The classic or SBA forecast of the series y with the two
    exponential smoothings folded into the scan over y
    (MOJOLEARN_SEQ_CROSTON_REG): `ses_forecast`'s step at the k-th compacted
    value is f = alpha x[k - 1] + (1 - alpha) f, so each smoothing keeps its
    state and the previous value in registers; the same operations in the
    same order as the compacted arrays, none stored. KEEP: also the forecast
    from the observations before each one to `fitted` [n] (NaN for the first;
    before any demand the observation before, as the reference's fitted
    values), the words `croston_ratio` answers for that prefix."""
    var alpha = Float32(0.1)
    var c = sub(Float32(1.0), alpha)
    var nd = 0
    var ni = 0
    var prev = 0
    var fd = Float32(0.0)     # ses state over the demands
    var xd = Float32(0.0)     # the last demand
    var fi = Float32(0.0)     # ses state over the intervals
    var xi = Float32(0.0)     # the last interval
    for i in range(n):
        comptime if KEEP:
            if i == 0:
                st(fitted, 0, bitcast[DType.float32](UInt32(0x7FC00000)))
            else:
                st(fitted, i, _scan_mean(nd, ni, fd, xd, fi, xi, ld(y, i - 1), variant))
        var v = ld(y, i)
        if v > Float32(0.0):
            if nd == 0:
                fd = v
            else:
                fd = fma3(alpha, xd, mul(c, fd))
            xd = v
            nd += 1
        if v != Float32(0.0):
            var w = Float32(i + 1 - prev)
            if ni == 0:
                fi = w
            else:
                fi = fma3(alpha, xi, mul(c, fi))
            xi = w
            prev = i + 1
            ni += 1
    return _scan_mean(nd, ni, fd, xd, fi, xi, ld(y, n - 1), variant)


@always_inline
def _scan_mean(nd: Int, ni: Int, fd: Float32, xd: Float32, fi: Float32, xi: Float32, last: Float32,
               variant: Int) -> Float32:
    """`croston_scan`'s forecast from its state after `last`: nd demands, ni nonzero observations, each smoothing's
    state and previous value."""
    if nd == 0:
        return mul(last, Float32(0.95)) if variant == CROSTON_SBA else last
    var alpha = Float32(0.1)
    var c = sub(Float32(1.0), alpha)
    var ydp = xd if nd == 1 else fma3(alpha, xd, mul(c, fd))
    var yip = xi if ni == 1 else fma3(alpha, xi, mul(c, fi))
    var mean = div(ydp, yip) if yip != Float32(0.0) else ydp
    if variant == CROSTON_SBA:
        mean = mul(mean, Float32(0.95))
    return mean


@always_inline
def croston_compact(y: FP, n: Int, dem: FP, itv: FP) -> Tuple[Int, Int]:
    """The positive demands of y to `dem` and the intervals between its nonzero observations to `itv`, in order;
    returns the count of each."""
    var nd = 0
    var ni = 0
    var prev = 0
    for i in range(n):
        var v = ld(y, i)
        if v > Float32(0.0):
            st(dem, nd, v)
            nd += 1
        if v != Float32(0.0):
            st(itv, ni, Float32(i + 1 - prev))
            prev = i + 1
            ni += 1
    return (nd, ni)


@always_inline
def croston_ratio(y: FP, n: Int, dem: FP, nd: Int, itv: FP, ni: Int, variant: Int) -> Float32:
    """The forecast of y's first n observations from their `croston_compact` rows: the smoothed demand over the
    smoothed interval, the last observation without a demand; either times 0.95 for SBA (`_croston_sba` scales what
    `_croston_classic` answers)."""
    if nd == 0:
        return mul(ld(y, n - 1), Float32(0.95)) if variant == CROSTON_SBA else ld(y, n - 1)
    var ad = Float32(0.1)
    var ai = Float32(0.1)
    if variant == CROSTON_OPTIMIZED:
        ad = golden_section_ses(dem, nd, Float32(0.1), Float32(0.3))
        ai = golden_section_ses(itv, ni, Float32(0.1), Float32(0.3))
    var ydp = ses_forecast(dem, nd, ad)
    var yip = ses_forecast(itv, ni, ai)
    var mean = div(ydp, yip) if yip != Float32(0.0) else ydp
    if variant == CROSTON_SBA:
        mean = mul(mean, Float32(0.95))
    return mean


def op_croston(t: Int, a: Args):
    """Series t: p0 y [B, n]; p1 mean [B] out; p2 scratch [B, 2 n].
    i0 n, i1 variant (0 classic, 1 optimized, 2 SBA)."""
    comptime if CROSTON_REG:
        if a.i1 != CROSTON_OPTIMIZED:
            st(a.p1, t, croston_scan[False](a.p0.unsafe_offset(t * a.i0), a.i0, a.i1, a.p1))
            return
    var n = a.i0
    var y = a.p0.unsafe_offset(t * n)
    var dem = a.p2.unsafe_offset(t * 2 * n)
    var itv = dem.unsafe_offset(n)
    var counts = croston_compact(y, n, dem, itv)
    st(a.p1, t, croston_ratio(y, n, dem, counts[0], itv, counts[1], a.i1))
