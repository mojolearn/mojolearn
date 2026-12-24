# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two units qmc_quad(log=True) adds to the quadrature's launches (lane w787; scipy's logsumexp of the integrand's
logarithms): the largest value of a run of an estimate's values, and every value v made exp(v - peak), whose sum is the
estimate over exp(peak). And the arithmetic of tanhsinh(log=True) and nsum(log=True) (lane w829), whose cells
(optimize/quad_cells.mojo, LOG) hold every value, sum and error as its logarithm: `log_plus`, `log_gap`, `LogSum`.
Float64 words (core/d64_words.mojo) on every column; no state."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_INF, D64_NAN, D64_ONE, D64_ZERO, dadd, deq, dexp, disnan, dlog, dlt, dmul, dneg, dsub,
)
from core.padjust_words import dexpm1, dlog1p
from optimize.quad_words import QUAD_RUN, QuadArgs, quad_runs

comptime _PW = MutPointer[UInt64, MutAnyOrigin]
comptime _NEG_INF = UInt64(0xFFF0000000000000)
#: the logarithm of 0, of 2^-52 and of 1/2
comptime LOG_ZERO = _NEG_INF
comptime LOG_EPS = bitcast[DType.uint64](Float64(-36.043653389117156))
comptime LOG_HALF = bitcast[DType.uint64](Float64(-0.6931471805599453))


@always_inline
def log_plus(x: D64, y: D64) -> D64:
    """log(e^x + e^y)."""
    if disnan(x) or disnan(y):
        return D64_NAN
    var high = x
    var low = y
    if dlt(x, y):
        high = y
        low = x
    if low == LOG_ZERO or high == D64_INF:
        return high
    return dadd(high, dlog1p(dexp(dsub(low, high))))


@always_inline
def log_gap(x: D64, y: D64) -> D64:
    """log |e^x - e^y|."""
    if disnan(x) or disnan(y):
        return D64_NAN
    if deq(x, y):
        return D64_NAN if x == D64_INF else LOG_ZERO
    var high = x
    var low = y
    if dlt(x, y):
        high = y
        low = x
    if low == LOG_ZERO:
        return high
    return dadd(high, dlog(dneg(dexpm1(dsub(low, high)))))


struct LogSum(Movable):
    """The logarithm of a sum of terms given by theirs: the terms over the largest so far, added in their order."""

    var peak: D64
    var sum: D64

    @always_inline
    def __init__(out self):
        self.peak = LOG_ZERO
        self.sum = D64_ZERO

    @always_inline
    def add(mut self, term: D64):
        if term == LOG_ZERO:
            return
        if dlt(self.peak, term):
            var held = D64_ZERO if self.sum == D64_ZERO else dmul(self.sum, dexp(dsub(self.peak, term)))
            self.sum = dadd(held, D64_ONE)
            self.peak = term
        else:
            self.sum = dadd(self.sum, D64_ONE if deq(self.peak, term) else dexp(dsub(term, self.peak)))

    @always_inline
    def value(self) -> D64:
        return LOG_ZERO if self.sum == D64_ZERO else dadd(self.peak, dlog(self.sum))


@always_inline
def log_peak_unit(u: Int, a: QuadArgs, w: _PW):
    """QC_LOG_PEAK. i0 the values, i4 an estimate's count of them, i1 the answers: unit c runs + r, the largest value
    of run r of estimate c (a NaN stays)."""
    var runs = quad_runs(a.i4)
    var c = u // runs
    var first = (u - c * runs) * QUAD_RUN
    var most: D64 = _NEG_INF
    for j in range(first, min(first + QUAD_RUN, a.i4)):  # native data loop (over the run's values)
        var v = w[a.i0 + c * a.i4 + j]
        if disnan(v) or disnan(most):
            most = D64_NAN
        elif dlt(most, v):
            most = v
    w[a.i1 + u] = most


@always_inline
def log_lift_unit(u: Int, a: QuadArgs, w: _PW):
    """QC_LOG_LIFT. The words above; i2 the estimates' peaks. Value u becomes exp(value - its estimate's peak)."""
    w[a.i0 + u] = dexp(dsub(w[a.i0 + u], w[a.i2 + u // a.i4]))
