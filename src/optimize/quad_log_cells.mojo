# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two units qmc_quad(log=True) adds to the quadrature's launches (lane w787; scipy's logsumexp of the integrand's
logarithms): the largest value of a run of an estimate's values, and every value v made exp(v - peak), whose sum is the
estimate over exp(peak). Float64 words (core/d64_words.mojo) on every column; no state."""
from core.d64_words import D64, D64_NAN, dexp, disnan, dlt, dsub
from optimize.quad_words import QUAD_RUN, QuadArgs, quad_runs

comptime _PW = MutPointer[UInt64, MutAnyOrigin]
comptime _NEG_INF = UInt64(0xFFF0000000000000)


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
