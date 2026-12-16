# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The unpaired (two-sample) bootstrap of the host column against its definition and SciPy's BCa construction
(audit parity-tests E, chunk 6, 2026-12-09; from e8b04101e1^ bindings/mojolearn/tests/test_resample_options.py, the
`paired=False` half of its `main`). src/checks/native_tests/resample_bca_interval.mojo covers the one-sample and
paired statistics only.

The body is resample/host/resample_host.mojo `host_bootstrap_unpaired` (the host column of
`bootstrap(paired=False)`): each replicate is mean(x*) - mean(y*), x resampled under the bootstrap key of the seed and
y under the second key. The samples are fixed here (a 64-bit LCG): x 700 skewed positive values (3 u^2), y 450 values
near normal (the sum of four uniforms, scaled), both float32.

    unit 0  sample 0's map is the one-sample map: with the same seed (4) and 3000 resamples, the one-sample
            bootstrap of x minus the unpaired distribution is, replicate by replicate, a mean of y values: their
            average is within 0.05 of y's mean, every word finite
    unit 1  the spread is the independent-samples standard error: the distribution's standard deviation (ddof 1)
            within 10 % of sqrt(var x / n_x + var y / n_y) (ddof 1); the point estimate is mean x - mean y to 1e-5
    unit 2  BCa (4000 resamples, seed 2, confidence 0.95): the old test's two-sample construction in binary64 over OUR
            distribution: the bias percentile ((#dist < theta) + (#dist <= theta)) / 2B; the jackknife of each sample
            (x without row i: mean - mean y; y without row j: mean x - mean); for each, u = (n - 1)(mean - jack),
            num += sum u^3 / n^3, den += sum u^2 / n^2; a = num / 6 / den^1.5; SciPy's levels
            ndtr(z0 + n / (1 - a n)), n = z0 +- ndtri(0.025); the ends as numpy.percentile (linear) of the
            distribution; our interval's ends within 1e-3 of its span (the old tolerance)

The oracle's ndtr / ndtri are resample_bca_interval.mojo's (Acklam's start, three Newton steps), held there to
SciPy's levels to 1e-12. Every unit is independent and the table runs across the host cores.
"""
from std.math import erfc, exp, log, sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from resample.host.resample_host import host_bootstrap, host_bootstrap_unpaired
from resample.resample_intervals import ALT_TWO_SIDED, METHOD_BCA, METHOD_PERCENTILE
from resample.resample_statistics import STAT_MEAN

comptime NX = 700
comptime NY = 450
comptime PARITY_UNPAIRED_UNITS = 3


def _uniforms(n: Int, salt: Int) -> List[Float64]:
    var u = List[Float64](length=n, fill=0.0)
    var state = UInt64(0x9E3779B97F4A7C15) ^ UInt64(salt)
    for i in range(n):  # small-loop: the fixture's draws
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        u[i] = Float64(Int((state >> 40) & 0xFFFFFF)) / 16777216.0
    return u^


def _x() -> List[Float32]:
    var u = _uniforms(NX, 11)
    var x = List[Float32](length=NX, fill=0)
    for i in range(NX):  # small-loop: the fixture
        x[i] = Float32(3.0 * u[i] * u[i])
    return x^


def _y() -> List[Float32]:
    var u = _uniforms(4 * NY, 12)
    var y = List[Float32](length=NY, fill=0)
    for i in range(NY):  # small-loop: the fixture
        y[i] = Float32(1.0 + 2.0 * (u[4 * i] + u[4 * i + 1] + u[4 * i + 2] + u[4 * i + 3] - 2.0))
    return y^


def _mean(v: List[Float32]) -> Float64:
    var s = 0.0
    for i in range(len(v)):  # small-loop: the sample
        s += Float64(v[i])
    return s / Float64(len(v))


def _var(v: List[Float32]) -> Float64:
    var m = _mean(v)
    var s = 0.0
    for i in range(len(v)):  # small-loop: the sample
        var d = Float64(v[i]) - m
        s += d * d
    return s / Float64(len(v) - 1)


def ndtr(x: Float64) -> Float64:
    return 0.5 * erfc(-x / sqrt(2.0))


def ndtri(p: Float64) -> Float64:
    var a: List[Float64] = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
                            1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    var b: List[Float64] = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
                            6.680131188771972e01, -1.328068155288572e01]
    var c: List[Float64] = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
                            -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    var d: List[Float64] = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
                            3.754408661907416e00]
    var x: Float64
    if p < 0.02425:
        var q = sqrt(-2.0 * log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    elif p > 1.0 - 0.02425:
        var q = sqrt(-2.0 * log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    else:
        var q = p - 0.5
        var r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    for _ in range(3):  # small-loop: Newton refinement
        var pdf = exp(-0.5 * x * x) / sqrt(2.0 * 3.141592653589793)
        x -= (ndtr(x) - p) / pdf
    return x


def _percentile(sorted: List[Float64], q: Float64) -> Float64:
    var h = Float64(len(sorted) - 1) * q
    var lo = Int(h)
    if lo >= len(sorted) - 1:
        return sorted[len(sorted) - 1]
    return sorted[lo] + (h - Float64(lo)) * (sorted[lo + 1] - sorted[lo])


def _accel_terms(jack: List[Float64], mut num: Float64, mut den: Float64):
    var n = len(jack)
    var m = 0.0
    for i in range(n):  # small-loop: the jackknife values
        m += jack[i]
    m /= Float64(n)
    var s3 = 0.0
    var s2 = 0.0
    for i in range(n):  # small-loop: the jackknife values
        var u = Float64(n - 1) * (m - jack[i])
        s3 += u * u * u
        s2 += u * u
    var nf = Float64(n)
    num += s3 / (nf * nf * nf)
    den += s2 / (nf * nf)


def unpaired_unit(unit: Int) raises:
    var x = _x()
    var y = _y()
    var mx = _mean(x)
    var my = _mean(y)
    if unit == 0:
        var b = host_bootstrap_unpaired(x, NX, y, NY, 3000, 4, METHOD_PERCENTILE, Float32(0.95), ALT_TWO_SIDED, 0)
        var one = host_bootstrap(x, NX, 1, STAT_MEAN, 3000, 4, METHOD_PERCENTILE, Float32(0.95), ALT_TWO_SIDED,
                                 Float32(0.5), 0)
        var s = 0.0
        for r in range(3000):  # small-loop: the replicates
            var d = Float64(b.distribution[r])
            require(d == d and abs(d) < 1e30, "a non-finite unpaired replicate at " + String(r))
            s += Float64(one.distribution[r]) - d
        var implied = s / 3000.0
        require(abs(implied - my) < 0.05, "sample 0 is not resampled by the one-sample map: the implied y means "
                + "average " + String(implied) + ", y's mean " + String(my))
    elif unit == 1:
        var b = host_bootstrap_unpaired(x, NX, y, NY, 3000, 4, METHOD_PERCENTILE, Float32(0.95), ALT_TWO_SIDED, 0)
        var m = 0.0
        for r in range(3000):  # small-loop: the replicates
            m += Float64(b.distribution[r])
        m /= 3000.0
        var ss = 0.0
        for r in range(3000):  # small-loop: the replicates
            var d = Float64(b.distribution[r]) - m
            ss += d * d
        var spread = sqrt(ss / 2999.0)
        var se = sqrt(_var(x) / Float64(NX) + _var(y) / Float64(NY))
        require(abs(spread - se) < 0.1 * se, "unpaired spread " + String(spread) + " vs the independent-samples SE "
                + String(se))
        require(abs(Float64(b.point_estimate) - (mx - my)) < 1e-5, "unpaired point estimate "
                + String(b.point_estimate) + " vs " + String(mx - my))
    else:
        var bb = 4000
        var b = host_bootstrap_unpaired(x, NX, y, NY, bb, 2, METHOD_BCA, Float32(0.95), ALT_TWO_SIDED, 0)
        var theta = Float64(b.point_estimate)
        var below = 0
        var at_or_below = 0
        var sorted = List[Float64](length=bb, fill=0.0)
        for r in range(bb):  # small-loop: the oracle over one distribution
            var v = Float64(b.distribution[r])
            below += 1 if v < theta else 0
            at_or_below += 1 if v <= theta else 0
            sorted[r] = Float64(b.sorted_distribution[r])
        var pct = Float64(below + at_or_below) / Float64(2 * bb)
        var sx = mx * Float64(NX)
        var sy = my * Float64(NY)
        var jx = List[Float64](length=NX, fill=0.0)
        var jy = List[Float64](length=NY, fill=0.0)
        for i in range(NX):  # small-loop: leave-one-out of x
            jx[i] = (sx - Float64(x[i])) / Float64(NX - 1) - my
        for j in range(NY):  # small-loop: leave-one-out of y
            jy[j] = mx - (sy - Float64(y[j])) / Float64(NY - 1)
        var num = 0.0
        var den = 0.0
        _accel_terms(jx, num, den)
        _accel_terms(jy, num, den)
        var a = num / 6.0 / (den * sqrt(den))
        var z0 = ndtri(pct)
        var za = ndtri(0.025)
        var n1 = z0 + za
        var n2 = z0 - za
        var lo = _percentile(sorted, ndtr(z0 + n1 / (1.0 - a * n1)))
        var hi = _percentile(sorted, ndtr(z0 + n2 / (1.0 - a * n2)))
        var span = hi - lo
        var got_lo = Float64(b.interval.low)
        var got_hi = Float64(b.interval.high)
        require(abs(got_lo - lo) <= 1e-3 * span and abs(got_hi - hi) <= 1e-3 * span,
                "unpaired BCa: ours [" + String(got_lo) + ", " + String(got_hi) + "], SciPy's construction ["
                + String(lo) + ", " + String(hi) + "]")


def test_unpaired_bootstrap() raises:
    check_cases("parity_resample_unpaired", PARITY_UNPAIRED_UNITS, unpaired_unit)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
