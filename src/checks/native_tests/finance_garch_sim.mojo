# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GARCH simulation, normal and standardized Student-t innovations (audit-new-finance, 2026-12-06;
sequence/garch_sim.mojo through sequence/garch_sim_impl.mojo on the host executor). The draws are the product's
streams, not numpy's, so nothing here compares a path with arch: every expectation is a MOMENT OF THE MODEL, derived
below, checked to a Monte Carlo tolerance, plus exact identities (the first forecast step, determinism).

  * GARCH(1,1) omega 0.05, alpha 0.1, beta 0.85: the unconditional variance omega / (1 - alpha - beta) = 1; the
    fourth moment exists (3 alpha^2 + 2 alpha beta + beta^2 = 0.9225 < 1), so the mean of e^2 over 2000 paths x 200
    steps (after a burn of 500) is 1 within 5 %.
  * the standardized innovations eps = (value - mu) / volatility: mean 0, variance 1; their kurtosis is 3 for the
    normal (within 0.25 over 4e5 draws) and 3 + 6 / (nu - 4) = 9 for the Student-t with nu = 5 (checked > 4.5: the
    sample kurtosis of a heavy tail converges slowly, and the normal's 3 is far below).
  * the simulation forecast from a fitted end state (r_n = y_n - mu, sigma_n): its first step's variance is the
    deterministic one-step forecast omega + alpha r_n^2 + beta sigma_n^2 on every path (exact up to float32); step h
    of the mean over 20000 paths is the analytic forecast s_h = omega + (alpha + beta) s_{h-1} within 4 %.
  * the same seed gives the same words; a different seed different words.

    pixi run mojo run -I . checks/native_tests/finance_garch_sim.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from sequence.exec import HostExec
from sequence.garch_sim_impl import garch_sim_impl
from sequence.garch_sim import GSIM_MODE_SIMULATE, GSIM_MODE_FORECAST
from sequence.garch_words import GARCH_DIST_NORMAL, GARCH_DIST_T


def _simulate(params: List[Float32], S: Int, L: Int, burn: Int, dist: Int, seed: Int, mut values: List[Float32],
              mut vol: List[Float32]) raises:
    var unused = List[Float32](length=1, fill=0.0)
    var addresses: List[Int] = [Int(params.unsafe_ptr()), 0, 0, Int(values.unsafe_ptr()), Int(vol.unsafe_ptr()), 0]
    var words: List[Int] = [1, S, L, 1, 0, 1, burn, GSIM_MODE_SIMULATE, dist, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF]
    var ex = HostExec()
    require(garch_sim_impl(ex, addresses, words) == S, "path count")
    _ = len(params)
    _ = len(unused)


def _moments(values: List[Float32], vol: List[Float32], mu: Float64) -> List[Float64]:
    """[mean e^2, mean eps, var eps, kurtosis eps] over every word."""
    var n = len(values)
    var e2 = 0.0
    var s1 = 0.0
    for i in range(n):  # small-loop(over the simulated words: a check's fold)
        var e = Float64(values[i]) - mu
        e2 += e * e
        s1 += e / Float64(vol[i])
    var m = s1 / Float64(n)
    var m2 = 0.0
    var m4 = 0.0
    for i in range(n):  # small-loop(over the simulated words)
        var z = (Float64(values[i]) - mu) / Float64(vol[i]) - m
        m2 += z * z
        m4 += z * z * z * z
    m2 /= Float64(n)
    m4 /= Float64(n)
    var out: List[Float64] = [e2 / Float64(n), m, m2, m4 / (m2 * m2)]
    return out^


def test_normal_moments() raises:
    var params: List[Float32] = [0.01, 0.05, 0.1, 0.85]
    var S = 2000
    var L = 200
    var values = List[Float32](length=S * L, fill=0.0)
    var vol = List[Float32](length=S * L, fill=0.0)
    _simulate(params, S, L, 500, GARCH_DIST_NORMAL, 7, values, vol)
    var mo = _moments(values, vol, 0.01)
    require(abs(mo[0] - 1.0) <= 0.05, "unconditional variance: " + String(mo[0]))
    require(abs(mo[1]) <= 0.01, "innovation mean: " + String(mo[1]))
    require(abs(mo[2] - 1.0) <= 0.02, "innovation variance: " + String(mo[2]))
    require(abs(mo[3] - 3.0) <= 0.25, "normal innovation kurtosis: " + String(mo[3]))


def test_student_t_moments() raises:
    var params: List[Float32] = [0.0, 0.05, 0.1, 0.85, 5.0]
    var S = 2000
    var L = 200
    var values = List[Float32](length=S * L, fill=0.0)
    var vol = List[Float32](length=S * L, fill=0.0)
    var ex_values = List[Float32](length=S * L, fill=0.0)
    var addresses: List[Int] = [Int(params.unsafe_ptr()), 0, 0, Int(values.unsafe_ptr()), Int(vol.unsafe_ptr()), 0]
    var words: List[Int] = [1, S, L, 1, 0, 1, 500, GSIM_MODE_SIMULATE, GARCH_DIST_T, 11, 0]
    var ex = HostExec()
    require(garch_sim_impl(ex, addresses, words) == S, "path count")
    var mo = _moments(values, vol, 0.0)
    require(abs(mo[1]) <= 0.01, "t innovation mean: " + String(mo[1]))
    require(abs(mo[2] - 1.0) <= 0.05, "t innovation variance (standardized): " + String(mo[2]))
    require(mo[3] > 4.5, "t(5) innovation kurtosis (9 in theory) not heavy: " + String(mo[3]))
    _ = len(params)
    _ = len(ex_values)


def test_forecast_mode() raises:
    # a fitted end state: n = 3 observations, the last r_n = 0.5 - 0.1 = 0.4, sigma_n = 1.2
    var params: List[Float32] = [0.1, 0.05, 0.1, 0.85]
    var y: List[Float32] = [0.3, -0.2, 0.5]
    var sigma: List[Float32] = [1.0, 1.1, 1.2]
    var S = 20000
    var h = 5
    var values = List[Float32](length=S * h, fill=0.0)
    var variance = List[Float32](length=S * h, fill=0.0)
    var mean = List[Float32](length=h, fill=0.0)
    var addresses: List[Int] = [Int(params.unsafe_ptr()), Int(y.unsafe_ptr()), Int(sigma.unsafe_ptr()),
                                Int(values.unsafe_ptr()), Int(variance.unsafe_ptr()), Int(mean.unsafe_ptr())]
    var words: List[Int] = [1, S, h, 1, 0, 1, 3, GSIM_MODE_FORECAST, GARCH_DIST_NORMAL, 3, 0]
    var ex = HostExec()
    require(garch_sim_impl(ex, addresses, words) == S, "path count")
    _ = values^
    var s1 = 0.05 + 0.1 * 0.4 * 0.4 + 0.85 * 1.2 * 1.2
    for s in range(S):  # small-loop(over the paths: step 1 is deterministic)
        require(abs(Float64(variance[s * h]) - s1) <= 1e-5 * s1, "first forecast step differs on a path")
    var want = s1
    for k in range(h):  # small-loop(over the horizon)
        if k > 0:
            want = 0.05 + 0.95 * want
        require(abs(Float64(mean[k]) - want) <= 0.04 * want, "simulation forecast step " + String(k + 1) + ": "
                + String(mean[k]) + ", analytic " + String(want))
    _ = len(params)
    _ = len(y)
    _ = len(sigma)


def test_seed() raises:
    var params: List[Float32] = [0.0, 0.05, 0.1, 0.85, 6.0]
    var a = List[Float32](length=40, fill=0.0)
    var av = List[Float32](length=40, fill=0.0)
    var b = List[Float32](length=40, fill=0.0)
    var bv = List[Float32](length=40, fill=0.0)
    var c = List[Float32](length=40, fill=0.0)
    var cv = List[Float32](length=40, fill=0.0)
    var words_a: List[Int] = [1, 4, 10, 1, 0, 1, 5, GSIM_MODE_SIMULATE, GARCH_DIST_T, 99, 1]
    var words_c: List[Int] = [1, 4, 10, 1, 0, 1, 5, GSIM_MODE_SIMULATE, GARCH_DIST_T, 100, 1]
    var ex = HostExec()
    var aa: List[Int] = [Int(params.unsafe_ptr()), 0, 0, Int(a.unsafe_ptr()), Int(av.unsafe_ptr()), 0]
    var ab: List[Int] = [Int(params.unsafe_ptr()), 0, 0, Int(b.unsafe_ptr()), Int(bv.unsafe_ptr()), 0]
    var ac: List[Int] = [Int(params.unsafe_ptr()), 0, 0, Int(c.unsafe_ptr()), Int(cv.unsafe_ptr()), 0]
    _ = garch_sim_impl(ex, aa, words_a)
    _ = garch_sim_impl(ex, ab, words_a)
    _ = garch_sim_impl(ex, ac, words_c)
    _ = cv^
    var differ = False
    for i in range(40):  # small-loop(over the words)
        require(a[i] == b[i] and av[i] == bv[i], "the same seed gave different words at " + String(i))
        if a[i] != c[i]:
            differ = True
    require(differ, "a different seed gave the same path")
    require(a[0] != a[10], "two paths of one series are the same")
    _ = len(params)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
