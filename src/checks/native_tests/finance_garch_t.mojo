# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GARCH with Student-t innovations (lane new-finance, 2026-12-06; sequence/garch.mojo `GarchDist`, `garch_term`,
`garch_nu_start`; arch's `arch_model(..., dist='t')`).

  * `test_term`: the per-observation term against arch's `StudentsT.loglikelihood` and `Normal.loglikelihood`
    written out here in float64 (-2 loglik_t = 2 (lgamma(nu/2) - lgamma((nu+1)/2)) + log(pi (nu - 2)) + log s2 +
    (nu + 1) log(1 + r^2 / (s2 (nu - 2))); -2 loglik_n = log 2 pi + log s2 + r^2 / s2), at several (nu, r, s2).
  * `test_nu_start`: arch's `StudentsT.starting_values` on residuals of known kurtosis: r = (2, -2, 0 x 6) with unit
    variances has mean 0, m2 = 1, m4 = 4, k = 4 > 3.75, so nu0 = (16 - 6) / (4 - 3) = 10; r = (1, -1) x 4 has
    k = 1 <= 3.75, so nu0 = 12.
  * `test_asymmetric_recursion`: the variance recursion with an asymmetric term, four steps worked by hand, and the
    chunked likelihood at the same point.
  * `test_*_t_fit`: the stored simulated GARCH(1, 1) with NORMAL innovations (checks/fixtures/sequence/
    garch_sim_n1500_seed0.f32: omega 0.05, alpha 0.1, beta 0.85; checks/native_tests/sequence_garch.mojo) fitted
    with dist='t': alpha and beta recovered within the normal fit's tolerances (0.05, 0.08), nu in arch's bounds
    and large (the data have normal tails: at least 8), and the t log-likelihood not below the normal fit's by more
    than 0.5 (the t family contains the normal one in the limit; the bound 500 and the optimiser's tolerance leave
    a little slack). The words of the fit: [B, n, h, p, o, q, mean, -1, -1, dist] (sequence/ops_impl.mojo
    `garch_impl`'s ten-word form).
Agreement with arch itself (params, log-likelihood, conditional volatility on random t data): the oracle fixture
checks/oracle_fixtures/finance/garch_t.oracle (tools/oracle/gen_finance.py; RUN OWED), checked by
checks/native_tests/oracle_finance.mojo.

    pixi run mojo run -I . checks/native_tests/finance_garch_t.mojo
"""
from std.math import lgamma, log, pi
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, read_f32_file
from sequence.exec import Exec, HostExec
from sequence.exec_device import DeviceExec
from sequence.ops_impl import garch_impl
from sequence.garch import (
    GarchDist, GarchGen, garch_nll_chunks, garch_nu_start, garch_recursion, garch_skewt_lower, garch_term, GARCH_NU_HI,
    GARCH_NU_LO,
)
from sequence.garch_words import GARCH_DIST_GED, GARCH_DIST_NORMAL, GARCH_DIST_SKEWT, GARCH_DIST_T
from sequence.ops import FP

comptime GARCH_N = 1500
comptime GARCH_H = 3
comptime GARCH_FIXTURE_PATH = "src/checks/fixtures/sequence/garch_sim_n1500_seed0.f32"


def _t_term64(nu: Float64, r: Float64, s2: Float64) -> Float64:
    return (2.0 * (lgamma(nu / 2.0) - lgamma((nu + 1.0) / 2.0)) + log(pi * (nu - 2.0)) + log(s2)
            + (nu + 1.0) * log(1.0 + r * r / (s2 * (nu - 2.0))))


def _n_term64(r: Float64, s2: Float64) -> Float64:
    return log(2.0 * pi) + log(s2) + r * r / s2


def test_term() raises:
    var nus: List[Float64] = [2.5, 4.0, 8.0, 30.0, 500.0]
    var rs: List[Float64] = [0.0, 0.5, -1.5, 3.0]
    var vs: List[Float64] = [0.25, 1.0, 4.0]
    for i in range(len(nus)):  # small-loop(the case grid)
        for j in range(len(rs)):  # small-loop(the case grid)
            for k in range(len(vs)):  # small-loop(the case grid)
                var nu = nus[i]
                var r = rs[j]
                var v = vs[k]
                var got = Float64(garch_term[GARCH_DIST_T](Float32(r), Float32(v), GarchDist(Float32(nu))))
                var want = _t_term64(nu, r, v)
                require(abs(got - want) <= 2e-5 * (1.0 + abs(want)), "t term nu=" + String(nu) + " r=" + String(r)
                        + " s2=" + String(v) + ": " + String(got) + ", want " + String(want))
                var gn = Float64(garch_term[GARCH_DIST_NORMAL](Float32(r), Float32(v), GarchDist()))
                var wn = _n_term64(r, v)
                require(abs(gn - wn) <= 2e-6 * (1.0 + abs(wn)), "normal term r=" + String(r) + " s2=" + String(v)
                        + ": " + String(gn) + ", want " + String(wn))


def test_ged_term() raises:
    """The generalized error density where it is another one: at shape 1 Laplace's of variance s2, -2 log f =
    log 2 + log s2 + 2 sqrt(2) |r| / s; at shape 2 the normal. Then three residuals 1.5, -0.5, 0 with variances 4, 1,
    0.25 at shape 1, by hand: 3 log 2 + log(4 * 1 * 0.25) + 2 sqrt(2) (0.75 + 0.5 + 0) = 2.0794415 + 0 + 3.5355339 =
    5.6149754, so their log-likelihood is -2.8074877."""
    var rs: List[Float64] = [0.0, 0.5, -1.5, 3.0]
    var vs: List[Float64] = [0.25, 1.0, 4.0]
    var root8 = 2.8284271247461903
    for j in range(len(rs)):  # small-loop(the case grid)
        for k in range(len(vs)):  # small-loop(the case grid)
            var r = rs[j]
            var v = vs[k]
            var one = Float64(garch_term[GARCH_DIST_GED](Float32(r), Float32(v), GarchDist.ged(Float32(1.0))))
            var want = log(2.0) + log(v) + root8 * abs(r) / (v ** 0.5)
            require(abs(one - want) <= 1e-5 * (1.0 + abs(want)), "Laplace term r=" + String(r) + " s2=" + String(v)
                    + ": " + String(one) + ", want " + String(want))
            var two = Float64(garch_term[GARCH_DIST_GED](Float32(r), Float32(v), GarchDist.ged(Float32(2.0))))
            var wn = _n_term64(r, v)
            require(abs(two - wn) <= 1e-5 * (1.0 + abs(wn)), "shape 2 term r=" + String(r) + " s2=" + String(v) + ": "
                    + String(two) + ", want " + String(wn))
    var r3: List[Float32] = [1.5, -0.5, 0.0]
    var v3: List[Float32] = [4.0, 1.0, 0.25]
    var total = 0.0
    for i in range(3):  # small-loop(three residuals)
        total += Float64(garch_term[GARCH_DIST_GED](r3[i], v3[i], GarchDist.ged(Float32(1.0))))
    require(abs(-0.5 * total + 2.8074877) <= 2e-5, "Laplace log-likelihood " + String(-0.5 * total)
            + ", want -2.8074877")


def test_skewt_term() raises:
    """Hansen's skewed t at eta 3, lambda 1/2, where its constants are elementary: c = Gamma(2) / (sqrt(pi)
    Gamma(3/2)) = 2 / pi, a = 4 (1/2) c (1/2) = 2 / pi, b^2 = 1 + 3/4 - a^2, so -2 log f = -2 log(b c) + log s2 +
    4 log(1 + u^2), u = (b z + a) / 1.5 where b z + a >= 0 and / 0.5 where it is not. At lambda 0 the Student-t."""
    var a = 2.0 / pi
    var b = (1.75 - a * a) ** 0.5
    var rs: List[Float64] = [0.0, 0.5, -0.25, -1.5, 3.0]
    var vs: List[Float64] = [0.25, 1.0, 4.0]
    for j in range(len(rs)):  # small-loop(the case grid)
        for k in range(len(vs)):  # small-loop(the case grid)
            var r = rs[j]
            var v = vs[k]
            var s = b * r / (v ** 0.5) + a
            var u = s / 1.5 if s >= 0.0 else s / 0.5
            var want = -2.0 * log(b * a) + log(v) + 4.0 * log(1.0 + u * u)
            var got = Float64(garch_term[GARCH_DIST_SKEWT](Float32(r), Float32(v),
                                                          GarchDist(Float32(3.0), Float32(0.5))))
            require(abs(got - want) <= 1e-5 * (1.0 + abs(want)), "skewed t term r=" + String(r) + " s2=" + String(v)
                    + ": " + String(got) + ", want " + String(want))
            var even = Float64(garch_term[GARCH_DIST_SKEWT](Float32(r), Float32(v),
                                                           GarchDist(Float32(8.0), Float32(0.0))))
            var wt = _t_term64(8.0, r, v)
            require(abs(even - wt) <= 2e-5 * (1.0 + abs(wt)), "skewed t at lambda 0 r=" + String(r) + " s2="
                    + String(v) + ": " + String(even) + ", want " + String(wt))


def test_skewt_lower() raises:
    """E[z^2 1(z < 0)] of the skewed t at eta 3, lambda 1/2, by hand: c = a = 2 / pi, m = 1 / pi, b^2 = 1.3447153. Left
    of the join: (1/2) ((1/2) (1/4 + a^2) + a m) / b^2 = 0.1971736. Between the join and 0, with w = a / 1.5 = 0.4244132
    and g(u) = c / (1 + u^2)^2: 1.5 c (2.25 I2 - 3 a I1 + a^2 I0) / b^2, I0 = w / (2 (1 + w^2)) + atan(w) / 2 =
    0.3805031, I1 = w^2 / (2 (1 + w^2)) = 0.0763166, I2 = atan(w) / 2 - w / (2 (1 + w^2)) = 0.0208695: 0.0393524. The
    sum is 0.236526; at lambda -1/2 the mirror image's, 1 - 0.236526; at lambda 0 one half."""
    var right = Float64(garch_skewt_lower(Float32(3.0), Float32(0.5)))
    require(abs(right - 0.236526) <= 1e-5, "skewed t's lower share at 1/2: " + String(right) + ", want 0.236526")
    var left = Float64(garch_skewt_lower(Float32(3.0), Float32(-0.5)))
    require(abs(left - 0.763474) <= 1e-5, "skewed t's lower share at -1/2: " + String(left) + ", want 0.763474")
    var even = Float64(garch_skewt_lower(Float32(8.0), Float32(0.0)))
    require(abs(even - 0.5) <= 1e-6, "skewed t's lower share at 0: " + String(even) + ", want 0.5")


def test_nu_start() raises:
    var r: List[Float32] = [2.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var s2 = List[Float32](length=8, fill=1.0)
    var nu = garch_nu_start(FP(unsafe_from_address=Int(r.unsafe_ptr())), FP(unsafe_from_address=Int(s2.unsafe_ptr())), 8)
    require(abs(Float64(nu) - 10.0) <= 1e-5, "nu start (k = 4): " + String(nu) + ", want 10")
    var flat: List[Float32] = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    var nu2 = garch_nu_start(FP(unsafe_from_address=Int(flat.unsafe_ptr())),
                             FP(unsafe_from_address=Int(s2.unsafe_ptr())), 8)
    require(Float64(nu2) == 12.0, "nu start (k = 1): " + String(nu2) + ", want 12")
    _ = len(r)
    _ = len(s2)
    _ = len(flat)


def test_asymmetric_recursion() raises:
    """GJR's recursion, omega 1, alpha 0.1, gamma 0.3, beta 0.5 and a backcast of 2, over residuals 1, -2, 3, -1, by
    hand. Before the sample the asymmetric term reads half the backcast; after it, the squares of the negatives alone:
      s2_0 = 1 + 0.1 * 2 + 0.3 * 1 + 0.5 * 2     = 2.5
      s2_1 = 1 + 0.1 * 1 + 0       + 0.5 * 2.5   = 2.35     (1 came before)
      s2_2 = 1 + 0.1 * 4 + 0.3 * 4 + 0.5 * 2.35  = 3.775    (-2 came before)
      s2_3 = 1 + 0.1 * 9 + 0       + 0.5 * 3.775 = 3.7875   (3 came before)
    The search's chunked likelihood is read at the same point: half the sum of log(2 pi) + log s2 + r^2 / s2."""
    var par: List[Float32] = [1.0, 0.1, 0.3, 0.5]
    var r: List[Float32] = [1.0, -2.0, 3.0, -1.0]
    var vb: List[Float32] = [1.0e-6, 1.0e6, 1.0e-6, 1.0e6, 1.0e-6, 1.0e6, 1.0e-6, 1.0e6]
    var s2 = List[Float32](length=4, fill=0.0)
    var rp = FP(unsafe_from_address=Int(r.unsafe_ptr()))
    var vp = FP(unsafe_from_address=Int(vb.unsafe_ptr()))
    garch_recursion[False](FP(unsafe_from_address=Int(par.unsafe_ptr())), rp, 4, 1, 1, 1, Float32(2.0), vp,
                           FP(unsafe_from_address=Int(s2.unsafe_ptr())), GarchGen())
    var want: List[Float64] = [2.5, 2.35, 3.775, 3.7875]
    var total = 0.0
    for t in range(4):  # small-loop(four steps)
        require(abs(Float64(s2[t]) - want[t]) <= 1e-6 * want[t], "asymmetric recursion step " + String(t) + ": "
                + String(s2[t]) + ", want " + String(want[t]))
        total += _n_term64(Float64(r[t]), want[t])
    var res = garch_nll_chunks[GARCH_DIST_NORMAL, False](par[0], par[1], par[2], par[3], rp, Float32(0.0), rp, 4, 1, 1, 1,
                                                         Float32(2.0), vp, GarchDist(), GarchGen())
    require(res[1], "the chunked likelihood met a bound")
    require(abs(Float64(res[0]) - 0.5 * total) <= 1e-5, "asymmetric chunked likelihood " + String(res[0]) + ", want "
            + String(0.5 * total))
    _ = len(par)
    _ = len(r)
    _ = len(vb)
    _ = len(s2)


def _fit[E: Exec](mut ex: E, y: List[Float32], dist: Int, mut params: List[Float32], mut info: List[Float32]) raises:
    var sigma = List[Float32](length=GARCH_N, fill=0.0)
    var forecast = List[Float32](length=GARCH_H, fill=0.0)
    var addresses: List[Int] = [Int(y.unsafe_ptr()), Int(params.unsafe_ptr()), Int(info.unsafe_ptr()),
                                Int(sigma.unsafe_ptr()), Int(forecast.unsafe_ptr())]
    var words: List[Int] = [1, GARCH_N, GARCH_H, 1, 0, 1, 0, -1, -1, dist]
    require(garch_impl(ex, addresses, words) == 1, "GARCH result count")
    for i in range(GARCH_N):  # small-loop(the conditional volatility is finite and positive)
        require(sigma[i] > 0.0 and sigma[i] < 1.0e30, "conditional volatility " + String(i) + " " + String(sigma[i]))
    for h in range(GARCH_H):  # small-loop(the forecast horizon)
        require(forecast[h] > 0.0, "variance forecast " + String(h) + " " + String(forecast[h]))
    _ = len(y)
    _ = len(sigma)
    _ = len(forecast)


def run_t_fit[E: Exec](mut ex: E) raises:
    var y = read_f32_file(GARCH_FIXTURE_PATH)
    require(len(y) == GARCH_N, "GARCH fixture holds " + String(len(y)) + " values, not 1500")
    var pn = List[Float32](length=4, fill=0.0)
    var infon = List[Float32](length=4, fill=0.0)
    _fit(ex, y, GARCH_DIST_NORMAL, pn, infon)
    var pt = List[Float32](length=5, fill=0.0)
    var infot = List[Float32](length=4, fill=0.0)
    _fit(ex, y, GARCH_DIST_T, pt, infot)
    require(abs(Float64(pt[2]) - 0.1) < 0.05, "t fit alpha " + String(pt[2]))
    require(abs(Float64(pt[3]) - 0.85) < 0.08, "t fit beta " + String(pt[3]))
    var nu = pt[4]
    require(nu >= GARCH_NU_LO and nu <= GARCH_NU_HI, "nu " + String(nu) + " outside arch's bounds")
    require(nu >= 8.0, "nu " + String(nu) + ": normal tails should give a large nu")
    require(Float64(infot[0]) >= Float64(infon[0]) - 0.5,
            "t log-likelihood " + String(infot[0]) + " below the normal fit's " + String(infon[0]))
    _ = y^


def test_host_t_fit() raises:
    comptime if CPU_COLUMN_BUILD:
        var ex = HostExec()
        run_t_fit(ex)


def test_device_t_fit() raises:
    comptime if not CPU_COLUMN_BUILD:
        var ex = DeviceExec()
        run_t_fit(ex)


def main() raises:
    # the column's own tests by hand (checks/native_tests/sequence_garch.mojo: discovery would elaborate the device
    # helpers in the host build)
    var suite = TestSuite()
    suite.test[test_term]()
    suite.test[test_ged_term]()
    suite.test[test_skewt_term]()
    suite.test[test_skewt_lower]()
    suite.test[test_nu_start]()
    suite.test[test_asymmetric_recursion]()
    comptime if CPU_COLUMN_BUILD:
        suite.test[test_host_t_fit]()
    else:
        suite.test[test_device_t_fit]()
    suite^.run()
