# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The pharmacometric simulation diagnostics' bodies (pmx/words.mojo) and host column (pmx/host.mojo) against
values worked by hand or taken from the references (lane nlme-sim-1, 2026-11-29). Every unit is independent and the
table runs across the host cores.

    unit 0  Cholesky of [[4, 2], [2, 3]] is [[2, 0], [1, sqrt 2]]; a matrix with a non-positive pivot is refused;
            the inverse square root of diag(4, 9) is diag(1/2, 1/3)
    unit 1  type 7 quantiles of 1, 2, 3, 4 (R's `quantile(1:4, c(0, .25, .5, 1))` = 1, 1.75, 2.5, 4) through the
            host segmented quantile, two segments and an excluded value; a censored (-inf) neighbour gives NaN
    unit 2  the pd boundary rule (0 -> 1/K, K -> 1 - 1/K) and one subject's pde by hand: one observation y = 2.5,
            replicates 1, 2, 3, 4 (mean 2.5, two decorrelated replicates below) -> 0.5, for both decorrelations
    unit 3  the test functions: lgamma(5) = log 24; P(chi2_2 <= 2) = 1 - e^-1 = 0.6321206;
            P(|T_10| >= 2) = 0.0733880 (R `2 * pt(-2, 10)`); Shapiro-Wilk of 1, 2, 4: W = 27 / 28 = 0.9642857 and
            p = 1 - 6/pi acos(sqrt W) = 0.6368 (R `shapiro.test(c(1, 2, 4))`, SciPy `shapiro`)
    unit 4  the draws: a stream is a pure function of (seed, replicate, unit, kind), the identity factor returns
            the normals themselves, and 4000 standard normals have mean within 0.05 of 0 and variance within 0.1
            of 1; pmx_draws_host's ETA with OMEGA = [[1, .5], [.5, 1]] has sample correlation within 0.05 of 0.5
    unit 5  bin assignment: edges 0, 1, 2 put 0 and 0.5 in bin 0, 1 and 2 in bin 1 (the last bin is closed) and
            -0.1, 2.1 and NaN outside
"""
from std.math import exp, log, sqrt, acos
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.numerics import _nd_nan, _nd_inf
from pmx.words import (
    PF, PI, PU, PMX_KIND_ETA, PMX_DECORR_CHOLESKY, PMX_DECORR_INVERSE,
    pmx_cholesky, pmx_inverse_sqrt, pmx_pd_value, pmx_npde_subject, pmx_subject_scratch, pmx_lgamma,
    pmx_chi2_cdf, pmx_t_two_sided, pmx_normal, pmx_correlated_draw, pmx_bin_of, pmx_tests_finish,
    PMX_SUM_X, PMX_SUM_D2, PMX_SUM_MTM, PMX_SUM_AY, PMX_SUM_SLOTS, PMX_TEST_SLOTS, PMX_TEST_W, PMX_TEST_P_NORMALITY,
    pmx_sw_term, pmx_moment_terms,
)
from pmx.host import pmx_segq_host, pmx_draws_host

comptime PMX_UNITS = 6


def _p(mut v: List[Float32]) -> PF:
    return PF(unsafe_from_address=Int(v.unsafe_ptr()))


def _near(got: Float64, want: Float64, tol: Float64, what: String) raises:
    require(abs(got - want) <= tol, what + ": got " + String(got) + ", want " + String(want) + " (tolerance " + String(tol) + ")")


def _unit_linalg() raises:
    var a: List[Float32] = [4.0, 2.0, 2.0, 3.0]
    require(pmx_cholesky(_p(a), 2, 2), "cholesky: refused an SPD matrix")
    _near(Float64(a[0]), 2.0, 1e-6, "L00")
    _near(Float64(a[2]), 1.0, 1e-6, "L10")
    _near(Float64(a[3]), sqrt(2.0), 1e-6, "L11")
    var bad: List[Float32] = [1.0, 2.0, 2.0, 1.0]
    require(not pmx_cholesky(_p(bad), 2, 2), "cholesky: accepted an indefinite matrix")
    var d: List[Float32] = [4.0, 0.0, 0.0, 9.0]
    var p = List[Float32](length=4, fill=Float32(0))
    var lam = List[Float32](length=2, fill=Float32(0))
    require(pmx_inverse_sqrt(_p(d), _p(p), _p(lam), 2, 2), "inverse sqrt: refused an SPD matrix")
    _near(Float64(d[0]), 0.5, 1e-6, "W00")
    _near(Float64(d[3]), 1.0 / 3.0, 1e-6, "W11")
    _near(Float64(d[1]), 0.0, 1e-6, "W01")


def _unit_quantiles() raises:
    # segment 0: 4, 1, 3, 2 (out of order); segment 1: 7 alone; one value excluded (segment id 2 = n_seg)
    var v: List[Float32] = [4.0, 7.0, 1.0, 99.0, 3.0, 2.0]
    var s: List[UInt32] = [0, 1, 0, 2, 0, 0]
    var probs: List[Float32] = [0.0, 0.25, 0.5, 1.0]
    var q = List[Float32](length=8, fill=Float32(0))
    var sq = pmx_segq_host(_p(v), PU(unsafe_from_address=Int(s.unsafe_ptr())), 6, 2, _p(probs), 4, _p(q))
    _near(Float64(q[0]), 1.0, 0.0, "q0")
    _near(Float64(q[1]), 1.75, 1e-6, "q.25")
    _near(Float64(q[2]), 2.5, 1e-6, "q.5")
    _near(Float64(q[3]), 4.0, 0.0, "q1")
    for i in range(4, 8):  # small-loop(over one segment's levels)
        _near(Float64(q[i]), 7.0, 0.0, "single value segment")
    require(Int(sq.cnt[0]) == 4 and Int(sq.cnt[1]) == 1, "segment counts")
    # censoring: -inf, 2, 3 -> the median 2 is finite, the first quartile (between -inf and 2) is NaN
    var c: List[Float32] = [-_nd_inf(), 2.0, 3.0]
    var cs: List[UInt32] = [0, 0, 0]
    var cp: List[Float32] = [0.25, 0.5]
    var cq = List[Float32](length=2, fill=Float32(0))
    var cc = pmx_segq_host(_p(c), PU(unsafe_from_address=Int(cs.unsafe_ptr())), 3, 1, _p(cp), 2, _p(cq))
    require(cq[0] != cq[0], "a quantile touching a censored value must be NaN")
    _near(Float64(cq[1]), 2.0, 0.0, "censored median")
    require(Int(cc.cens[0]) == 1, "censored count")


def _unit_npde() raises:
    _near(Float64(pmx_pd_value(0, 10)), 0.1, 1e-7, "pd 0")
    _near(Float64(pmx_pd_value(10, 10)), 0.9, 1e-7, "pd K")
    _near(Float64(pmx_pd_value(3, 10)), 0.3, 1e-7, "pd 3")
    for method in range(2):  # small-loop(over the two decorrelations)
        var y: List[Float32] = [2.5]
        var ysim: List[Float32] = [1.0, 2.0, 3.0, 4.0]
        var keep: List[Int32] = [1]
        var scratch = List[Float32](length=pmx_subject_scratch(1), fill=Float32(0))
        var idx = List[Int32](length=1, fill=Int32(0))
        var pde: List[Float32] = [Float32(-1)]
        var status = pmx_npde_subject(_p(y), _p(ysim), 1, 4, 0, 1, PI(unsafe_from_address=Int(keep.unsafe_ptr())),
                                      PMX_DECORR_CHOLESKY if method == 0 else PMX_DECORR_INVERSE, _p(scratch),
                                      PI(unsafe_from_address=Int(idx.unsafe_ptr())), _p(pde))
        require(status == 0, "npde subject status " + String(status))
        _near(Float64(pde[0]), 0.5, 1e-7, "one-observation pde, method " + String(method))


def _unit_tests() raises:
    _near(Float64(pmx_lgamma(Float32(5))), log(24.0), 2e-5, "lgamma(5)")
    _near(Float64(pmx_chi2_cdf(Float32(2), 2)), 1.0 - exp(-1.0), 2e-5, "chi2 cdf")
    _near(Float64(pmx_t_two_sided(Float32(2), 10)), 0.0733880, 2e-5, "t two-sided")
    # Shapiro-Wilk of 1, 2, 4 from the fold sums the columns compute
    var xs: List[Float32] = [1.0, 2.0, 4.0]
    var sums = List[Float32](length=PMX_SUM_SLOTS, fill=Float32(0))
    for i in range(3):  # small-loop(over the sample)
        sums[PMX_SUM_X] += xs[i]
    var d = List[Float32](length=3, fill=Float32(0))
    for i in range(3):  # small-loop(over the sample)
        var t = pmx_moment_terms(xs[i], sums[PMX_SUM_X], 3)
        d[i] = t[0]
        sums[PMX_SUM_D2] += t[1]
    for i in range(3):  # small-loop(over the sample)
        sums[PMX_SUM_MTM] += pmx_sw_term(i, 3, 0, Float32(0), d[i])
    for i in range(3):  # small-loop(over the sample)
        sums[PMX_SUM_AY] += pmx_sw_term(i, 3, 1, sums[PMX_SUM_MTM], d[i])
    var block = List[Float32](length=PMX_TEST_SLOTS, fill=Float32(0))
    pmx_tests_finish(3, _p(sums), _p(block))
    _near(Float64(block[PMX_TEST_W]), 27.0 / 28.0, 2e-5, "Shapiro-Wilk W")
    var want = 1.0 - 6.0 / 3.141592653589793 * acos(sqrt(27.0 / 28.0))
    _near(Float64(block[PMX_TEST_P_NORMALITY]), want, 1e-4, "Shapiro-Wilk p")


def _unit_draws() raises:
    var seed = UInt64(0x1234_5678_9ABC)
    require(bitcast[DType.uint32](pmx_normal(seed, 3, 5, PMX_KIND_ETA, 7)) == bitcast[DType.uint32](pmx_normal(seed, 3, 5, PMX_KIND_ETA, 7)),
            "a stream is a pure function of its counter")
    require(pmx_normal(seed, 3, 5, PMX_KIND_ETA, 7) != pmx_normal(seed, 3, 6, PMX_KIND_ETA, 7), "two units share a word")
    var eye: List[Float32] = [1.0, 0.0, 0.0, 1.0]
    var out = List[Float32](length=2, fill=Float32(0))
    pmx_correlated_draw(seed, 0, 0, PMX_KIND_ETA, _p(eye), 2, _p(out))
    require(out[0] == pmx_normal(seed, 0, 0, PMX_KIND_ETA, 0) and out[1] == pmx_normal(seed, 0, 0, PMX_KIND_ETA, 1),
            "the identity factor returns the normals")
    var s1 = 0.0
    var s2 = 0.0
    for j in range(4000):  # small-loop(over one stream's words)
        var z = Float64(pmx_normal(seed, 0, 0, PMX_KIND_ETA, j))
        s1 += z
        s2 += z * z
    _near(s1 / 4000.0, 0.0, 0.05, "normal mean")
    _near(s2 / 4000.0 - (s1 / 4000.0) ** 2, 1.0, 0.1, "normal variance")
    var omega: List[Float32] = [1.0, 0.5, 0.5, 1.0]
    var eta = List[Float32](length=2 * 4000, fill=Float32(0))
    var none = List[Float32](length=1, fill=Float32(0))
    var code = pmx_draws_host(Int(omega.unsafe_ptr()), 2, Int(none.unsafe_ptr()), 0, 4000, 0, 1, UInt64(11),
                              Int(eta.unsafe_ptr()), Int(none.unsafe_ptr()))
    require(code == 0, "draws status " + String(code))
    var sa = 0.0
    var sb = 0.0
    var saa = 0.0
    var sbb = 0.0
    var sab = 0.0
    for i in range(4000):  # small-loop(over the subjects)
        var a = Float64(eta[2 * i])
        var b = Float64(eta[2 * i + 1])
        sa += a
        sb += b
        saa += a * a
        sbb += b * b
        sab += a * b
    var n = 4000.0
    var cov = sab / n - (sa / n) * (sb / n)
    var r = cov / sqrt((saa / n - (sa / n) ** 2) * (sbb / n - (sb / n) ** 2))
    _near(r, 0.5, 0.05, "ETA correlation")


def _unit_bins() raises:
    var e: List[Float32] = [0.0, 1.0, 2.0]
    var ep = _p(e)
    require(pmx_bin_of(Float32(0), ep, 2) == 0 and pmx_bin_of(Float32(0.5), ep, 2) == 0, "bin 0")
    require(pmx_bin_of(Float32(1), ep, 2) == 1 and pmx_bin_of(Float32(2), ep, 2) == 1, "bin 1, closed last bin")
    require(pmx_bin_of(Float32(-0.1), ep, 2) == -1 and pmx_bin_of(Float32(2.1), ep, 2) == -1, "outside")
    require(pmx_bin_of(_nd_nan(), ep, 2) == -1, "NaN outside")


def pmx_unit(unit: Int) raises:
    if unit == 0:
        _unit_linalg()
    elif unit == 1:
        _unit_quantiles()
    elif unit == 2:
        _unit_npde()
    elif unit == 3:
        _unit_tests()
    elif unit == 4:
        _unit_draws()
    else:
        _unit_bins()


def test_pmx() raises:
    check_cases("pmx", PMX_UNITS, pmx_unit)


def main() raises:
    var suite = TestSuite()
    suite.test[test_pmx]()
    suite^.run()
