# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane fast-kernels2's host-reachable bodies (2026-12-07): the haversine cell, Minkowski at a
float32-subnormal p in float64, the AMSGrad element update and its scalars, the AFT fit's initial_point and the
bootstrap's NaN arms.

Every expectation is derived by hand from the reference's formula, never from this code's output:
- haversine (scikit-learn / SciPy, radians, unit sphere): (0, 0) to (0, pi/2) and to (pi/2, 0) are both pi/2.
- Minkowski (SciPy `minkowski`: (sum |u - v|^p)^(1/p) in float64): at p = 2^-149 (the smallest float32 subnormal)
  every nonzero |d|^p is exactly 1.0 in float64 (p log|d| is below 1e-36), so the distance is 0 with no differing
  feature, 1 with one, and +inf with two or more (2^(1/p) overflows); at p = 2, (0, 0) to (3, 4) is 5.
- AMSGrad (torch.optim.Adam(amsgrad=True), one step from zero state, p = 1, g = 0.5, lr = 0.1, betas (0.9, 0.999),
  eps 1e-8): m = 0.05, v = 0.00025, step_size = lr / (1 - 0.9) = 1, sqrt(1 - 0.999) = 0.0316228, denom = 0.5 + eps,
  p = 1 - 0.05 / 0.5 = 0.9; a second step with g = 0 shrinks v and keeps v_max at the first step's v.
- Exponential AFT, intercept only, durations 1, 2, 3, 4, all events: the MLE intercept is log(sum t / sum d) =
  log(2.5); started there, Newton's first direction is below the precision and the fit stops after one iteration;
  from the pinned start (the mean log duration, 0.7945) it takes more than one.
- bootstrap (SciPy): a BCa acceleration of 0/0 and a bias percentile of 0 give NaN; pearson over a constant column is
  NaN (lane w602a: in every build, the canonical NaN; they were refused in an identical one).

Light fixtures (tens of values); the tests are a few single calls each: nothing to split.
The fault arms (tools/identity_lanes/native_faults.checks, lane fast-kernels2): neighbors/sabotage/fk2_haversine_radius
.patch (test_haversine fails), neighbors/sabotage/fk2_lp_f64_root.patch (test_minkowski_subnormal fails),
training/sabotage/fk2_amsgrad_max.patch (test_amsgrad_element fails), survx/sabotage/fk2_aft_init.patch
(test_aft_initial_point fails), resample/sabotage/fk2_bca_nan.patch (test_bootstrap_nan fails, in every build since
lane w602a).
"""
from std.math import log
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from neighbors.impl.distance.detail.distance_ops import extra_metric_cell, lp_f64_cell, DIST_HAVERSINE
from training.adam_amsgrad_fast import amsgrad_element, amsgrad_scalars
from survx.aft import aft_fit, AFT_EXPONENTIAL
from survival.common import F64P
from resample.resample_intervals import bca_accel_of, bca_interval
from resample.estimator import point_estimate_host
from resample.resample_statistics import STAT_PEARSON

comptime _AP = MutPointer[Float32, MutAnyOrigin]


def _ptr(values: List[Float32]) -> _AP:
    return _AP(unsafe_from_address=Int(values.unsafe_ptr()))


def _p64(values: List[Float64]) -> F64P:
    return F64P(unsafe_from_address=Int(values.unsafe_ptr()))


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol


def test_haversine() raises:
    var half_pi = 1.5707963267948966
    var x: List[Float32] = [0.0, 0.0]
    var y: List[Float32] = [0.0, Float32(half_pi)]
    var z: List[Float32] = [Float32(half_pi), 0.0]
    var d1 = extra_metric_cell(_ptr(x), 0, _ptr(y), 0, 2, DIST_HAVERSINE)
    var d2 = extra_metric_cell(_ptr(x), 0, _ptr(z), 0, 2, DIST_HAVERSINE)
    require(_near(Float64(d1), half_pi, 1e-5), "haversine (0,0)-(0,pi/2) is " + String(d1) + ", want pi/2")
    require(_near(Float64(d2), half_pi, 1e-5), "haversine (0,0)-(pi/2,0) is " + String(d2) + ", want pi/2")
    var d0 = extra_metric_cell(_ptr(x), 0, _ptr(x), 0, 2, DIST_HAVERSINE)
    require(d0 == Float32(0.0), "haversine of a point to itself is " + String(d0))
    _ = x^
    _ = y^
    _ = z^


def test_minkowski_subnormal() raises:
    var tiny = bitcast[DType.float32](UInt32(1))
    var x: List[Float32] = [1.0, 2.0, 3.0]
    var one: List[Float32] = [1.0, 5.0, 3.0]
    var many: List[Float32] = [2.0, 3.0, 4.0]
    var d_same = lp_f64_cell(_ptr(x), 0, _ptr(x), 0, 3, tiny)
    var d_one = lp_f64_cell(_ptr(x), 0, _ptr(one), 0, 3, tiny)
    var d_many = lp_f64_cell(_ptr(x), 0, _ptr(many), 0, 3, tiny)
    require(d_same == Float32(0.0), "subnormal-p Minkowski with no differing feature is " + String(d_same))
    require(d_one == Float32(1.0), "subnormal-p Minkowski with one differing feature is " + String(d_one))
    require(d_many > Float32(3.0e38), "subnormal-p Minkowski with three differing features is " + String(d_many)
            + ", SciPy gives inf")
    var a: List[Float32] = [0.0, 0.0]
    var b: List[Float32] = [3.0, 4.0]
    var d2 = lp_f64_cell(_ptr(a), 0, _ptr(b), 0, 2, Float32(2.0))
    require(d2 == Float32(5.0), "p = 2 Minkowski (0,0)-(3,4) is " + String(d2))
    _ = x^
    _ = one^
    _ = many^
    _ = a^
    _ = b^


def test_amsgrad_element() raises:
    var sc1 = amsgrad_scalars(0.1, 0.9, 0.999, 1)
    require(_near(Float64(sc1[0]), 1.0, 1e-6), "step size " + String(sc1[0]))
    require(_near(Float64(sc1[1]), 0.0316227766, 1e-7), "sqrt(bias correction 2) " + String(sc1[1]))
    var r1 = amsgrad_element(
        Float32(1.0), Float32(0.5), Float32(0.0), Float32(0.0), Float32(0.0), False, False, Float32(0.9),
        Float32(0.999), Float32(1e-8), Float32(0.0), Float32(0.1), sc1[0], sc1[1],
    )
    require(_near(Float64(r1[0]), 0.9, 1e-5), "AMSGrad step 1 parameter " + String(r1[0]))
    require(_near(Float64(r1[1]), 0.05, 1e-6), "AMSGrad step 1 exp_avg " + String(r1[1]))
    require(_near(Float64(r1[2]), 0.00025, 1e-8), "AMSGrad step 1 exp_avg_sq " + String(r1[2]))
    require(r1[3] == r1[2], "AMSGrad step 1 max_exp_avg_sq is not exp_avg_sq")
    var sc2 = amsgrad_scalars(0.1, 0.9, 0.999, 2)
    var r2 = amsgrad_element(
        r1[0], Float32(0.0), r1[1], r1[2], r1[3], False, False, Float32(0.9), Float32(0.999), Float32(1e-8),
        Float32(0.0), Float32(0.1), sc2[0], sc2[1],
    )
    require(r2[2] < r1[2], "AMSGrad step 2 exp_avg_sq did not shrink")
    require(r2[3] == r1[2], "AMSGrad step 2 max_exp_avg_sq is " + String(r2[3]) + ", the running max is "
            + String(r1[2]))
    # lane w703c: two steps by hand where the max binds, lr 0.5, betas (0, 0.5), eps 0, p = 1, g = 4 then 1: v = 8, the
    # denominator sqrt(8) / sqrt(0.5) = 4, p = 0.5; then v = 4.5 under the kept 8, sqrt(8 / 0.75) = 3.2659863, p = 0.5 -
    # 0.5 / 3.2659863 = 0.3469069 (sqrt(4.5 / 0.75) without the max gives 0.2958759)
    var p = Float32(1.0)
    var m = Float32(0.0)
    var v = Float32(0.0)
    var x = Float32(0.0)
    var g: List[Float32] = [4.0, 1.0]
    var want: List[Float64] = [0.5, 0.3469069]
    for step in range(2):  # small-loop(two steps)
        var sc = amsgrad_scalars(0.5, 0.0, 0.5, step + 1)
        var r = amsgrad_element(p, g[step], m, v, x, False, False, Float32(0.0), Float32(0.5), Float32(0.0),
                                Float32(0.0), Float32(0.5), sc[0], sc[1])
        p = r[0]
        m = r[1]
        v = r[2]
        x = r[3]
        require(_near(Float64(p), want[step], 1e-6), "AMSGrad by hand, step " + String(step + 1) + ": " + String(p))


def test_aft_initial_point() raises:
    var none: List[Float64] = [0.0]
    var ones4: List[Float64] = [1.0, 1.0, 1.0, 1.0]
    var t: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var ev: List[Float64] = [1.0, 1.0, 1.0, 1.0]
    var start: List[Float64] = [log(2.5)]
    var at = aft_fit(AFT_EXPONENTIAL, _p64(none), 4, 0, _p64(t), _p64(ev), _p64(ones4), 0.0, 1e-9, 1e-12, 200,
                     "check", Int(start.unsafe_ptr()))
    require(at.converged, "exponential from initial_point converged")
    require(at.iterations == 1, "exponential from its optimum took " + String(at.iterations) + " iterations, want 1")
    require(_near(at.params[0], log(2.5), 1e-9), "exponential intercept " + String(at.params[0]))
    var pinned = aft_fit(AFT_EXPONENTIAL, _p64(none), 4, 0, _p64(t), _p64(ev), _p64(ones4), 0.0, 1e-9, 1e-12, 200,
                         "check")
    require(pinned.iterations > 1, "exponential from the pinned start took " + String(pinned.iterations)
            + " iterations")
    _ = none^
    _ = ones4^
    _ = t^
    _ = ev^
    _ = start^


def test_bootstrap_nan() raises:
    var sample: List[Float32] = [1.0, 2.0, 2.0, 2.0, 3.0, 2.0]  # (x, y) rows: y constant
    var sorted_dist: List[Float32] = [0.1, 0.2, 0.3, 0.4]
    # lane w602a (T2, 2026-12-22): SciPy's NaN in EVERY build (was: refused in an identical one); the NaN is the
    # canonical word, so the three answers below are one payload on every column
    var a = bca_accel_of(Float32(0.0), Float32(0.0))
    require(a != a, "a BCa acceleration of 0/0 is " + String(a) + ", SciPy gives NaN")
    var ends = bca_interval(sorted_dist, 4, Float32(0.025), Float32(0.0), Float32(0.0))
    require(ends.interval.low != ends.interval.low and ends.interval.high != ends.interval.high,
            "a BCa interval at z0p = 0 is not NaN")
    var pe = point_estimate_host(sample, 3, 2, STAT_PEARSON, Float32(0.0))
    require(pe != pe, "a pearson point estimate over a constant column is " + String(pe))
    _ = sample^
    _ = sorted_dist^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
