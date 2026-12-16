# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A fitted Holt-Winters model's in-sample prediction and stored level
(ported from python/mojolearn/tests/test_holtwinters_inference.py
`test_saved_model_forecasts_and_predicts`, its numerical half).

One fixture per seasonal type fits the original 2 x 96 series (period 12,
start_periods 2, eps 2.24e-3, initialization 'estimated') through the host
fit body the reference training context runs
(core/mojolearn_tsa_host_impl.mojo::holtwinters_fit_host_into), then:

- the in-sample prediction over [0, n) is finite everywhere (before 2 *
  period it is the fit's in-sample head, statsmodels' fitted values from
  the initial state); in [period, 2 * period) it agrees with the smoothing
  updates of the stored level and season (rtol = atol = 2e-3);
- the stored level at i = t - period agrees, within float32 rounding
  (rtol = atol = 2e-4), with the smoothing update applied to y[t] and the
  in-sample prediction's inputs level[i - 1] + trend[i - 1] and
  season[i - period], which pins the time index of those inputs;
- the in-sample prediction at t is lt + season (additive) or lt * season
  (multiplicative) from those inputs (rtol = atol = 1e-5).

The save/load bytes, the loaded-model answers, the straddling public
predict and the host-model route stay in the Python file (public
boundary); the composed spans are checked over packed state in
holtwinters_state_cpu. The series is the original closed form, evaluated
in Float64 and rounded to Float32 here.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from std.math import isfinite, isnan, sin, cos, pi
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr, i32_ptr
from tsa.mojolearn_tsa_host_impl import holtwinters_fit_host_into
from holtwinters.host.hw_predict import hw_predict_in_sample_ptr
from holtwinters.impl.internal.hw_estimate import HW_INIT_ESTIMATED


comptime HW_INFERENCE_FIXTURES = 2
comptime HW_N = 96
comptime HW_B = 2
comptime HW_F = 12


def close(actual: Float64, desired: Float64, tolerance: Float64) -> Bool:
    return abs(actual - desired) <= tolerance + tolerance * abs(desired)


def hw_series() -> List[Float32]:
    """Series-major `HW_B x HW_N`, the original `_series(np, 96, 2, 12)`."""
    var count = HW_B * HW_N
    var result = List[Float32](unsafe_uninit_length=count)
    var rp = result.unsafe_ptr()
    def cell(index: Int) {imm rp}:
        var s = Float64(index // HW_N)
        var t = Float64(index % HW_N)
        var value = (20.0 + (s + 1.0) * 3.0 * sin(2.0 * pi * t / Float64(HW_F) + s) + 0.05 * t
                     + 0.5 * cos(0.37 * t * (s + 1.0)))
        rp.unsafe_store(index, Float32(value))
    host_parallelize(cell, count)
    return result^


def fixture(unit: Int) raises:
    var additive = unit == 0
    var name = String("additive") if additive else String("multiplicative")
    var y = hw_series()
    var plane = (HW_N - HW_F) * HW_B
    # the three blocks and the in-sample head (holtwinters_params.mojo `hw_packed_len`)
    var components = List[Float32](length=3 * plane + 2 * HW_F * HW_B, fill=0)
    var scalars = List[Float32](length=4 * HW_B, fill=0)
    var flags = List[Int32](length=2 * HW_B, fill=0)
    var cp = f32_ptr(Int(components.unsafe_ptr()))
    var written = holtwinters_fit_host_into(Int(y.unsafe_ptr()), HW_N, HW_B, HW_F, 2, Float32(2.24e-3),
        HW_INIT_ESTIMATED, name, cp, f32_ptr(Int(scalars.unsafe_ptr())), i32_ptr(Int(flags.unsafe_ptr())))
    require(written == plane, "Holt-Winters fit component extent")
    var ins = hw_predict_in_sample_ptr(cp, plane, HW_N, HW_B, HW_F, additive, 0, HW_N)
    require(len(ins) == HW_N * HW_B, "in-sample prediction extent")
    var failures = List[Int](length=HW_N * HW_B, fill=0)
    var fp = failures.unsafe_ptr()
    var ip = ins.unsafe_ptr()
    var yp = y.unsafe_ptr()
    var kp = components.unsafe_ptr()
    var ap = scalars.unsafe_ptr() + HW_B
    var gp = scalars.unsafe_ptr() + 3 * HW_B
    def cell(index: Int) {imm fp, imm ip, imm yp, imm kp, imm ap, imm gp, imm plane, imm additive}:
        var t = index // HW_B
        var s = index % HW_B
        var value = ip[index]
        if t < 2 * HW_F:
            # THE IN-SAMPLE HEAD (statsmodels' fitted values from the estimated initial state; was NaN): finite, and
            # for f <= t < 2 f the recurrence's own step at t: the season update gives the season it read, stmp =
            # (s' - gamma * (y - l')) / (1 - gamma) (multiplicative: y / l'), and the level update then holds with
            # this prediction, l' = alpha * (y - xhat) + xhat - stmp (multiplicative: alpha * y / stmp + (1 - alpha)
            # * xhat / stmp), l' and s' the components at t - f
            if not isfinite(value):
                fp.unsafe_store(index, 5)
                return
            if t < HW_F:
                return
            var j = t - HW_F
            var gamma = Float64(gp[s])
            if 1.0 - gamma < 1e-3:
                return  # gamma at its bound: the season update does not give the season it read
            var l_new = Float64(kp[s + j * HW_B])
            var s_new = Float64(kp[2 * plane + s + j * HW_B])
            var alpha_h = Float64(ap[s])
            var y_t = Float64(yp[s * HW_N + t])
            var xhat = Float64(value)
            var level_want: Float64
            if additive:
                var stmp_h = (s_new - gamma * (y_t - l_new)) / (1.0 - gamma)
                level_want = alpha_h * (y_t - xhat) + xhat - stmp_h
            else:
                var stmp_m = (s_new - gamma * (y_t / l_new)) / (1.0 - gamma)
                level_want = alpha_h * y_t / stmp_m + (1.0 - alpha_h) * xhat / stmp_m
            if not close(l_new, level_want, 2e-3):
                fp.unsafe_store(index, 6)
            return
        if not isfinite(value):
            fp.unsafe_store(index, 2)
            return
        var i = t - HW_F
        var lt = Float64(kp[s + (i - 1) * HW_B]) + Float64(kp[plane + s + (i - 1) * HW_B])
        var stmp = Float64(kp[2 * plane + s + (i - HW_F) * HW_B])
        var alpha = Float64(ap[s])
        var observed = Float64(yp[s * HW_N + t])
        var want: Float64
        var prediction: Float64
        if additive:
            want = alpha * (observed - stmp) + (1.0 - alpha) * lt
            prediction = lt + stmp
        else:
            want = alpha * (observed / stmp) + (1.0 - alpha) * lt
            prediction = lt * stmp
        if not close(Float64(kp[s + i * HW_B]), want, 2e-4):
            fp.unsafe_store(index, 3)
        elif not close(Float64(value), prediction, 1e-5):
            fp.unsafe_store(index, 4)
    host_parallelize(cell, HW_N * HW_B)
    for failure in failures:
        require(failure != 5, name + ": in-sample prediction before 2 * period (the fit's head) is not finite")
        require(failure != 6, name + ": in-sample prediction in [period, 2 * period) disagrees with the smoothing "
            + "updates of the stored level and season")
        require(failure != 2, name + ": in-sample prediction after 2 * period is not finite")
        require(failure != 3, name + ": stored level disagrees with the smoothing update")
        require(failure != 4, name + ": in-sample prediction disagrees with its inputs")
    _ = ins^
    _ = components^
    _ = scalars^
    _ = flags^
    _ = y^


def test_fixtures() raises:
    check_cases("fixture", HW_INFERENCE_FIXTURES, fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
