# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The forecasters run on several threads at once with no process lock (lane lock-device, 2026-12-09:
MEMBER_GIL_FREE; Theta and ETS were MEMBER_GIL_DOOR, converted by this lane's first run; ARIMA had no GIL bit): Theta,
AutoTheta, ETS and ARIMA fit one series of 40 observations (y 1 x 40, SERIES x OBSERVATIONS as every forecaster made by
name reads it, no X) and forecast 6 steps (no X, the predict keywords in option words, dst 1 x 6 float32), 8 units on
two seeds across the host cores, each on its own state and equal to the single-thread run, words and digest
(checks/native_tests/lock_device_explicit.mojo, the forecast_x kinds' case). Lane nf-rest, 2026-12-12: was
lock_device_threads.mojo's forecast form, y 40 x 1 (read series-major as 40 series of one observation: "each series
needs more than 3 observations") and an ask with no option words."""
from std.testing import TestSuite
from core.member_abi import MEMBER_OP_PREDICT, MEMBER_F32
from checks.native_tests.lock_device_threads import LockDeviceCase, Y_NONE
from checks.native_tests.lock_device_explicit import ExplicitCase, ExplicitInputs, lock_device_explicit_case, lcg_words

comptime _OBS = 40
comptime _H = 6


def _inputs(seed: Int, var options: List[Float64]) -> ExplicitInputs:
    """A series in [1, 10) with a slow upward drift (0.05 per period), and the ask's option words."""
    var y = lcg_words(seed, _OBS, Float32(1.0), Float32(9.0))
    for i in range(_OBS):  # small-loop: the fixed 40-period test series
        y[i] = y[i] + Float32(0.05) * Float32(i)
    var inp = ExplicitInputs()
    inp.fit_y = y^
    inp.fit_y_rows = 1
    inp.fit_y_cols = _OBS
    inp.ask_options = options^
    inp.dst_rows = 1
    return inp^


def _forecaster(name: String, options: List[Float64]) raises:
    var base = LockDeviceCase(name, MEMBER_OP_PREDICT, _H, MEMBER_F32, Y_NONE)
    lock_device_explicit_case(ExplicitCase(base^, _inputs(0, options.copy()), _inputs(1, options.copy())))


def test_theta_threads() raises:
    _forecaster(String("Theta"), [Float64(_H)])  # predict(h): option word 0 the horizon


def test_auto_theta_threads() raises:
    _forecaster(String("AutoTheta"), [Float64(_H)])


def test_ets_threads() raises:
    _forecaster(String("ETS"), [Float64(_H)])


def test_arima_threads() raises:
    # ARIMA's C form is predict(start=0, end=None): option words [start, end, 1 = end given]; the 6 steps after the 40
    # observations (ARIMA.forecast(steps) is predict(n_obs, n_obs + steps))
    _forecaster(String("ARIMA"), [Float64(_OBS), Float64(_OBS + _H), 1.0])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
