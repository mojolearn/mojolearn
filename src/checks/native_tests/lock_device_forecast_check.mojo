# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The forecasters run on several threads at once with no process lock (lane lock-device, 2026-12-09:
MEMBER_GIL_FREE; Theta and ETS were MEMBER_GIL_DOOR, converted by this lane's first run; ARIMA had no GIL bit): Theta,
AutoTheta, ETS and ARIMA fit one series of 40 observations (y, no X) and forecast 6 steps (dst 6 x 1 float32, no X),
8 units on two seeds across the host cores, each on its own state and equal to the single-thread run, words and digest
(checks/native_tests/lock_device_threads.mojo, its forecast form). The forecast_x kinds (ExponentialSmoothing, the
Croston kinds, GARCH, VAR, STL, AutoARIMA, ProphetForecaster) read their series series-major: their case is owed to a
harness form this file does not build; they run the sequence image and resident registries Theta / ETS and ARIMA run."""
from std.testing import TestSuite
from core.member_abi import MEMBER_OP_PREDICT, MEMBER_F32
from checks.native_tests.lock_device_threads import LockDeviceCase, lock_device_family_case, Y_TARGET

comptime _HORIZON = 6


def _forecaster(name: String) -> LockDeviceCase:
    var scenario = LockDeviceCase(name, MEMBER_OP_PREDICT, 1, MEMBER_F32, Y_TARGET)
    scenario.horizon = _HORIZON
    return scenario^


def test_theta_threads() raises:
    lock_device_family_case(_forecaster(String("Theta")))


def test_auto_theta_threads() raises:
    lock_device_family_case(_forecaster(String("AutoTheta")))


def test_ets_threads() raises:
    lock_device_family_case(_forecaster(String("ETS")))


def test_arima_threads() raises:
    lock_device_family_case(_forecaster(String("ARIMA")))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
