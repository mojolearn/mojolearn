# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/lock_device_forecast_x_check.mojo, which compiled
# the whole member route in; the case is native.lock_device_threads' over the built C library, same cases and
# assertions; predict's h goes by name, as every C caller passes it.
"""The forecast_x kinds run on several threads at once with no process lock (lane lock-device, 2026-12-09:
MEMBER_GIL_FREE, were MEMBER_GIL_DOOR; case added by lane lock-audit-b, 2026-12-10): CrostonClassic and CrostonSBA fit
one series of 40 intermittent demands (y 1 x 40, SERIES x OBSERVATIONS, no X) and predict(h=6) (no X, the keyword
h, dst 1 x 6 float32), 8 units on two seeds across the host cores, each on its own state and equal to the single-thread
run, words and state blob (tests/native/lock_device_threads.mojo `lock_device_explicit_case`). Reaches the forecast_x store and the
x_sequence glue entry the other forecast_x kinds run. Not here: ExponentialSmoothing, VAR, STL and AutoARIMA take
their series as the constructor's lent `endog` array (core/member_host_door.mojo `_aux_lend`), which a by-name
construction of this harness does not carry."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_OP_PREDICT, MEMBER_F32
from native.lock_device_threads import (
    LockDeviceCase, Y_NONE, ExplicitCase, ExplicitInputs, lock_device_explicit_case, lcg_words,
)

comptime _OBS = 40
comptime _H = 6


def _inputs(seed: Int) -> ExplicitInputs:
    """Demands in [1, 10) on two of every three periods, zero on the third (an intermittent series)."""
    var y = lcg_words(seed, _OBS, Float32(1.0), Float32(9.0))
    for i in range(_OBS):  # small-loop: the fixed 40-period test series
        if (i + seed) % 3 == 0:
            y[i] = Float32(0.0)
    var inp = ExplicitInputs()
    inp.fit_y = y^
    inp.fit_y_rows = 1
    inp.fit_y_cols = _OBS
    inp.int_option(String("h"), _H)
    inp.dst_rows = 1
    return inp^


def _croston(name: String) raises:
    var base = LockDeviceCase(name, MEMBER_OP_PREDICT, _H, MEMBER_F32, Y_NONE)
    lock_device_explicit_case(ExplicitCase(base^, _inputs(0), _inputs(1)))


def test_croston_classic_threads() raises:
    _croston(String("CrostonClassic"))


def test_croston_sba_threads() raises:
    _croston(String("CrostonSBA"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
