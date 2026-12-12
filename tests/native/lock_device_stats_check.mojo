# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/lock_device_stats_check.mojo, which compiled the
# whole member route in; the cases are native.lock_device_threads' over the built C library, same cases and assertions.
"""Two of the statistics families converted together run on several threads at once with no process lock (lane
lock-device, 2026-12-09: MEMBER_GIL_FREE, were MEMBER_GIL_DOOR; cases added by lane lock-audit-b, 2026-12-10), 8 units
on two seeds across the host cores, each on its own state and equal to the single-thread run (the fitted model's
state blob is the comparison):
  * KaplanMeierFitter fit(durations): y 40 x 1 durations in [1, 20), every event observed, no X
    (tests/native/lock_device_threads.mojo `lock_device_explicit_case`);
  * Pelt fit(signal): X 40 x 3 float32 (tests/native/lock_device_threads.mojo `lock_device_family_case`).
The other kinds of that row (MCMC and SMC over model programs, MixedLM, KalmanFilter, CSP epochs, the geostat and
NLME models, RandomStream, GaussianCopula, RealSHT, CoxPH, ComBat) read inputs neither harness builds; they share the
store template and the API tables these two run."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32
from native.lock_device_threads import (
    LockDeviceCase, lock_device_family_case, Y_NONE, LOCK_DEVICE_FIT_ONLY, ExplicitCase, ExplicitInputs,
    lock_device_explicit_case, lcg_words,
)

comptime _SUBJECTS = 40


def _durations(seed: Int) -> ExplicitInputs:
    var inp = ExplicitInputs()
    inp.fit_y = lcg_words(seed, _SUBJECTS, Float32(1.0), Float32(19.0))
    inp.fit_y_rows = _SUBJECTS
    inp.fit_y_cols = 1
    return inp^


def test_kaplan_meier_threads() raises:
    var base = LockDeviceCase(String("KaplanMeierFitter"), LOCK_DEVICE_FIT_ONLY, 1, MEMBER_F32, Y_NONE)
    lock_device_explicit_case(ExplicitCase(base^, _durations(0), _durations(1)))


def test_pelt_threads() raises:
    lock_device_family_case(LockDeviceCase(String("Pelt"), LOCK_DEVICE_FIT_ONLY, 1, MEMBER_F32, Y_NONE))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
