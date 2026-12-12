# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/lock_device_mlp_check.mojo, which compiled the
# whole member route in; the case is native.lock_device_threads' over the built C library, same case and assertions.
"""The MLP kinds run on several threads at once with no process lock (lane lock-device, 2026-12-09: MEMBER_GIL_FREE,
was MEMBER_GIL_DOOR): MLPRegressor fit (20 iterations, seeded) + predict, 8 units on two seeds across the host cores,
each equal to the single-thread run (tests/native/lock_device_threads.mojo)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_OP_PREDICT, MEMBER_F32
from native.lock_device_threads import LockDeviceCase, lock_device_family_case, Y_TARGET


def test_mlp_regressor_threads() raises:
    var scenario = LockDeviceCase(String("MLPRegressor"), MEMBER_OP_PREDICT, 1, MEMBER_F32, Y_TARGET)
    scenario.int_param(String("max_iter"), 20)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
