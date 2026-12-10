# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The kernel SVM kinds run on several threads at once with no process lock (lane lock-device, 2026-12-09:
MEMBER_GIL_FREE, was MEMBER_GIL_DOOR): SVR fit + predict, 8 units on two seeds across the host cores, each equal to the
single-thread run (checks/native_tests/lock_device_threads.mojo)."""
from std.testing import TestSuite
from core.member_abi import MEMBER_OP_PREDICT, MEMBER_F32
from checks.native_tests.lock_device_threads import LockDeviceCase, lock_device_family_case, Y_TARGET


def test_svr_threads() raises:
    lock_device_family_case(LockDeviceCase(String("SVR"), MEMBER_OP_PREDICT, 1, MEMBER_F32, Y_TARGET))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
