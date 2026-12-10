# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The KMeans and x_cluster kinds run on several threads at once with no process lock (lane lock-device, 2026-12-09:
MEMBER_GIL_FREE, were without a GIL bit): KMeans and MiniBatchKMeans fit + predict (labels, int32), 8 units on two
seeds across the host cores, each equal to the single-thread run (checks/native_tests/lock_device_threads.mojo)."""
from std.testing import TestSuite
from core.member_abi import MEMBER_OP_PREDICT, MEMBER_I32
from checks.native_tests.lock_device_threads import LockDeviceCase, lock_device_family_case, Y_NONE


def test_kmeans_threads() raises:
    var case = LockDeviceCase(String("KMeans"), MEMBER_OP_PREDICT, 1, MEMBER_I32, Y_NONE)
    case.int_param(String("n_clusters"), 3)
    case.int_param(String("random_state"), 0)
    lock_device_family_case(case)


def test_minibatch_kmeans_threads() raises:
    var case = LockDeviceCase(String("MiniBatchKMeans"), MEMBER_OP_PREDICT, 1, MEMBER_I32, Y_NONE)
    case.int_param(String("n_clusters"), 3)
    case.int_param(String("random_state"), 0)
    lock_device_family_case(case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
