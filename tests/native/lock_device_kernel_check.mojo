# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/lock_device_kernel_check.mojo, which compiled the
# whole member route in; the case is native.lock_device_threads' over the built C library, same cases and assertions.
"""The GP, KernelRidge and kernel approximation kinds run on several threads at once with no process lock (lane
lock-device, 2026-12-09: MEMBER_GIL_FREE, were without a GIL bit): GaussianProcessRegressor and KernelRidge fit +
predict (float32), RBFSampler and Nystroem fit + transform (8 columns), 8 units on two seeds across the host cores, each
on its own state and equal to the single-thread run (tests/native/lock_device_threads.mojo). Cholesky (also
converted) has no case here: its input is a square positive definite matrix the harness does not build; its factor
and solve entries are the ones the GP fit runs."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM, MEMBER_F32
from native.lock_device_threads import LockDeviceCase, lock_device_family_case, Y_NONE, Y_TARGET


def test_gaussian_process_regressor_threads() raises:
    var scenario = LockDeviceCase(String("GaussianProcessRegressor"), MEMBER_OP_PREDICT, 1, MEMBER_F32, Y_TARGET)
    lock_device_family_case(scenario)


def test_kernel_ridge_threads() raises:
    var scenario = LockDeviceCase(String("KernelRidge"), MEMBER_OP_PREDICT, 1, MEMBER_F32, Y_TARGET)
    scenario.float_param(String("alpha"), 1.0)
    lock_device_family_case(scenario)


def test_rbf_sampler_threads() raises:
    var scenario = LockDeviceCase(String("RBFSampler"), MEMBER_OP_TRANSFORM, 8, MEMBER_F32, Y_NONE)
    scenario.int_param(String("n_components"), 8)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def test_nystroem_threads() raises:
    var scenario = LockDeviceCase(String("Nystroem"), MEMBER_OP_TRANSFORM, 8, MEMBER_F32, Y_NONE)
    scenario.int_param(String("n_components"), 8)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
