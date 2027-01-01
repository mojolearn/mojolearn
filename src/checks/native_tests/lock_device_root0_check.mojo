# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROOT-0 CASE (lane pin-rest, 2026-12-10): a family whose device work runs on DEVICE 0's context whatever plan
the calling thread bound must take device 0's device-work record (core/device_work_lock.mojo DEVICE_WORK_ROOT0), or
two threads bound to two plan roots run on device 0's context at once. Each case is the family thread case
(checks/native_tests/lock_device_threads.mojo) with `lock_roots = 2`: units 0, 2, 4, 6 bind plan root 0 and units 1,
3, 5, 7 plan root 1 in the device-work table (`device_work_plan_bind`, the lock's view of a multi-GPU driver's
thread), so half the units would take device 1's record under a plain take. Every unit must equal its seed's
single-thread run, words and digest. One GPU is enough: the binding is the lock table's only (no device plan), so
every context stays on device 0, which is exactly the race the ROOT-0 records close.

Families: x_neighbors through its member (core/member_families.mojo `member_family_root0_context` XNEIGHBORS, the
published entry x_neighbors/native_descriptor_device.mojo `xn_native_v1` and the store x_neighbors/xn_store.mojo):
AdditiveChi2Sampler (the GPU chi2 stage, x_neighbors/kfeat_dev.mojo, the race lock-fix2 found), SkewedChi2Sampler,
KNNImputer; x_decomp through its member (XDECOMP; x_decomp/descriptor_device.mojo `x_decomp_device_v1`):
FactorAnalysis.

FAULT ARMS (each must make a case fail or hang on a GPU leg): drop the ROOT-0 address in
core/member_route_resolve.mojo `member_route` (`device_work_at` for every family): units on root 1 take device 1's
record and race the units on root 0 over `xn_ctx`'s caches (a wrong word or digest, or a crash); drop the `own`
take in `DeviceWorkHold` and bind roots 1 and 2 (not covered here: the ROOT-0 record alone still serializes these
families, which use no plan-root context; the native check final_core_check.mojo case 5 covers the two records).

RUN OWED (GPU leg, one GPU): `bash tools/ops/native_testsuite.sh one gpu lock_device_root0_check final_core_check`.
The same command on a two-GPU box (CUDA_VISIBLE_DEVICES=0,1) runs the same cases with device 1 present.
"""
from std.testing import TestSuite
from core.abi.abi_core import MEMBER_OP_TRANSFORM
from core.member_dtypes import MEMBER_F32
from checks.native_tests.lock_device_threads import (
    LockDeviceCase, lock_device_family_case, Y_NONE, LOCK_DEVICE_FEATURES,
)


def _root0(var scenario: LockDeviceCase) -> LockDeviceCase:
    scenario.lock_roots = 2
    return scenario^


def test_additive_chi2_root0() raises:
    var scenario = LockDeviceCase(String("AdditiveChi2Sampler"), MEMBER_OP_TRANSFORM, 3 * LOCK_DEVICE_FEATURES, MEMBER_F32,
                              Y_NONE)
    scenario.int_param(String("sample_steps"), 2)
    lock_device_family_case(_root0(scenario^))


def test_skewed_chi2_root0() raises:
    var scenario = LockDeviceCase(String("SkewedChi2Sampler"), MEMBER_OP_TRANSFORM, 4, MEMBER_F32, Y_NONE)
    scenario.int_param(String("n_components"), 4)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(_root0(scenario^))


def test_knn_imputer_root0() raises:
    var scenario = LockDeviceCase(String("KNNImputer"), MEMBER_OP_TRANSFORM, LOCK_DEVICE_FEATURES, MEMBER_F32, Y_NONE)
    lock_device_family_case(_root0(scenario^))


def test_factor_analysis_root0() raises:
    var scenario = LockDeviceCase(String("FactorAnalysis"), MEMBER_OP_TRANSFORM, 2, MEMBER_F32, Y_NONE)
    scenario.int_param(String("n_components"), 2)
    lock_device_family_case(_root0(scenario^))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
