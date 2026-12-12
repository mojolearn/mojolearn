# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/lock_device_prep_check.mojo, which compiled the
# whole member route in; the case is native.lock_device_threads' over the built C library, same cases and assertions.
"""The scaler, prep, select, naive Bayes, discriminant and covariance kinds run on several threads at once with no
process lock (lane lock-device, 2026-12-09: MEMBER_GIL_FREE; prep / select / naive Bayes / discriminant / covariance
were MEMBER_GIL_DOOR, the scalers had no GIL bit): StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler and
VarianceThreshold fit + transform (3 columns, float32); GaussianNB and LinearDiscriminantAnalysis (class codes 0..2) and
EmpiricalCovariance fit (the fitted model's digest is the comparison), 8 units on two seeds across the host cores, each
on its own state and equal to the single-thread run (tests/native/lock_device_threads.mojo). They share the x_prep
transports, stores and arena cache this lane read."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_OP_TRANSFORM, MEMBER_F32
from native.lock_device_threads import (
    LockDeviceCase, lock_device_family_case, Y_NONE, Y_CLASSES, LOCK_DEVICE_FIT_ONLY,
)


def _transform(name: String) -> LockDeviceCase:
    return LockDeviceCase(name, MEMBER_OP_TRANSFORM, 3, MEMBER_F32, Y_NONE)


def test_standard_scaler_threads() raises:
    lock_device_family_case(_transform(String("StandardScaler")))


def test_minmax_scaler_threads() raises:
    lock_device_family_case(_transform(String("MinMaxScaler")))


def test_robust_scaler_threads() raises:
    lock_device_family_case(_transform(String("RobustScaler")))


def test_maxabs_scaler_threads() raises:
    lock_device_family_case(_transform(String("MaxAbsScaler")))


def test_variance_threshold_threads() raises:
    lock_device_family_case(_transform(String("VarianceThreshold")))


def test_gaussian_nb_threads() raises:
    lock_device_family_case(LockDeviceCase(String("GaussianNB"), LOCK_DEVICE_FIT_ONLY, 1, MEMBER_F32, Y_CLASSES))


def test_lda_threads() raises:
    lock_device_family_case(LockDeviceCase(String("LinearDiscriminantAnalysis"), LOCK_DEVICE_FIT_ONLY, 1, MEMBER_F32,
                                           Y_CLASSES))


def test_empirical_covariance_threads() raises:
    lock_device_family_case(LockDeviceCase(String("EmpiricalCovariance"), LOCK_DEVICE_FIT_ONLY, 1, MEMBER_F32, Y_NONE))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
