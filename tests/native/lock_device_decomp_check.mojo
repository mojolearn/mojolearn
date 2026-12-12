# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/lock_device_decomp_check.mojo, which compiled the
# whole member route in; the case is native.lock_device_threads' over the built C library, same cases and assertions.
"""The decomposition and XDecomp kinds run on several threads at once with no process lock (lane lock-device,
2026-12-09: MEMBER_GIL_FREE, were without a GIL bit): PCA, TruncatedSVD, NMF, FactorAnalysis and GaussianRandomProjection
fit + transform (2 columns), 8 units on two seeds across the host cores, each on its own state and equal to the
single-thread run (tests/native/lock_device_threads.mojo). The rows are in [0, 4): NMF's non-negative input."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_OP_TRANSFORM, MEMBER_F32
from native.lock_device_threads import LockDeviceCase, lock_device_family_case, Y_NONE


def _case(name: String) -> LockDeviceCase:
    var scenario = LockDeviceCase(name, MEMBER_OP_TRANSFORM, 2, MEMBER_F32, Y_NONE)
    scenario.int_param(String("n_components"), 2)
    return scenario^


def test_pca_threads() raises:
    lock_device_family_case(_case(String("PCA")))


def test_truncated_svd_threads() raises:
    var scenario = _case(String("TruncatedSVD"))
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def test_nmf_threads() raises:
    var scenario = _case(String("NMF"))
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def test_factor_analysis_threads() raises:
    lock_device_family_case(_case(String("FactorAnalysis")))


def test_gaussian_random_projection_threads() raises:
    var scenario = _case(String("GaussianRandomProjection"))
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
