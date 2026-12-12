# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/lock_device_cluster_check.mojo, which compiled the
# whole member route in; the case is native.lock_device_threads' over the built C library, same cases and assertions.
"""The KMeans and x_cluster kinds run on several threads at once with no process lock (lane lock-device, 2026-12-09:
MEMBER_GIL_FREE, were without a GIL bit): KMeans and MiniBatchKMeans fit + predict (labels, int32), 8 units on two
seeds across the host cores, each equal to the single-thread run (tests/native/lock_device_threads.mojo)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_OP_PREDICT, MEMBER_I32, MEMBER_F32
from native.lock_device_threads import LockDeviceCase, lock_device_family_case, Y_NONE, LOCK_DEVICE_FIT_ONLY


def test_kmeans_threads() raises:
    var scenario = LockDeviceCase(String("KMeans"), MEMBER_OP_PREDICT, 1, MEMBER_I32, Y_NONE)
    scenario.int_param(String("n_clusters"), 3)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def test_minibatch_kmeans_threads() raises:
    var scenario = LockDeviceCase(String("MiniBatchKMeans"), MEMBER_OP_PREDICT, 1, MEMBER_I32, Y_NONE)
    scenario.int_param(String("n_clusters"), 3)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


# lock-audit (2026-12-10): the x_cluster family (family 25, x_cluster/xcluster_member.mojo, GIL_FREE since lock-device)
# had no thread case: BisectingKMeans and BayesianGaussianMixture fit + predict (labels, int32), OPTICS fit only (its
# labels are a fitted attribute: the digest is the comparison).
def test_bisecting_kmeans_threads() raises:
    var scenario = LockDeviceCase(String("BisectingKMeans"), MEMBER_OP_PREDICT, 1, MEMBER_I32, Y_NONE)
    scenario.int_param(String("n_clusters"), 3)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def test_bayesian_gaussian_mixture_threads() raises:
    var scenario = LockDeviceCase(String("BayesianGaussianMixture"), MEMBER_OP_PREDICT, 1, MEMBER_I32, Y_NONE)
    scenario.int_param(String("n_components"), 3)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def test_optics_threads() raises:
    # min_samples left at its default (5 of 40 rows)
    lock_device_family_case(LockDeviceCase(String("OPTICS"), LOCK_DEVICE_FIT_ONLY, 1, MEMBER_F32, Y_NONE))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
