# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/lock_device_cluster2_check.mojo, which compiled the
# whole member route in; the case is native.lock_device_threads' over the built C library, same cases and assertions.
"""The remaining clustering and manifold kinds run on several threads at once with no process lock (lane lock-device,
2026-12-09: MEMBER_GIL_FREE; TSNE was MEMBER_GIL_DOOR, the others had no GIL bit): GaussianMixture fit + predict (labels,
int32), KernelPCA fit + transform (2 columns), and DBSCAN, KernelDensity, AgglomerativeClustering, HDBSCAN,
SpectralClustering and TSNE fit (their labels / embedding are fitted attributes: the fitted model's digest is the
comparison), 8 units on two seeds across the host cores, each on its own state and equal to the single-thread run
(tests/native/lock_device_threads.mojo). The graph kinds (PageRank, Louvain, Leiden, PAGA, PhenoGraph) read an
adjacency the harness does not build; they run on the same x_neighbors image as KernelPCA."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM, MEMBER_F32, MEMBER_I32
from native.lock_device_threads import (
    LockDeviceCase, lock_device_family_case, Y_NONE, LOCK_DEVICE_FIT_ONLY,
)


def _fit_only(name: String) -> LockDeviceCase:
    return LockDeviceCase(name, LOCK_DEVICE_FIT_ONLY, 1, MEMBER_F32, Y_NONE)


def test_gaussian_mixture_threads() raises:
    var scenario = LockDeviceCase(String("GaussianMixture"), MEMBER_OP_PREDICT, 1, MEMBER_I32, Y_NONE)
    scenario.int_param(String("n_components"), 3)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def test_kernel_pca_threads() raises:
    var scenario = LockDeviceCase(String("KernelPCA"), MEMBER_OP_TRANSFORM, 2, MEMBER_F32, Y_NONE)
    scenario.int_param(String("n_components"), 2)
    lock_device_family_case(scenario)


def test_dbscan_threads() raises:
    var scenario = _fit_only(String("DBSCAN"))
    scenario.float_param(String("eps"), 0.5)
    scenario.int_param(String("min_samples"), 3)
    lock_device_family_case(scenario)


def test_kernel_density_threads() raises:
    lock_device_family_case(_fit_only(String("KernelDensity")))


def test_agglomerative_threads() raises:
    var scenario = _fit_only(String("AgglomerativeClustering"))
    scenario.int_param(String("n_clusters"), 3)
    lock_device_family_case(scenario)


def test_hdbscan_threads() raises:
    var scenario = _fit_only(String("HDBSCAN"))
    scenario.int_param(String("min_cluster_size"), 5)
    lock_device_family_case(scenario)


def test_spectral_clustering_threads() raises:
    var scenario = _fit_only(String("SpectralClustering"))
    scenario.int_param(String("n_clusters"), 3)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def test_tsne_threads() raises:
    var scenario = _fit_only(String("TSNE"))
    scenario.int_param(String("n_components"), 2)
    scenario.float_param(String("perplexity"), 5.0)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
