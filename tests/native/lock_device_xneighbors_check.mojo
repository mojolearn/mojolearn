# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/lock_device_xneighbors_check.mojo, which compiled
# the whole member route in; the cases are native.lock_device_threads' over the built C library, same cases and
# assertions.
"""The x_neighbors member kinds and the graph family run on several threads at once with no process lock (lane
lock-audit-c, 2026-12-10; the kinds carry MEMBER_GIL_FREE since lane lock-device, 2026-12-09, cluster/xneighbors_member.mojo
and cluster/graph_member.mojo `word |= MEMBER_GIL_FREE`). lock_device_cluster2_check.mojo covers KernelPCA only; this
file adds the other kinds whose input the harness builds (tests/native/lock_device_threads.mojo: 40 rows of 3
float32 features in [0, 4), class codes 0..2): PolynomialCountSketch, AdditiveChi2Sampler, SkewedChi2Sampler and
KNNImputer fit + transform (their map into a dst the case sizes), NearestCentroid, LocalOutlierFactor and PhenoGraph
fit (their centroids / scores / labels are fitted attributes: the fitted model's digest is the comparison). 8 units
on two seeds across the host cores, each on its own state and equal to the single-thread run.

What they share and what each would race on without its lock: the member store's lock word
(cluster/xneighbors_member.mojo `_STORE`), the x_neighbors image's DeviceStore (x_neighbors/xn_store.mojo), and,
through PhenoGraph, the graph member's store and the inner XNEIGHBORS state it makes per fit (cluster/graph_member.mojo).
Not here: PageRank, Louvain, Leiden and PAGA read an n x n adjacency (and PAGA its groups), and LabelPropagation /
LabelSpreading / OneClassSVM / SVGP are left to their own families' cases; the GPU-only chi2 stage (x_neighbors/
kfeat_dev.mojo KFEAT_STAGE, taken and given back under its own lock word since lane lock-fix2) is reached only on a GPU column (RUN OWED: the same file
on the GPU leg).

Run risk (nothing here was compiled or run): a kind that refuses this light input fails as a refusal, not a race; fix
the case's keywords."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_OP_TRANSFORM, MEMBER_F32
from native.lock_device_threads import (
    LockDeviceCase, lock_device_family_case, Y_NONE, Y_CLASSES, LOCK_DEVICE_FIT_ONLY, LOCK_DEVICE_FEATURES,
)


def test_polynomial_count_sketch_threads() raises:
    var scenario = LockDeviceCase(String("PolynomialCountSketch"), MEMBER_OP_TRANSFORM, 8, MEMBER_F32, Y_NONE)
    scenario.int_param(String("n_components"), 8)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def test_additive_chi2_threads() raises:
    # sample_steps 2: each feature maps to 2 * 2 - 1 = 3 columns
    var scenario = LockDeviceCase(String("AdditiveChi2Sampler"), MEMBER_OP_TRANSFORM, 3 * LOCK_DEVICE_FEATURES, MEMBER_F32,
                              Y_NONE)
    scenario.int_param(String("sample_steps"), 2)
    lock_device_family_case(scenario)


def test_skewed_chi2_threads() raises:
    var scenario = LockDeviceCase(String("SkewedChi2Sampler"), MEMBER_OP_TRANSFORM, 4, MEMBER_F32, Y_NONE)
    scenario.int_param(String("n_components"), 4)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def test_knn_imputer_threads() raises:
    var scenario = LockDeviceCase(String("KNNImputer"), MEMBER_OP_TRANSFORM, LOCK_DEVICE_FEATURES, MEMBER_F32, Y_NONE)
    scenario.int_param(String("n_neighbors"), 5)
    lock_device_family_case(scenario)


def test_nearest_centroid_threads() raises:
    lock_device_family_case(LockDeviceCase(String("NearestCentroid"), LOCK_DEVICE_FIT_ONLY, 1, MEMBER_F32, Y_CLASSES))


def test_local_outlier_factor_threads() raises:
    var scenario = LockDeviceCase(String("LocalOutlierFactor"), LOCK_DEVICE_FIT_ONLY, 1, MEMBER_F32, Y_NONE)
    scenario.int_param(String("n_neighbors"), 5)
    lock_device_family_case(scenario)


def test_phenograph_threads() raises:
    # the graph family (cluster/graph_member.mojo): PhenoGraph reads the data X (n x d) and builds its k-NN graph
    var scenario = LockDeviceCase(String("PhenoGraph"), LOCK_DEVICE_FIT_ONLY, 1, MEMBER_F32, Y_NONE)
    scenario.int_param(String("k"), 10)
    scenario.int_param(String("min_cluster_size"), 5)
    scenario.int_param(String("seed"), 0)
    lock_device_family_case(scenario)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
