# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# RUN part of the x_cluster fit door (MiniBatchKMeans fit and partial_fit,
# BisectingKMeans, MeanShift, OPTICS, AffinityPropagation): typed Mojo only
# (no Python imports). UNPACK is bindings/cluster_fit_public_native_unpack.mojo,
# PACK and the operator are bindings/cluster_fit_public_native_pack.mojo.
# The refusals that compare a setting with X's shape are here, on Mojo values,
# with the public wording; a setting's own range is its schema's
# (core/schema/xcluster.json). The numerical work is the typed driver call of
# core/kmeans_variants_api.mojo, core/cluster_centroid_fit_api.mojo and
# core/optics_fit_api.mojo; this file builds their requests. Every
# iteration, batch, bisection and seed loop runs inside the entry.
from cluster.kmeans_variants_api import VariantsSpan
from std.math import isinf
from x_cluster.optics_fit_api import OpticsMetric, OpticsFitRequest


# ------------------------------------------------------------------ shared
def cluster_rows_cover(k: Int, n: Int) raises:
    """`n_clusters` is in [1, n_samples]."""
    if k < 1 or k > n:
        raise Error("n_samples=" + String(n) + " should be >= n_clusters=" + String(k) + ".")


# --------------------------------------------------------- MiniBatchKMeans
def minibatch_auto_n_init(has_init: Bool, init_random: Bool) -> Int:
    """n_init='auto': three restarts for init='random', one for
    'k-means++' or explicit centers."""
    return 3 if (not has_init and init_random) else 1


# TOMBSTONE: minibatch_fit_request, minibatch_partial_request (the door's typed requests) deleted by lane
# typed-core-L4 wave 4f: the x_cluster member builds MiniBatchFitRequest / MiniBatchPartialRequest itself;
# recoverable at its parent commit.


def minibatch_partial_batch(batch_size: Int, n: Int) -> Int:
    """The effective batch of a first `partial_fit`: no more than X's rows."""
    return min(batch_size, n)


def minibatch_partial_init_size(explicit: Bool, init_size: Int, batch: Int, k: Int, n: Int) -> Int:
    """The init sample of a first `partial_fit`: the given `init_size`, or
    three batches; three per cluster when that is under `k`; no more than
    X's rows."""
    var size = init_size if explicit else 3 * batch
    if size < k:
        size = 3 * k
    return min(size, n)


def minibatch_seed_high(seed: Int) -> Int:
    """The random stream's high word of a 63-bit seed."""
    return seed >> 32


def minibatch_seed_low(seed: Int) -> Int:
    return seed & 0xFFFFFFFF


# --------------------------------------------------------- BisectingKMeans
# TOMBSTONE: bisect_fit_request and bisect_tree_rows (the BisectingKMeans door's request and tree row count) deleted
# by lane typed-core-L4 wave 4e: the x_cluster member builds BisectFitRequest itself; recoverable at its parent commit.


# --------------------------------------------------------------- MeanShift
def meanshift_seed_features(seed_features: Int, d: Int) raises:
    """Explicit seeds have X's feature count."""
    if seed_features != d:
        raise Error("seeds have " + String(seed_features) + " features, X has " + String(d))


# TOMBSTONE: meanshift_fit_request (the MeanShift door's request) deleted by lane typed-core-L4 wave 4e: the x_cluster
# member builds MeanShiftFitRequest itself; recoverable at its parent commit.


# ----------------------------------------------------- AffinityPropagation
def affinity_similarity_square(precomputed: Bool, n: Int, d: Int) raises:
    if precomputed and n != d:
        raise Error("The matrix of similarities must be a square array. Got (" + String(n) + ", " + String(d)
                    + ") instead.")


def affinity_preference_rows(count: Int, n: Int) raises:
    if count != n:
        raise Error("preference must be a scalar or have one value per sample")


# TOMBSTONE: affinity_fit_request (the AffinityPropagation door's request) deleted by lane typed-core-L4 wave 4e: the
# x_cluster member builds AffinityFitRequest itself; recoverable at its parent commit.


# ------------------------------------------------------------------ OPTICS
# OPTICS metric codes (x_cluster/optics.mojo).
comptime OPTICS_PRECOMPUTED = 5


def optics_minkowski_metric(p: Float64) -> OpticsMetric:
    """`OPTICS._metric_code` for minkowski: (code, p); p=2 keeps the
    squared-distance euclidean route (-1), p=1 is manhattan, +inf chebyshev."""
    if p == 2:
        return OpticsMetric(-1, 2.0)
    if p == 1:
        return OpticsMetric(1, 1.0)
    if isinf(p) and p > 0:
        return OpticsMetric(2, p)
    return OpticsMetric(3, p)


def optics_euclidean_metric() -> OpticsMetric:
    """'euclidean' and 'l2': the squared-distance route."""
    return OpticsMetric(-1, 2.0)


def optics_precomputed_square(metric: Int, n: Int, d: Int) raises:
    if metric == OPTICS_PRECOMPUTED and n != d:
        raise Error("metric='precomputed' needs a square distance matrix, got (" + String(n) + ", " + String(d) + ")")


def optics_fit_request(source: VariantsSpan, n: Int, d: Int, min_samples: Int, min_cluster_size: Int,
                       is_xi: Bool, predecessor_correction: Bool, metric: OpticsMetric, max_eps: Float64,
                       xi: Float64, eps: Float64) -> OpticsFitRequest:
    """ORDER MATCHES x_cluster/entries.mojo::optics_entry: n, d, min_samples,
    min_cluster_size, method (0 xi), predecessor_correction, metric;
    max_eps, xi, eps, p."""
    return OpticsFitRequest(source, n, d, min_samples, min_cluster_size, 0 if is_xi else 1,
                            predecessor_correction, metric.copy(), max_eps, xi, eps)


