# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The k-means typed bodies of the host column (cluster/kmeans_native_host.mojo calls them): fit, predict, score and
transform over the caller's addresses. Moved unchanged out of core/core_host_impl.mojo by lane untangle-front
(2026-12-09): shared code never imports family code, and these bodies are the cluster family's own (the neighbor
bodies went to neighbors/knn_host_impl.mojo, the COO scan to spectral/nonzero_host.mojo). Same statements, same
order: no bit change."""
from core.hostptr import f32_ptr, read_f32
from cluster.host.kmeans_oracle import (
    INIT_ARRAY,
    host_kmeans_fit,
    host_kmeans_predict,
    host_kmeans_score,
    host_kmeans_transform,
    host_kmeans_validate,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]


def kmeans_fit_host(
    x_address: Int,
    centroids_address: Int,
    lp: _U32P,
    weights_address: Int,
    ns: Int,
    nf: Int,
    nc: Int,
    nw: Int,
    mi: Int,
    tl: Float64,
    sd: UInt64,
    ninit: Int,
    ii: Int,
    mm: Int,
    ovs: Float64,
    history: Int = 0,
) raises -> Tuple[Float64, Int, Float64, Float64, Int, Int]:
    """Fit k-means on the host; writes the centroids and labels and returns
    (inertia, n_iter, sum_scale, weight_scale, loop_iterations, loop_ns):
    the last two are the fit loop (`host_fit_main`'s two clock reads).
    `history` (lane w530-t11, store_history): one row per Lloyd iteration of
    every restart (lane w530-t11b); 0 none."""
    host_kmeans_validate(ns, nf, nc, nw)
    var x = read_f32(x_address, ns * nf)
    var centroids: List[Float32]
    if ii == INIT_ARRAY:
        centroids = read_f32(centroids_address, nc * nf)
    else:
        centroids = List[Float32](length=nc * nf, fill=Float32(0.0))
    var weights = List[Float32]()
    if nw != 0:
        weights = read_f32(weights_address, nw)
    var labels = List[UInt32](length=ns, fill=UInt32(0))
    var r = host_kmeans_fit(
        x, ns, nf, nc, centroids, labels, weights, nw, mi, tl, sd,
        ninit, ii, mm, ovs, False, history, relative_tol=True,
    )
    var cp = f32_ptr(centroids_address)
    for i in range(nc * nf):
        cp[unsafe_offset=i] = centroids[i]
    for i in range(ns):
        lp[unsafe_offset=i] = labels[i]
    return (r.inertia, r.n_iter, r.sum_scale, r.weight_scale, r.loop_iterations, r.loop_ns)


def kmeans_predict_host(
    x_address: Int, centroids_address: Int, lp: _U32P, ns: Int, nf: Int, nc: Int, mm: Int
) raises:
    """The nearest centroid of every row on the host (`host_kmeans_predict`)."""
    if ns < 1 or nf < 1 or nc < 1:
        raise Error(
            "kmeans_predict needs n_samples, n_features and n_clusters >= 1: got "
            + String(ns)
            + ", "
            + String(nf)
            + ", "
            + String(nc)
        )
    var x = read_f32(x_address, ns * nf)
    var centroids = read_f32(centroids_address, nc * nf)
    var labels = List[UInt32](length=ns, fill=UInt32(0))
    host_kmeans_predict(x, ns, nf, centroids, nc, mm, labels)
    for i in range(ns):
        lp[unsafe_offset=i] = labels[i]


def kmeans_score_host(
    x_address: Int, centroids_address: Int, weights_address: Int, ns: Int, nf: Int, nc: Int, nw: Int, mm: Int
) raises -> Float64:
    """`KMeans.score`'s inertia on the host (`host_kmeans_score`, lane
    mf-kmeans5); `nw` 0 for unit weights (`weights_address` not read)."""
    if ns < 1 or nf < 1 or nc < 1:
        raise Error(
            "kmeans_score needs n_samples, n_features and n_clusters >= 1: got "
            + String(ns)
            + ", "
            + String(nf)
            + ", "
            + String(nc)
        )
    var x = read_f32(x_address, ns * nf)
    var centroids = read_f32(centroids_address, nc * nf)
    var weights = List[Float32]()
    if nw != 0:
        weights = read_f32(weights_address, nw)
    return host_kmeans_score(x, ns, nf, centroids, nc, mm, weights, nw)


def kmeans_transform_host(
    x_address: Int, centroids_address: Int, op: _F32P, ns: Int, nf: Int, nc: Int, mm: Int
) raises:
    """The distance from every row to every centroid on the host
    (`host_kmeans_transform`)."""
    if ns < 1 or nf < 1 or nc < 1:
        raise Error(
            "kmeans_transform needs n_samples, n_features and n_clusters >= 1: got "
            + String(ns)
            + ", "
            + String(nf)
            + ", "
            + String(nc)
        )
    var x = read_f32(x_address, ns * nf)
    var centroids = read_f32(centroids_address, nc * nf)
    var out = List[Float32](length=ns * nc, fill=Float32(0.0))
    host_kmeans_transform(x, ns, nf, centroids, nc, mm, out)
    for i in range(ns * nc):
        op[unsafe_offset=i] = out[i]
