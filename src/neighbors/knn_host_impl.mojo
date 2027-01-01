# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed bodies of the core host binding (`bindings/_mojolearn_core_host.mojo`).

The binding keeps the Python door: it unpacks Python object arguments, calls
one function here under `GILReleased` and converts the typed result back.
Every statement that reads, compares, copies or folds data lives here with
no Python import, word for word as it was in the binding (lane thin-core,
2026-10-21: a pure move, same operations in the same order, no bit change).
"""
from core.hostptr import f32_ptr, i32_ptr, read_f32, read_i32, u32_ptr
from neighbors.impl.ball_cover.common import rbc_validate_metric
from neighbors.impl.ball_cover.knn import RBC_KNN_MAX_K
from neighbors.impl.distance.detail.distance_ops import DIST_INNER_PRODUCT
from neighbors.radius_shapes import radius_check_shapes  # the shapes' refusals, both columns'
from neighbors.host_ball_cover import HostBallCover, cover_knn_run, cover_radius_run
from neighbors.knn_host_predict import (
    host_rbc_radius_counts,
    host_rbc_radius_fill_rows,
    KNN_HOST_WEIGHTS_DISTANCE,
    KNN_HOST_WEIGHTS_UNIFORM,
    host_class_probs,
    host_class_vote,
    host_distance_weights,
    host_knn_search,
    host_monotonic,
    host_regress_avg,
    host_unique_labels,
    host_weighted_class_probs,
    host_weighted_regress_avg,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]


# TOMBSTONE: the transpose_to_f32 (only the core host transpose exports called it) deleted 2026-11-23 on lane/sab-host-missed-cls (no product caller); code recoverable at 4519097d38.

# lane untangle-front (2026-12-09): nonzero_f64_count / nonzero_f64_fill moved unchanged to spectral/nonzero_host.mojo
# and the k-means bodies to cluster/kmeans_host_impl.mojo (this file was core/core_host_impl.mojo; shared code never
# imports family code).


def knn_search_host(
    index_address: Int,
    queries_address: Int,
    dp: _F32P,
    xp: _U32P,
    ni: Int,
    nq: Int,
    nf: Int,
    kk: Int,
    sq: Bool,
    metric: Int,
    metric_arg: Float32,
) raises:
    """Exact k-NN on the host: `nq x kk` float32 distances to `dp` and
    uint32 indices to `xp`, ascending by (distance, index) per row."""
    if ni < 0 or nq < 0 or nf < 0 or kk < 0:
        raise Error("knn_search: a negative dimension was passed")
    var index = read_f32(index_address, ni * nf)
    var queries = read_f32(queries_address, nq * nf)
    var out_dist = List[Float32](length=max(0, nq * kk), fill=Float32(0.0))
    var out_idx = List[UInt32](length=max(0, nq * kk), fill=UInt32(0))
    host_knn_search(
        index, ni, queries, nq, nf, kk, metric, sq, out_dist, out_idx,
        metric_arg,
    )
    # the inner-product search selected the NEGATED products: hand back
    # the products (exact), as the GPU binding's device negation (lane
    # pyglue-numeric: the Python wrapper negated them)
    var neg = metric == DIST_INNER_PRODUCT
    for i in range(nq * kk):
        dp[unsafe_offset=i] = -out_dist[i] if neg else out_dist[i]
        xp[unsafe_offset=i] = out_idx[i]


def knn_host_weighted(weights: Int, who: String) raises -> Bool:
    """`knn_classifier_predict` / `knn_regressor_predict`'s weights check,
    same message."""
    var weighted = weights == KNN_HOST_WEIGHTS_DISTANCE
    if weights != KNN_HOST_WEIGHTS_UNIFORM and not weighted:
        raise Error(
            who
            + ": weights value "
            + String(weights)
            + " is neither WEIGHTS_UNIFORM nor WEIGHTS_DISTANCE"
        )
    return weighted


def knn_classify_host(
    index_address: Int,
    queries_address: Int,
    y_address: Int,
    lp: _I32P,
    pp: _F32P,
    up: _I32P,
    ni: Int,
    nq: Int,
    nf: Int,
    kk: Int,
    no: Int,
    want_proba: Bool,
    n_classes: List[Int],
    metric: Int,
    metric_arg: Float32,
    weights: Int,
) raises:
    """The k-NN classifier on the host, a search then a vote or a tally
    (`knn_classifier_predict`)."""
    if no < 1:
        raise Error(
            "knn_classifier_predict: n_outputs must be positive, got "
            + String(no)
        )
    var weighted = knn_host_weighted(weights, "knn_classifier_predict")
    if ni < 0 or nq < 0 or nf < 0 or kk < 0:
        raise Error("knn_classify: a negative dimension was passed")
    var index = read_f32(index_address, ni * nf)
    var queries = read_f32(queries_address, nq * nf)
    var dist = List[Float32](length=max(0, nq * kk), fill=Float32(0.0))
    var idx = List[UInt32](length=max(0, nq * kk), fill=UInt32(0))
    # policy 8: the weighted arm needs the ROOTED distance
    host_knn_search(index, ni, queries, nq, nf, kk, metric, weighted, dist, idx, metric_arg)
    var w = List[Float32]()
    if weighted:
        w = host_distance_weights(dist, nq, kk)
    # The unique sets first, checked against the caller's counts
    # before a byte is written (`_check_class_counts`).
    var ys = List[List[Int32]]()
    var uniqs = List[List[Int32]]()
    for i in range(no):
        ys.append(read_i32(y_address + i * ni * 4, ni))
        uniqs.append(host_unique_labels(ys[i], ni))
        if len(uniqs[i]) != n_classes[i]:
            raise Error(
                "knn_classifier_predict: the implemented getUniquelabels found "
                + String(len(uniqs[i]))
                + " classes for output "
                + String(i)
                + " and the caller sized its buffers for "
                + String(n_classes[i])
                + "; one of the two class sets is wrong and nothing is "
                + "written"
            )
    var labels_out = List[Int32](length=max(0, nq * no), fill=Int32(0))
    var off = 0
    for i in range(no):
        var n_uniq = len(uniqs[i])
        var mono = host_monotonic(ys[i], ni, uniqs[i])
        var proba: List[Float32]
        if weighted:
            proba = host_weighted_class_probs(idx, mono, w, n_uniq, nq, kk)
        else:
            proba = host_class_probs(idx, mono, n_uniq, nq, kk)
        if want_proba:
            for j in range(nq * n_uniq):
                pp[unsafe_offset=off + j] = proba[j]
            off += nq * n_uniq
        else:
            host_class_vote(proba, uniqs[i], n_uniq, nq, labels_out, no, i)
    if not want_proba:
        for j in range(nq * no):
            lp[unsafe_offset=j] = labels_out[j]
    var uoff = 0
    for i in range(no):
        for j in range(len(uniqs[i])):
            up[unsafe_offset=uoff + j] = uniqs[i][j]
        uoff += len(uniqs[i])


def knn_regress_host(
    index_address: Int,
    queries_address: Int,
    y_address: Int,
    op: _F32P,
    ni: Int,
    nq: Int,
    nf: Int,
    kk: Int,
    no: Int,
    metric: Int,
    metric_arg: Float32,
    weights: Int,
) raises:
    """The k-NN regressor on the host, a search then the neighbours' mean
    (`knn_regressor_predict`)."""
    if no < 1:
        raise Error(
            "knn_regressor_predict: n_outputs must be positive, got "
            + String(no)
        )
    var weighted = knn_host_weighted(weights, "knn_regressor_predict")
    if ni < 0 or nq < 0 or nf < 0 or kk < 0:
        raise Error("knn_regress: a negative dimension was passed")
    var index = read_f32(index_address, ni * nf)
    var queries = read_f32(queries_address, nq * nf)
    var dist = List[Float32](length=max(0, nq * kk), fill=Float32(0.0))
    var idx = List[UInt32](length=max(0, nq * kk), fill=UInt32(0))
    host_knn_search(index, ni, queries, nq, nf, kk, metric, weighted, dist, idx, metric_arg)
    var w = List[Float32]()
    if weighted:
        w = host_distance_weights(dist, nq, kk)
    var out = List[Float32](length=max(0, nq * no), fill=Float32(0.0))
    for i in range(no):
        var y = read_f32(y_address + i * ni * 4, ni)
        if weighted:
            host_weighted_regress_avg(idx, y, w, nq, kk, out, no, i)
        else:
            host_regress_avg(idx, y, nq, kk, out, no, i)
    for j in range(nq * no):
        op[unsafe_offset=j] = out[j]


def host_validate_neighbors(
    idx: List[UInt32], n_index: Int, n_queries: Int, k: Int,
    n_outputs: Int, weights: Int,
) raises:
    """`neighbors/estimator.mojo::_validate_neighbors`, its words."""
    if n_index < 1 or n_queries < 1 or k < 1 or k > n_index or n_outputs < 1:
        raise Error("precomputed neighbors: invalid shape")
    if weights != KNN_HOST_WEIGHTS_UNIFORM and weights != KNN_HOST_WEIGHTS_DISTANCE:
        raise Error("precomputed neighbors: unsupported weights")
    for i in range(n_queries * k):
        if UInt64(idx[i]) >= UInt64(n_index):
            raise Error("precomputed neighbor index outside reference data")


def knn_classify_neighbors_host(
    dist_address: Int,
    idx_address: Int,
    y_address: Int,
    lp: _I32P,
    pp: _F32P,
    up: _I32P,
    ni: Int,
    nq: Int,
    kk: Int,
    no: Int,
    want_proba: Bool,
    n_classes: List[Int],
    weights: Int,
) raises:
    """Vote on globally merged neighbors: float32 distances and uint32
    global indices, both `nq x kk`."""
    if ni < 1 or nq < 1 or kk < 1 or kk > ni or no < 1:
        raise Error("precomputed neighbors: invalid shape")
    var xp = u32_ptr(idx_address)
    var idx = List[UInt32](length=nq * kk, fill=UInt32(0))
    for i in range(nq * kk):
        idx[i] = xp[unsafe_offset=i]
    host_validate_neighbors(idx, ni, nq, kk, no, weights)
    if len(n_classes) != no:
        raise Error("precomputed neighbors: class-count shape mismatch")
    for count in n_classes:
        if count < 1:
            raise Error("precomputed neighbors: class counts must be positive")
    var weighted = weights == KNN_HOST_WEIGHTS_DISTANCE
    var w = List[Float32]()
    if weighted:
        w = host_distance_weights(read_f32(dist_address, nq * kk), nq, kk)
    var ys = List[List[Int32]]()
    var uniqs = List[List[Int32]]()
    for i in range(no):
        ys.append(read_i32(y_address + i * ni * 4, ni))
        uniqs.append(host_unique_labels(ys[i], ni))
        if len(uniqs[i]) != n_classes[i]:
            raise Error(
                "knn_classifier_predict: the implemented getUniquelabels found "
                + String(len(uniqs[i]))
                + " classes for output "
                + String(i)
                + " and the caller sized its buffers for "
                + String(n_classes[i])
                + "; one of the two class sets is wrong and nothing is "
                + "written"
            )
    var labels_out = List[Int32](length=nq * no, fill=Int32(0))
    var off = 0
    for i in range(no):
        var n_uniq = len(uniqs[i])
        var mono = host_monotonic(ys[i], ni, uniqs[i])
        var proba: List[Float32]
        if weighted:
            proba = host_weighted_class_probs(idx, mono, w, n_uniq, nq, kk)
        else:
            proba = host_class_probs(idx, mono, n_uniq, nq, kk)
        if want_proba:
            for j in range(nq * n_uniq):
                pp[unsafe_offset=off + j] = proba[j]
            off += nq * n_uniq
        else:
            host_class_vote(proba, uniqs[i], n_uniq, nq, labels_out, no, i)
    if not want_proba:
        for j in range(nq * no):
            lp[unsafe_offset=j] = labels_out[j]
    var uoff = 0
    for i in range(no):
        for j in range(len(uniqs[i])):
            up[unsafe_offset=uoff + j] = uniqs[i][j]
        uoff += len(uniqs[i])


def knn_regress_neighbors_host(
    dist_address: Int,
    idx_address: Int,
    y_address: Int,
    op: _F32P,
    ni: Int,
    nq: Int,
    kk: Int,
    no: Int,
    weights: Int,
) raises:
    """Regress on globally merged neighbors."""
    if ni < 1 or nq < 1 or kk < 1 or kk > ni or no < 1:
        raise Error("precomputed neighbors: invalid shape")
    var xp = u32_ptr(idx_address)
    var idx = List[UInt32](length=nq * kk, fill=UInt32(0))
    for i in range(nq * kk):
        idx[i] = xp[unsafe_offset=i]
    host_validate_neighbors(idx, ni, nq, kk, no, weights)
    var weighted = weights == KNN_HOST_WEIGHTS_DISTANCE
    var w = List[Float32]()
    if weighted:
        w = host_distance_weights(read_f32(dist_address, nq * kk), nq, kk)
    var out = List[Float32](length=nq * no, fill=Float32(0.0))
    for i in range(no):
        var y = read_f32(y_address + i * ni * 4, ni)
        if weighted:
            host_weighted_regress_avg(idx, y, w, nq, kk, out, no, i)
        else:
            host_regress_avg(idx, y, nq, kk, out, no, i)
    for j in range(nq * no):
        op[unsafe_offset=j] = out[j]


def radius_neighbors_count_host(
    index_address: Int,
    queries_address: Int,
    ap: _I32P,
    ni: Int,
    nq: Int,
    nf: Int,
    rad: Float32,
    mtr: Int,
    marg: Float32,
    covers: Int = 0,
) raises -> Int:
    """Pass one of the radius query: `nq + 1` int32 row starts to `ap`;
    returns the edge count. `covers` not 0: by a random ball cover
    (algorithm='rbc'), else every row is compared; the answer is the same. Above
    1 it is the address of `ni` uint64 words, which pass two reads again."""
    var nnz = 0
    radius_check_shapes(ni, nq, nf, rad, "radius_neighbors_count")
    rbc_validate_metric(mtr, marg)
    var index = read_f32(index_address, ni * nf)
    var queries = read_f32(queries_address, nq * nf)
    var counts = List[Int32](length=nq, fill=Int32(0))
    if covers != 0:
        var cover = HostBallCover(index, ni, nf, mtr, marg, covers if covers > 1 else 0)
        var cp = rebind[_I32P](counts.unsafe_ptr())
        cover_radius_run(cover, queries, nq, rad, cp, cp, cp, _F32P(unsafe_from_address=queries_address), False)
    else:
        host_rbc_radius_counts(
            index, ni, queries, nq, nf, rad, mtr, marg, counts
        )
    ap[unsafe_offset=0] = Int32(0)
    for q in range(nq):
        nnz += Int(counts[q])
        ap[unsafe_offset=q + 1] = Int32(nnz)
    return nnz


def radius_neighbors_fill_host(
    index_address: Int,
    queries_address: Int,
    ap: _I32P,
    idx_address: Int,
    dist_address: Int,
    ni: Int,
    nq: Int,
    nf: Int,
    rad: Float32,
    cap: Int,
    sq: Bool,
    mtr: Int,
    marg: Float32,
    covers: Int = 0,
) raises -> Int:
    """Pass two of the radius query: columns ascending within each row and
    the distances, in CSR order. Returns the edge count it found. `covers`
    as in pass one over the same rows, whose caller asks for true distances (`sq`)."""
    var nnz = 0
    radius_check_shapes(ni, nq, nf, rad, "radius_neighbors_fill")
    rbc_validate_metric(mtr, marg)
    if cap < 0:
        raise Error(
            "radius_neighbors_fill: nnz_capacity must not be negative, got "
            + String(cap)
        )
    var index = read_f32(index_address, ni * nf)
    var queries = read_f32(queries_address, nq * nf)
    var indptr = List[Int32](length=nq + 1, fill=Int32(0))
    if ap[unsafe_offset=0] != Int32(0) or Int(ap[unsafe_offset=nq]) != cap:
        raise Error(
            "radius_neighbors_fill: indptr must start at zero and end at"
            " nnz_capacity; call radius_neighbors_count first"
        )
    for q in range(nq):
        if ap[unsafe_offset=q + 1] < ap[unsafe_offset=q]:
            raise Error("radius_neighbors_fill: indptr must be nondecreasing")
        indptr[q] = ap[unsafe_offset=q]
    indptr[nq] = ap[unsafe_offset=nq]
    var cols = List[Int32](length=cap, fill=Int32(0))
    var dists = List[Float32](length=cap, fill=Float32(0.0))
    var actual_counts = List[Int32](length=nq, fill=Int32(0))
    if covers != 0 and sq:
        var cover = HostBallCover(index, ni, nf, mtr, marg, covers if covers > 1 else 0, covers > 1)
        cover_radius_run(cover, queries, nq, rad, rebind[_I32P](actual_counts.unsafe_ptr()), rebind[_I32P](indptr.unsafe_ptr()),
                         rebind[_I32P](cols.unsafe_ptr()), rebind[_F32P](dists.unsafe_ptr()), True)
    else:
        host_rbc_radius_fill_rows(
            index, ni, queries, nq, nf, rad, sq, mtr, marg,
            indptr, actual_counts, cols, dists,
        )
    for q in range(nq):
        var expected = Int(indptr[q + 1] - indptr[q])
        var actual = Int(actual_counts[q])
        nnz += actual
        if actual != expected:
            raise Error(
                "radius_neighbors_fill: query row " + String(q)
                + " changed from " + String(expected) + " to "
                + String(actual) + " edges between the count and fill calls."
                " Re-run radius_neighbors_count against the arrays this call"
                " was given rather than returning a stale CSR layout."
            )
    if nnz > 0:
        var xp = i32_ptr(idx_address)
        var dp = f32_ptr(dist_address)
        for p in range(nnz):
            xp[unsafe_offset=p] = cols[p]
            dp[unsafe_offset=p] = dists[p]
    for q in range(nq + 1):
        ap[unsafe_offset=q] = indptr[q]
    return nnz


def rbc_knn_search_host(
    index_address: Int,
    queries_address: Int,
    xp: _I32P,
    dp: _F32P,
    ni: Int,
    nq: Int,
    nf: Int,
    kk: Int,
    mtr: Int,
    marg: Float32,
) raises -> Int:
    """EXACT k-NN on the host by a random ball cover, under its metric table
    and total order: `nq * kk` int32 indices and float32 TRUE distances.
    Returns how many distances to rows it computed."""
    radius_check_shapes(ni, nq, nf, Float32(1.0), "rbc_knn_search")
    rbc_validate_metric(mtr, marg)
    if kk < 1:
        raise Error("rbc_knn_search: k must be at least 1, got " + String(kk))
    if kk > ni:
        raise Error(
            "rbc_knn_search: k = "
            + String(kk)
            + " exceeds the "
            + String(ni)
            + " points in the index. Refused rather than padded: a padded"
            " answer is indistinguishable from a complete one."
        )
    if kk > RBC_KNN_MAX_K:
        raise Error(
            "rbc_knn_search: k = "
            + String(kk)
            + " exceeds RBC_KNN_MAX_K = "
            + String(RBC_KNN_MAX_K)
            + ". Use knn_search, whose selector is sized per launch."
        )
    var index = read_f32(index_address, ni * nf)
    var queries = read_f32(queries_address, nq * nf)
    var out_idx = List[Int32](length=nq * kk, fill=Int32(-1))
    var out_dist = List[Float32](length=nq * kk, fill=Float32(0.0))
    var cover = HostBallCover(index, ni, nf, mtr, marg)
    var made = cover_knn_run(cover, queries, nq, kk, rebind[_I32P](out_idx.unsafe_ptr()), rebind[_F32P](out_dist.unsafe_ptr()))
    for i in range(nq * kk):
        xp[unsafe_offset=i] = out_idx[i]
        dp[unsafe_offset=i] = out_dist[i]
    return made
