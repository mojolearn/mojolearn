# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""`SpectralClustering.predict` on the host, and the pieces the device pass
shares with it (lane/spectral-predict, 2026-09-15; DEVIATION 2860).

NEW CAPABILITY. Neither cuML nor scikit-learn labels a new row under a
fitted SpectralClustering. The rule is the Nystrom out-of-sample extension
of Bengio, Paiement, Vincent, Delalleau, Le Roux and Ouimet, "Out-of-Sample
Extensions for LLE, Isomap, MDS, Eigenmaps, and Spectral Clustering" (NIPS
2003), section 3 (spectral clustering), with Fowlkes, Belongie, Chung and
Malik, "Spectral Grouping Using the Nystrom Method" (TPAMI 2004), followed
by the fit's own k-means assignment. The device spelling is
`spectral/impl/spectral_predict.mojo`; the core verify
(core/schema/verify_lanes*.json; the old `tools/identity_break.py`'s infer and
batch parts are at 838ad63a2e) holds the two to the same bytes.

WHAT THE FIT KEEPS (`SpectralPredictionState`, filled by the `_keep` fit
entries only when `prediction_data=True`, COPIES of values the fit already
computes and nothing recomputed):

    eigenvalues   `k` Ritz values `theta_c` of the NEGATED normalized
                  Laplacian, in EMBEDDING column order (the reversed
                  gather's order)
    eigenvectors  `n_train x k` row-major unit Ritz vectors BEFORE the
                  division by the degree scaling, embedding column order
    diag          `n_train` `sqrt(degree)` with zeros replaced by ones, the
                  vector the fit divides by
    centroids     `n_clusters x k` the fit's final k-means centroids

THE RULE, for a query row `q` with affinity slots `(j_s, a_s)`:

 1. Affinity. `affinity='nearest_neighbors'`: the identical k-NN of `q`
    against the training rows (`knn_search` at L2SqrtExpanded, the fit's own
    search) at `k = n_neighbors`; each neighbor gets `a = 0.5`, the value
    the fit's symmetrization `0.5 * (a_ij + a_ji)` gives a one-directional
    edge, because a new row has no reverse edges; the training degrees are
    NOT changed. The slots are the neighbors in ascending training index.
    `affinity='precomputed'`: the caller's `(n_queries, n_train)` affinity,
    slot `j` for every training row `j`, in ascending `j`.
    `affinity='rbf'` (lane w1087): the fit's own cell `exp(-gamma ||q -
    x_j||^2)` for every training row `j`, in ascending `j`; another kernel's
    name (lane w1289): that kernel's cell in its place, never negative.
    `affinity='precomputed_nearest_neighbors'` (lane w1087): the caller's
    `(n_queries, n_train)` distances; the `n_neighbors` smallest, a tie to the
    lower index, are the neighbors, as in the fit's own graph, and each gets
    the one-directional edge's 0.5 as for 'nearest_neighbors'.
 2. Degree. `d_q = ftz(d_q + a_s)` over the slots in order, seeded `+0.0`
    (the fit's per-row ascending degree fold); `s_q = ftz(identical_sqrt(
    d_q))`, and `1.0` where that is zero (the fit's zero-to-one rule).
 3. Nystrom. For each embedding column `c`, `mu_c = ftz(1.0 + theta_c)` is
    the normalized affinity's eigenvalue. Then
        acc = ftz(identical_mul_add(identical_div(a_s,
                  identical_mul(s_q, diag[j_s])), u_c[j_s], acc))
    over the slots in order, seeded `+0.0`, and
        e_c(q) = identical_div(identical_div(acc, mu_c), s_q)
    which is Bengio et al.'s `(1 / lambda_k) sum_i Ktilde(x, x_i) v_k[i]`
    followed by the fit's own row scaling (the division by the degree
    scaling, `divide_rows_kernel`).
 4. Assignment. `kmeans_predict` at `METRIC_L2_EXPANDED` against the fit's
    centroids: the fit's final assignment pass, ties to the lowest centroid
    index.

THE THRESHOLD. Nothing is dropped: the clustering fit keeps every column
(`drop_first = false`), the trivial one included (its `mu` is near 1). A
column whose `|mu_c|` is below `SPECTRAL_PREDICT_MIN_ABS_EIGENVALUE` (or is
NaN) would amplify the projection by more than `1 / threshold`, so predict
REFUSES BY NAME, naming the column and the value. The test is on the
float32 `mu_c` above, computed on the host by both bindings.

ON THE TRAINING ROWS the rule reproduces `embedding_` only in exact
arithmetic and only for the fit's own graph: a training row asked as a query
sees itself as a neighbor at `0.5` (the fit gave it `1.0` on the diagonal,
which the normalized Laplacian then sets aside), no reverse edges, and the
Lanczos pairs satisfy the eigen-equation only to `eigen_tol`. So
`predict(X_train) == labels_` is MEASURED, not promised
(`bench/results/identity_break/2026-09-15_spectral-predict/`).

THE FAULT ARM (spectral/checks/sabotage/w1084e_spectral_predict_host.patch)
negates embedding column 1 of every query (column 0 when `k == 1`), a value
and not an order. Column 0 is the trivial column: constant after the degree
division, so negating it moves every query equally far from every centroid
and no label (measured inert on 18 cells before this arm moved to column 1).
"""
from spectral.lap_cells import lap_sqrt_one
from checks.numerics import (
    ftz,
    identical_div,
    identical_mul,
    identical_mul_add,
    identical_sqrt,
)
from cluster.host.kmeans_oracle import METRIC_L2_EXPANDED, host_kmeans_predict
from neighbors.knn_host_words import KNN_HOST_METRIC_FROM_IS_SQRT
from neighbors.seam_knn import seam_host_knn_search  # the nbr stack's whole host search (seam 500), once per search


from spectral.impl.spectral_predict_common import (
    SPECTRAL_AFFINITY_NEAREST_NEIGHBORS,
    SPECTRAL_AFFINITY_PRECOMPUTED,
    SPECTRAL_AFFINITY_PRECOMPUTED_NEIGHBORS,
    SPECTRAL_PREDICT_MIN_ABS_EIGENVALUE,
    SPECTRAL_PREDICT_ONE_WAY_EDGE,
    SpectralKernel,
    SpectralPrediction,
    SpectralPredictionState,
    spectral_affinity_refused,
    spectral_distance_refusal,
    spectral_distance_slots,
    spectral_is_kernel,
    spectral_kernel_can_be_negative,
    spectral_kernel_negative,
    spectral_kernel_of,
    spectral_predict_check_state,
    spectral_predict_mu,
    spectral_predict_validate,
    spectral_reads_rows,
)
from core.family_cast_impl import family_min_f32
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from spectral.spectral_affinity_plan import spectral_kernel_rows_host

comptime _F32U = MutPointer[Float32, MutUntrackedOrigin]


@fieldwise_init
struct SpectralSlots(Movable):
    """`width` slots per query: `cols` a training row index or -1 (empty),
    `vals` the affinity. Row-major `n_queries x width`."""

    var width: Int
    var cols: List[Int32]
    var vals: List[Float32]


def spectral_keep_embedding_order(
    ritz: List[Float32],
    ritz_vectors: List[Float32],
    k: Int,
    n: Int,
    mut state: SpectralPredictionState,
):
    """The reversed gather of `compute_eigenpairs` applied to the Ritz values
    and the undivided Ritz vectors: embedding column `c` is Lanczos column
    `k - 1 - c`. A copy in a different order; no arithmetic."""
    state.eigenvalues = List[Float32](capacity=k)
    for c in range(k):
        state.eigenvalues.append(ritz[k - 1 - c])
    state.eigenvectors = List[Float32](capacity=n * k)
    for p in range(n):
        for c in range(k):
            state.eigenvectors.append(ritz_vectors[(k - 1 - c) * n + p])


def spectral_slots_from_knn(idx: List[UInt32], n_queries: Int, k: Int) -> SpectralSlots:
    """Each query's k neighbor indices sorted ascending (an insertion sort
    on distinct integers), every value the one-way edge weight."""
    var cols = List[Int32](capacity=n_queries * k)
    var vals = List[Float32](capacity=n_queries * k)
    for q in range(n_queries):
        var row = List[Int32](capacity=k)
        for s in range(k):
            var v = Int32(idx[q * k + s])
            var pos = len(row)
            row.append(v)
            while pos > 0 and row[pos - 1] > v:
                row[pos] = row[pos - 1]
                pos -= 1
            row[pos] = v
        for s in range(k):
            cols.append(row[s])
            vals.append(SPECTRAL_PREDICT_ONE_WAY_EDGE)
    return SpectralSlots(k, cols^, vals^)


def spectral_slots_from_dense(affinity: List[Float32], n_queries: Int, n_train: Int) raises -> SpectralSlots:
    """Slot `j` of query `q` is training row `j` with `affinity[q, j]`. A
    non-finite or negative affinity is refused by name, as the fit refuses
    one (a negative degree has a NaN square root)."""
    var cols = List[Int32](capacity=n_queries * n_train)
    var vals = List[Float32](capacity=n_queries * n_train)
    for q in range(n_queries):
        for j in range(n_train):
            var v = affinity[q * n_train + j]
            if spectral_affinity_refused(v):
                raise Error(
                    "spectral_predict: the affinity to the training rows has a non-finite or"
                    " negative value at (" + String(q) + ", " + String(j) + "); refused by name"
                )
            cols.append(Int32(j))
            vals.append(v)
    return SpectralSlots(n_train, cols^, vals^)


def spectral_slots_from_kernel(
    input: List[Float32], train_x: List[Float32], n_queries: Int, n_train: Int, n_features: Int, kernel: SpectralKernel
) raises -> SpectralSlots:
    """Slot `j` of query `q` is training row `j` with the fit's own kernel cell of the two rows
    (spectral/spectral_affinity_plan.mojo `spectral_kernel_rows_host`, over the host's cores). A kernel that can be
    negative is refused where it is, in the fit's words (one pass, those kernels' alone)."""
    var cells = n_queries * n_train
    var vals = List[Float32](length=cells, fill=Float32(0.0))
    spectral_kernel_rows_host(Int(input.unsafe_ptr()), n_queries, Int(train_x.unsafe_ptr()), n_train, n_features, kernel,
                              Int(vals.unsafe_ptr()))
    if spectral_kernel_can_be_negative(kernel.kind):
        var at = _F32U(unsafe_from_address=Int(vals.unsafe_ptr()))
        if family_min_f32(at, cells) < Float32(0.0) or not host_all_finite_f32(at, cells):
            raise Error("mojolearn SpectralClustering.predict: " + spectral_kernel_negative())
    _ = len(input)  # read through their addresses by the tasks above
    _ = len(train_x)
    var cols = List[Int32](length=cells, fill=Int32(0))
    var cols_at = Int(cols.unsafe_ptr())

    def numbered(q: Int) {imm cols_at, imm n_train}:
        var row = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=cols_at + 4 * q * n_train)
        for j in range(n_train):  # one query's slots
            row.unsafe_store(j, Int32(j))

    host_parallelize(numbered, n_queries, cells)
    return SpectralSlots(n_train, cols^, vals^)


def spectral_slots_from_distances(distances: List[Float32], n_queries: Int, n_train: Int, k: Int) raises -> SpectralSlots:
    """The k nearest training rows of each query by the caller's distances (`spectral_distance_slots`, the device's body),
    queries across the host's cores. A distance refused is named, the first query's first."""
    var cols = List[Int32](length=n_queries * k, fill=Int32(-1))
    var vals = List[Float32](length=n_queries * k, fill=Float32(0.0))
    var bad = List[Int](length=n_queries, fill=-1)
    var from_at = Int(distances.unsafe_ptr())
    var cols_at = Int(cols.unsafe_ptr())
    var vals_at = Int(vals.unsafe_ptr())
    var bad_at = Int(bad.unsafe_ptr())

    def query(q: Int) {imm from_at, imm cols_at, imm vals_at, imm bad_at, imm n_train, imm k}:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at)[unsafe_offset=q] = spectral_distance_slots(
            MutPointer[Float32, MutAnyOrigin](unsafe_from_address=from_at), q, n_train, k,
            MutPointer[Int32, MutAnyOrigin](unsafe_from_address=cols_at),
            MutPointer[Float32, MutAnyOrigin](unsafe_from_address=vals_at))

    host_parallelize(query, n_queries, n_queries * n_train)
    _ = len(distances)  # read through its address by the tasks above
    for q in range(n_queries):
        if bad[q] >= 0:
            raise Error(spectral_distance_refusal(q, bad[q]))
    return SpectralSlots(k, cols^, vals^)


def host_spectral_nystrom(
    slots: SpectralSlots,
    n_queries: Int,
    state: SpectralPredictionState,
    mu: List[Float32],
    k: Int,
) -> List[Float32]:
    """Steps 2 and 3 of the rule, one query at a time. Row-major
    `n_queries x k`."""
    var w = slots.width
    var out = List[Float32](length=n_queries * k, fill=Float32(0.0))
    for q in range(n_queries):
        var deg = Float32(0.0)
        for s in range(w):
            if slots.cols[q * w + s] >= 0:
                deg = ftz(deg + slots.vals[q * w + s])
        var sd = lap_sqrt_one[DType.float32](deg)  # the Laplacian's one body (spectral/lap_cells.mojo, lane w530-t7)
        for c in range(k):
            var acc = Float32(0.0)
            for s in range(w):
                var j = Int(slots.cols[q * w + s])
                if j >= 0:
                    var kt = identical_div(
                        slots.vals[q * w + s], identical_mul(sd, state.diag[j])
                    )
                    acc = ftz(identical_mul_add(kt, state.eigenvectors[j * k + c], acc))
            var e = identical_div(identical_div(acc, mu[c]), sd)
            out[q * k + c] = e
    return out^


def host_spectral_predict(
    input: List[Float32],
    train_x: List[Float32],
    n_train: Int,
    n_queries: Int,
    n_features: Int,
    n_components: Int,
    n_clusters: Int,
    n_neighbors: Int,
    affinity: Int,
    state: SpectralPredictionState,
) raises -> SpectralPrediction:
    """The whole rule on the host. `input` is the queries (`n_queries x
    n_features`), or the precomputed affinity or distances (`n_queries x
    n_train`); `train_x` is the training rows for nearest_neighbors and rbf
    and unread otherwise."""
    spectral_predict_validate(
        n_train, n_queries, n_features, n_components, n_clusters, n_neighbors, affinity
    )
    spectral_predict_check_state(state, n_train, n_components, n_clusters)
    var mu = spectral_predict_mu(state.eigenvalues)
    var k = n_components
    var slots: SpectralSlots
    var reads = spectral_reads_rows(affinity)
    if len(input) < n_queries * (n_features if reads else n_train) or (reads and len(train_x) < n_train * n_features):
        raise Error("spectral_predict: a buffer is shorter than its shape; refused by name")
    if affinity == SPECTRAL_AFFINITY_NEAREST_NEIGHBORS:
        var dist = List[Float32](length=n_queries * n_neighbors, fill=Float32(0.0))
        var idx = List[UInt32](length=n_queries * n_neighbors, fill=UInt32(0))
        seam_host_knn_search(
            train_x, n_train, input, n_queries, n_features, n_neighbors,
            KNN_HOST_METRIC_FROM_IS_SQRT, True, dist, idx,
        )
        slots = spectral_slots_from_knn(idx, n_queries, n_neighbors)
    elif spectral_is_kernel(affinity):
        slots = spectral_slots_from_kernel(input, train_x, n_queries, n_train, n_features,
                                           spectral_kernel_of(affinity, n_neighbors))
    elif affinity == SPECTRAL_AFFINITY_PRECOMPUTED_NEIGHBORS:
        slots = spectral_slots_from_distances(input, n_queries, n_train, n_neighbors)
    else:
        slots = spectral_slots_from_dense(input, n_queries, n_train)
    var emb = host_spectral_nystrom(slots, n_queries, state, mu, k)
    var u_labels = List[UInt32](length=n_queries, fill=UInt32(0))
    host_kmeans_predict(emb, n_queries, k, state.centroids, n_clusters, METRIC_L2_EXPANDED, u_labels)
    var labels = List[Int32](capacity=n_queries)
    for i in range(n_queries):
        labels.append(Int32(u_labels[i]))
    return SpectralPrediction(labels^, emb^)
