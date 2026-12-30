# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`SpectralClustering.predict` on the device (lane/spectral-predict,
2026-09-15; DEVIATION 2860, new capability).

The rule, its reference (Bengio et al., NIPS 2003; Fowlkes et al., TPAMI
2004), its threshold and its tie rules are stated once, in
`spectral/host/spectral_predict_host.mojo`, which is also the CPU spelling.
This file runs steps 1 to 4 on the device: the fit's own `knn_search` for
the nearest-neighbors affinity, the slots (one thread per query sorts its k
neighbor indices, or takes them from the caller's distances; the dense
affinity and the 'rbf' one are one thread per cell), one
`nystrom_kernel` thread per query (the degree fold, the square root and the
projection, each fold over the slots in ascending slot order seeded `+0.0`),
then `kmeans_predict_device`, the fit's final assignment pass. `mu` is the
k-sized `spectral_predict_mu`. No fold crosses queries, so a row's label
does not depend on the batch. The refusals keep the host's order and
wording: `mu` first, then the slots (the first offending query, found by an
integer `Atomic.min`, read once before the assignment).
"""

from std.atomic import Atomic
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext

from spectral.lap_cells import lap_sqrt_one
from checks.numerics import (
    ftz,
    identical_div,
    identical_mul,
    identical_mul_add,
    identical_sqrt,
)
from cluster.kmeans_ivf_seam import spectral_kmeans_assign  # the cluster unit's kernels, once per predict
from cluster.impl.kmeans_params import METRIC_L2_EXPANDED
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_store_into  # lane w1144: THE LABELS THERE
from neighbors.seam_knn import seam_knn_search, seam_knn_search_slot_queries  # the nbr stack's entry (split build)
from spectral.checks.device_io import download_f32, download_i32, upload_f32
from spectral.impl.labels_device import IDN_SPECTRAL_LABELS_DEVICE, download_labels_i32
from spectral.impl.spectral_predict_common import (
    SPECTRAL_AFFINITY_NEAREST_NEIGHBORS,
    SPECTRAL_AFFINITY_PRECOMPUTED_NEIGHBORS,
    SPECTRAL_AFFINITY_RBF,
    SPECTRAL_PREDICT_ONE_WAY_EDGE,
    SpectralPrediction,
    SpectralPredictionState,
    spectral_affinity_refused,
    spectral_distance_refusal,
    spectral_distance_slots,
    spectral_predict_check_state,
    spectral_predict_mu,
    spectral_predict_validate,
    spectral_scale_of,
)
from kernel_methods.kernel_cells import rbf_rows_cell  # the fit's own cell (spectral/impl/rbf_affinity_device.mojo)

comptime SPECTRAL_PREDICT_TPB = 64
comptime _SP_NONE = Int32(0x7FFFFFFF)


def spectral_slots_knn_kernel(
    idx: MutPointer[UInt32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    vals: MutPointer[Float32, MutAnyOrigin],
    bad: MutPointer[Int32, MutAnyOrigin],
    n_train_in: Int32,
    k_in: Int32,
    nq_in: Int32,
):
    """`spectral_slots_from_knn` for query `q`: its k neighbor indices in
    ascending order (the same insertion sort on distinct integers), every
    value the one-way edge weight. An index past the training rows folds `q`
    into `bad` (integer min: the first such query)."""
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if q >= Int(nq_in):
        return
    var k = Int(k_in)
    var base = q * k
    for s in range(k):
        var j = idx.unsafe_load(base + s)
        if Int(j) >= Int(n_train_in):
            _ = Atomic.min(bad, Int32(q))
        var v = Int32(j)
        var pos = s
        while pos > 0 and cols.unsafe_load(base + pos - 1) > v:
            cols.unsafe_store(base + pos, cols.unsafe_load(base + pos - 1))
            pos -= 1
        cols.unsafe_store(base + pos, v)
        vals.unsafe_store(base + s, SPECTRAL_PREDICT_ONE_WAY_EDGE)


def spectral_slots_dense_kernel(
    affinity: MutPointer[Float32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    bad: MutPointer[Int32, MutAnyOrigin],
    n_train_in: Int32,
    nq_in: Int32,
):
    """`spectral_slots_from_dense`, one thread per cell `(q, j)`: slot `j`
    is training row `j` (the values are the affinity itself); a refused
    value (`spectral_affinity_refused`, a bit test) folds `q` into `bad`."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var w = Int(n_train_in)
    if i >= Int(nq_in) * w:
        return
    var q = i // w
    var j = i - q * w
    if spectral_affinity_refused(affinity.unsafe_load(i)):
        _ = Atomic.min(bad, Int32(q))
    cols.unsafe_store(i, Int32(j))


def spectral_slots_rbf_kernel(
    queries: MutPointer[Float32, MutAnyOrigin],
    rows: MutPointer[Float32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    vals: MutPointer[Float32, MutAnyOrigin],
    n_train_in: Int32,
    d_in: Int32,
    nq_in: Int32,
    scale: Float32,
):
    """`spectral_slots_from_rbf`, one thread per cell `(q, j)`: slot `j` is training row `j` with the fit's own 'rbf'
    cell of the two rows (spectral/impl/rbf_affinity_device.mojo)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var w = Int(n_train_in)
    if i >= Int(nq_in) * w:
        return
    var q = i // w
    var j = i - q * w
    var d = Int(d_in)
    vals.unsafe_store(i, rbf_rows_cell(queries, q * d, rows, j * d, d, scale))
    cols.unsafe_store(i, Int32(j))


def spectral_slots_distances_kernel(
    distances: MutPointer[Float32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    vals: MutPointer[Float32, MutAnyOrigin],
    bad: MutPointer[Int32, MutAnyOrigin],
    n_train_in: Int32,
    k_in: Int32,
    nq_in: Int32,
):
    """`spectral_slots_from_distances`, one thread per query: `spectral_distance_slots`, the host's body; a refused
    distance folds the query into `bad`."""
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if q >= Int(nq_in):
        return
    if spectral_distance_slots(distances, q, Int(n_train_in), Int(k_in), cols, vals) >= 0:
        _ = Atomic.min(bad, Int32(q))


def nystrom_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    vals: MutPointer[Float32, MutAnyOrigin],
    diag: MutPointer[Float32, MutAnyOrigin],
    vecs: MutPointer[Float32, MutAnyOrigin],
    mu: MutPointer[Float32, MutAnyOrigin],
    width_in: Int32,
    k_in: Int32,
    nq_in: Int32,
):
    """Steps 2 and 3 for query `q` (`host_spectral_nystrom`, statement for
    statement). `vecs` is `n_train x k` row-major; `dst` `n_queries x k`."""
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if q >= Int(nq_in):
        return
    var w = Int(width_in)
    var k = Int(k_in)
    var deg = Float32(0.0)
    for s in range(w):
        if cols.unsafe_load(q * w + s) >= Int32(0):
            deg = ftz(deg + vals.unsafe_load(q * w + s))
    var sd = lap_sqrt_one[DType.float32](deg)  # the Laplacian's one body (spectral/lap_cells.mojo, lane w530-t7)
    for c in range(k):
        var acc = Float32(0.0)
        for s in range(w):
            var j = Int(cols.unsafe_load(q * w + s))
            if j >= 0:
                var kt = identical_div(
                    vals.unsafe_load(q * w + s), identical_mul(sd, diag.unsafe_load(j))
                )
                acc = ftz(identical_mul_add(kt, vecs.unsafe_load(j * k + c), acc))
        dst.unsafe_store(q * k + c, identical_div(identical_div(acc, mu.unsafe_load(c)), sd))


def spectral_predict_device(
    ctx: DeviceContext,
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
    """`host_spectral_predict` on the device (module docstring): the fitted
    state uploaded for this call, then `spectral_predict_run`."""
    spectral_predict_validate(
        n_train, n_queries, n_features, n_components, n_clusters, n_neighbors, affinity
    )
    spectral_predict_check_state(state, n_train, n_components, n_clusters)
    var mu = spectral_predict_mu(state.eigenvalues)
    # Lane ne1-a-cluster-spectral (N326): the four fitted uploads moved ahead
    # of the slot step so a resident copy (spectral/impl/spectral_predict_resident.mojo)
    # runs the same `spectral_predict_run`; only the enqueue order of copies
    # changed, every kernel reads the same bytes.
    var d_diag = upload_f32(ctx, state.diag)
    var d_vecs = upload_f32(ctx, state.eigenvectors)
    var d_mu = upload_f32(ctx, mu)
    var d_cent = upload_f32(ctx, state.centroids)
    var out = spectral_predict_run(
        ctx, input, train_x, n_train, n_queries, n_features, n_components, n_clusters, n_neighbors, affinity,
        d_diag, d_vecs, d_mu, d_cent,
    )
    _ = d_diag^
    _ = d_vecs^
    _ = d_mu^
    _ = d_cent^
    return out^


def spectral_predict_run(
    ctx: DeviceContext,
    input: List[Float32],
    train_x: List[Float32],
    n_train: Int,
    n_queries: Int,
    n_features: Int,
    n_components: Int,
    n_clusters: Int,
    n_neighbors: Int,
    affinity: Int,
    # `mut` (never written): `nystrom_kernel` declares mutable pointers, and
    # `unsafe_ptr()` of a read-only argument is an immutable one, which
    # `enqueue_function` refuses. Both callers pass their own handle copies.
    mut d_diag: DeviceBuffer[DType.float32],
    mut d_vecs: DeviceBuffer[DType.float32],
    mut d_mu: DeviceBuffer[DType.float32],
    mut d_cent: DeviceBuffer[DType.float32],
    train_rows: Optional[DeviceBuffer[DType.float32]] = None,
    query_rows: Optional[DeviceBuffer[DType.float32]] = None,
    labels_there: Int = 0,
    embedding_home: Bool = True,
) raises -> SpectralPrediction:
    """Steps 1 to 4 (module docstring) over the fitted state already on the
    device: `d_diag` (n_train), `d_vecs` (n_train x k), `d_mu` (k, from
    `spectral_predict_mu`) and `d_cent` (n_clusters x k). The caller has
    validated the shapes and the state.

    THE SLOT FORM (lane vdf-scope-cluster8, 2026-11-24; nearest-neighbors
    affinity): `train_rows` holds the training rows ON THE DEVICE (at least
    n_train x n_features float32 on `ctx`; `train_x` is then not read) and
    `query_rows`, when given, the queries there too (`input` is then not
    read); host queries beside device training rows are uploaded once. The
    search is `knn_search_slot_queries`, `knn_search`'s own body on the same
    words (the index and queries copied device to device instead of from the
    host), so the neighbor indices and every later step are the same.

    THE LABELS THERE (lane w1144): `labels_there`, a slot's negative word: the labels are left in it, device to device, and
    the answer's list of them is empty; `embedding_home` False: the extended embedding is not read home either."""
    var k = n_components
    comptime tpb = SPECTRAL_PREDICT_TPB
    var qgrid = (n_queries + tpb - 1) // tpb
    var bad = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill[DType.int32](ctx, bad, _SP_NONE)
    var width: Int
    var d_cols: DeviceBuffer[DType.int32]
    var d_vals: DeviceBuffer[DType.float32]
    var h_idx = ctx.enqueue_create_host_buffer[DType.uint32](1)
    if affinity == SPECTRAL_AFFINITY_NEAREST_NEIGHBORS:
        var device_train = Bool(train_rows)
        var device_query = Bool(query_rows)
        if (not device_query and len(input) < n_queries * n_features) or (
                not device_train and len(train_x) < n_train * n_features):
            raise Error("spectral_predict: a buffer is shorter than its shape; refused by name")
        # The fit's own search, reading the caller's rows where they are.
        var nnz = n_queries * n_neighbors
        var h_dist = ctx.enqueue_create_host_buffer[DType.float32](nnz)
        h_idx = ctx.enqueue_create_host_buffer[DType.uint32](nnz)
        ctx.synchronize()
        if device_train or device_query:
            # THE SLOT FORM (docstring): the training rows and the queries on the device, each a slot or its one upload
            # (lane w833: a hand-off slot's queries beside host training rows, uploaded as `knn_search` uploads them).
            var d_train = train_rows.value().copy() if device_train else upload_f32(ctx, train_x)
            var d_query: DeviceBuffer[DType.float32]
            if device_query:
                d_query = query_rows.value().copy()
            else:
                d_query = upload_f32(ctx, input)
            _ = seam_knn_search_slot_queries(
                ctx,
                d_train,
                n_train,
                d_query,
                n_queries,
                n_features,
                n_neighbors,
                MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(h_dist.unsafe_ptr())),
                MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(h_idx.unsafe_ptr())),
            )
            ctx.synchronize()
            _ = d_query^  # both device copies outlive the search's launches
            _ = d_train^
        else:
            _ = seam_knn_search(
                ctx,
                MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(train_x.unsafe_ptr())),
                n_train,
                MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(input.unsafe_ptr())),
                n_queries,
                n_features,
                n_neighbors,
                h_dist.unsafe_ptr(),
                h_idx.unsafe_ptr(),
                True,
            )
        var d_idx = ctx.enqueue_create_buffer[DType.uint32](nnz)
        ctx.enqueue_copy(dst_buf=d_idx, src_ptr=h_idx.unsafe_ptr())
        width = n_neighbors
        d_cols = ctx.enqueue_create_buffer[DType.int32](nnz)
        d_vals = ctx.enqueue_create_buffer[DType.float32](nnz)
        ctx.enqueue_function[spectral_slots_knn_kernel](
            d_idx.unsafe_ptr(),
            d_cols.unsafe_ptr(),
            d_vals.unsafe_ptr(),
            bad.unsafe_ptr(),
            Int32(n_train),
            Int32(n_neighbors),
            Int32(n_queries),
            grid_dim=(qgrid, 1, 1),
            block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
        _ = d_idx^
        _ = h_dist^
    elif affinity == SPECTRAL_AFFINITY_RBF:
        # (lane w1087) every row of the two sets by the other, where they lie: a slot, the kept copy, or one upload
        if (not query_rows and len(input) < n_queries * n_features) or (
                not train_rows and len(train_x) < n_train * n_features):
            raise Error("spectral_predict: a buffer is shorter than its shape; refused by name")
        var d_train = train_rows.value().copy() if train_rows else upload_f32(ctx, train_x)
        var d_query = query_rows.value().copy() if query_rows else upload_f32(ctx, input)
        var cells = n_queries * n_train
        width = n_train
        d_cols = ctx.enqueue_create_buffer[DType.int32](cells)
        d_vals = ctx.enqueue_create_buffer[DType.float32](cells)
        ctx.enqueue_function[spectral_slots_rbf_kernel](
            d_query.unsafe_ptr(),
            d_train.unsafe_ptr(),
            d_cols.unsafe_ptr(),
            d_vals.unsafe_ptr(),
            Int32(n_train),
            Int32(n_features),
            Int32(n_queries),
            spectral_scale_of(n_neighbors),
            grid_dim=((cells + tpb - 1) // tpb, 1, 1),
            block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
        _ = d_query^  # both outlive the launch that reads them
        _ = d_train^
    elif affinity == SPECTRAL_AFFINITY_PRECOMPUTED_NEIGHBORS:
        # (lane w1087) the caller's distances, in a slot or uploaded once
        if (len(query_rows.value()) if query_rows else len(input)) < n_queries * n_train:
            raise Error("spectral_predict: a buffer is shorter than its shape; refused by name")
        var d_dist = query_rows.value().copy() if query_rows else upload_f32(ctx, input)
        width = n_neighbors
        d_cols = ctx.enqueue_create_buffer[DType.int32](n_queries * width)
        d_vals = ctx.enqueue_create_buffer[DType.float32](n_queries * width)
        ctx.enqueue_function[spectral_slots_distances_kernel](
            d_dist.unsafe_ptr(),
            d_cols.unsafe_ptr(),
            d_vals.unsafe_ptr(),
            bad.unsafe_ptr(),
            Int32(n_train),
            Int32(width),
            Int32(n_queries),
            grid_dim=(qgrid, 1, 1),
            block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
        _ = d_dist^
    else:
        var cells = n_queries * n_train
        if (len(query_rows.value()) if query_rows else len(input)) < cells:
            raise Error("spectral_predict: a buffer is shorter than its shape; refused by name")
        width = n_train
        d_vals = ctx.enqueue_create_buffer[DType.float32](cells)
        if query_rows:  # the affinity in a slot (lane w833)
            ctx.enqueue_copy(dst_buf=d_vals, src_buf=query_rows.value().create_sub_buffer[DType.float32](0, cells))
        else:
            ctx.enqueue_copy(dst_buf=d_vals, src_ptr=input.unsafe_ptr())
        d_cols = ctx.enqueue_create_buffer[DType.int32](cells)
        ctx.enqueue_function[spectral_slots_dense_kernel](
            d_vals.unsafe_ptr(),
            d_cols.unsafe_ptr(),
            bad.unsafe_ptr(),
            Int32(n_train),
            Int32(n_queries),
            grid_dim=((cells + tpb - 1) // tpb, 1, 1),
            block_dim=(tpb, 1, 1),
        )
    var d_out = ctx.enqueue_create_buffer[DType.float32](n_queries * k)
    var d_labels = ctx.enqueue_create_buffer[DType.uint32](n_queries)
    ctx.enqueue_function[nystrom_kernel](
        d_out.unsafe_ptr(),
        d_cols.unsafe_ptr(),
        d_vals.unsafe_ptr(),
        d_diag.unsafe_ptr(),
        d_vecs.unsafe_ptr(),
        d_mu.unsafe_ptr(),
        Int32(width),
        Int32(k),
        Int32(n_queries),
        grid_dim=(qgrid, 1, 1),
        block_dim=(tpb, 1, 1),
    )
    # The slot refusal (the first offending query), before the assignment.
    var first_bad = download_i32(ctx, bad, 1)[0]
    if first_bad != _SP_NONE:
        _spectral_refuse_slots(
            Int(first_bad), affinity, input, h_idx.unsafe_ptr(), n_train, n_neighbors
        )
    spectral_kmeans_assign(
        ctx, d_out, n_queries, k, n_clusters, d_cent, d_labels, METRIC_L2_EXPANDED
    )
    var emb = List[Float32]()
    if embedding_home:
        emb = download_f32(ctx, d_out, n_queries * k)
    if labels_there < 0:
        # (a label is below n_clusters: the uint32 words are the int32 codes)
        fold_x_store_into(ctx, labels_there, d_labels, n_queries)  # (waits: the buffers below outlive every launch)
        _ = bad^
        _ = h_idx^
        _ = d_cols^
        _ = d_vals^
        _ = d_out^
        _ = d_labels^
        return SpectralPrediction(List[Int32](), emb^)
    var u_labels = List[UInt32]()
    var labels = List[Int32]()
    comptime if IDN_SPECTRAL_LABELS_DEVICE:
        labels = download_labels_i32(ctx, d_labels, n_queries)
    else:
        u_labels = List[UInt32](length=n_queries, fill=UInt32(0))
        ctx.enqueue_copy(dst_ptr=u_labels.unsafe_ptr(), src_buf=d_labels)
        ctx.synchronize()
    _ = bad^
    _ = h_idx^
    _ = d_cols^
    _ = d_vals^
    _ = d_out^
    _ = d_labels^
    comptime if not IDN_SPECTRAL_LABELS_DEVICE:
        labels = List[Int32](capacity=n_queries)
        for i in range(n_queries):
            labels.append(Int32(u_labels[i]))
    return SpectralPrediction(labels^, emb^)


def _spectral_refuse_slots(
    q: Int,
    affinity: Int,
    input: List[Float32],
    h_idx: MutPointer[UInt32, MutUntrackedOrigin],
    n_train: Int,
    n_neighbors: Int,
) raises:
    """The host's slot refusal for query `q`, in its wording: only the
    offending query's own row is read (the error path); queries in a slot
    (`input` empty) are refused by their number alone."""
    if affinity == SPECTRAL_AFFINITY_NEAREST_NEIGHBORS:
        for s in range(n_neighbors):
            var j = h_idx[unsafe_offset=q * n_neighbors + s]
            if Int(j) >= n_train:
                raise Error(
                    "spectral_predict: the k-NN search returned training index " + String(j)
                    + " for n_train=" + String(n_train) + "; refused by name"
                )
    else:
        for j in range(n_train if len(input) >= (q + 1) * n_train else 0):
            if spectral_affinity_refused(input[q * n_train + j]):
                if affinity == SPECTRAL_AFFINITY_PRECOMPUTED_NEIGHBORS:
                    raise Error(spectral_distance_refusal(q, j))
                raise Error(
                    "spectral_predict: the affinity to the training rows has a non-finite or"
                    " negative value at (" + String(q) + ", " + String(j) + "); refused by name"
                )
    raise Error("spectral_predict: query " + String(q) + " was refused by its slots")
