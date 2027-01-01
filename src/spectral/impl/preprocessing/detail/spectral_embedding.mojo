# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""cuVS `cpp/src/preprocessing/spectral/detail/spectral_embedding.cuh`
(v26.08.00, the file cuML 26.08's `ML::SpectralEmbedding::transform` reaches
through `cuvs::preprocessing::spectral_embedding::transform`), function for
function: `create_laplacian` (`:31-52`), `compute_eigenpairs` (`:54-116`),
`transform` on a COO (`:118-131`), `create_connectivity_graph` (`:133-205`)
and `transform` on a dataset (`:207-223`).

THE SEQUENCE, AND WHERE EACH PIECE LIVES
  dataset -> kNN (k = n_neighbors, L2SqrtExpanded, the point itself
             included)                        neighbors/estimator.mojo::knn_search
          -> COO (row i, col = neighbor, 1.0f)
          -> coo_symmetrize with 0.5f*(a+b)   impl/sparse/linalg/detail/symmetrize.mojo
          -> coo_sort, coo_remove_scalar(0)   impl/sparse/op/coo_ops.mojo
          -> laplacian_normalized (or the
             unnormalized one), then NEGATED  impl/sparse/linalg/detail/laplacian.mojo
          -> Lanczos, LA on -L, k pairs       impl/sparse/solver/detail/lanczos.mojo
          -> eigenvectors /= diagonal (norm)  here, `embedding_gather_kernel`
          -> columns gathered in REVERSE,
             dropping the last when drop_first the same kernel

WHY `LA` ON THE NEGATED LAPLACIAN: the Laplacian's eigenvalues are in
`[0, 2]` and the embedding wants the SMALLEST; `create_laplacian` negates
every value (`:45-49`) so the largest algebraic eigenpairs of `-L` are the
smallest of `L`. The Lanczos returns them ASCENDING, so the LAST column is
the trivial (eigenvalue `~0`) vector, and the reversed gather (`:89-115`)
puts the smallest first and, with `drop_first`, leaves the trivial one out.
cuML's Python asks for `n_components + 1` when `drop_first` is set
(`spectral_embedding.pyx:294`); this function receives THAT number in
`params.n_components`, exactly as theirs does.

THE kNN SELF-NEIGHBOR: `all_neighbors::build` searches the dataset against
itself, so each row's first neighbor is the row itself at distance 0 and
the COO carries `(i, i, 1.0)`; `compute_graph_laplacian`'s degree then
counts it and the diagonal subtracts it back (see laplacian.mojo). Ours
reaches the same through `knn_search(index = queries = dataset)`. Ties in
the k-th distance are a hazard in theirs and in ours alike (which point is
the k-th neighbor is then a selection tie-break); the fixtures are hashed so
no two distances coincide.

THE OUTPUT LAYOUT: theirs writes `embedding` COLUMN-MAJOR `n x n_out`; ours
returns ROW-MAJOR `n x n_out` (`embedding[p * n_out + c]`). A layout, not
an arithmetic; `cluster/detail/spectral.mojo` wanted row-major anyway (it
transposes theirs to get it, `spectral.cuh:47-52`).
"""

from x_decomp.cells import F32Ptr
from x_decomp.device import DevExec, absmax_scratch, launch_absmax
from core.hostptr import copy_f32
from max.gpu import block_dim, block_idx, thread_idx
from std.math import isfinite
from max.gpu.host import DeviceBuffer, DeviceContext

from core.fold_x_device import fold_x_store_into  # lane w1144: `_embedding_answer`
from core.identity_trace import IdentityTrace
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, ftz
from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from neighbors.seam_knn import seam_knn_search, seam_knn_self_search_resident  # the nbr stack's entry (split build)
from core.admitted_finite_status import enqueue_finite_word
from spectral.checks.device_io import download_u32
from spectral.checks.device_io import download_f32, upload_f32
from spectral.impl.spectral_predict_common import SpectralPredictionState
from spectral.impl.sparse.coo import CooGraph
from spectral.impl.sparse.linalg.detail.laplacian import (
    DeviceCoo,
    LAPLACIAN_TPB,
    compute_graph_laplacian,
    compute_graph_laplacian_device_input,
    laplacian_normalize_device,
    laplacian_normalized,
)
from spectral.impl.sparse.linalg.detail.dense_graph import dense_graph_laplacian
from spectral.impl.preprocessing.detail.fast_graph import (
    fast_graph_eligible,
    fast_knn_graph,
)
from spectral.impl.sparse.linalg.detail.symmetrize import coo_symmetrize
from spectral.impl.sparse.op.coo_ops import coo_remove_scalar, coo_sort
from spectral.impl.sparse.solver.detail.lanczos import (
    IDN_SPECTRAL_VECS_DEVICE,
    LANCZOS_TPB,
    lanczos_compute_eigenpairs,
    lanczos_compute_eigenpairs_dev,
    LANCZOS_LOCK_NORMALIZED,
    LANCZOS_LOCK_PLAIN,
)
from spectral.impl.sparse.solver.lanczos_types import (
    LANCZOS_LA,
    LANCZOS_LM_PLUS_ONE,
    lanczos_low_count,
    LanczosSolverConfig,
    LanczosStatus,
    SPECTRAL_SOLVER_AMG,
    SPECTRAL_SOLVER_RAW,
    SPECTRAL_SOLVER_TSVD,
    spectral_solver_is_block,
)
from spectral.impl.sparse.solver.detail.lobpcg_device import lobpcg_eigenpairs_device
from spectral.lobpcg import lobpcg_direct


#: FAST on Apple: the Lanczos basis width for sparse Laplacians (fewer
#: than `FAST_NCV_DENSE_ROW` entries per row), in place of the reference's
#: `max(2k + 1, 20)`; still clamped to `n - k`. Same tolerance, same
#: residual test.
# TOMBSTONE: MOJOLEARN_SPECTRAL_NCV_FAST_OFF (old path, no A/B recorded beside the Apple fast default) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at 10d6718946.
# Restore: git apply experiments/removed/MOJOLEARN_SPECTRAL_NCV_FAST_OFF.patch; record in docs/TOMBSTONES.md.
comptime SPECTRAL_NCV_FAST = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
comptime FAST_NCV = 48
comptime FAST_NCV_DENSE_ROW = 64
comptime FAST_NCV_MIN_N = 8192 if is_defined[
    "MOJOLEARN_LEGACY_NARROW_SPECTRAL_NCV"
]() else 32 * FAST_NCV
"""The wider basis only from here: on a small graph 48 vectors are a large
fraction of the space and the three-term recurrence can break down (the
144-point blobs gate of check-spectral came back all NaN at ncv 48, a basis
of 1/3 of the space). The rule is now that ratio: the basis is at most 1/32
of the space (n >= 32 * FAST_NCV = 1,536), ten times below the failing
fraction. Was 8192, just below the board's 10k/20k graphs; removed as
benchmark-tuned on 2026-10-04, replacement UNMEASURED. `-D
MOJOLEARN_LEGACY_NARROW_SPECTRAL_NCV` restores 8192."""


struct SpectralEmbeddingParams(Copyable, Movable):
    """`cuvs::preprocessing::spectral_embedding::params`
    (`cuvs/preprocessing/spectral_embedding.hpp:28-69` of v26.08.00, VERIFIED
    against `~/CascadeProjects/upstream/cuvs-v26.08.00`): `n_components`,
    `n_neighbors`, `norm_laplacian`, `drop_first`, `tolerance{1e-5f}` (`:59`),
    `std::optional<uint64_t> seed = std::nullopt` (`:68`, as `has_seed` +
    `seed`). Field for field, defaults included."""

    var n_components: Int
    var n_neighbors: Int
    var norm_laplacian: Bool
    var drop_first: Bool
    var tolerance: Float32
    var has_seed: Bool
    var seed: UInt64
    #: SPECTRAL_SOLVER_* (lane w709): the eigensolver and the sign rule
    var solver: Int
    #: (lane w1144) the word of a hand-off slot of n_samples x n_out words that takes the embedding on the device
    #: (`_embedding_answer`); 0, unless the caller sets it: the embedding comes home
    var answer_there: Int
    #: (sweep w1163) the caller tested the dataset finite, in its own words: the graph's own test of it is not made again.
    #: False, unless the caller sets it
    var tested: Bool

    def __init__(out self, *, n_components: Int, n_neighbors: Int, norm_laplacian: Bool, drop_first: Bool,
                 tolerance: Float32, has_seed: Bool, seed: UInt64, solver: Int = SPECTRAL_SOLVER_RAW):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.norm_laplacian = norm_laplacian
        self.drop_first = drop_first
        self.tolerance = tolerance
        self.has_seed = has_seed
        self.seed = seed
        self.solver = solver
        self.answer_there = 0
        self.tested = False

    @staticmethod
    def default_with(n_components: Int, n_neighbors: Int) -> Self:
        return Self(
            n_components=n_components,
            n_neighbors=n_neighbors,
            norm_laplacian=True,
            drop_first=True,
            tolerance=Float32(1e-5),
            has_seed=False,
            seed=UInt64(0),
        )


def negate_kernel(vals: MutPointer[Float32, MutAnyOrigin], nnz_in: Int32):
    """`raft::linalg::map(x -> -x)` over the Laplacian's values (`:45-49`).
    A sign flip moves no bits of magnitude."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(nnz_in):
        return
    vals.unsafe_store(i, -vals.unsafe_load(i))


def embedding_gather_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    vecs: MutPointer[Float32, MutAnyOrigin],
    diag: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    n_out_in: Int32,
    divide_in: Int32,
):
    """`dst[p, c] = vecs[(n_out - 1 - c) * n + p]`, divided by `diag[p]`
    with `divide_rows_kernel`'s expression when `divide_in != 0`. `vecs` is
    `k x n` row-major, `dst` `n x n_out` row-major. A copy and one division
    per cell, so the words are those of the divide, then the host gather."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(n_in)
    var n_out = Int(n_out_in)
    if i >= n * n_out:
        return
    var p = i // n_out
    var c = i - p * n_out
    var v = vecs.unsafe_load((n_out - 1 - c) * n + p)
    if divide_in != 0:
        v = ftz(v / diag.unsafe_load(p))
    dst.unsafe_store(i, v)


def embedding_sign_kernel(x: MutPointer[Float32, MutAnyOrigin], signs: MutPointer[Float32, MutAnyOrigin],
                          count: Int64, columns: Int32):
    """x[p, c] = -x[p, c] for a column whose sign (`launch_absmax`) is -1. A sign, no rounding."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    if signs.unsafe_load(i % Int(columns)) < Float32(0):
        x.unsafe_store(i, -x.unsafe_load(i))


def create_connectivity_graph(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    dataset: List[Float32],
    n_samples: Int,
    n_features: Int,
    mut trace: IdentityTrace,
) raises -> CooGraph:
    """`create_connectivity_graph` (`:133-205`): kNN, `(i, neighbor, 1.0)`,
    symmetrize with `0.5f * (a + b)`, sort, drop zeros. Returns the SORTED
    symmetric COO (their `connectivity_graph`)."""
    var k_search = params.n_neighbors
    if n_samples <= 0 or n_features <= 0:
        raise Error("spectral: dataset must be n_samples x n_features with both positive")
    if len(dataset) != n_samples * n_features:
        raise Error("spectral: dataset length does not match n_samples x n_features")
    if k_search < 1 or k_search > n_samples:
        raise Error(
            "spectral: n_neighbors=" + String(k_search)
            + " must satisfy 1 <= n_neighbors <= n_samples (" + String(n_samples) + ")"
        )
    for i in range(0 if params.tested else len(dataset)):
        var x = dataset[i]
        if not isfinite(x):
            raise Error(
                "spectral: dataset has a non-finite value at index " + String(i)
                + " -- refused by name (a NaN may not reach a card)"
            )
    var nnz = n_samples * k_search
    var h_data = ctx.enqueue_create_host_buffer[DType.float32](n_samples * n_features)
    var h_dist = ctx.enqueue_create_host_buffer[DType.float32](nnz)
    var h_idx = ctx.enqueue_create_host_buffer[DType.uint32](nnz)
    ctx.synchronize()
    copy_f32(dataset.unsafe_ptr(), h_data.unsafe_ptr(), n_samples * n_features)
    # brute_force (L2SqrtExpanded), dataset against itself (:150-159)
    _ = seam_knn_search(
        ctx,
        h_data.unsafe_ptr(),
        n_samples,
        h_data.unsafe_ptr(),
        n_samples,
        n_features,
        k_search,
        h_dist.unsafe_ptr(),
        h_idx.unsafe_ptr(),
        True,
    )
    # knn_cols = indices; knn_rows = idx / k_search; vals = 1.0f  (:161-176)
    var rows = List[Int32]()
    var cols = List[Int32]()
    var vals = List[Float32]()
    for e in range(nnz):
        rows.append(Int32(e // k_search))
        cols.append(Int32(h_idx.unsafe_ptr().unsafe_load(e)))
        vals.append(Float32(1.0))
    _ = h_data^
    _ = h_dist^
    _ = h_idx^
    var knn = CooGraph(n_samples, rows^, cols^, vals^)
    trace.record_list_i32("spectral.knn.cols", knn.cols)
    # coo_symmetrize (:183-188), coo_sort (:190-197), coo_remove_scalar(0)
    # (:199-204)
    var sym_raw = coo_symmetrize(ctx, knn)
    var sym_sorted = coo_sort(sym_raw)
    var graph = coo_remove_scalar(sym_sorted, Float32(0.0))
    return graph^


def create_connectivity_graph_resident(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    mut data: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    mut trace: IdentityTrace,
) raises -> CooGraph:
    """`create_connectivity_graph` over rows ALREADY ON THE DEVICE (`data`, on `ctx`: a model-selection fold taken
    out of the metrics image's resident store, lane vdf-scope-cluster4, 2026-11-24). The same refusals (the
    non-finite one from one device status word, without the index), the same search
    (`knn_self_search_resident`: `knn_search`'s refusals, plan, norms, search and (distance, index) order on the
    same bytes, L2SqrtExpanded), the indices read back once (the host form downloads them too), then the same
    COO statements: the same graph, so the same bits. No upload of the rows (the host form staged and uploaded
    them twice, index and queries)."""
    var k_search = params.n_neighbors
    if n_samples <= 0 or n_features <= 0:
        raise Error("spectral: dataset must be n_samples x n_features with both positive")
    if len(data) < n_samples * n_features:
        raise Error("spectral: dataset length does not match n_samples x n_features")
    if k_search < 1 or k_search > n_samples:
        raise Error(
            "spectral: n_neighbors=" + String(k_search)
            + " must satisfy 1 <= n_neighbors <= n_samples (" + String(n_samples) + ")"
        )
    if not params.tested:
        var d_status = ctx.enqueue_create_buffer[DType.int32](1)
        enqueue_finite_word(ctx, data.unsafe_ptr(), n_samples * n_features, d_status, 0)
        var h_status = ctx.enqueue_create_host_buffer[DType.int32](1)
        ctx.enqueue_copy(dst_ptr=h_status.unsafe_ptr(), src_buf=d_status)
        ctx.synchronize()
        var bad = h_status.unsafe_ptr().unsafe_load(0) != Int32(0)
        _ = h_status^
        _ = d_status^
        if bad:
            raise Error(
                "spectral: dataset has a non-finite value -- refused by name (a NaN may not reach a card)"
            )
    var nnz = n_samples * k_search
    var d_dist = ctx.enqueue_create_buffer[DType.float32](nnz)
    var d_idx = ctx.enqueue_create_buffer[DType.uint32](nnz)
    # `knn_search` records into its own fresh trace; so does this search.
    var search_trace = IdentityTrace()
    _ = seam_knn_self_search_resident(ctx, search_trace, data, n_samples, n_features, k_search, d_dist, d_idx, True)
    var idx = download_u32(ctx, d_idx, nnz)
    _ = d_dist^
    _ = d_idx^
    # knn_cols = indices; knn_rows = idx / k_search; vals = 1.0f  (:161-176)
    var rows = List[Int32](capacity=nnz)
    var cols = List[Int32](capacity=nnz)
    var vals = List[Float32](capacity=nnz)
    for e in range(nnz):  # driver-loop: over the k-NN edges, the host form's COO build (same statements)
        rows.append(Int32(e // k_search))
        cols.append(Int32(idx[e]))
        vals.append(Float32(1.0))
    var knn = CooGraph(n_samples, rows^, cols^, vals^)
    trace.record_list_i32("spectral.knn.cols", knn.cols)
    var sym_raw = coo_symmetrize(ctx, knn)
    var sym_sorted = coo_sort(sym_raw)
    var graph = coo_remove_scalar(sym_sorted, Float32(0.0))
    return graph^


def create_laplacian(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    graph: CooGraph,
    mut diagonal: DeviceBuffer[DType.float32],
    tpb: Int = LAPLACIAN_TPB,
    check_values: Bool = False,
) raises -> DeviceCoo:
    """`create_laplacian` (`:31-52`): normalized or plain, then negated.
    `check_values` adds the value refusal (finite, non-negative)."""
    var lap: DeviceCoo
    if params.norm_laplacian:
        lap = laplacian_normalized(ctx, graph, diagonal, tpb, check_values)
    else:
        lap = compute_graph_laplacian(ctx, graph, tpb, check_values)
    ctx.enqueue_function[negate_kernel](
        lap.vals.unsafe_ptr(),
        Int32(lap.nnz),
        grid_dim=((lap.nnz + tpb - 1) // tpb, 1, 1),
        block_dim=(tpb, 1, 1),
    )
    ctx.synchronize()
    return lap^


def _coo_to_square(
    dense: MutPointer[Float32, MutAnyOrigin], rows: MutPointer[Int32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin], vals: MutPointer[Float32, MutAnyOrigin],
    n_words: Int64, nnz_words: Int64,
):
    # Int is not DevicePassable: the sizes cross the launch as Int64.
    var n = Int(n_words)
    var nnz = Int(nnz_words)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < nnz:
        # The Laplacian's canonical COO has distinct coordinates.
        dense.unsafe_store(Int(rows.unsafe_load(i)) * n + Int(cols.unsafe_load(i)), vals.unsafe_load(i))


def _select_largest_eigenpairs(
    vectors: MutPointer[Float32, MutAnyOrigin], values: MutPointer[Float32, MutAnyOrigin],
    all_vectors: MutPointer[Float32, MutAnyOrigin], all_values: MutPointer[Float32, MutAnyOrigin],
    n_words: Int64, k_words: Int64, value_words: Int64, low_words: Int64,
):
    # columns [0, low) of the ascending pairs, then the top k - low (low 0: the k largest)
    var n = Int(n_words)
    var k = Int(k_words)
    var low = Int(low_words)
    var value_count = Int(value_words)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < n * k:
        var c = i // n
        var col = c if c < low else c + n - k
        vectors.unsafe_store(i, all_vectors.unsafe_load((i % n) * n + col))
    if i < value_count:
        values.unsafe_store(i, all_values.unsafe_load(i if i < low else i + n - k))


def _direct_embedding_eigenpairs(
    ctx: DeviceContext, lap: DeviceCoo, k: Int, mut vectors: DeviceBuffer[DType.float32],
    mut values: List[Float32], need_values: Bool, tpb: Int, which: Int = LANCZOS_LA,
) raises:
    # k == n - 1. Thick restart needs one more basis column than this
    # matrix has. The dense solve costs O(n^2) storage, as does the output,
    # and returns independent vectors even for repeated eigenvalues.
    var n = lap.n
    var dense = ctx.enqueue_create_buffer[DType.float32](n * n)
    ctx.enqueue_memset(dense, Float32(0))
    ctx.enqueue_function[_coo_to_square](
        dense.unsafe_ptr(), lap.rows.unsafe_ptr(), lap.cols.unsafe_ptr(), lap.vals.unsafe_ptr(), Int64(n), Int64(lap.nnz),
        grid_dim=((lap.nnz + tpb - 1) // tpb, 1, 1), block_dim=(tpb, 1, 1),
    )
    var w = ctx.enqueue_create_buffer[DType.float32](n)
    var v = ctx.enqueue_create_buffer[DType.float32](n * n)
    var tail = DevExec.eigh_into(ctx, dense, w, v, n)
    var low = 0
    if which == LANCZOS_LM_PLUS_ONE:
        # the diffusion map only: the n eigenvalues decide which one of them is left out
        low = lanczos_low_count(download_f32(ctx, w, n), n, k)
    # eigh consumed the input. Reuse its first k words if the caller needs the values.
    ctx.enqueue_function[_select_largest_eigenpairs](
        vectors.unsafe_ptr(), dense.unsafe_ptr(), v.unsafe_ptr(), w.unsafe_ptr(), Int64(n), Int64(k), Int64(k if need_values else 0),
        Int64(low),
        grid_dim=((n * k + tpb - 1) // tpb, 1, 1), block_dim=(tpb, 1, 1),
    )
    if need_values:
        values = download_f32(ctx, dense, k)
    else:
        ctx.synchronize()
    _ = tail^
    _ = v^
    _ = w^
    _ = dense^


def compute_eigenpairs(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    n_samples: Int,
    mut laplacian: DeviceCoo,
    mut diagonal: DeviceBuffer[DType.float32],
    mut embedding: List[Float32],
    mut trace: IdentityTrace,
    lanczos_tpb: Int = LANCZOS_TPB,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
) raises -> Int:
    """`compute_eigenpairs_keep` keeping nothing."""
    var state = SpectralPredictionState()
    return compute_eigenpairs_keep(
        ctx, params, n_samples, laplacian, diagonal, embedding, state, False,
        trace, lanczos_tpb, scratch_pad, scratch_poison,
    )


def _embedding_answer(ctx: DeviceContext, params: SpectralEmbeddingParams, mut d_emb: DeviceBuffer[DType.float32],
                      count: Int, mut embedding: List[Float32]) raises:
    """The finished embedding's `count` words: their ONE download, or (`params.answer_there`) one copy into the caller's
    hand-off slot, and `embedding` is then empty. Waits either way."""
    embedding.clear()
    if count <= 0:
        return
    if params.answer_there < 0:
        fold_x_store_into(ctx, params.answer_there, d_emb, count)
        return
    embedding = download_f32(ctx, d_emb, count)


def compute_eigenpairs_keep(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    n_samples: Int,
    mut laplacian: DeviceCoo,
    mut diagonal: DeviceBuffer[DType.float32],
    mut embedding: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    mut trace: IdentityTrace,
    lanczos_tpb: Int = LANCZOS_TPB,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
) raises -> Int:
    """`compute_eigenpairs_keep_device`, then ONE download of the embedding
    (`n_samples x n_out` row-major). Returns `n_out`."""
    var d_emb = ctx.enqueue_create_buffer[DType.float32](1)
    var n_out = compute_eigenpairs_keep_device(
        ctx, params, n_samples, laplacian, diagonal, d_emb, state, keep, trace,
        lanczos_tpb, scratch_pad, scratch_poison,
    )
    _embedding_answer(ctx, params, d_emb, n_samples * n_out, embedding)
    _ = d_emb^
    trace.record_list_f32("spectral.embedding", embedding)
    return n_out


def compute_eigenpairs_keep_device(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    n_samples: Int,
    mut laplacian: DeviceCoo,
    mut diagonal: DeviceBuffer[DType.float32],
    mut d_embedding: DeviceBuffer[DType.float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    mut trace: IdentityTrace,
    lanczos_tpb: Int = LANCZOS_TPB,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
    which: Int = LANCZOS_LA,
) raises -> Int:
    """`compute_eigenpairs_status_device` with cuVS's iteration bound
    (`max_restarts = 0`) and the status dropped."""
    var status = LanczosStatus.empty()
    return compute_eigenpairs_status_device(
        ctx, params, n_samples, laplacian, diagonal, d_embedding, state, keep,
        trace, 0, status, lanczos_tpb, scratch_pad, scratch_poison, which,
    )


def compute_eigenpairs_status_device(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    n_samples: Int,
    mut laplacian: DeviceCoo,
    mut diagonal: DeviceBuffer[DType.float32],
    mut d_embedding: DeviceBuffer[DType.float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    mut trace: IdentityTrace,
    max_restarts: Int,
    mut status: LanczosStatus,
    lanczos_tpb: Int = LANCZOS_TPB,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
    which: Int = LANCZOS_LA,
) raises -> Int:
    """`compute_eigenpairs` (`:54-116`) leaving the embedding ON THE DEVICE
    (lane cpu4-umap, 2026-10-04): `d_embedding` is replaced by an
    `n_samples x n_out` row-major buffer (a 1-word placeholder when
    `n_out == 0`), the same words `compute_eigenpairs_keep` downloads; the
    queue is drained before return. The embedding is not traced here (the
    callers record it). `embedding` comes back `n_samples x
    n_out` row-major with `n_out = n_components - 1` when `drop_first`.
    Returns `n_out`.

    With `keep` (lane/spectral-predict, 2026-09-15, for
    `SpectralClustering(prediction_data=True)`), `state` receives COPIES of
    the Ritz values, the Ritz vectors before the division and the diagonal,
    in embedding column order (`spectral_keep_embedding_order`). Nothing is
    recomputed and nothing recorded moves.

    `max_restarts > 0` bounds the Lanczos at that many thick restarts
    (`max_iterations = min(10 n, ncv + max_restarts (ncv - k))`; lane
    sc-ann-1-spectral, 2026-11-27: cuVS's `10 n` alone allows about
    `10 n / (ncv - k)` restarts, 590k at a million rows). `0` keeps cuVS's
    bound exactly. `status` receives how the solve ended (the direct dense
    solve reports converged with residual 0)."""
    var k = params.n_components
    if keep and (params.drop_first or not params.norm_laplacian):
        raise Error(
            "spectral: prediction data is kept for the clustering embedding only"
            " (norm_laplacian true, drop_first false)"
        )
    # `max_iterations = 10 * n_samples` (:64), the RAFT_EXPECTS (:65-66),
    # `ncv = min(n - n_components, max(2k + 1, 20))` (:67) and
    # `tolerance = config.tolerance` (:68) ALL MATCH THE REFERENCE EXACTLY, checked
    # against cuvs-v26.08.00. They were briefly recorded as DEVIATION 780
    # while no 26.08 checkout existed; that claim is STRUCK. Nothing in this
    # block is a choice of ours.
    # RAFT_EXPECTS(n_samples - n_components > 0)  (:65-66)
    if n_samples - k <= 0:
        raise Error("Please set `ncv` to a value in (0, n_samples)")
    var ncv_hi = 2 * k + 1
    if ncv_hi < 20:
        ncv_hi = 20
    comptime if SPECTRAL_NCV_FAST:
        # FAST on Apple, sparse rows: a wider Krylov basis. Restarts cost
        # launches and syncs that a sparse matvec does not amortize (UMAP
        # 100k: 362 restarts at ncv 20, 73 at 48); dense kNN rows keep
        # the reference basis, their matvec is the cost.
        if (
            laplacian.nnz < FAST_NCV_DENSE_ROW * n_samples
            and ncv_hi < FAST_NCV
            and n_samples >= FAST_NCV_MIN_N
        ):
            ncv_hi = FAST_NCV
    var ncv = n_samples - k
    if ncv_hi < ncv:
        ncv = ncv_hi
    # Small n: cuVS's min(n - k, max(2k + 1, 20)) leaves no Krylov room
    # past k + 1 when n <= 2k + 1 (cuVS refuses those shapes). The full
    # space, ncv = n, is exact after one build and takes every n > k + 1,
    # as scikit-learn's eigensolvers do on a handful of rows.
    if ncv <= k + 1 and n_samples > k + 1:
        ncv = n_samples
    var max_iterations = 10 * n_samples
    if max_restarts > 0:
        var cap = ncv + max_restarts * (ncv - k)
        if cap < max_iterations:
            max_iterations = cap
    var config = LanczosSolverConfig(
        n_components=k,
        max_iterations=max_iterations,
        ncv=ncv,
        tolerance=params.tolerance,
        which=which,
        has_seed=params.has_seed,
        seed=params.seed,
    )
    var eigenvalues = List[Float32]()
    var eigenvectors = List[Float32]()
    var no_v0 = List[Float32]()
    # IDN_SPECTRAL_VECS_DEVICE: an untraced run draws the start vector on
    # the device and leaves the Ritz vectors there for the gather below.
    var vecs_on_device = False
    comptime if IDN_SPECTRAL_VECS_DEVICE:
        vecs_on_device = not trace.enabled
    # THE COMPONENTS RULE (spectral/impl/sparse/solver/detail/lanczos.mojo `lanczos_null_lock`; the host column's
    # `host_null_lock`): a graph with several components has its null space locked; normalized: D^(1/2) 1_C
    # (`diagonal`), plain: 1_C. A connected graph locks nothing.
    var lock_mode = LANCZOS_LOCK_NORMALIZED if params.norm_laplacian else LANCZOS_LOCK_PLAIN
    var block = spectral_solver_is_block(params.solver)
    var direct = k >= 1 and (k == n_samples - 1 or (block and lobpcg_direct(n_samples, k)))
    if block and not direct:
        vecs_on_device = True  # LOBPCG leaves its vectors on the device, traced or not
    var d_vecs = ctx.enqueue_create_buffer[DType.float32](k * n_samples if direct or vecs_on_device else 1)
    status = LanczosStatus(restarts=0, iterations=0, converged=True, residual=Float32(0.0))
    if direct:
        _direct_embedding_eigenpairs(
            ctx, laplacian, k, d_vecs, eigenvalues, keep or trace.enabled, lanczos_tpb, which)
        if trace.enabled:
            trace.record_list_f32("spectral.ritz", eigenvalues)
            trace.record_device[DType.float32](ctx, "spectral.ritz.vectors", d_vecs, k * n_samples)
    elif block:
        # lane w709: eigen_solver='lobpcg' and 'amg' (spectral/lobpcg.mojo; the host column: spectral/host/spectral_oracle.mojo)
        status = lobpcg_eigenpairs_device(ctx, laplacian, k, params.tolerance, params.seed, params.norm_laplacian,
            diagonal, eigenvalues, d_vecs, multigrid=params.solver == SPECTRAL_SOLVER_AMG,
            truncated_svd=params.solver == SPECTRAL_SOLVER_TSVD)
        if trace.enabled:
            trace.record_list_f32("spectral.ritz", eigenvalues)
            trace.record_device[DType.float32](ctx, "spectral.ritz.vectors", d_vecs, k * n_samples)
    elif vecs_on_device:
        _ = lanczos_compute_eigenpairs_dev(
            ctx, config, laplacian, eigenvalues, d_vecs, trace, status, lanczos_tpb,
            scratch_pad, scratch_poison, lock_mode, Int(diagonal.unsafe_ptr()),
        )
    else:
        _ = lanczos_compute_eigenpairs(
            ctx, config, laplacian, no_v0, False, eigenvalues, eigenvectors, trace,
            status, lanczos_tpb, scratch_pad, scratch_poison, lock_mode, Int(diagonal.unsafe_ptr()),
        )
        trace.record_list_f32("spectral.ritz", eigenvalues)
        trace.record_list_f32("spectral.ritz.vectors", eigenvectors)
        d_vecs = upload_f32(ctx, eigenvectors)
    # eigenvectors /= diagonal (norm_laplacian, :80-87) and the reversed
    # gather (:89-115) in one device pass: embedding column c_out is
    # eigenvector column n_out - 1 - c_out; with drop_first the LAST
    # (trivial) column is dropped.
    var n_out = k - 1 if params.drop_first else k
    d_embedding = ctx.enqueue_create_buffer[DType.float32](n_samples * n_out if n_out > 0 else 1)
    if n_out > 0:
        var divide = Int32(1) if params.norm_laplacian else Int32(0)
        ctx.enqueue_function[embedding_gather_kernel](
            d_embedding.unsafe_ptr(),
            d_vecs.unsafe_ptr(),
            diagonal.unsafe_ptr(),
            Int32(n_samples),
            Int32(n_out),
            divide,
            grid_dim=((n_out * n_samples + lanczos_tpb - 1) // lanczos_tpb, 1, 1),
            block_dim=(lanczos_tpb, 1, 1),
        )
    # lane w709: scikit-learn's signs (SPECTRAL_SOLVER_*): each embedding column's entry of the largest size is positive.
    # One reduction and one launch a fit; the host column's twin is `_host_embedding_signs`
    var signed = params.solver != SPECTRAL_SOLVER_RAW and n_out > 0
    # RAW reads neither: two more handles on a buffer the fit holds, no allocation
    var d_signs = d_vecs.copy()
    var d_scan = d_vecs.copy()
    if signed:
        d_signs = ctx.enqueue_create_buffer[DType.float32](n_out)
        d_scan = ctx.enqueue_create_buffer[DType.float32](max(absmax_scratch(n_samples, n_out, True), 1))
        launch_absmax(ctx, F32Ptr(unsafe_from_address=Int(d_embedding.unsafe_ptr())),
            F32Ptr(unsafe_from_address=Int(d_signs.unsafe_ptr())), F32Ptr(unsafe_from_address=Int(d_scan.unsafe_ptr())),
            n_samples, n_out, True)
        ctx.enqueue_function[embedding_sign_kernel](
            d_embedding.unsafe_ptr(), d_signs.unsafe_ptr(), Int64(n_samples * n_out), Int32(n_out),
            grid_dim=((n_out * n_samples + lanczos_tpb - 1) // lanczos_tpb, 1, 1), block_dim=(lanczos_tpb, 1, 1),
        )
    if keep:
        # The prediction state in embedding column order (the reversed
        # gather of the undivided Ritz vectors), formed on the device, with the embedding's signs (`keep` drops no
        # column: n_out == k, checked above).
        state.eigenvalues = List[Float32](capacity=k)
        for c in range(k):
            state.eigenvalues.append(eigenvalues[k - 1 - c])
        var d_keep = ctx.enqueue_create_buffer[DType.float32](n_samples * k)
        ctx.enqueue_function[embedding_gather_kernel](
            d_keep.unsafe_ptr(),
            d_vecs.unsafe_ptr(),
            diagonal.unsafe_ptr(),
            Int32(n_samples),
            Int32(k),
            Int32(0),
            grid_dim=((k * n_samples + lanczos_tpb - 1) // lanczos_tpb, 1, 1),
            block_dim=(lanczos_tpb, 1, 1),
        )
        if signed:
            ctx.enqueue_function[embedding_sign_kernel](
                d_keep.unsafe_ptr(), d_signs.unsafe_ptr(), Int64(n_samples * k), Int32(k),
                grid_dim=((k * n_samples + lanczos_tpb - 1) // lanczos_tpb, 1, 1), block_dim=(lanczos_tpb, 1, 1),
            )
        state.eigenvectors = download_f32(ctx, d_keep, n_samples * k)
        state.diag = download_f32(ctx, diagonal, n_samples)
        _ = d_keep^
    # The gathers and the signs read these: drain before they are released.
    ctx.synchronize()
    _ = d_signs^
    _ = d_scan^
    _ = d_vecs^
    return n_out


def transform_graph(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    connectivity_graph: CooGraph,
    mut embedding: List[Float32],
    mut trace: IdentityTrace,
    laplacian_tpb: Int = LAPLACIAN_TPB,
    lanczos_tpb: Int = LANCZOS_TPB,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
) raises -> Int:
    """`transform_graph_keep` keeping nothing."""
    var state = SpectralPredictionState()
    return transform_graph_keep(
        ctx, params, connectivity_graph, embedding, state, False, trace,
        laplacian_tpb, lanczos_tpb, scratch_pad, scratch_poison,
    )


def transform_graph_keep(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    connectivity_graph: CooGraph,
    mut embedding: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    mut trace: IdentityTrace,
    laplacian_tpb: Int = LAPLACIAN_TPB,
    lanczos_tpb: Int = LANCZOS_TPB,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
) raises -> Int:
    """`transform` on a COO (`:118-131`): `create_laplacian` then
    `compute_eigenpairs`. The values of the graph are validated first
    (finite, non-negative: a negative affinity makes `sqrt(degree)` a NaN in
    theirs and no NaN may reach a card). Returns `n_out`.

    `transform_graph_keep_device`, then ONE download of the embedding."""
    var d_emb = ctx.enqueue_create_buffer[DType.float32](1)
    var n_out = transform_graph_keep_device(
        ctx, params, connectivity_graph, d_emb, state, keep, trace,
        laplacian_tpb, lanczos_tpb, scratch_pad, scratch_poison,
    )
    _embedding_answer(ctx, params, d_emb, connectivity_graph.n * n_out, embedding)
    _ = d_emb^
    trace.record_list_f32("spectral.embedding", embedding)
    return n_out


def transform_graph_keep_device(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    connectivity_graph: CooGraph,
    mut d_embedding: DeviceBuffer[DType.float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    mut trace: IdentityTrace,
    laplacian_tpb: Int = LAPLACIAN_TPB,
    lanczos_tpb: Int = LANCZOS_TPB,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
) raises -> Int:
    """`transform_graph_keep`'s body with the embedding left on the device
    (`compute_eigenpairs_keep_device`). Returns `n_out`."""
    var n = connectivity_graph.n
    if n <= 0:
        raise Error("spectral: connectivity_graph must have n > 0")
    # The value refusal (finite, non-negative) is raised inside
    # `compute_graph_laplacian`, first, from a device flag (the host walk
    # only names the entry once the flag is set).
    var diagonal = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.synchronize()
    var lap = create_laplacian(ctx, params, connectivity_graph, diagonal, laplacian_tpb, True)
    trace.record_device[DType.int32](ctx, "spectral.L.indptr", lap.indptr, n + 1)
    trace.record_device[DType.int32](ctx, "spectral.L.cols", lap.cols, lap.nnz)
    trace.record_device[DType.float32](ctx, "spectral.L.vals", lap.vals, lap.nnz)
    if params.norm_laplacian:
        trace.record_device[DType.float32](ctx, "spectral.diag", diagonal, n)
    var n_out = compute_eigenpairs_keep_device(
        ctx, params, n, lap, diagonal, d_embedding, state, keep, trace, lanczos_tpb,
        scratch_pad, scratch_poison,
    )
    _ = diagonal^
    _ = lap^
    return n_out


def transform_device_coo(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    n: Int,
    nnz: Int,
    var rows: DeviceBuffer[DType.int32],
    var cols: DeviceBuffer[DType.int32],
    var vals: DeviceBuffer[DType.float32],
    mut embedding: List[Float32],
    mut trace: IdentityTrace,
    laplacian_tpb: Int = LAPLACIAN_TPB,
    lanczos_tpb: Int = LANCZOS_TPB,
) raises -> Int:
    """`transform_graph` over a COO already on the device (lane
    cpu3-neighbors, 2026-10-04: the UMAP spectral init builds its positive
    edges on the device instead of a host COO). The same Laplacian (the
    device-input core of `compute_graph_laplacian`, value refusal on), the
    same negation and eigenpairs, keeping nothing. Returns `n_out`.

    `transform_device_coo_device`, then ONE download of the embedding."""
    var d_emb = ctx.enqueue_create_buffer[DType.float32](1)
    var n_out = transform_device_coo_device(
        ctx, params, n, nnz, rows^, cols^, vals^, d_emb, trace,
        laplacian_tpb, lanczos_tpb,
    )
    embedding.clear()
    if n_out > 0:
        embedding = download_f32(ctx, d_emb, n * n_out)
    _ = d_emb^
    trace.record_list_f32("spectral.embedding", embedding)
    return n_out


def transform_device_coo_device(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    n: Int,
    nnz: Int,
    var rows: DeviceBuffer[DType.int32],
    var cols: DeviceBuffer[DType.int32],
    var vals: DeviceBuffer[DType.float32],
    mut d_embedding: DeviceBuffer[DType.float32],
    mut trace: IdentityTrace,
    laplacian_tpb: Int = LAPLACIAN_TPB,
    lanczos_tpb: Int = LANCZOS_TPB,
) raises -> Int:
    """`transform_device_coo` leaving the embedding ON THE DEVICE (lane
    cpu4-umap, 2026-10-04): `d_embedding` receives the `n x n_out`
    row-major words `transform_device_coo` would download; nothing is read
    back and the embedding is not traced (`transform_device_coo` records its
    List). Returns `n_out`."""
    if n <= 0:
        raise Error("spectral: connectivity_graph must have n > 0")
    var diagonal = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.synchronize()
    var lap = laplacian_device_coo(
        ctx, params, n, nnz, rows^, cols^, vals^, diagonal, trace, laplacian_tpb
    )
    var state = SpectralPredictionState()
    var n_out = compute_eigenpairs_keep_device(
        ctx, params, n, lap, diagonal, d_embedding, state, False, trace, lanczos_tpb,
    )
    _ = diagonal^
    _ = lap^
    return n_out


def laplacian_device_coo(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    n: Int,
    nnz: Int,
    var rows: DeviceBuffer[DType.int32],
    var cols: DeviceBuffer[DType.int32],
    var vals: DeviceBuffer[DType.float32],
    mut diagonal: DeviceBuffer[DType.float32],
    mut trace: IdentityTrace,
    laplacian_tpb: Int = LAPLACIAN_TPB,
) raises -> DeviceCoo:
    """`transform_device_coo_device`'s first half (lane sc-ann-1-spectral,
    2026-11-27, split so a caller can tell an input refusal from an eigen
    solve failure): the device-input Laplacian with its value refusal, the
    normalization into `diagonal` (`n` floats), the negation, the records.
    Returns the negated Laplacian with the queue drained. `n > 0` is the
    CALLER'S refusal (`transform_device_coo_device` makes it before it sizes
    `diagonal`; umap/spectral_init.mojo's callers hold n >= 2: one test per
    solve, as before the split)."""
    var lap = compute_graph_laplacian_device_input(
        ctx, n, nnz, rows^, cols^, vals^, True, laplacian_tpb
    )
    if params.norm_laplacian:
        lap = laplacian_normalize_device(ctx, lap^, diagonal, laplacian_tpb)
    ctx.enqueue_function[negate_kernel](
        lap.vals.unsafe_ptr(),
        Int32(lap.nnz),
        grid_dim=((lap.nnz + laplacian_tpb - 1) // laplacian_tpb, 1, 1),
        block_dim=(laplacian_tpb, 1, 1),
    )
    ctx.synchronize()
    trace.record_device[DType.int32](ctx, "spectral.L.indptr", lap.indptr, n + 1)
    trace.record_device[DType.int32](ctx, "spectral.L.cols", lap.cols, lap.nnz)
    trace.record_device[DType.float32](ctx, "spectral.L.vals", lap.vals, lap.nnz)
    if params.norm_laplacian:
        trace.record_device[DType.float32](ctx, "spectral.diag", diagonal, n)
    return lap^


def transform_dense_keep(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    dense: DeviceBuffer[DType.float32],
    n: Int,
    m: Int,
    drop_diag: Bool,
    var indptr: DeviceBuffer[DType.int32],
    mut embedding: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    mut trace: IdentityTrace,
    laplacian_tpb: Int = LAPLACIAN_TPB,
    lanczos_tpb: Int = LANCZOS_TPB,
) raises -> Int:
    """`transform_graph_keep` on a DENSE device affinity (lane
    cpu2-l9-neighbors): the row-sorted COO with its diagonal is compacted on
    the device (`dense_graph.mojo`) from the row offsets `dense_graph_scan`
    left in `indptr`, then the same Laplacian, negation, records and
    eigenpairs. The caller has already refused a non-finite or negative
    value from the scan's flags. Returns `n_out`."""
    if n <= 0:
        raise Error("spectral: connectivity_graph must have n > 0")
    var diagonal = ctx.enqueue_create_buffer[DType.float32](n)
    var lap = dense_graph_laplacian(ctx, dense, n, m, drop_diag, indptr^, laplacian_tpb)
    if params.norm_laplacian:
        lap = laplacian_normalize_device(ctx, lap^, diagonal, laplacian_tpb)
    ctx.enqueue_function[negate_kernel](
        lap.vals.unsafe_ptr(),
        Int32(lap.nnz),
        grid_dim=((lap.nnz + laplacian_tpb - 1) // laplacian_tpb, 1, 1),
        block_dim=(laplacian_tpb, 1, 1),
    )
    ctx.synchronize()
    trace.record_device[DType.int32](ctx, "spectral.L.indptr", lap.indptr, n + 1)
    trace.record_device[DType.int32](ctx, "spectral.L.cols", lap.cols, lap.nnz)
    trace.record_device[DType.float32](ctx, "spectral.L.vals", lap.vals, lap.nnz)
    if params.norm_laplacian:
        trace.record_device[DType.float32](ctx, "spectral.diag", diagonal, n)
    var n_out = compute_eigenpairs_keep(
        ctx, params, n, lap, diagonal, embedding, state, keep, trace, lanczos_tpb,
    )
    _ = diagonal^
    _ = lap^
    return n_out


def _use_fast_graph(n_samples: Int, k: Int, trace: IdentityTrace) -> Bool:
    """FAST on Apple (`fast_graph.mojo`'s gate), a shape it serves, and no
    identity trace asking for the host COO stages."""
    return fast_graph_eligible(n_samples, k) and not trace.enabled


def create_laplacian_fast(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    dataset: List[Float32],
    n_samples: Int,
    n_features: Int,
    mut diagonal: DeviceBuffer[DType.float32],
    tpb: Int = LAPLACIAN_TPB,
) raises -> DeviceCoo:
    """`create_connectivity_graph` + `create_laplacian` with the graph built
    on the device (`fast_graph.mojo`); the refusals are
    `create_connectivity_graph`'s, in its order."""
    var k_search = params.n_neighbors
    if n_samples <= 0 or n_features <= 0:
        raise Error("spectral: dataset must be n_samples x n_features with both positive")
    if len(dataset) != n_samples * n_features:
        raise Error("spectral: dataset length does not match n_samples x n_features")
    if k_search < 1 or k_search > n_samples:
        raise Error(
            "spectral: n_neighbors=" + String(k_search)
            + " must satisfy 1 <= n_neighbors <= n_samples (" + String(n_samples) + ")"
        )
    for i in range(0 if params.tested else len(dataset)):
        var x = dataset[i]
        if not isfinite(x):
            raise Error(
                "spectral: dataset has a non-finite value at index " + String(i)
                + " -- refused by name (a NaN may not reach a card)"
            )
    var lap = fast_knn_graph(ctx, dataset, n_samples, n_features, k_search, tpb)
    if params.norm_laplacian:
        lap = laplacian_normalize_device(ctx, lap^, diagonal, tpb)
    ctx.enqueue_function[negate_kernel](
        lap.vals.unsafe_ptr(),
        Int32(lap.nnz),
        grid_dim=((lap.nnz + tpb - 1) // tpb, 1, 1),
        block_dim=(tpb, 1, 1),
    )
    ctx.synchronize()
    return lap^


def transform_dataset_keep(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    dataset: List[Float32],
    n_samples: Int,
    n_features: Int,
    mut embedding: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    mut trace: IdentityTrace,
    laplacian_tpb: Int = LAPLACIAN_TPB,
    lanczos_tpb: Int = LANCZOS_TPB,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
) raises -> Int:
    """`transform` on a dataset (`:207-223`): the kNN graph, then
    `transform_graph_keep`. Records the graph as `spectral.W.*`. On FAST
    Apple the graph and Laplacian are built on the device instead
    (`create_laplacian_fast`, the same matrix)."""
    if _use_fast_graph(n_samples, params.n_neighbors, trace):
        var diagonal = ctx.enqueue_create_buffer[DType.float32](n_samples)
        var lap = create_laplacian_fast(
            ctx, params, dataset, n_samples, n_features, diagonal, laplacian_tpb
        )
        var n_out = compute_eigenpairs_keep(
            ctx, params, n_samples, lap, diagonal, embedding, state, keep,
            trace, lanczos_tpb, scratch_pad, scratch_poison,
        )
        _ = diagonal^
        _ = lap^
        return n_out
    var graph = create_connectivity_graph(ctx, params, dataset, n_samples, n_features, trace)
    trace.record_list_i32("spectral.W.rows", graph.rows)
    trace.record_list_i32("spectral.W.cols", graph.cols)
    trace.record_list_f32("spectral.W.vals", graph.vals)
    return transform_graph_keep(
        ctx, params, graph, embedding, state, keep, trace, laplacian_tpb,
        lanczos_tpb, scratch_pad, scratch_poison,
    )


def transform_dataset_resident(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    mut data: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    mut embedding: List[Float32],
    mut trace: IdentityTrace,
) raises -> Int:
    """`transform_dataset` over rows already on this image's context (`data`: a slot of the metrics image's
    resident store, a model-selection fold taken on the device; lane vdf-scope-cluster6): the connectivity graph
    from the device rows (`create_connectivity_graph_resident`, as SpectralClustering's resident fit), then the
    same graph route. The FAST Apple graph route reads a host dataset: there the rows are read back once and the
    host form runs (Apple FAST only)."""
    if _use_fast_graph(n_samples, params.n_neighbors, trace):
        var dataset = download_f32(ctx, data, n_samples * n_features)
        return transform_dataset(ctx, params, dataset, n_samples, n_features, embedding, trace)
    var graph = create_connectivity_graph_resident(ctx, params, data, n_samples, n_features, trace)
    trace.record_list_i32("spectral.W.rows", graph.rows)
    trace.record_list_i32("spectral.W.cols", graph.cols)
    trace.record_list_f32("spectral.W.vals", graph.vals)
    var state = SpectralPredictionState()
    return transform_graph_keep(ctx, params, graph, embedding, state, False, trace)


def transform_dataset(
    ctx: DeviceContext,
    params: SpectralEmbeddingParams,
    dataset: List[Float32],
    n_samples: Int,
    n_features: Int,
    mut embedding: List[Float32],
    mut trace: IdentityTrace,
    laplacian_tpb: Int = LAPLACIAN_TPB,
    lanczos_tpb: Int = LANCZOS_TPB,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
) raises -> Int:
    """`transform` on a dataset (`:207-223`): the kNN graph, then
    `transform_graph`. Records the graph as `spectral.W.*`."""
    var state = SpectralPredictionState()
    return transform_dataset_keep(
        ctx, params, dataset, n_samples, n_features, embedding, state, False,
        trace, laplacian_tpb, lanczos_tpb, scratch_pad, scratch_poison,
    )
