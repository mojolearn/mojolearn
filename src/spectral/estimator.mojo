# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Host-list surface for spectral clustering: what `bindings/` calls.

Shaped like `kde/estimator.mojo` and `metrics/estimator.mojo`. Host lists in,
host lists out; no `DeviceBuffer` and no `DeviceContext` crosses this
boundary. `spectral/README.md` section 5 (HAND-OFF) names what belongs to a
Python caller and this file performs none of it: the `n_components` default,
`n_neighbors=10`, `n_init=10`, the handling of `eigen_tol`, and the refusals
of `affinity` outside `{nearest_neighbors, precomputed}` and
`assign_labels != 'kmeans'`, are all `python/mojolearn/_spectral_impl.py`'s.

**THAT README SECTION IS WRONG ABOUT ONE OF THEM AND IS NOT THIS LANE'S FILE
TO EDIT.** It says `eigen_tol='auto'` means "cuVS's `1e-5`". At the 26.08
pin it does not: cuML's `spectral_clustering.pyx:346-347` maps `'auto'` to
`0.0`, and `cuvs::cluster::spectral::detail::fit_predict` then assigns
`spectral_embedding_config.tolerance = config.tolerance` unconditionally
(`cpp/src/cluster/detail/spectral.cuh:36`), OVERWRITING the `1e-5` struct
default at `preprocessing/spectral_embedding.hpp:59`. `'auto'` therefore
means a ZERO tolerance on the clustering path. See DEVIATION 890 below.

Two entries, because cuVS has two: `fit_predict` on a DATASET (which builds
a kNN connectivity graph first, cuML's `affinity='nearest_neighbors'`) and
`fit_predict` on a connectivity GRAPH given as COO triples (cuML's
`affinity='precomputed'`). Both land in
`spectral/impl/spectral_clustering.mojo`, which is cuML's own
surface, so nothing here reimplements a forward.

**THE IDENTITY CARD IS EMITTED FROM HERE WHEN THE ENVIRONMENT ASKS FOR
ONE**, unlike `metrics/estimator.mojo`, and for a reason: the implemented
`fit_predict` takes an `IdentityTrace` as a REQUIRED argument and records
exactly the stage list `IDENTICAL_SPECTRAL_CONTRACT.md` section 8 freezes.
So `MOJOLEARN_IDENTITY_TRACE=<path>` around a Python `fit_predict` produces
the same card `spectral/spectral_main.mojo` does for the same shape, and
nothing partial or invented. `IdentityTrace()` reads that variable once and
is disabled when it is unset, which is the shipping state.

WHAT THIS FILE DOES NOT DO. It does not validate the DATA beyond lengths:
`transform_graph` refuses a non-finite or negative affinity BY NAME, and
`create_connectivity_graph` refuses a non-finite dataset value BY NAME,
before any recorded stage. It does not sort a caller's COO either, because
it must not: `compute_graph_laplacian` sorts it itself through
`_mark_and_insert_diagonal` and then refuses a repeated `(row, col)` key by
name (DEVIATIONS 775/777), which is the behavior a caller has to see.

DEVIATIONS 890-899 are this surface's, shared with `metrics/estimator.mojo`.
Four are spent, the first two on the SURFACE and neither on arithmetic:

  * **890**, on `_config` below: a non-positive `eigen_tol` is refused by
    name instead of mirroring cuML's `'auto' -> 0.0`, which overwrites
    cuVS's own `1e-5` struct default with a zero that disables the
    convergence test outright.
  * **891**, in `python/mojolearn/_spectral_impl.py`: `random_state=None`
    means cuVS's struct default SEED 0 and is deterministic, where cuML's
    Python draws a fresh random seed and scikit-learn's None means an
    entropy draw. The no-seed arm of the Lanczos start vector is refused
    outright by DEVIATION 772, so None cannot mean "no seed" here.
  * **892**, on `spectral_diffmap_graph_host` (lane sc-graph-1): the
    diffusion map takes the LARGEST ALGEBRAIC eigenpairs of the symmetric
    transitions (the LA Lanczos on the negated normalized Laplacian of the
    density-normalized kernel, float32) where Scanpy's `eigsh` takes the
    largest magnitude in double (spectral/NOT_IMPLEMENTED.tsv).
  * **893**, on `spectral_dpt_host` (lane sc-dpt-1): the diffusion
    pseudotime's n_dcs=None means every component of the map (Scanpy's
    `tl.dpt` defaults to 10); an all-zero scale gives the one quiet NaN word
    on every column and an empty one is refused (numpy: NaN, and the empty
    maximum's ValueError) (spectral/NOT_IMPLEMENTED.tsv).

Nothing else in this file computes.
"""

from std.memory import unsafe_memcpy
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE as _DEVCTX_MODE, NUMERIC_IDENTICAL as _DEVCTX_IDENTICAL

#: This binding's ONE process-lifetime DeviceContext (core/neural_context.mojo,
#: lane/devctx-lifetime): a context per call exhausts Metal command queues.
comptime _DEVCTX_SLOT = "MojolearnMetricsContextIdenticalV3" if _DEVCTX_MODE == _DEVCTX_IDENTICAL else "MojolearnMetricsContextFastV3"


from core.identity_trace import IdentityTrace
from spectral.impl.spectral_predict_common import (
    SpectralKernel,
    SpectralPrediction,
    SpectralPredictionState,
)
from spectral.impl.spectral_clustering import (
    MLSpectralClusteringParams,
    fit_predict_connectivity_keep,
    fit_predict_dense_connectivity_keep,
    fit_predict_keep,
    fit_predict_resident_keep,
)
from spectral.impl.spectral_embedding import (
    MLSpectralEmbeddingParams,
    transform,
    transform_resident,
    transform_connectivity,
    transform_dense_connectivity,
)
from spectral.impl.sparse.linalg.detail.dense_graph import (
    DG_ANY_NONZERO,
    DG_NEGATIVE,
    DG_NONFINITE,
    DG_TOTAL,
    DG_UNEVEN,
    dense_graph_average,
    dense_graph_check_size,
    dense_graph_scan,
)
from spectral.impl.spectral_predict import spectral_predict_device
from spectral.impl.kernel_affinity_device import kernel_affinity_device
from spectral.dense_coo_device import knn_affinity_f32_device_into
from spectral.spectral_native_api import SPECTRAL_KNN_REFUSED
from spectral.impl.sparse.coo import CooGraph
from spectral.impl.sparse.solver.lanczos_types import SPECTRAL_SOLVER_RAW  # lane w709: `solver`, SPECTRAL_SOLVER_*
from spectral.impl.sparse.op.coo_ops import coo_remove_diagonal
from spectral.impl.preprocessing.detail.diffmap import transform_diffmap_keep, transform_dpt
from spectral.impl.preprocessing.detail.dpt_branch import transform_dpt_branches
from spectral.diffmap_words import diffmap_eigenvalue
from core.hostptr import f32_ptr, i32_ptr
from core.transfer import transfer_upload_ptr
from core.fold_x_word import fold_x_slot
from metrics.metrics_store import metrics_store_buffer


def _config(
    n_clusters: Int,
    n_components: Int,
    n_init: Int,
    n_neighbors: Int,
    eigen_tol: Float32,
    seed: UInt64,
    solver: Int,
) raises -> MLSpectralClusteringParams:
    """`ML::SpectralClustering::params` (`spectral_clustering.hpp:19-32`),
    with the checks that would otherwise surface as a confusing error from
    three layers down.

    `n_init` and `n_neighbors` are checked here; `n_clusters` is checked by
    `fit_predict_graph`, `n_components` by the Lanczos entry (`1 <= k < n`
    and `n - k > 0`).

    **DEVIATION 890: a non-positive `eigen_tol` is REFUSED BY NAME.** The
    field itself is cuVS's plumbed `tolerance`, exactly the reference's and not a
    choice of ours (contract section 4, C3 STRUCK). The refusal is ours, and
    it is here because cuML 26.08's Python maps `eigen_tol='auto'` to
    `0.0` (`spectral_clustering.pyx:346-347`) and nothing downstream turns
    that back into a default: `cuvs::cluster::spectral::detail::fit_predict`
    assigns `spectral_embedding_config.tolerance = config.tolerance`
    unconditionally, so the `1e-5` struct default at
    `preprocessing/spectral_embedding.hpp:59` is OVERWRITTEN WITH ZERO.
    A zero tolerance disables the convergence test (`lanczos_smallest`'s
    loop condition is `res > tol AND iter < maxIter`), so the solve runs to
    `max_iterations = 10 * n_samples` and an exactly converged problem keeps
    restarting on an invariant subspace (DEVIATION 774's breakdown vectors,
    which once refused). Refusing names the
    choice; silently substituting `1e-5` would run a number the caller did
    not ask for. `python/mojolearn/_spectral_impl.py` carries the same
    refusal where a caller can read it, and defaults to `1e-5`."""
    if n_init < 1:
        raise Error(
            "spectral clustering: n_init must be at least 1, got "
            + String(n_init)
        )
    if n_neighbors < 1:
        raise Error(
            "spectral clustering: n_neighbors must be at least 1, got "
            + String(n_neighbors)
        )
    if not (eigen_tol > Float32(0.0)):
        raise Error(
            "spectral clustering: eigen_tol must be positive, got "
            + String(eigen_tol)
        )
    return MLSpectralClusteringParams(
        n_clusters=n_clusters,
        n_components=n_components,
        n_init=n_init,
        n_neighbors=n_neighbors,
        eigen_tol=eigen_tol,
        seed=seed,
        solver=solver,
    )


# TOMBSTONE: spectral_fit_predict_dataset_host (its only callers were the deleted by-name spectral exports) deleted 2026-11-23 on lane/sab-host-missed-cls; code recoverable at 4519097d38.


def spectral_fit_predict_dataset_host_keep(
    dataset: List[Float32],
    n_samples: Int,
    n_features: Int,
    n_clusters: Int,
    n_components: Int,
    n_init: Int,
    n_neighbors: Int,
    eigen_tol: Float32,
    seed: UInt64,
    mut labels: List[Int32],
    mut embedding: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> Int:
    """`ML::SpectralClustering::fit_predict(handle, config, dataset,
    labels)` (`spectral_clustering.cu:35-41`), which is cuVS's dataset
    overload (`cluster/detail/spectral.cuh:64-80`): the kNN connectivity
    graph, then the embedding, then k-means.

    `dataset` is row-major `n_samples x n_features`. `labels` comes back
    with `n_samples` ids in `[0, n_clusters)`; `embedding` comes back
    row-major `n_samples x n_out` and the return value is `n_out`.

    `n_out == n_components` on this path, not `n_components - 1`: cuVS's
    clustering overload sets `drop_first = false` (`:36`) and
    `norm_laplacian = true`, so the trivial eigenvector is KEPT and k-means
    runs on all `n_components` columns. That is theirs, not a choice, and it
    is why this embedding is not the same object as a `SpectralEmbedding`
    transform, which drops it."""
    if n_samples <= 0 or n_features <= 0:
        raise Error(
            "spectral clustering: X must be n_samples x n_features with both"
            " positive, got " + String(n_samples) + " x " + String(n_features)
        )
    if len(dataset) < n_samples * n_features:
        raise Error(
            "spectral clustering: X holds " + String(len(dataset))
            + " floats, needs " + String(n_samples * n_features)
        )
    var config = _config(
        n_clusters, n_components, n_init, n_neighbors, eigen_tol, seed, solver
    )
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var trace = IdentityTrace()
    trace.header(
        "spectral clustering (dataset): n_samples=" + String(n_samples)
        + " n_features=" + String(n_features)
        + " n_clusters=" + String(n_clusters)
        + " n_components=" + String(n_components)
        + " n_init=" + String(n_init)
        + " n_neighbors=" + String(n_neighbors)
        + " eigen_tol=" + String(eigen_tol)
        + " seed=" + String(seed)
    )
    fit_predict_keep(
        ctx, config, dataset, n_samples, n_features, labels, embedding, state, keep, trace
    )
    return state.columns  # (the embedding may lie in a slot, its list empty: `SpectralPredictionState.embedding_there`)


def spectral_fit_predict_dataset_resident_keep(
    mut data: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    n_clusters: Int,
    n_components: Int,
    n_init: Int,
    n_neighbors: Int,
    eigen_tol: Float32,
    seed: UInt64,
    mut labels: List[Int32],
    mut embedding: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> Int:
    """`spectral_fit_predict_dataset_host_keep` over rows already on this image's context (`data`: a slot of the
    metrics image's resident store, a model-selection fold taken on the device; lane vdf-scope-cluster4,
    2026-11-24). The same refusals, config, trace header and fit on the same words, so the same bits; no upload
    of the rows."""
    if n_samples <= 0 or n_features <= 0:
        raise Error(
            "spectral clustering: X must be n_samples x n_features with both"
            " positive, got " + String(n_samples) + " x " + String(n_features)
        )
    if len(data) < n_samples * n_features:
        raise Error(
            "spectral clustering: X holds " + String(len(data))
            + " floats, needs " + String(n_samples * n_features)
        )
    var config = _config(
        n_clusters, n_components, n_init, n_neighbors, eigen_tol, seed, solver
    )
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var trace = IdentityTrace()
    trace.header(
        "spectral clustering (dataset): n_samples=" + String(n_samples)
        + " n_features=" + String(n_features)
        + " n_clusters=" + String(n_clusters)
        + " n_components=" + String(n_components)
        + " n_init=" + String(n_init)
        + " n_neighbors=" + String(n_neighbors)
        + " eigen_tol=" + String(eigen_tol)
        + " seed=" + String(seed)
    )
    fit_predict_resident_keep(
        ctx, config, data, n_samples, n_features, labels, embedding, state, keep, trace
    )
    return state.columns  # (the embedding may lie in a slot, its list empty: `SpectralPredictionState.embedding_there`)


# TOMBSTONE: spectral_fit_predict_graph_host (its only callers were the deleted by-name spectral exports) deleted 2026-11-23 on lane/sab-host-missed-cls; code recoverable at 4519097d38.


def spectral_fit_predict_graph_host_keep(
    rows: List[Int32],
    cols: List[Int32],
    vals: List[Float32],
    n_samples: Int,
    n_clusters: Int,
    n_components: Int,
    n_init: Int,
    n_neighbors: Int,
    eigen_tol: Float32,
    seed: UInt64,
    mut labels: List[Int32],
    mut embedding: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> Int:
    """`ML::SpectralClustering::fit_predict(handle, config, rows, cols,
    vals, labels)` (`spectral_clustering.cu:51-64`), cuVS's graph overload
    (`cluster/detail/spectral.cuh:17-62`): the affinity graph is GIVEN, so
    no kNN runs and `n_neighbors` is carried in the config and read by
    nobody on this path.

    `(rows, cols, vals)` is one COO triple per nonzero over `n_samples x
    n_samples`. It need not be sorted -- `compute_graph_laplacian` sorts it,
    inserts a zero diagonal where a row lacks one, and then refuses a
    repeated `(row, col)` key by name (DEVIATIONS 775/777; RAFT's
    `coo_reduce_duplicates`, which would SUM them instead, is not implemented).
    A non-finite or negative value is refused by name by `transform_graph`.

    Returns `n_out`, the number of embedding columns."""
    if n_samples <= 0:
        raise Error(
            "spectral clustering: n_samples must be positive, got "
            + String(n_samples)
        )
    var nnz = len(vals)
    if nnz <= 0:
        raise Error(
            "spectral clustering: the connectivity graph has no entries"
        )
    if len(rows) != nnz or len(cols) != nnz:
        raise Error(
            "spectral clustering: rows, cols and vals must be the same"
            " length, got " + String(len(rows)) + ", " + String(len(cols))
            + ", " + String(nnz)
        )
    var config = _config(
        n_clusters, n_components, n_init, n_neighbors, eigen_tol, seed, solver
    )
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var trace = IdentityTrace()
    trace.header(
        "spectral clustering (precomputed graph): n_samples="
        + String(n_samples) + " nnz=" + String(nnz)
        + " n_clusters=" + String(n_clusters)
        + " n_components=" + String(n_components)
        + " n_init=" + String(n_init)
        + " eigen_tol=" + String(eigen_tol)
        + " seed=" + String(seed)
    )
    var r = rows.copy()
    var c = cols.copy()
    var v = vals.copy()
    var graph = CooGraph(n_samples, r^, c^, v^)
    fit_predict_connectivity_keep(ctx, config, graph, labels, embedding, state, keep, trace)
    return state.columns  # (the embedding may lie in a slot, its list empty: `SpectralPredictionState.embedding_there`)


def spectral_predict_host(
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
    """`SpectralClustering.predict` (lane/spectral-predict, 2026-09-15;
    DEVIATION 2860): the Nystrom extension and the fit's k-means assignment,
    `spectral/impl/spectral_predict.mojo` on the device. The rule is stated
    in `spectral/host/spectral_predict_host.mojo`."""
    var ctx = process_ctx[_DEVCTX_SLOT]()
    return spectral_predict_device(
        ctx, input, train_x, n_train, n_queries, n_features, n_components,
        n_clusters, n_neighbors, affinity, state,
    )


def _embedding_config(
    n_components: Int,
    n_neighbors: Int,
    norm_laplacian: Bool,
    drop_first: Bool,
    seed: UInt64,
    solver: Int,
    there: Int = 0,
) -> MLSpectralEmbeddingParams:
    """`ML::SpectralEmbedding::params`. There is always a seed: the no-seed
    arm of the Lanczos start vector is refused (DEVIATION 772). `there` (lane
    w1144): below 0 the hand-off slot the embedding is left in, `embedding`
    then comes back empty."""
    var config = MLSpectralEmbeddingParams(
        n_components=n_components,
        n_neighbors=n_neighbors,
        norm_laplacian=norm_laplacian,
        drop_first=drop_first,
        has_seed=True,
        seed=seed,
        solver=solver,
    )
    config.answer_there = there
    return config^


def spectral_embedding_dataset_resident(
    mut data: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    n_components: Int,
    n_neighbors: Int,
    norm_laplacian: Bool,
    drop_first: Bool,
    seed: UInt64,
    mut embedding: List[Float32],
    tolerance: Float32 = Float32(1e-5),
    solver: Int = SPECTRAL_SOLVER_RAW,
    there: Int = 0,
    tested: Bool = False,
) raises -> Int:
    """`spectral_embedding_dataset_host` over rows already on this image's context (`data`: a slot of the metrics
    image's resident store, a model-selection fold taken on the device; lane vdf-scope-cluster6). The same
    refusals, config, trace header and transform on the same words, so the same bits; no upload of the rows.
    `there`: `_embedding_config`'s. `tested`: the caller tested the rows finite; they are not tested again."""
    if n_samples <= 0 or n_features <= 0:
        raise Error(
            "spectral embedding: X must be n_samples x n_features with both"
            " positive, got " + String(n_samples) + " x " + String(n_features)
        )
    if len(data) < n_samples * n_features:
        raise Error(
            "spectral embedding: X holds " + String(len(data))
            + " floats, needs " + String(n_samples * n_features)
        )
    var config = _embedding_config(
        n_components, n_neighbors, norm_laplacian, drop_first, seed, solver, there
    )
    config.tested = tested
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var trace = IdentityTrace()
    trace.header(
        "spectral embedding (dataset): n_samples=" + String(n_samples)
        + " n_features=" + String(n_features)
        + " n_components=" + String(n_components)
        + " n_neighbors=" + String(n_neighbors)
        + " norm_laplacian=" + String(norm_laplacian)
        + " drop_first=" + String(drop_first)
        + " seed=" + String(seed)
    )
    return transform_resident(ctx, config, data, n_samples, n_features, embedding, trace, tolerance)


def spectral_embedding_dataset_host(
    dataset: List[Float32],
    n_samples: Int,
    n_features: Int,
    n_components: Int,
    n_neighbors: Int,
    norm_laplacian: Bool,
    drop_first: Bool,
    seed: UInt64,
    mut embedding: List[Float32],
    tolerance: Float32 = Float32(1e-5),
    solver: Int = SPECTRAL_SOLVER_RAW,
    tested: Bool = False,
) raises -> Int:
    """`ML::SpectralEmbedding::transform(handle, config, dataset,
    embedding)`: the kNN connectivity graph, the Laplacian, the Lanczos.
    `tested`: the caller tested X finite; it is not tested again.

    `n_components` is the Lanczos count, the caller's plus one when
    `drop_first` (the reference's Python does that sum, and so does ours).
    `embedding` comes back row-major `n_samples x n_out`; returns `n_out`."""
    if n_samples <= 0 or n_features <= 0:
        raise Error(
            "spectral embedding: X must be n_samples x n_features with both"
            " positive, got " + String(n_samples) + " x " + String(n_features)
        )
    if len(dataset) < n_samples * n_features:
        raise Error(
            "spectral embedding: X holds " + String(len(dataset))
            + " floats, needs " + String(n_samples * n_features)
        )
    var config = _embedding_config(
        n_components, n_neighbors, norm_laplacian, drop_first, seed, solver
    )
    config.tested = tested
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var trace = IdentityTrace()
    trace.header(
        "spectral embedding (dataset): n_samples=" + String(n_samples)
        + " n_features=" + String(n_features)
        + " n_components=" + String(n_components)
        + " n_neighbors=" + String(n_neighbors)
        + " norm_laplacian=" + String(norm_laplacian)
        + " drop_first=" + String(drop_first)
        + " seed=" + String(seed)
    )
    return transform(ctx, config, dataset, n_samples, n_features, embedding, trace, tolerance)


def spectral_embedding_graph_host(
    rows: List[Int32],
    cols: List[Int32],
    vals: List[Float32],
    n_samples: Int,
    n_components: Int,
    norm_laplacian: Bool,
    drop_first: Bool,
    seed: UInt64,
    mut embedding: List[Float32],
    tolerance: Float32 = Float32(1e-5),
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> Int:
    """`ML::SpectralEmbedding::transform(handle, config, rows, cols, vals,
    embedding)`: the affinity graph is GIVEN as COO triples, so no kNN runs.
    Diagonal entries are dropped first, as the reference's Python does. A repeated `(row, col)` key, a non-finite value and a negative value are
    each refused by name further down. Returns `n_out`."""
    if n_samples <= 0:
        raise Error(
            "spectral embedding: n_samples must be positive, got "
            + String(n_samples)
        )
    var nnz = len(vals)
    if nnz <= 0:
        raise Error("spectral embedding: the connectivity graph has no entries")
    if len(rows) != nnz or len(cols) != nnz:
        raise Error(
            "spectral embedding: rows, cols and vals must be the same"
            " length, got " + String(len(rows)) + ", " + String(len(cols))
            + ", " + String(nnz)
        )
    var config = _embedding_config(
        n_components, 0, norm_laplacian, drop_first, seed, solver
    )
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var trace = IdentityTrace()
    trace.header(
        "spectral embedding (precomputed graph): n_samples="
        + String(n_samples) + " nnz=" + String(nnz)
        + " n_components=" + String(n_components)
        + " norm_laplacian=" + String(norm_laplacian)
        + " drop_first=" + String(drop_first)
        + " seed=" + String(seed)
    )
    var r = rows.copy()
    var c = cols.copy()
    var v = vals.copy()
    var graph = coo_remove_diagonal(CooGraph(n_samples, r^, c^, v^))
    return transform_connectivity(ctx, config, graph, embedding, trace, tolerance)


def spectral_diffmap_graph_host(
    rows_addr: Int,
    cols_addr: Int,
    vals_addr: Int,
    nonzeros: Int,
    n_samples: Int,
    n_comps: Int,
    seed: UInt64,
    mut eigenvectors: List[Float32],
    mut eigenvalues: List[Float32],
    tolerance: Float32 = Float32(1e-5),
) raises -> Int:
    """The diffusion map (lane sc-graph-1, 2026-11-28; Scanpy `tl.diffmap`)
    of the `nonzeros` connectivities given as COO triples at the three host
    addresses (memory the caller keeps alive for the call): their diagonal
    dropped as `spectral_embedding_graph_host` drops it, then
    `spectral/impl/preprocessing/detail/diffmap.mojo` on this binding's
    context. `eigenvectors` comes back `n_samples x n_comps` row-major and
    `eigenvalues` the `n_comps` eigenvalues of the symmetric transition
    matrix, decreasing. Returns `n_comps`.

    lane perf-leftovers-1 (2026-11-29): the triples go up ONCE, read in
    place, and the diagonal is dropped on the device in parallel
    (`transform_diffmap_keep`: a flag launch, a scan and a scatter keep the
    off-diagonal entries in their order, as `coo_remove_diagonal` did). Gone:
    the owned copy of each array, a second copy of each, and the serial host
    filter over every entry that built a third."""
    if n_samples <= 0:
        raise Error("diffusion map: n_samples must be positive, got " + String(n_samples))
    var nnz = nonzeros
    if nnz <= 0:
        raise Error("diffusion map: the connectivity graph has no entries")
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var trace = IdentityTrace()
    trace.header(
        "diffusion map: n_samples=" + String(n_samples) + " nnz=" + String(nnz)
        + " n_comps=" + String(n_comps) + " seed=" + String(seed)
    )
    var rows0 = transfer_upload_ptr[DType.int32](ctx, i32_ptr(rows_addr), nnz, nnz)
    var cols0 = transfer_upload_ptr[DType.int32](ctx, i32_ptr(cols_addr), nnz, nnz)
    var vals0 = transfer_upload_ptr[DType.float32](ctx, f32_ptr(vals_addr), nnz, nnz)
    var state = SpectralPredictionState()
    var k = transform_diffmap_keep(ctx, n_comps, seed, tolerance, n_samples, nnz, rows0^, cols0^, vals0^, state,
                                   trace)
    eigenvectors = state.eigenvectors.copy()
    eigenvalues = List[Float32](capacity=k)
    for i in range(k):  # small-loop(the n_comps eigenvalues): 1 + the Ritz value
        eigenvalues.append(diffmap_eigenvalue(state.eigenvalues[i]))
    trace.record_list_f32("diffmap.eigenvalues", eigenvalues)
    trace.record_list_f32("diffmap.eigenvectors", eigenvectors)
    return k


def spectral_dpt_host(
    eigenvalues: Int,
    eigenvectors: Int,
    n_samples: Int,
    stride: Int,
    n_dcs: Int,
    root: Int,
    mut pseudotime: List[Float32],
    mut scale: List[Float32],
) raises -> Int:
    """The diffusion pseudotime (lane sc-dpt-1, 2026-11-28; Scanpy `tl.dpt`, n_branchings 0) of a fitted
    diffusion map to cell `root`: `eigenvalues` / `eigenvectors` the host addresses of the map's eigenvalues and
    its n_samples x stride eigenvectors, the first `n_dcs` components used
    (`spectral/impl/preprocessing/detail/diffmap.mojo` `transform_dpt` on this binding's context). `pseudotime`
    comes back with n_samples words and `scale` with one (the largest finite distance, -1 for none). Returns 1,
    the output width. The shapes were checked by the caller (`spectral_dpt_check`)."""
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var trace = IdentityTrace()
    trace.header(
        "diffusion pseudotime: n_samples=" + String(n_samples) + " stride=" + String(stride)
        + " n_dcs=" + String(n_dcs) + " root=" + String(root)
    )
    var m = transform_dpt(ctx, eigenvalues, eigenvectors, n_samples, stride, n_dcs, root, pseudotime, trace)
    scale = List[Float32](length=1, fill=m)
    return 1


def spectral_dpt_branches_host(eigenvalues: Int, eigenvectors: Int, n_samples: Int, stride: Int, n_dcs: Int, root: Int,
                               branchings: Int, min_cells: Int, shift: Bool, pseudotime: List[Float32],
                               answer: Int) raises:
    """The branchings of a map (lane w1060; Scanpy `tl.dpt`, n_branchings > 0: spectral/dpt_branch_words.mojo) whose
    pseudotimes `spectral_dpt_host` answered: 3 x n_samples int32 words at the host address `answer`, each cell's
    group, its place in the order by group and pseudotime, and that order's cells."""
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var words = transform_dpt_branches(ctx, eigenvalues, eigenvectors, n_samples, stride, n_dcs, root, branchings,
                                       min_cells, shift, pseudotime)
    unsafe_memcpy(dest=i32_ptr(answer), src=words.unsafe_ptr(), count=len(words))


# ---- dense affinity routes (lane cpu2-l9-neighbors, 2026-10-04) ----------
#: Refusal codes of the two dense entries (returned, not raised, so the
#: Python caller raises its own ValueError by name, in its own order).
comptime SPECTRAL_DENSE_EMPTY = -1
comptime SPECTRAL_DENSE_NONFINITE = -2
comptime SPECTRAL_DENSE_NEGATIVE = -3


def _dense_upload(
    ctx: DeviceContext, dense_addr: Int, n: Int
) raises -> DeviceBuffer[DType.float32]:
    """The caller's n x n float32 matrix on this image's device: host words uploaded once, or, for a NEGATIVE
    `dense_addr` (core/fold_x_word.mojo), the buffer of that slot of the metrics image's resident store, which its
    kernels made on this context: read in place, never written (`dense_graph_scan` and `dense_graph_laplacian` read
    it, `knn_affinity_f32_device_into` too). The returned reference keeps the slot's memory alive."""
    dense_graph_check_size(n)
    if dense_addr < 0:
        return metrics_store_buffer(fold_x_slot(dense_addr), n * n)
    var d = ctx.enqueue_create_buffer[DType.float32](n * n)
    ctx.enqueue_copy(
        dst_buf=d, src_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=dense_addr)
    )
    return d^


def _distances_upload(ctx: DeviceContext, dense_addr: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """The dense precomputed distances of a k-NN affinity (`_dense_upload`), or the one unread word its COO form
    (`dense_addr` 0) hands `knn_affinity_f32_device_into`."""
    if dense_addr == 0:
        return ctx.enqueue_create_buffer[DType.float32](1)
    return _dense_upload(ctx, dense_addr, n)


def _dense_refusal(flags: List[Int32]) -> Int:
    """The COO route's refusal order: no nonzero, then non-finite, then
    negative; 0 when the graph is accepted."""
    if flags[DG_ANY_NONZERO] == Int32(0):
        return SPECTRAL_DENSE_EMPTY
    if flags[DG_NONFINITE] != Int32(0):
        return SPECTRAL_DENSE_NONFINITE
    if flags[DG_NEGATIVE] != Int32(0):
        return SPECTRAL_DENSE_NEGATIVE
    return 0


def _dense_scan(ctx: DeviceContext, mut d: DeviceBuffer[DType.float32], n: Int, mut indptr: DeviceBuffer[DType.int32],
                uneven_out: Int) raises -> List[Int32]:
    """`dense_graph_scan` of the affinity `d`. `uneven_out` (audit w1025a): 0 for an affinity this image built, which is
    symmetric; else the address of an int32 host word, for a caller's own matrix, whose cells are compared across the
    diagonal in the same pass: one that is accepted and not symmetric is replaced by its average with its transpose, as
    scikit-learn's check_symmetric does, scanned again, and the word is 1 (0 otherwise)."""
    if uneven_out == 0:
        return dense_graph_scan(ctx, d, n, indptr)
    var flags = dense_graph_scan[True](ctx, d, n, indptr)
    var uneven = _dense_refusal(flags) == 0 and flags[DG_UNEVEN] != Int32(0)
    if uneven:
        dense_graph_average(ctx, d, n)
        flags = dense_graph_scan(ctx, d, n, indptr)
    i32_ptr(uneven_out).unsafe_store(0, Int32(1) if uneven else Int32(0))
    return flags^


def spectral_fit_predict_dense_host_keep(
    dense_addr: Int,
    n_samples: Int,
    n_clusters: Int,
    n_components: Int,
    n_init: Int,
    n_neighbors: Int,
    eigen_tol: Float32,
    seed: UInt64,
    mut labels: List[Int32],
    mut embedding: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    solver: Int = SPECTRAL_SOLVER_RAW,
    uneven_out: Int = 0,
) raises -> Int:
    """`spectral_fit_predict_graph_host_keep` on the DENSE affinity at
    `dense_addr` (n x n float32, host): one upload, and the COO the host
    scan built (row-major nonzeros, the diagonal kept) compacted on the
    device instead (`dense_graph.mojo`). Returns `n_out`, or a negative
    SPECTRAL_DENSE_* refusal code before any fit work. `uneven_out`:
    `_dense_scan`'s."""
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var d = _dense_upload(ctx, dense_addr, n_samples)
    var n_out = _fit_dense_device(
        ctx, d, n_samples, n_clusters, n_components, n_init, n_neighbors, eigen_tol, seed,
        labels, embedding, state, keep, solver, uneven_out,
    )
    _ = d^
    return n_out


def _fit_dense_device(
    ctx: DeviceContext,
    mut d: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_clusters: Int,
    n_components: Int,
    n_init: Int,
    n_neighbors: Int,
    eigen_tol: Float32,
    seed: UInt64,
    mut labels: List[Int32],
    mut embedding: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    solver: Int = SPECTRAL_SOLVER_RAW,
    uneven_out: Int = 0,
) raises -> Int:
    """The dense fit on the n x n affinity ALREADY on this image's device in
    `d`: the scan, the compaction and the fit, as
    `spectral_fit_predict_dense_host_keep` after its upload (lane vdf-misc4,
    2026-11-24). Returns `n_out`, or a negative SPECTRAL_DENSE_* refusal code
    before any fit work. `uneven_out`: `_dense_scan`'s."""
    var config = _config(
        n_clusters, n_components, n_init, n_neighbors, eigen_tol, seed, solver
    )
    var indptr = ctx.enqueue_create_buffer[DType.int32](n_samples + 1)
    var flags = _dense_scan(ctx, d, n_samples, indptr, uneven_out)
    var code = _dense_refusal(flags)
    if code != 0:
        return code
    var trace = IdentityTrace()
    trace.header(
        "spectral clustering (dense affinity): n_samples="
        + String(n_samples) + " kept=" + String(Int(flags[DG_TOTAL]))
        + " n_clusters=" + String(n_clusters)
        + " n_components=" + String(n_components)
        + " n_init=" + String(n_init)
        + " eigen_tol=" + String(eigen_tol)
        + " seed=" + String(seed)
    )
    fit_predict_dense_connectivity_keep(
        ctx, config, d, n_samples, Int(flags[DG_TOTAL]), indptr^, labels, embedding, state, keep, trace
    )
    return state.columns  # (the embedding may lie in a slot, its list empty: `SpectralPredictionState.embedding_there`)


def spectral_embedding_dense_host(
    dense_addr: Int,
    n_samples: Int,
    n_components: Int,
    norm_laplacian: Bool,
    drop_first: Bool,
    seed: UInt64,
    mut embedding: List[Float32],
    tolerance: Float32 = Float32(1e-5),
    solver: Int = SPECTRAL_SOLVER_RAW,
    uneven_out: Int = 0,
    there: Int = 0,
) raises -> Int:
    """`spectral_embedding_graph_host` on the DENSE affinity at
    `dense_addr` (n x n float32, host): the diagonal dropped as that route's
    `coo_remove_diagonal` drops it, the graph compacted on the device.
    Returns `n_out`, or a negative SPECTRAL_DENSE_* refusal code.
    `uneven_out`: `_dense_scan`'s."""
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var d = _dense_upload(ctx, dense_addr, n_samples)
    var n_out = _embedding_dense_device(
        ctx, d, n_samples, n_components, norm_laplacian, drop_first, seed, embedding, tolerance, solver, uneven_out,
        there,
    )
    _ = d^
    return n_out


def _embedding_dense_device(
    ctx: DeviceContext,
    mut d: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_components: Int,
    norm_laplacian: Bool,
    drop_first: Bool,
    seed: UInt64,
    mut embedding: List[Float32],
    tolerance: Float32,
    solver: Int,
    uneven_out: Int = 0,
    there: Int = 0,
) raises -> Int:
    """The dense embedding on the n x n affinity ALREADY on this image's
    device in `d`: the scan, the compaction and the transform, as
    `spectral_embedding_dense_host` after its upload. `uneven_out`:
    `_dense_scan`'s. `there`: `_embedding_config`'s."""
    var config = _embedding_config(
        n_components, 0, norm_laplacian, drop_first, seed, solver, there
    )
    var indptr = ctx.enqueue_create_buffer[DType.int32](n_samples + 1)
    var flags = _dense_scan(ctx, d, n_samples, indptr, uneven_out)
    var code = _dense_refusal(flags)
    if code != 0:
        return code
    var trace = IdentityTrace()
    trace.header(
        "spectral embedding (dense affinity): n_samples="
        + String(n_samples) + " kept=" + String(Int(flags[DG_TOTAL]))
        + " n_components=" + String(n_components)
        + " norm_laplacian=" + String(norm_laplacian)
        + " drop_first=" + String(drop_first)
        + " seed=" + String(seed)
    )
    var n_out = transform_dense_connectivity(
        ctx, config, d, n_samples, Int(flags[DG_TOTAL]), indptr^, embedding, trace, tolerance
    )
    return n_out


def _affinity_buffer(ctx: DeviceContext, affinity_out: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """The n x n buffer a generated affinity is written into: one of this call's own, or, for a NEGATIVE `affinity_out`
    (core/fold_x_word.mojo), that slot of the metrics image's resident store, which the estimator keeps for its
    `affinity_matrix_`: built there and read there by the solve, no copy of it made (audit w1025a)."""
    if affinity_out < 0:
        return metrics_store_buffer(fold_x_slot(affinity_out), n * n)
    return ctx.enqueue_create_buffer[DType.float32](max(n * n, 1))


def _affinity_publish(ctx: DeviceContext, mut d: DeviceBuffer[DType.float32], n: Int, affinity_out: Int) raises:
    """The generated affinity's one copy to the estimator's public
    `affinity_matrix_` (n x n float32 at the host address `affinity_out`),
    when asked (0 = the standalone function: nothing comes back; a negative
    word: `_affinity_buffer` made `d` the slot itself)."""
    if affinity_out > 0 and n > 0:
        ctx.enqueue_copy(
            dst_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=affinity_out),
            src_buf=d.create_sub_buffer[DType.float32](0, n * n),
        )
        ctx.synchronize()


def spectral_embedding_kernel_host(
    x_addr: Int,
    n_samples: Int,
    n_features: Int,
    kernel: SpectralKernel,
    affinity_out: Int,
    n_components: Int,
    norm_laplacian: Bool,
    drop_first: Bool,
    seed: UInt64,
    mut embedding: List[Float32],
    tolerance: Float32 = Float32(1e-5),
    solver: Int = SPECTRAL_SOLVER_RAW,
    there: Int = 0,
) raises -> Int:
    """A kernel affinity ('rbf') on this image's device (lane vdf-misc3,
    2026-11-24): X uploaded once, exp(-gamma ||x_i - x_j||^2) built on the
    device (`kernel_affinity_device`), copied once to
    `affinity_out` when the estimator publishes it, and the dense embedding
    run on the same device buffer. Was: the x_decomp image built it, the n x n
    went to the host and this image uploaded it again."""
    dense_graph_check_size(n_samples)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var d = _affinity_buffer(ctx, affinity_out, n_samples)
    kernel_affinity_device(ctx, x_addr, n_samples, n_features, kernel, d)
    _affinity_publish(ctx, d, n_samples, affinity_out)
    var n_out = _embedding_dense_device(
        ctx, d, n_samples, n_components, norm_laplacian, drop_first, seed, embedding, tolerance, solver, 0, there
    )
    _ = d^
    return n_out


def spectral_embedding_knn_host(
    dense_addr: Int,
    row_addr: Int,
    column_addr: Int,
    value_addr: Int,
    nnz: Int,
    n_samples: Int,
    n_neighbors: Int,
    status_addr: Int,
    affinity_out: Int,
    n_components: Int,
    norm_laplacian: Bool,
    drop_first: Bool,
    seed: UInt64,
    mut embedding: List[Float32],
    tolerance: Float32 = Float32(1e-5),
    solver: Int = SPECTRAL_SOLVER_RAW,
    there: Int = 0,
) raises -> Int:
    """affinity='precomputed_nearest_neighbors' on this image's device (lane
    vdf-misc3, 2026-11-24): the precomputed distances (dense at `dense_addr`,
    or COO triples when `dense_addr` is 0) uploaded once, the connectivity
    affinity built on the device (`knn_affinity_f32_device_into`, the base
    image's kernels and bytes), its 3 status words to `status_addr`; a
    refusal returns SPECTRAL_KNN_REFUSED before any embedding work. Then the
    one copy to `affinity_out` when asked and the dense embedding on the same
    device buffer. Was: the base image built it into host storage and this
    image uploaded it again."""
    dense_graph_check_size(n_samples)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var d = _affinity_buffer(ctx, affinity_out, n_samples)
    knn_affinity_f32_device_into(
        ctx, _distances_upload(ctx, dense_addr, n_samples), row_addr, column_addr, value_addr, nnz, dense_addr == 0,
        n_samples, n_neighbors, d, status_addr,
    )
    if MutPointer[Int32, MutAnyOrigin](unsafe_from_address=status_addr)[unsafe_offset=0] != Int32(0):
        _ = d^
        return SPECTRAL_KNN_REFUSED
    _affinity_publish(ctx, d, n_samples, affinity_out)
    var n_out = _embedding_dense_device(
        ctx, d, n_samples, n_components, norm_laplacian, drop_first, seed, embedding, tolerance, solver, 0, there
    )
    _ = d^
    return n_out


def spectral_fit_predict_kernel_host(
    x_addr: Int,
    n_samples: Int,
    n_features: Int,
    kernel: SpectralKernel,
    affinity_out: Int,
    n_clusters: Int,
    n_components: Int,
    n_init: Int,
    n_neighbors: Int,
    eigen_tol: Float32,
    seed: UInt64,
    mut labels: List[Int32],
    mut embedding: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> Int:
    """SpectralClustering's kernel affinities ('rbf' and, lane w1289,
    scikit-learn's other kernel names) on this image's device (lane
    vdf-misc4, 2026-11-24): X uploaded once, the kernel of every two rows
    built on the device (`kernel_affinity_device`, as
    `spectral_embedding_kernel_host`), copied once to `affinity_out` (the
    estimator's public `affinity_matrix_`; 0 for none) and the dense fit run
    on the same device buffer. Was: the x_decomp image built it, the n x n
    went to the host and this image uploaded it again
    (`spectral_fit_predict_dense_host_keep`)."""
    dense_graph_check_size(n_samples)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var d = _affinity_buffer(ctx, affinity_out, n_samples)
    kernel_affinity_device(ctx, x_addr, n_samples, n_features, kernel, d)
    _affinity_publish(ctx, d, n_samples, affinity_out)
    var n_out = _fit_dense_device(
        ctx, d, n_samples, n_clusters, n_components, n_init, n_neighbors, eigen_tol, seed,
        labels, embedding, state, keep, solver,
    )
    _ = d^
    return n_out


def spectral_fit_predict_knn_host(
    dense_addr: Int,
    row_addr: Int,
    column_addr: Int,
    value_addr: Int,
    nnz: Int,
    n_samples: Int,
    affinity_neighbors: Int,
    status_addr: Int,
    affinity_out: Int,
    n_clusters: Int,
    n_components: Int,
    n_init: Int,
    n_neighbors: Int,
    eigen_tol: Float32,
    seed: UInt64,
    mut labels: List[Int32],
    mut embedding: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> Int:
    """SpectralClustering affinity='precomputed_nearest_neighbors' on this
    image's device (lane vdf-misc4, 2026-11-24): the precomputed distances
    (dense at `dense_addr`, or COO triples when it is 0) uploaded once, the
    connectivity affinity built on the device (`knn_affinity_f32_device_into`,
    the base image's kernels and bytes) with `affinity_neighbors`, its 3
    status words to `status_addr`; a refusal returns SPECTRAL_KNN_REFUSED
    before any fit work. Then the one copy to `affinity_out` and the dense fit
    on the same device buffer. Was: the base image built it into host storage
    and this image uploaded it again."""
    dense_graph_check_size(n_samples)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var d = _affinity_buffer(ctx, affinity_out, n_samples)
    knn_affinity_f32_device_into(
        ctx, _distances_upload(ctx, dense_addr, n_samples), row_addr, column_addr, value_addr, nnz, dense_addr == 0,
        n_samples, affinity_neighbors, d, status_addr,
    )
    if MutPointer[Int32, MutAnyOrigin](unsafe_from_address=status_addr)[unsafe_offset=0] != Int32(0):
        _ = d^
        return SPECTRAL_KNN_REFUSED
    _affinity_publish(ctx, d, n_samples, affinity_out)
    var n_out = _fit_dense_device(
        ctx, d, n_samples, n_clusters, n_components, n_init, n_neighbors, eigen_tol, seed,
        labels, embedding, state, keep, solver,
    )
    _ = d^
    return n_out
