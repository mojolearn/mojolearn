# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native spectral marshalling and result ownership, shared by boundary adapters.

The backend selects the established image's numerical functions. All loads,
output room guards and copies are the existing binding work; this module adds
no solver, numerical data loop, transfer or algorithm selection threshold.
"""
from std.memory import unsafe_memcpy
from core.hostptr import f32_ptr, i32_ptr, read_f32, read_i32
from core.fold_x_word import fold_x_slot
from spectral.spectral_native_api import (
    SpectralInput, SpectralStateView, SpectralFitRequest, SpectralEmbeddingRequest,
    SpectralQueryShape, SpectralQueryRequest, SpectralPrepareRequest,
    SpectralResidentQueryRequest, SpectralNativeKernels,
    SPECTRAL_DATASET, SPECTRAL_GRAPH, SPECTRAL_DENSE, SPECTRAL_KERNEL, SPECTRAL_KNN, SPECTRAL_DATASET_STORE,
    SPECTRAL_DIFFMAP, SPECTRAL_DPT,
)
from spectral.impl.spectral_predict_common import (
    SpectralPredictionState, SpectralPrediction, spectral_predict_validate,
    spectral_predict_check_state, spectral_reads_rows,
)


struct SpectralFitResult(Movable):
    var columns: Int
    var labels: List[Int32]
    var embedding: List[Float32]
    var state: SpectralPredictionState

    def __init__(out self):
        self.columns = 0
        self.labels = List[Int32]()
        self.embedding = List[Float32]()
        self.state = SpectralPredictionState()


struct SpectralEmbeddingResult(Movable):
    var columns: Int
    var embedding: List[Float32]
    #: SPECTRAL_DIFFMAP only: the eigenvalues, one per column.
    var eigenvalues: List[Float32]

    def __init__(out self):
        self.columns = 0
        self.embedding = List[Float32]()
        self.eigenvalues = List[Float32]()


def spectral_guard_fit(result: SpectralFitResult, request: SpectralFitRequest) raises:
    var rows = request.input.rows
    var columns = request.options.components
    if request.labels > 0 and len(result.labels) != rows:
        raise Error("spectral clustering: the kernel returned " + String(len(result.labels))
                    + " labels for " + String(rows)
                    + " samples; the output buffer was sized for n_samples")
    if request.embedding > 0 and len(result.embedding) != rows * columns:
        raise Error("spectral clustering: the kernel returned " + String(len(result.embedding))
                    + " embedding floats, but the output buffer was sized for n_samples * n_components = "
                    + String(rows * columns))


def spectral_guard_embedding(embedding: List[Float32], rows: Int, columns: Int, room: Int) raises:
    if columns != room or len(embedding) != rows * room:
        raise Error("spectral embedding: the kernel returned " + String(len(embedding))
                    + " floats in " + String(columns) + " columns, but the output buffer"
                    " was sized for " + String(rows) + " x " + String(room))


def spectral_write_state(state: SpectralPredictionState, view: SpectralStateView,
                         rows: Int, components: Int, clusters: Int) raises:
    spectral_predict_check_state(state, rows, components, clusters)
    var eigenvalues = f32_ptr(view.eigenvalues)
    var eigenvectors = f32_ptr(view.eigenvectors)
    var diagonal = f32_ptr(view.diagonal)
    var centroids = f32_ptr(view.centroids)
    unsafe_memcpy(dest=eigenvalues, src=state.eigenvalues.unsafe_ptr(), count=len(state.eigenvalues))
    unsafe_memcpy(dest=eigenvectors, src=state.eigenvectors.unsafe_ptr(), count=len(state.eigenvectors))
    unsafe_memcpy(dest=diagonal, src=state.diag.unsafe_ptr(), count=len(state.diag))
    unsafe_memcpy(dest=centroids, src=state.centroids.unsafe_ptr(), count=len(state.centroids))


def spectral_read_state(view: SpectralStateView, shape: SpectralQueryShape) raises -> SpectralPredictionState:
    var state = SpectralPredictionState()
    state.eigenvalues = read_f32(view.eigenvalues, max(0, shape.components))
    state.eigenvectors = read_f32(view.eigenvectors, max(0, shape.training_rows * shape.components))
    state.diag = read_f32(view.diagonal, max(0, shape.training_rows))
    state.centroids = read_f32(view.centroids, max(0, shape.clusters * shape.components))
    return state^


def spectral_write_fit(request: SpectralFitRequest, result: SpectralFitResult) raises -> Int:
    var dense_kind = (request.input.route == SPECTRAL_DENSE or request.input.route == SPECTRAL_KERNEL
                      or request.input.route == SPECTRAL_KNN)
    if dense_kind and result.columns < 0:
        return result.columns
    # (lane w1144) an answer left in a slot, and labels nobody asked for, are no host list here
    spectral_guard_fit(result, request)
    if request.options.keep_state:
        spectral_write_state(result.state, request.state, request.input.rows,
                             request.options.components, request.options.clusters)
    if request.labels > 0:
        unsafe_memcpy(dest=i32_ptr(request.labels), src=result.labels.unsafe_ptr(), count=request.input.rows)
    if request.embedding > 0:
        unsafe_memcpy(dest=f32_ptr(request.embedding), src=result.embedding.unsafe_ptr(), count=len(result.embedding))
    _ = result
    return result.columns


def spectral_write_embedding(request: SpectralEmbeddingRequest,
                             result: SpectralEmbeddingResult) raises -> Int:
    var dense_kind = (request.input.route == SPECTRAL_DENSE or request.input.route == SPECTRAL_KERNEL
                      or request.input.route == SPECTRAL_KNN)
    if dense_kind and result.columns < 0:
        return result.columns
    if request.embedding < 0:
        # (lane w1144) the embedding lies in the caller's hand-off slot (the slot, dense and affinity routes of a device
        # image leave it there): no word of it here. The member reads the width
        return result.columns
    spectral_guard_embedding(result.embedding, request.input.rows, result.columns,
                             request.options.output_components)
    unsafe_memcpy(dest=f32_ptr(request.embedding), src=result.embedding.unsafe_ptr(), count=len(result.embedding))
    # SPECTRAL_DIFFMAP's eigenvalues are written in its own branch of
    # `SpectralKernels.embedding_result`, reached only after every released
    # route's test (lane zero-cost-existing-1): a released route pays no
    # route compare here, as at the release.
    _ = result
    return result.columns


def spectral_write_diffmap_eigenvalues(request: SpectralEmbeddingRequest,
                                       result: SpectralEmbeddingResult) raises:
    """SPECTRAL_DIFFMAP: the embedding's guard (the order of the released
    refusals: the embedding's shape first), then the eigenvalues, one per
    column, into the request's `source` words."""
    spectral_guard_embedding(result.embedding, request.input.rows, result.columns,
                             request.options.output_components)
    if len(result.eigenvalues) != result.columns:
        raise Error("diffusion map: the kernel returned " + String(len(result.eigenvalues))
                    + " eigenvalues for " + String(result.columns) + " components")
    unsafe_memcpy(dest=f32_ptr(request.input.source), src=result.eigenvalues.unsafe_ptr(),
                  count=len(result.eigenvalues))
    _ = result


def spectral_dpt_check(request: SpectralEmbeddingRequest) raises:
    """SPECTRAL_DPT's words (lane sc-dpt-1): at least one cell, 1 <= components used <= the row stride, an output
    width of 1, the root a row, and the three host addresses present. The door refuses each case by name first;
    this is the image's own guard."""
    var rows = request.input.rows
    var used = request.input.features
    var stride = request.options.lanczos_components
    var root = request.options.neighbors
    if rows < 1:
        raise Error("diffusion pseudotime: the map must hold at least one cell, got " + String(rows))
    if used < 1 or used > stride:
        raise Error("diffusion pseudotime: " + String(used) + " components used of a stride of " + String(stride))
    if request.options.output_components != 1:
        raise Error("diffusion pseudotime: the output width must be 1, got " + String(request.options.output_components))
    if root < 0 or root >= rows:
        raise Error("diffusion pseudotime: root " + String(root) + " is not a row of " + String(rows))
    _ = f32_ptr(request.input.source)
    _ = f32_ptr(request.input.graph_values)
    _ = f32_ptr(request.input.status)
    if request.input.nonzeros < 0:
        raise Error("diffusion pseudotime: " + String(request.input.nonzeros) + " branchings")
    if request.input.nonzeros > 0:
        _ = i32_ptr(request.input.graph_rows)


def spectral_write_prediction(result: SpectralPrediction, labels: Int, embedding: Int,
                              shape: SpectralQueryShape, check_output: Bool) raises:
    if check_output and (len(result.labels) != shape.rows or len(result.embedding) != shape.rows * shape.components):
        raise Error("spectral_predict: the kernel returned the wrong number of outputs")
    unsafe_memcpy(dest=i32_ptr(labels), src=result.labels.unsafe_ptr(), count=shape.rows)
    unsafe_memcpy(dest=f32_ptr(embedding), src=result.embedding.unsafe_ptr(), count=shape.rows * shape.components)
    _ = result


trait SpectralBackend:
    @staticmethod
    def mode() raises -> Int: ...
    @staticmethod
    def capabilities() raises -> Int: ...
    @staticmethod
    def dataset_copy_count(count: Int) -> Int: ...
    @staticmethod
    def check_query_output() -> Bool: ...
    @staticmethod
    def fit_dataset(request: SpectralFitRequest, source: List[Float32], mut result: SpectralFitResult) raises: ...
    @staticmethod
    def fit_graph(request: SpectralFitRequest, rows: List[Int32], columns: List[Int32],
                  values: List[Float32], mut result: SpectralFitResult) raises: ...
    @staticmethod
    def fit_dense(request: SpectralFitRequest, mut result: SpectralFitResult) raises: ...
    @staticmethod
    def fit_dataset_store(request: SpectralFitRequest, mut result: SpectralFitResult) raises: ...
    @staticmethod
    def fit_affinity(request: SpectralFitRequest, mut result: SpectralFitResult) raises: ...
    @staticmethod
    def embed_dataset(request: SpectralEmbeddingRequest, source: List[Float32], mut result: SpectralEmbeddingResult) raises: ...
    @staticmethod
    def embed_graph(request: SpectralEmbeddingRequest, rows: List[Int32], columns: List[Int32],
                    values: List[Float32], mut result: SpectralEmbeddingResult) raises: ...
    @staticmethod
    def embed_dense(request: SpectralEmbeddingRequest, mut result: SpectralEmbeddingResult) raises: ...
    @staticmethod
    def embed_affinity(request: SpectralEmbeddingRequest, mut result: SpectralEmbeddingResult) raises: ...
    @staticmethod
    def embed_dataset_store(request: SpectralEmbeddingRequest, mut result: SpectralEmbeddingResult) raises: ...
    # SPECTRAL_DIFFMAP (lane sc-graph-1): the diffusion map of a COO graph; the image reads the
    # `request.input.nonzeros` COO words at graph_rows / graph_columns / graph_values (lane perf-leftovers-1).
    @staticmethod
    def embed_diffmap(request: SpectralEmbeddingRequest, mut result: SpectralEmbeddingResult) raises: ...
    # SPECTRAL_DPT (lane sc-dpt-1): the diffusion pseudotime of a fitted map; `result.embedding` receives the
    # rows pseudotimes and `result.eigenvalues` the one scale word.
    @staticmethod
    def embed_dpt(request: SpectralEmbeddingRequest, mut result: SpectralEmbeddingResult) raises: ...
    @staticmethod
    def query(source: List[Float32], training: List[Float32], shape: SpectralQueryShape,
              state: SpectralPredictionState) raises -> SpectralPrediction: ...
    @staticmethod
    def prepare(var training: List[Float32], shape: SpectralQueryShape,
                state: SpectralPredictionState) raises -> Int: ...
    @staticmethod
    def query_resident(handle: Int, source: List[Float32], shape: SpectralQueryShape) raises -> SpectralPrediction: ...
    # SPECTRAL_CAP_DEV_QUERY (lane vdf-scope-cluster8): the training rows / the queries in a resident-store slot.
    @staticmethod
    def prepare_slot(slot: Int, shape: SpectralQueryShape, state: SpectralPredictionState) raises -> Int: ...
    # (lane w1144) `labels_there`: a hand-off slot's negative word the labels are left in, 0 for host labels;
    # `embedding_home` False: the extended embedding is not read home.
    @staticmethod
    def query_resident_slot(handle: Int, slot: Int, shape: SpectralQueryShape, labels_there: Int,
                            embedding_home: Bool) raises -> SpectralPrediction: ...
    @staticmethod
    def release(handle: Int) raises: ...
    @staticmethod
    def resident_count() raises -> Int: ...


struct SpectralKernels[B: SpectralBackend](SpectralNativeKernels):
    @staticmethod
    def mode() raises -> Int:
        return Self.B.mode()

    @staticmethod
    def capabilities() raises -> Int:
        return Self.B.capabilities()

    @staticmethod
    def fit_result(r: SpectralFitRequest) raises -> SpectralFitResult:
        var result = SpectralFitResult()
        # (lane w1144) where the answers go (spectral/spectral_native_api.mojo `SpectralFitRequest`)
        result.state.labels_there = min(r.labels, 0)
        result.state.embedding_there = min(r.embedding, 0)
        result.state.labels_wanted = r.labels != 0
        if r.input.route == SPECTRAL_DATASET:
            var source = read_f32(r.input.source, Self.B.dataset_copy_count(r.input.rows * r.input.features))
            _ = f32_ptr(r.embedding)
            Self.B.fit_dataset(r, source, result)
            _ = source
        elif r.input.route == SPECTRAL_GRAPH:
            var rows = read_i32(r.input.graph_rows, max(0, r.input.nonzeros))
            var columns = read_i32(r.input.graph_columns, max(0, r.input.nonzeros))
            var values = read_f32(r.input.graph_values, max(0, r.input.nonzeros))
            _ = f32_ptr(r.embedding)
            Self.B.fit_graph(r, rows, columns, values, result)
            _ = rows
            _ = columns
            _ = values
        elif r.input.route == SPECTRAL_DENSE:
            _ = f32_ptr(r.input.source)
            _ = f32_ptr(r.embedding)
            Self.B.fit_dense(r, result)
        elif r.input.route == SPECTRAL_KERNEL or r.input.route == SPECTRAL_KNN:
            # lane vdf-misc4: the affinity is generated on this image's device
            # from X (rbf) or the precomputed distances (knn) and the dense fit
            # reads it there.
            _ = f32_ptr(r.embedding)
            Self.B.fit_affinity(r, result)
        elif r.input.route == SPECTRAL_DATASET_STORE:
            # lane vdf-scope-cluster4: the dataset route over a slot of the image's resident store.
            _ = f32_ptr(r.embedding)
            Self.B.fit_dataset_store(r, result)
        else:
            raise Error("Spectral native ABI: unknown fit input route")
        return result^

    @staticmethod
    def fit(r: SpectralFitRequest) raises -> Int:
        var result = Self.fit_result(r)
        return spectral_write_fit(r, result)

    @staticmethod
    def embedding_result(r: SpectralEmbeddingRequest) raises -> SpectralEmbeddingResult:
        var result = SpectralEmbeddingResult()
        if r.input.route == SPECTRAL_DATASET:
            var source = read_f32(r.input.source, Self.B.dataset_copy_count(r.input.rows * r.input.features))
            _ = f32_ptr(r.embedding)
            Self.B.embed_dataset(r, source, result)
            _ = source
        elif r.input.route == SPECTRAL_GRAPH:
            var rows = read_i32(r.input.graph_rows, max(0, r.input.nonzeros))
            var columns = read_i32(r.input.graph_columns, max(0, r.input.nonzeros))
            var values = read_f32(r.input.graph_values, max(0, r.input.nonzeros))
            _ = f32_ptr(r.embedding)
            Self.B.embed_graph(r, rows, columns, values, result)
            _ = rows
            _ = columns
            _ = values
        elif r.input.route == SPECTRAL_DENSE:
            _ = f32_ptr(r.input.source)
            _ = f32_ptr(r.embedding)
            Self.B.embed_dense(r, result)
        elif r.input.route == SPECTRAL_KERNEL or r.input.route == SPECTRAL_KNN:
            # lane vdf-misc3: the affinity is generated on this image's device
            # from X (rbf) or the precomputed distances (knn) and stays there.
            _ = f32_ptr(r.embedding)
            Self.B.embed_affinity(r, result)
        elif r.input.route == SPECTRAL_DATASET_STORE:
            # lane vdf-scope-cluster6: the dataset route over a slot of the image's resident store.
            _ = f32_ptr(r.embedding)
            Self.B.embed_dataset_store(r, result)
        elif r.input.route == SPECTRAL_DIFFMAP:
            # lane sc-graph-1: the diffusion map of the COO connectivities. lane perf-leftovers-1: each image
            # reads the caller's COO words itself (the device uploads them once, in place; the host column takes
            # its one owned copy), so the three host copies made here before the device upload are gone.
            _ = i32_ptr(r.input.graph_rows)
            _ = i32_ptr(r.input.graph_columns)
            _ = f32_ptr(r.input.graph_values)
            _ = f32_ptr(r.embedding)
            _ = f32_ptr(r.input.source)
            Self.B.embed_diffmap(r, result)
            # its eigenvalues here, behind the released routes' tests (the
            # embedding itself is written by `spectral_write_embedding`)
            spectral_write_diffmap_eigenvalues(r, result)
        elif r.input.route == SPECTRAL_DPT:
            # lane sc-dpt-1: the diffusion pseudotime, tested after every other route (no released route pays
            # its compare). The pseudotimes are written by `spectral_write_embedding` (width 1); the scale here.
            spectral_dpt_check(r)
            _ = f32_ptr(r.embedding)
            Self.B.embed_dpt(r, result)
            if len(result.eigenvalues) != 1:
                raise Error("diffusion pseudotime: the kernel returned " + String(len(result.eigenvalues))
                            + " scale words where 1 was expected")
            f32_ptr(r.input.status).unsafe_store(0, result.eigenvalues[0])
        else:
            raise Error("Spectral native ABI: unknown embedding input route")
        return result^

    @staticmethod
    def embed(r: SpectralEmbeddingRequest) raises -> Int:
        var result = Self.embedding_result(r)
        return spectral_write_embedding(r, result)

    @staticmethod
    def query(r: SpectralQueryRequest) raises -> Int:
        var reads = spectral_reads_rows(r.shape.affinity)
        var source = read_f32(r.source, max(0, r.shape.rows * (r.shape.features if reads else r.shape.training_rows)))
        var training = List[Float32]()
        if reads:
            training = read_f32(r.training, max(0, r.shape.training_rows * r.shape.features))
        var state = spectral_read_state(r.state, r.shape)
        _ = i32_ptr(r.labels)
        _ = f32_ptr(r.embedding)
        var result = Self.B.query(source, training, r.shape, state)
        spectral_write_prediction(result, r.labels, r.embedding, r.shape, Self.B.check_query_output())
        _ = source
        _ = training
        _ = state
        return 0

    @staticmethod
    def prepare(r: SpectralPrepareRequest) raises -> Int:
        spectral_predict_validate(r.shape.training_rows, r.shape.rows, r.shape.features,
                                  r.shape.components, r.shape.clusters, r.shape.neighbors, r.shape.affinity)
        var state = spectral_read_state(r.state, r.shape)
        if r.training < 0:
            # SPECTRAL_CAP_DEV_QUERY: the training rows are a slot of the image's resident store (no host read).
            return Self.B.prepare_slot(fold_x_slot(r.training), r.shape, state)
        var training = List[Float32]()
        if spectral_reads_rows(r.shape.affinity):
            training = read_f32(r.training, max(0, r.shape.training_rows * r.shape.features))
        return Self.B.prepare(training^, r.shape, state)

    @staticmethod
    def query_resident(r: SpectralResidentQueryRequest) raises -> Int:
        if r.source < 0 and r.labels < 0:
            # (lane w1144) the queries in a slot and the labels left in one; the embedding only where the caller asked it
            var there = Self.B.query_resident_slot(r.handle, fold_x_slot(r.source), r.shape, r.labels, r.embedding != 0)
            if r.embedding != 0:
                if len(there.embedding) != r.shape.rows * r.shape.components:
                    raise Error("spectral_predict: the kernel returned the wrong number of outputs")
                unsafe_memcpy(dest=f32_ptr(r.embedding), src=there.embedding.unsafe_ptr(), count=len(there.embedding))
                _ = len(there.embedding)
            return 0
        _ = i32_ptr(r.labels)
        _ = f32_ptr(r.embedding)
        if r.source < 0:
            # SPECTRAL_CAP_DEV_QUERY: the queries are a slot of the image's resident store (no host read).
            var on_device = Self.B.query_resident_slot(r.handle, fold_x_slot(r.source), r.shape, 0, True)
            spectral_write_prediction(on_device, r.labels, r.embedding, r.shape, True)
            return 0
        var width = r.shape.features if spectral_reads_rows(r.shape.affinity) else r.shape.training_rows
        var source = read_f32(r.source, max(0, r.shape.rows * width))
        var result = Self.B.query_resident(r.handle, source, r.shape)
        spectral_write_prediction(result, r.labels, r.embedding, r.shape, True)
        _ = source
        return 0

    @staticmethod
    def release(handle: Int) raises:
        Self.B.release(handle)

    @staticmethod
    def resident_count() raises -> Int:
        return Self.B.resident_count()
