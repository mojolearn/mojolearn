# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Device spectral adapter: the existing numerical entries and their image context."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from spectral.spectral_native_api import (
    SpectralFitRequest, SpectralEmbeddingRequest, SpectralQueryShape,
    SPECTRAL_CAP_DENSE, SPECTRAL_CAP_RESIDENT, SPECTRAL_CAP_AFFINITY, SPECTRAL_CAP_DEV_STORE, SPECTRAL_KERNEL,
    SPECTRAL_CAP_DEV_QUERY,
)
from spectral.spectral_native_execution import (
    SpectralBackend, SpectralKernels, SpectralFitResult, SpectralEmbeddingResult,
)
from spectral.impl.spectral_predict_common import (
    SpectralPredictionState, SpectralPrediction, spectral_kernel_of, spectral_negative_entry, spectral_reads_rows,
)
from metrics.metrics_store import metrics_store_buffer, metrics_store_ctx
from core.zero_row_device import device_first_negative_word
from spectral.estimator import spectral_fit_predict_dataset_resident_keep, spectral_embedding_dataset_resident
from spectral.estimator import (
    spectral_fit_predict_dataset_host_keep, spectral_fit_predict_graph_host_keep,
    spectral_fit_predict_dense_host_keep, spectral_embedding_dataset_host,
    spectral_embedding_graph_host, spectral_embedding_dense_host, spectral_predict_host,
    spectral_embedding_kernel_host, spectral_embedding_knn_host,
    spectral_fit_predict_kernel_host, spectral_fit_predict_knn_host, spectral_diffmap_graph_host,
    spectral_dpt_host, spectral_dpt_branches_host,
)
from spectral.impl.spectral_predict_resident import (
    spectral_resident_prepare, spectral_resident_predict, spectral_resident_release,
    spectral_resident_count, spectral_resident_prepare_slot,
)


struct SpectralDeviceBackend(SpectralBackend):
    @staticmethod
    def mode() raises -> Int:
        return Int(GLOBAL_NUMERIC_MODE)

    @staticmethod
    def capabilities() raises -> Int:
        # SPECTRAL_CAP_DEV_STORE (lane vdf-scope-cluster4): fit's dataset route over a slot of the image's
        # resident store (metrics/metrics_store.mojo). SPECTRAL_CAP_DEV_QUERY (lane vdf-scope-cluster8): prepare /
        # query_resident over slots of that store.
        return (SPECTRAL_CAP_DENSE | SPECTRAL_CAP_RESIDENT | SPECTRAL_CAP_AFFINITY | SPECTRAL_CAP_DEV_STORE
                | SPECTRAL_CAP_DEV_QUERY)

    @staticmethod
    def dataset_copy_count(count: Int) -> Int:
        # Preserve this image's existing low-level negative-count refusal.
        return max(0, count)

    @staticmethod
    def check_query_output() -> Bool:
        return True

    @staticmethod
    def fit_dataset(r: SpectralFitRequest, source: List[Float32], mut result: SpectralFitResult) raises:
        # The non-keep entry is a wrapper calling this same function with False.
        result.columns = spectral_fit_predict_dataset_host_keep(
            source, r.input.rows, r.input.features, r.options.clusters,
            r.options.components, r.options.initializations, r.options.neighbors,
            Float32(r.options.tolerance), UInt64(r.options.seed), result.labels,
            result.embedding, result.state, r.options.keep_state, r.options.solver,
        )

    @staticmethod
    def fit_graph(r: SpectralFitRequest, rows: List[Int32], columns: List[Int32],
                  values: List[Float32], mut result: SpectralFitResult) raises:
        result.columns = spectral_fit_predict_graph_host_keep(
            rows, columns, values, r.input.rows, r.options.clusters, r.options.components,
            r.options.initializations, r.options.neighbors, Float32(r.options.tolerance),
            UInt64(r.options.seed), result.labels, result.embedding, result.state,
            r.options.keep_state, r.options.solver,
        )

    @staticmethod
    def fit_dense(r: SpectralFitRequest, mut result: SpectralFitResult) raises:
        result.columns = spectral_fit_predict_dense_host_keep(
            r.input.source, r.input.rows, r.options.clusters, r.options.components,
            r.options.initializations, r.options.neighbors, Float32(r.options.tolerance),
            UInt64(r.options.seed), result.labels, result.embedding, result.state,
            r.options.keep_state, r.options.solver, r.input.status,
        )

    @staticmethod
    def fit_dataset_store(r: SpectralFitRequest, mut result: SpectralFitResult) raises:
        """`fit_dataset` over the rows in slot `r.input.source` of the resident store (no upload)."""
        var data = metrics_store_buffer(r.input.source, max(1, r.input.rows * r.input.features))
        result.columns = spectral_fit_predict_dataset_resident_keep(
            data, r.input.rows, r.input.features, r.options.clusters,
            r.options.components, r.options.initializations, r.options.neighbors,
            Float32(r.options.tolerance), UInt64(r.options.seed), result.labels,
            result.embedding, result.state, r.options.keep_state, r.options.solver,
        )
        _ = data^

    @staticmethod
    def fit_affinity(r: SpectralFitRequest, mut result: SpectralFitResult) raises:
        # lane vdf-misc4: SpectralClustering rbf / precomputed_nearest_neighbors
        # build the affinity on this device and fit from it (no host image).
        if r.input.route == SPECTRAL_KERNEL:
            result.columns = spectral_fit_predict_kernel_host(
                r.input.source, r.input.rows, r.input.features,
                spectral_kernel_of(r.input.nonzeros, r.input.graph_values), r.input.affinity_out,
                r.options.clusters, r.options.components, r.options.initializations,
                r.options.neighbors, Float32(r.options.tolerance), UInt64(r.options.seed),
                result.labels, result.embedding, result.state, r.options.keep_state, r.options.solver,
            )
        else:
            result.columns = spectral_fit_predict_knn_host(
                r.input.source, r.input.graph_rows, r.input.graph_columns, r.input.graph_values,
                r.input.nonzeros, r.input.rows, r.input.features, r.input.status, r.input.affinity_out,
                r.options.clusters, r.options.components, r.options.initializations,
                r.options.neighbors, Float32(r.options.tolerance), UInt64(r.options.seed),
                result.labels, result.embedding, result.state, r.options.keep_state, r.options.solver,
            )

    @staticmethod
    def embed_dataset(r: SpectralEmbeddingRequest, source: List[Float32], mut result: SpectralEmbeddingResult) raises:
        result.columns = spectral_embedding_dataset_host(
            source, r.input.rows, r.input.features, r.options.lanczos_components,
            r.options.neighbors, r.options.normalize_laplacian, r.options.drop_first,
            UInt64(r.options.seed), result.embedding, Float32(r.options.tolerance), r.options.solver,
            r.input.status != 0,
        )

    @staticmethod
    def embed_dataset_store(r: SpectralEmbeddingRequest, mut result: SpectralEmbeddingResult) raises:
        """`embed_dataset` over the rows in slot `r.input.source` of the resident store (no upload)."""
        var data = metrics_store_buffer(r.input.source, max(1, r.input.rows * r.input.features))
        result.columns = spectral_embedding_dataset_resident(
            data, r.input.rows, r.input.features, r.options.lanczos_components,
            r.options.neighbors, r.options.normalize_laplacian, r.options.drop_first,
            UInt64(r.options.seed), result.embedding, Float32(r.options.tolerance), r.options.solver,
            min(r.embedding, 0), r.input.status != 0,
        )
        _ = data^

    @staticmethod
    def embed_graph(r: SpectralEmbeddingRequest, rows: List[Int32], columns: List[Int32],
                    values: List[Float32], mut result: SpectralEmbeddingResult) raises:
        result.columns = spectral_embedding_graph_host(
            rows, columns, values, r.input.rows, r.options.lanczos_components,
            r.options.normalize_laplacian, r.options.drop_first, UInt64(r.options.seed),
            result.embedding, Float32(r.options.tolerance), r.options.solver,
        )

    @staticmethod
    def embed_diffmap(r: SpectralEmbeddingRequest, mut result: SpectralEmbeddingResult) raises:
        # lane perf-leftovers-1: the caller's COO words go up once, in place (no host copy)
        result.columns = spectral_diffmap_graph_host(
            r.input.graph_rows, r.input.graph_columns, r.input.graph_values, r.input.nonzeros, r.input.rows,
            r.options.lanczos_components, UInt64(r.options.seed), result.embedding, result.eigenvalues,
            Float32(r.options.tolerance),
        )

    @staticmethod
    def embed_dpt(r: SpectralEmbeddingRequest, mut result: SpectralEmbeddingResult) raises:
        result.columns = spectral_dpt_host(
            r.input.source, r.input.graph_values, r.input.rows, r.options.lanczos_components,
            r.input.features, r.options.neighbors, result.embedding, result.eigenvalues,
        )
        if r.input.nonzeros > 0 and result.eigenvalues[0] >= Float32(0):
            spectral_dpt_branches_host(
                r.input.source, r.input.graph_values, r.input.rows, r.options.lanczos_components, r.input.features,
                r.options.neighbors, r.input.nonzeros, r.options.seed, r.options.drop_first, result.embedding,
                r.input.graph_rows,
            )

    @staticmethod
    def embed_dense(r: SpectralEmbeddingRequest, mut result: SpectralEmbeddingResult) raises:
        result.columns = spectral_embedding_dense_host(
            r.input.source, r.input.rows, r.options.lanczos_components,
            r.options.normalize_laplacian, r.options.drop_first, UInt64(r.options.seed),
            result.embedding, Float32(r.options.tolerance), r.options.solver, r.input.status,
            min(r.embedding, 0),
        )

    @staticmethod
    def embed_affinity(r: SpectralEmbeddingRequest, mut result: SpectralEmbeddingResult) raises:
        if r.input.route == SPECTRAL_KERNEL:
            result.columns = spectral_embedding_kernel_host(
                r.input.source, r.input.rows, r.input.features,
                spectral_kernel_of(r.input.nonzeros, r.input.graph_values), r.input.affinity_out,
                r.options.lanczos_components, r.options.normalize_laplacian, r.options.drop_first,
                UInt64(r.options.seed), result.embedding, Float32(r.options.tolerance), r.options.solver,
                min(r.embedding, 0),
            )
        else:
            result.columns = spectral_embedding_knn_host(
                r.input.source, r.input.graph_rows, r.input.graph_columns, r.input.graph_values,
                r.input.nonzeros, r.input.rows, r.input.features, r.input.status, r.input.affinity_out,
                r.options.lanczos_components, r.options.normalize_laplacian, r.options.drop_first,
                UInt64(r.options.seed), result.embedding, Float32(r.options.tolerance), r.options.solver,
                min(r.embedding, 0),
            )

    @staticmethod
    def query(source: List[Float32], training: List[Float32], shape: SpectralQueryShape,
              state: SpectralPredictionState) raises -> SpectralPrediction:
        return spectral_predict_host(
            source, training, shape.training_rows, shape.rows, shape.features,
            shape.components, shape.clusters, shape.neighbors, shape.affinity, state,
        )

    @staticmethod
    def prepare(var training: List[Float32], shape: SpectralQueryShape,
                state: SpectralPredictionState) raises -> Int:
        return spectral_resident_prepare(training^, shape.training_rows, shape.features,
                                         shape.components, shape.clusters, shape.affinity, state)

    @staticmethod
    def query_resident(handle: Int, source: List[Float32], shape: SpectralQueryShape) raises -> SpectralPrediction:
        return spectral_resident_predict(handle, source, shape.training_rows, shape.rows,
                                         shape.features, shape.components, shape.clusters,
                                         shape.neighbors, shape.affinity)

    @staticmethod
    def prepare_slot(slot: Int, shape: SpectralQueryShape, state: SpectralPredictionState) raises -> Int:
        """`prepare` over the training rows in slot `slot` of the resident store (the handle copies them device
        to device; no host read, no upload)."""
        var rows = metrics_store_buffer(slot, max(1, shape.training_rows * shape.features))
        return spectral_resident_prepare_slot(rows^, shape.training_rows, shape.features, shape.components,
                                              shape.clusters, shape.affinity, state)

    @staticmethod
    def query_resident_slot(handle: Int, slot: Int, shape: SpectralQueryShape, labels_there: Int,
                            embedding_home: Bool) raises -> SpectralPrediction:
        """`query_resident` over the queries in slot `slot` of the resident store (no host read, no upload); `labels_there`
        a hand-off slot's negative word: the labels are left in it (lane w1144), 0: they come home."""
        var reads = spectral_reads_rows(shape.affinity)
        var width = shape.features if reads else shape.training_rows
        var queries = metrics_store_buffer(slot, max(1, shape.rows * width))
        if not reads and device_first_negative_word(metrics_store_ctx(), queries, shape.rows * width) >= 0:
            # the test the member makes of a host affinity (lane w833), or of host distances, in its words
            raise Error("mojolearn SpectralClustering.predict: " + spectral_negative_entry(shape.affinity))
        var out = spectral_resident_predict(handle, List[Float32](), shape.training_rows, shape.rows,
                                            shape.features, shape.components, shape.clusters,
                                            shape.neighbors, shape.affinity, Optional(queries.copy()),
                                            labels_there, embedding_home)
        _ = queries^  # the slot outlives the predict's launches
        return out^

    @staticmethod
    def release(handle: Int) raises:
        spectral_resident_release(handle)

    @staticmethod
    def resident_count() raises -> Int:
        return spectral_resident_count()


comptime SpectralDeviceKernels = SpectralKernels[SpectralDeviceBackend]
