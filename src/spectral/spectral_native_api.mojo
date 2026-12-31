# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed spectral requests over the existing synchronous native descriptor ABI.

Addresses borrow caller-owned storage for the duration of the call. DATASET,
GRAPH and DENSE name existing implementations; capability bits preserve the
image's dense and resident support. Numerical validation, defaults, output
room checks and dense refusal codes remain in the original provider route.
This ABI does not select a replacement algorithm or copy tensor data.
"""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_fixed_call import native_descriptor_call_fixed

comptime SPECTRAL_MODE = 0
comptime SPECTRAL_CAPABILITIES = 1
comptime SPECTRAL_FIT = 2
comptime SPECTRAL_EMBED = 3
comptime SPECTRAL_QUERY = 4
comptime SPECTRAL_PREPARE = 5
comptime SPECTRAL_QUERY_RESIDENT = 6
comptime SPECTRAL_RELEASE = 7
comptime SPECTRAL_RESIDENT_COUNT = 8
comptime SPECTRAL_NATIVE_COUNT = 9
comptime SPECTRAL_CAP_DENSE = 1
comptime SPECTRAL_CAP_RESIDENT = 2
#: The image builds the RBF and precomputed-kNN affinities ON ITS OWN DEVICE
#: (routes SPECTRAL_KERNEL / SPECTRAL_KNN) and runs the dense embedding on that
#: device buffer: no n x n affinity crosses to the host between images (lane
#: vdf-misc3, 2026-11-24). Lane vdf-misc4 (2026-11-24): the same two routes
#: on `fit` (SpectralClustering), the dense fit run on that device buffer.
comptime SPECTRAL_CAP_AFFINITY = 4
#: The image reads `fit`'s SPECTRAL_DATASET_STORE route (its resident store, lane vdf-scope-cluster4), and, where it
#: also says SPECTRAL_CAP_DENSE / SPECTRAL_CAP_AFFINITY, a NEGATIVE `source` word (core/fold_x_word.mojo numbering) of
#: `fit`'s and `embed`'s SPECTRAL_DENSE, SPECTRAL_KERNEL and SPECTRAL_KNN: a slot of that store holding the n x n
#: affinity, the rows, or the n x n distances, read in place (lane w1025), and a NEGATIVE `affinity_out` word of
#: SPECTRAL_KERNEL and SPECTRAL_KNN: a slot of n x n words the affinity is built in and stays in (audit w1025a).
comptime SPECTRAL_CAP_DEV_STORE = 8
#: `prepare` and `query_resident` read slot words of the metrics image's resident store (lane vdf-scope-cluster8,
#: 2026-11-24): a NEGATIVE `training` word of SpectralPrepareRequest names the store slot holding the training
#: rows, a NEGATIVE `source` word of SpectralResidentQueryRequest the slot holding the queries
#: (core/fold_x_word.mojo numbering), the affinities made of the rows only. The same kernels on the same words.
comptime SPECTRAL_CAP_DEV_QUERY = 16
comptime SPECTRAL_DATASET = 0
comptime SPECTRAL_GRAPH = 1
#: source = a dense n x n affinity. status = 0, or, for a caller's own matrix, the address of an int32 host word: the
#: matrix is then tested symmetric in the pass that refuses it, one that is not is solved as its average with its
#: transpose, and the word is 1 (0 otherwise; audit w1025a, spectral/symmetric_cells.mojo).
comptime SPECTRAL_DENSE = 2
#: source = X (rows x features float32, host): the affinity by a kernel of every
#: two rows on the device, exp(-gamma ||x_i - x_j||^2) and (lane w1289)
#: scikit-learn's other kernel names (embedding; and fit since lane vdf-misc4,
#: 2026-11-24). nonzeros = the affinity word, graph_values = the kernel's
#: numbers (spectral/impl/spectral_predict_common.mojo `spectral_kernel_of`).
comptime SPECTRAL_KERNEL = 3
#: source = a dense precomputed distance matrix (rows x rows float32, host)
#: or 0 with graph_rows / graph_columns / graph_values = its COO triples
#: (nonzeros of them); features = n_neighbors; status = 3 int32 host words
#: (code, bad row, stored): the connectivity affinity 0.5 (C + C^T) on the
#: device (embedding; and fit since lane vdf-misc4, 2026-11-24).
comptime SPECTRAL_KNN = 4
#: source = the id of a slot of the metrics image's resident store (metrics/metrics_store.mojo) holding X (rows x
#: features float32, a model-selection fold taken on the device): `fit`'s dataset route without a host X (lane
#: vdf-scope-cluster4, 2026-11-24; capability SPECTRAL_CAP_DEV_STORE). The same kernels on the same words as
#: SPECTRAL_DATASET.
comptime SPECTRAL_DATASET_STORE = 5
#: `embed` only (lane sc-graph-1, 2026-11-28): the diffusion map of the
#: connectivities given as graph_rows / graph_columns / graph_values
#: (nonzeros of them); `source` = the host float32 words that receive the
#: output_components eigenvalues (decreasing), `embedding` the rows x
#: output_components eigenvectors. Options: lanczos_components ==
#: output_components, seed, tolerance; the Laplacian is normalized and
#: nothing is dropped.
comptime SPECTRAL_DIFFMAP = 6
#: `embed` only (lane sc-dpt-1, 2026-11-28): the diffusion pseudotime (Haghverdi et al. 2016; Scanpy `tl.dpt`,
#: n_branchings 0) of a fitted diffusion map to one root cell. `source` = the host float32 eigenvalues (at least
#: `features` of them), `graph_values` = the host rows x lanczos_components row-major eigenvectors (the map's
#: `embedding_`), `features` = the components used (the first n_dcs), `options.neighbors` = the root row,
#: `output_components` = 1, `embedding` = the rows float32 pseudotimes, `status` = one host float32 word that
#: receives the scale (the largest finite distance; -1 when no distance is finite). graph_columns is 0.
#: `nonzeros` = the branchings to detect (lane w1060; Scanpy's n_branchings): 0, and graph_rows is 0; or above 0, and
#: graph_rows = the host int32 words, 3 x rows of them, that receive each cell's group, its place in the order by group
#: and pseudotime, and that order's cells (unwritten when no distance is finite); `options.seed` = the cells a group
#: must have more than to be split, `options.drop_first` = Scanpy's allow_kendall_tau_shift. Tested after every other
#: embedding route.
comptime SPECTRAL_DPT = 7
#: `embed`'s and `fit`'s return when the kNN affinity refused (the words are
#: in status).
comptime SPECTRAL_KNN_REFUSED = -4


struct SpectralInput(ImplicitlyCopyable, Movable):
    var source: Int
    var graph_rows: Int
    var graph_columns: Int
    var graph_values: Int
    var route: Int
    var rows: Int
    var features: Int
    var nonzeros: Int
    #: SPECTRAL_KERNEL / SPECTRAL_KNN: the host n x n float32 the generated
    #: affinity is written to once at the end (the estimator's public
    #: `affinity_matrix_`), 0 for none (the standalone function), or a
    #: negative word, the store's slot it is built in (SPECTRAL_CAP_DEV_STORE).
    var affinity_out: Int
    #: SPECTRAL_KNN: the 3 int32 host status words; SPECTRAL_DENSE: the
    #: symmetry word, or 0; `embed`'s SPECTRAL_DATASET and SPECTRAL_DATASET_STORE:
    #: 1 when the caller tested X finite, which is then not tested again; else 0.
    var status: Int
    #: 0 (a word of the ABI that no route reads: SPECTRAL_KERNEL's numbers are in graph_values)
    var scale: Float64

    def __init__(out self, source: Int, graph_rows: Int, graph_columns: Int, graph_values: Int,
                 route: Int, rows: Int, features: Int, nonzeros: Int,
                 affinity_out: Int = 0, status: Int = 0, scale: Float64 = 0.0):
        self.source = source
        self.graph_rows = graph_rows
        self.graph_columns = graph_columns
        self.graph_values = graph_values
        self.route = route
        self.rows = rows
        self.features = features
        self.nonzeros = nonzeros
        self.affinity_out = affinity_out
        self.status = status
        self.scale = scale

@fieldwise_init
struct SpectralStateView(ImplicitlyCopyable, Movable):
    var eigenvalues: Int
    var eigenvectors: Int
    var diagonal: Int
    var centroids: Int

struct SpectralFitOptions(ImplicitlyCopyable, Movable):
    var clusters: Int
    var components: Int
    var initializations: Int
    var neighbors: Int
    var tolerance: Float64
    var seed: Int
    var keep_state: Bool
    #: SPECTRAL_SOLVER_* (spectral/impl/sparse/solver/lanczos_types.mojo; lane w709)
    var solver: Int

    def __init__(out self, clusters: Int, components: Int, initializations: Int, neighbors: Int, tolerance: Float64,
                 seed: Int, keep_state: Bool, solver: Int = 0):
        self.clusters = clusters
        self.components = components
        self.initializations = initializations
        self.neighbors = neighbors
        self.tolerance = tolerance
        self.seed = seed
        self.keep_state = keep_state
        self.solver = solver

@fieldwise_init
struct SpectralFitRequest(ImplicitlyCopyable, Movable):
    var input: SpectralInput
    #: the host int32 words the labels are written to; (lane w1144) 0: another assignment labels the rows, so none are made;
    #: below 0 (a device image): the hand-off slot they are left in (core/fold_x_word.mojo)
    var labels: Int
    #: the host float32 words the embedding is written to, or (a device image) a slot's negative word
    var embedding: Int
    var state: SpectralStateView
    var options: SpectralFitOptions

struct SpectralEmbeddingOptions(ImplicitlyCopyable, Movable):
    var lanczos_components: Int
    var output_components: Int
    var neighbors: Int
    var normalize_laplacian: Bool
    var drop_first: Bool
    var seed: Int
    var tolerance: Float64
    #: SPECTRAL_SOLVER_*, as SpectralFitOptions' (the diffusion map and the pseudotime leave it 0)
    var solver: Int

    def __init__(out self, lanczos_components: Int, output_components: Int, neighbors: Int, normalize_laplacian: Bool,
                 drop_first: Bool, seed: Int, tolerance: Float64, solver: Int = 0):
        self.lanczos_components = lanczos_components
        self.output_components = output_components
        self.neighbors = neighbors
        self.normalize_laplacian = normalize_laplacian
        self.drop_first = drop_first
        self.seed = seed
        self.tolerance = tolerance
        self.solver = solver

@fieldwise_init
struct SpectralEmbeddingRequest(ImplicitlyCopyable, Movable):
    var input: SpectralInput
    var embedding: Int
    var options: SpectralEmbeddingOptions

@fieldwise_init
struct SpectralQueryShape(ImplicitlyCopyable, Movable):
    var training_rows: Int
    var rows: Int
    var features: Int
    var components: Int
    var clusters: Int
    #: n_neighbors; of a kernel's affinity, which reads none, the kernel's numbers
    #: (spectral/impl/spectral_predict_common.mojo `spectral_kernel_numbers`)
    var neighbors: Int
    #: 0 'nearest_neighbors', 1 'precomputed', 2 'rbf', 3 'precomputed_nearest_neighbors', from 4 a kernel
    #: (`spectral_kernel_affinity`)
    var affinity: Int

@fieldwise_init
struct SpectralQueryRequest(ImplicitlyCopyable, Movable):
    var source: Int
    var training: Int
    var state: SpectralStateView
    var labels: Int
    var embedding: Int
    var shape: SpectralQueryShape

@fieldwise_init
struct SpectralPrepareRequest(ImplicitlyCopyable, Movable):
    var training: Int
    var state: SpectralStateView
    var shape: SpectralQueryShape

@fieldwise_init
struct SpectralResidentQueryRequest(ImplicitlyCopyable, Movable):
    var handle: Int
    var source: Int
    var labels: Int
    var embedding: Int
    var shape: SpectralQueryShape

trait SpectralNativeKernels:
    @staticmethod
    def mode() raises -> Int: ...
    @staticmethod
    def capabilities() raises -> Int: ...
    @staticmethod
    def resident_count() raises -> Int: ...
    @staticmethod
    def fit(request: SpectralFitRequest) raises -> Int: ...
    @staticmethod
    def embed(request: SpectralEmbeddingRequest) raises -> Int: ...
    @staticmethod
    def query(request: SpectralQueryRequest) raises -> Int: ...
    @staticmethod
    def prepare(request: SpectralPrepareRequest) raises -> Int: ...
    @staticmethod
    def query_resident(request: SpectralResidentQueryRequest) raises -> Int: ...
    @staticmethod
    def release(handle: Int) raises: ...

def spectral_native_dispatch[K: SpectralNativeKernels](operation: Int,
    aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if result == 0:
            raise Error("Spectral native ABI: missing result span")
        var value = 0
        if operation == SPECTRAL_MODE or operation == SPECTRAL_CAPABILITIES or operation == SPECTRAL_RESIDENT_COUNT:
            if na != 0 or np != 0 or nf != 0:
                raise Error("Spectral native ABI: metadata takes no arguments")
            if operation == SPECTRAL_MODE:
                value = K.mode()
            elif operation == SPECTRAL_CAPABILITIES:
                value = K.capabilities()
            else:
                value = K.resident_count()
        elif operation == SPECTRAL_FIT:
            # lane vdf-misc4: + affinity_out (a[10]), status (a[11]) and gamma
            # (f[1]), the generated-affinity words of SPECTRAL_KERNEL / SPECTRAL_KNN.
            if na != 12 or np != 11 or nf != 2 or aa == 0 or pp == 0 or ff == 0:
                raise Error("Spectral native ABI: fit requires 12 addresses, 11 integers and 2 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            var request = SpectralFitRequest(SpectralInput(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], a[unsafe_offset=10], a[unsafe_offset=11], f[unsafe_offset=1]), a[unsafe_offset=4], a[unsafe_offset=5], SpectralStateView(a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8], a[unsafe_offset=9]), SpectralFitOptions(p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7], f[unsafe_offset=0], p[unsafe_offset=8], p[unsafe_offset=9] != 0, p[unsafe_offset=10]))
            value = K.fit(request)
        elif operation == SPECTRAL_EMBED:
            if na != 7 or np != 11 or nf != 2 or aa == 0 or pp == 0 or ff == 0:
                raise Error("Spectral native ABI: embed requires 7 addresses, 11 integers and 2 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            var request = SpectralEmbeddingRequest(SpectralInput(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], a[unsafe_offset=5], a[unsafe_offset=6], f[unsafe_offset=1]), a[unsafe_offset=4], SpectralEmbeddingOptions(p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7] != 0, p[unsafe_offset=8] != 0, p[unsafe_offset=9], f[unsafe_offset=0], p[unsafe_offset=10]))
            value = K.embed(request)
        elif operation == SPECTRAL_QUERY:
            if na != 8 or np != 7 or nf != 0 or aa == 0 or pp == 0:
                raise Error("Spectral native ABI: query requires 8 addresses, 7 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var request = SpectralQueryRequest(a[unsafe_offset=0], a[unsafe_offset=1], SpectralStateView(a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5]), a[unsafe_offset=6], a[unsafe_offset=7], SpectralQueryShape(p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6]))
            value = K.query(request)
        elif operation == SPECTRAL_PREPARE:
            if na != 5 or np != 7 or nf != 0 or aa == 0 or pp == 0:
                raise Error("Spectral native ABI: prepare requires 5 addresses, 7 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var request = SpectralPrepareRequest(a[unsafe_offset=0], SpectralStateView(a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4]), SpectralQueryShape(p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6]))
            value = K.prepare(request)
        elif operation == SPECTRAL_QUERY_RESIDENT:
            if na != 3 or np != 8 or nf != 0 or aa == 0 or pp == 0:
                raise Error("Spectral native ABI: query_resident requires 3 addresses, 8 integers and 0 floats")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var request = SpectralResidentQueryRequest(p[unsafe_offset=0], a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], SpectralQueryShape(p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7]))
            value = K.query_resident(request)
        elif operation == SPECTRAL_RELEASE:
            if na != 0 or np != 1 or nf != 0 or pp == 0:
                raise Error("Spectral native ABI: release requires one integer")
            K.release(Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)[])
        else:
            raise Error("Spectral native ABI: unknown operation")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


@fieldwise_init
struct SpectralDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def metadata(self, operation: Int) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, operation, a, p, f)

    def fit(self, r: SpectralFitRequest) raises -> Int:
        var a: Array[Int, 12] = [r.input.source, r.input.graph_rows, r.input.graph_columns, r.input.graph_values, r.labels, r.embedding, r.state.eigenvalues, r.state.eigenvectors, r.state.diagonal, r.state.centroids, r.input.affinity_out, r.input.status]
        var p: Array[Int, 11] = [r.input.route, r.input.rows, r.input.features, r.input.nonzeros, r.options.clusters, r.options.components, r.options.initializations, r.options.neighbors, r.options.seed, Int(r.options.keep_state), r.options.solver]
        var f: Array[Float64, 2] = [r.options.tolerance, r.input.scale]
        return native_descriptor_call_fixed(self.entry, SPECTRAL_FIT, a, p, f)

    def embed(self, r: SpectralEmbeddingRequest) raises -> Int:
        var a: Array[Int, 7] = [r.input.source, r.input.graph_rows, r.input.graph_columns, r.input.graph_values, r.embedding, r.input.affinity_out, r.input.status]
        var p: Array[Int, 11] = [r.input.route, r.input.rows, r.input.features, r.input.nonzeros, r.options.lanczos_components, r.options.output_components, r.options.neighbors, Int(r.options.normalize_laplacian), Int(r.options.drop_first), r.options.seed, r.options.solver]
        var f: Array[Float64, 2] = [r.options.tolerance, r.input.scale]
        return native_descriptor_call_fixed(self.entry, SPECTRAL_EMBED, a, p, f)

    def query(self, r: SpectralQueryRequest) raises -> Int:
        var a: Array[Int, 8] = [r.source, r.training, r.state.eigenvalues, r.state.eigenvectors, r.state.diagonal, r.state.centroids, r.labels, r.embedding]
        var p: Array[Int, 7] = [r.shape.training_rows, r.shape.rows, r.shape.features, r.shape.components, r.shape.clusters, r.shape.neighbors, r.shape.affinity]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, SPECTRAL_QUERY, a, p, f)

    def prepare(self, r: SpectralPrepareRequest) raises -> Int:
        var a: Array[Int, 5] = [r.training, r.state.eigenvalues, r.state.eigenvectors, r.state.diagonal, r.state.centroids]
        var p: Array[Int, 7] = [r.shape.training_rows, r.shape.rows, r.shape.features, r.shape.components, r.shape.clusters, r.shape.neighbors, r.shape.affinity]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, SPECTRAL_PREPARE, a, p, f)

    def query_resident(self, r: SpectralResidentQueryRequest) raises -> Int:
        var a: Array[Int, 3] = [r.source, r.labels, r.embedding]
        var p: Array[Int, 8] = [r.handle, r.shape.training_rows, r.shape.rows, r.shape.features, r.shape.components, r.shape.clusters, r.shape.neighbors, r.shape.affinity]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, SPECTRAL_QUERY_RESIDENT, a, p, f)

    def release(self, handle: Int) raises:
        var a: Array[Int, 0] = []
        var p: Array[Int, 1] = [handle]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, SPECTRAL_RELEASE, a, p, f)
