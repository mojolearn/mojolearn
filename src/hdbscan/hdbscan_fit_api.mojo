# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed public HDBSCAN fit and prediction-preparation requests and scratch.

Public label/core/probability and prediction-data exporters remain boundary
owners. Only info, oversized tree and exemplar scratch are owned here. Capture
methods are called at UNPACK before GIL release to retain the old snapshot stage.
"""
from core.hostptr import read_f32, read_i32
from cluster.kmeans_variants_api import VariantsSpan
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_fixed_call import native_descriptor_call_fixed

comptime HDBSCAN_FIT_COUNT = 5
comptime HDBSCAN_FIT_MODE = 0
comptime HDBSCAN_FIT_HOST = 1
comptime HDBSCAN_FIT_RUN = 2
comptime HDBSCAN_FIT_PREDICTION = 3
#: lane w520-s3a: store_centers' centroids_ / medoids_ (hdbscan/impl/centers.mojo): a [x, labels, probabilities,
#: centroids out (k x d f32; 0 none), medoids out (k x d f32; 0 none), the rows the medoid is measured over (0: x)]
#: i [rows, features, clusters, the metric word]
comptime HDBSCAN_FIT_CENTERS = 4


@fieldwise_init
struct HdbscanFitOptions(Copyable, Movable):
    var rows: Int
    var features: Int
    var min_samples: Int
    var min_cluster_size: Int
    var max_cluster_size: Int
    var allow_single: Bool
    var method: Int
    var metric: Int
    var prediction_data: Bool
    var alpha: Float64
    var epsilon: Float64


@fieldwise_init
struct HdbscanFitRequest(Copyable, Movable):
    var source: VariantsSpan
    var labels: VariantsSpan
    var core_distances: VariantsSpan
    var probabilities: VariantsSpan
    var options: HdbscanFitOptions


struct HdbscanFitState(Movable):
    var info: List[Int32]
    var tree_parents: List[Int32]
    var tree_children: List[Int32]
    var tree_lambdas: List[Float32]
    var tree_sizes: List[Int32]
    var inverse: List[Int32]
    var host_source: List[Float32]
    # lane w530-t16 (gen_min_span_tree): the fit's minimum spanning tree, n - 1 edges (from, to, distance), written
    # by the fit when the caller sized them before it (`ask_mst`); empty (nothing written, nothing kept) otherwise
    var mst_from: List[Int32]
    var mst_to: List[Int32]
    var mst_distance: List[Float32]
    # lane w749b (algorithm='kd_tree' / 'ball_tree'): each row's `knn_width` nearest rows' distances, the row itself
    # first, rows x knn_width float32 nearest first, FOUND ELSEWHERE (the tree of cluster/neighbor_search.mojo, on
    # the library's column) and given to the fit before it (`give_knn`): the fit then takes its core distances from
    # them and runs no k-NN of its own. Empty (the fit's own k-NN, as before) otherwise
    var knn_given: List[Float32]
    var knn_width: Int
    # lane w997 (OPEN_WORK E2 (1)): the same distances LEFT ON THE DEVICE by the tree of a GPU library, in a slot the
    # member owns and frees after the fit: THE FOLD X WORD of the slot (core/fold_x_word.mojo; negative), 0 none.
    # The fit's upload of the given distances reads the word where it read the list's address (`knn_words`).
    var knn_word: Int
    # lane w1144 (fit_predict into a slot): THE FOLD X WORD of the caller's int32 slot that a GPU library's fit copies its
    # labels into where they lie, beside the host labels the state keeps; 0 none
    var labels_word: Int

    def __init__(out self, prediction_data: Bool):
        self.labels_word = 0
        self.knn_given = List[Float32]()
        self.knn_width = 0
        self.knn_word = 0
        self.info = List[Int32](length=5 if prediction_data else 4, fill=0)
        self.tree_parents = List[Int32]()
        self.tree_children = List[Int32]()
        self.tree_lambdas = List[Float32]()
        self.tree_sizes = List[Int32]()
        self.inverse = List[Int32]()
        self.host_source = List[Float32]()
        self.mst_from = List[Int32]()
        self.mst_to = List[Int32]()
        self.mst_distance = List[Float32]()

    def ask_mst(mut self, rows: Int):
        """Size the MST words the fit writes (n - 1 edges): the fit's only cost of gen_min_span_tree."""
        var edges = rows - 1 if rows > 1 else 0
        self.mst_from = List[Int32](length=edges, fill=0)
        self.mst_to = List[Int32](length=edges, fill=0)
        self.mst_distance = List[Float32](length=edges, fill=0)

    def mst_words(self) -> Int:
        """The address of the from words when the MST was asked (`ask_mst`), else 0: the backends' one test."""
        return Int(self.mst_from.unsafe_ptr()) if len(self.mst_from) > 0 else 0

    def give_knn(mut self, var distances: List[Float32], width: Int):
        """The k-NN distances found elsewhere (lane w749b), moved in: rows x `width`, the fit's k (min_samples + 1,
        at most the rows)."""
        self.knn_given = distances^
        self.knn_width = width
        self.knn_word = 0

    def give_knn_word(mut self, word: Int, width: Int):
        """The k-NN distances found elsewhere and left on the device (lane w997): THE FOLD X WORD `word` (negative) of
        a slot of rows x `width` float32 words that the caller owns past the fit. No list is held."""
        self.knn_given = List[Float32]()
        self.knn_width = width
        self.knn_word = word

    def knn_words(self) -> Int:
        """The address of the given k-NN distances (a slot's word, below 0, when they were left on the device), else
        0: the backends' one test."""
        if self.knn_word != 0:
            return self.knn_word
        return Int(self.knn_given.unsafe_ptr()) if len(self.knn_given) > 0 else 0

    def prepare_tree(mut self, rows: Int):
        # Same five zero-initialized allocations, at the original boundary
        # stage after probabilities allocation and before mode admission.
        self.tree_parents = List[Int32](length=2 * rows, fill=0)
        self.tree_children = List[Int32](length=2 * rows, fill=0)
        self.tree_lambdas = List[Float32](length=2 * rows, fill=0)
        self.tree_sizes = List[Int32](length=2 * rows, fill=0)
        self.inverse = List[Int32](length=rows, fill=0)


struct HdbscanFitPlan(Movable):
    var storage: List[HdbscanFitState]

    def __init__(out self, prediction_data: Bool):
        self.storage = List[HdbscanFitState]()
        self.storage.append(HdbscanFitState(prediction_data))

    def address(self) -> Int:
        return Int(self.storage.unsafe_ptr())

    def restore_saved(mut self, var info: List[Int32], var parents: List[Int32], var lambdas: List[Float32]):
        """(lane lack-a3) The WRITE of a fitted state from a model file (`mojolearn-hdbscan-4`): the info words and
        the two tree heads the file holds, which every query reads; the children, sizes and inverse map the file does
        not hold stay empty (only the prediction step reads them, and a loaded state has its prediction data).
        Nothing of the fit runs: the algorithm, its kernels and its fit path are not involved. Once per load."""
        self.storage[0].info = info^
        self.storage[0].tree_parents = parents^
        self.storage[0].tree_lambdas = lambdas^

    def capture_host_source(mut self, request: HdbscanFitRequest) raises:
        self.storage[0].host_source = read_f32(request.source.address,
            max(0, request.options.rows * request.options.features))


@fieldwise_init
struct HdbscanPredictionRequest(Copyable, Movable):
    var labels: VariantsSpan
    var parents: VariantsSpan
    var children: VariantsSpan
    var lambdas: VariantsSpan
    var sizes: VariantsSpan
    var inverse: VariantsSpan
    var deaths: VariantsSpan
    var selected: VariantsSpan
    var offsets: VariantsSpan
    var index_into: VariantsSpan
    var rows: Int
    var edges: Int
    var condensed: Int
    var clusters: Int

    def validate(self) raises:
        if self.rows < 2 or self.edges < 1 or self.condensed < 1 or self.clusters < 0:
            raise Error("hdbscan_generate_prediction_data: shape refused by name"
                " (n_leaves=" + String(self.rows) + ", n_edges=" + String(self.edges)
                + ", n_clusters=" + String(self.condensed) + ", n_selected="
                + String(self.clusters) + ")")


struct HdbscanPredictionState(Movable):
    var labels: List[Int32]
    var parents: List[Int32]
    var children: List[Int32]
    var lambdas: List[Float32]
    var sizes: List[Int32]
    var inverse: List[Int32]
    var exemplars: List[Int32]

    def __init__(out self, rows: Int):
        self.labels = List[Int32]()
        self.parents = List[Int32]()
        self.children = List[Int32]()
        self.lambdas = List[Float32]()
        self.sizes = List[Int32]()
        self.inverse = List[Int32]()
        self.exemplars = List[Int32](length=rows, fill=0)

    def capture(mut self, r: HdbscanPredictionRequest) raises:
        r.validate()
        # Same six native copies and order as the old binding, under the
        # caller's GIL before dispatch; no Python buffers enter native RUN.
        self.labels = read_i32(r.labels.address, r.rows)
        self.parents = read_i32(r.parents.address, r.edges)
        self.children = read_i32(r.children.address, r.edges)
        self.lambdas = read_f32(r.lambdas.address, r.edges)
        self.sizes = read_i32(r.sizes.address, r.edges)
        self.inverse = read_i32(r.inverse.address, r.clusters)

    def release_inputs(mut self):
        # The old provider dropped these six snapshots before returning the
        # exemplar count. Do not extend their peak lifetime into output PACK.
        self.labels = List[Int32]()
        self.parents = List[Int32]()
        self.children = List[Int32]()
        self.lambdas = List[Float32]()
        self.sizes = List[Int32]()
        self.inverse = List[Int32]()


struct HdbscanPredictionPlan(Movable):
    var storage: List[HdbscanPredictionState]

    def __init__(out self, rows: Int):
        self.storage = List[HdbscanPredictionState]()
        self.storage.append(HdbscanPredictionState(rows))

    def address(self) -> Int:
        return Int(self.storage.unsafe_ptr())


@fieldwise_init
struct HdbscanFitDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def metadata(self, operation: Int) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, operation, a, p, f)

    def fit(self, r: HdbscanFitRequest, mut plan: HdbscanFitPlan) raises -> Int:
        var o = r.options.copy()
        var a: Array[Int, 5] = [r.source.address, r.labels.address,
            r.core_distances.address, r.probabilities.address, plan.address()]
        var p: Array[Int, 10] = [r.source.count, o.rows, o.features, o.min_samples,
            o.min_cluster_size, o.max_cluster_size, Int(o.allow_single), o.method,
            o.metric, Int(o.prediction_data)]
        var f: Array[Float64, 2] = [o.alpha, o.epsilon]
        var answer = native_descriptor_call_fixed(self.entry, HDBSCAN_FIT_RUN, a, p, f)
        _ = plan
        return answer

    def prediction(self, r: HdbscanPredictionRequest, mut plan: HdbscanPredictionPlan) raises -> Int:
        var a: Array[Int, 5] = [plan.address(), r.deaths.address,
            r.selected.address, r.offsets.address, r.index_into.address]
        var p: Array[Int, 4] = [r.rows, r.edges, r.condensed, r.clusters]
        var f: Array[Float64, 0] = []
        var answer = native_descriptor_call_fixed(self.entry, HDBSCAN_FIT_PREDICTION, a, p, f)
        _ = plan
        return answer


def hdbscan_centers_call(entry: NativeDescriptorCall, x: Int, labels: Int, probabilities: Int, rows: Int,
                         features: Int, clusters: Int, centroids: Int, medoids: Int, measured: Int, metric: Int) raises:
    """lane w520-s3a: HDBSCAN_FIT_CENTERS through the fit entry of the state's column (one call per fit with
    store_centers): the k x d centroids and / or medoids into the caller's float32 words (0: not asked). `measured`
    (0: `x`) the rows the medoid's distances are taken between, `metric` the fit's metric word (hdbscan/impl/centers.mojo
    THE MEDOID'S METRIC)."""
    var a: Array[Int, 6] = [x, labels, probabilities, centroids, medoids, measured]
    var p: Array[Int, 4] = [rows, features, clusters, metric]
    var f: Array[Float64, 0] = []
    _ = native_descriptor_call_fixed(entry, HDBSCAN_FIT_CENTERS, a, p, f)
