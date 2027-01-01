# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed requests/results for the existing MiniBatch/Bisect/center kernels.

Outputs are caller-owned one-element native heap slots. This is the same
stable writable storage rule as NativeCallOutput; no Python result envelope
or result registry crosses the synchronous compiled descriptor boundary.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.fit_loop_clock import FitLoop

comptime KMEANS_VARIANTS_COUNT = 11
comptime VARIANTS_MODE = 0
comptime VARIANTS_CAPABILITIES = 1
comptime VARIANTS_MINIBATCH_FIT = 2
comptime VARIANTS_MINIBATCH_PARTIAL = 3
comptime VARIANTS_BISECT_FIT = 4
comptime VARIANTS_BISECT_PREDICT = 5
comptime VARIANTS_NEAREST = 6
comptime VARIANTS_DISTANCES = 7
comptime VARIANTS_PREPARE = 8
comptime VARIANTS_RELEASE = 9
comptime VARIANTS_RESIDENT_QUERY = 10
comptime VARIANTS_CAP_RESIDENT = 1
# The numerical fits' and queries' word counts: THE one definition, read by the admission
# (x_cluster/variants_dispatch.mojo) and the driver's fixed-size arrays (KMeansVariantsDriver: a literal of another
# length does not compile). Lane w611 (2026-12-22, the sweep after operation 9 of the ANN and medimg tables: lane
# w530-t11b appended store_history's word to both by hand; they agreed, but nothing tied them).
comptime VARIANTS_FIT_ADDRESSES = 3  # minibatch fit, partial fit, bisect fit, nearest, distances
#: the last three: store_history's FitHistory address (lane w530-t11b), the entry's ip[13], compute_labels, ip[14], and
#: the address of the sample weights, ip[15] (audit w1011a; also the last of a partial fit's, ip[11]): host float32
#: words, or, on an image that answers VARIANTS_CAP_FOLD_X, a slot's negative word; 0: they follow the other words of the
#: auxiliary block
comptime VARIANTS_MINIBATCH_FIT_INTS = 18
comptime VARIANTS_MINIBATCH_FIT_FLOATS = 2
comptime VARIANTS_MINIBATCH_PARTIAL_INTS = 14
comptime VARIANTS_MINIBATCH_PARTIAL_FLOATS = 1
#: the last: store_history's FitHistory address (lane w530-t11b), the entry's ip[8]
comptime VARIANTS_BISECT_FIT_INTS = 11
comptime VARIANTS_BISECT_FIT_FLOATS = 1
comptime VARIANTS_QUERY_INTS = 7  # nearest, distances; the last: a score's sample weights' address, 0 none (lane w1347)
# the resident and tree operations (lane w611a: the same one definition, read by the admission and the driver)
comptime VARIANTS_BISECT_PREDICT_ADDRESSES = 4  # source, centers, nodes, output
comptime VARIANTS_BISECT_PREDICT_INTS = 6  # the three counts, rows, features, the labels' slot word (0: in the output)
comptime VARIANTS_PREPARE_ADDRESSES = 1
comptime VARIANTS_PREPARE_INTS = 2
comptime VARIANTS_RELEASE_INTS = 1
comptime VARIANTS_RESIDENT_QUERY_ADDRESSES = 3  # source, destination (a score's sample weights, 0 none), output
comptime VARIANTS_RESIDENT_QUERY_INTS = 5
# VARIANTS_CAP_DEVSCAN (2): core/member_admit_words.mojo (lane split-seams-b, moved unchanged), imported back
from core.member_admit_words import VARIANTS_CAP_DEVSCAN
#: THE FOLD X WORD (lane vdf-scope-cluster3, core/fold_x_device.mojo): every fit and query of the device variants
#: entry reads X ONLY through an upload that takes a negative X word as an x_prep store slot
#: (x_cluster/device_ops.mojo `put_addr`, x_cluster/minibatch_ptr.mojo `minibatch_entry_ptr_idn`,
#: x_cluster/resident.mojo `xc_resident_query`, x_cluster/device_execution.mojo `_fold_execute`), in every mode
#: (lane vdf2-tail: a `fast` build's MiniBatchKMeans and BisectingKMeans fits take the word by their slot forms;
#: the Apple zero-copy routes take host words only). The host entry does not answer it.
comptime VARIANTS_CAP_FOLD_X = 4
# Bit 8 (VARIANTS_CAP_FOLD_X_SLOT, lane vdf-scope-cluster8: the fold word on the slot entries of a `fast` build only)
# is retired by lane vdf2-tail: the fast image answers VARIANTS_CAP_FOLD_X itself, so nothing reads bit 8.


@fieldwise_init
struct VariantsSpan(ImplicitlyCopyable, Movable):
    var address: Int
    var count: Int


struct MiniBatchFitRequest(Copyable, Movable):
    var source: VariantsSpan
    var auxiliary: VariantsSpan
    var rows: Int
    var features: Int
    var clusters: Int
    var max_iter: Int
    var batch_size: Int
    var max_no_improvement: Int
    var init_size: Int
    var n_init: Int
    var has_init: Bool
    var seed: Int
    var random_init: Bool
    var has_weights: Bool
    var scan_input: Bool
    var tolerance: Float64
    var reassignment_ratio: Float64
    # THE FIT HISTORY (lane w530-t11b, store_history): the member state's core FitHistory address, the entry's int
    # word 13 (x_cluster/minibatch.mojo MiniBatchParams.history); 0 (every other caller) keeps none
    var history: Int
    var labels: Bool  # compute_labels: the last assignment of every row (its labels and exact inertia)
    var weights: Int  # the sample weights' address word (VARIANTS_MINIBATCH_FIT_INTS); 0: in `auxiliary`

    def __init__(out self, source: VariantsSpan, auxiliary: VariantsSpan, rows: Int, features: Int, clusters: Int,
                 max_iter: Int, batch_size: Int, max_no_improvement: Int, init_size: Int, n_init: Int,
                 has_init: Bool, seed: Int, random_init: Bool, has_weights: Bool, scan_input: Bool,
                 tolerance: Float64, reassignment_ratio: Float64, history: Int = 0, labels: Bool = True,
                 weights: Int = 0):
        self.weights = weights
        self.labels = labels
        self.source = source
        self.auxiliary = auxiliary
        self.rows = rows
        self.features = features
        self.clusters = clusters
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.max_no_improvement = max_no_improvement
        self.init_size = init_size
        self.n_init = n_init
        self.has_init = has_init
        self.seed = seed
        self.random_init = random_init
        self.has_weights = has_weights
        self.scan_input = scan_input
        self.tolerance = tolerance
        self.reassignment_ratio = reassignment_ratio
        self.history = history


@fieldwise_init
struct MiniBatchPartialRequest(Copyable, Movable):
    var source: VariantsSpan
    var auxiliary: VariantsSpan
    var rows: Int
    var features: Int
    var clusters: Int
    var first: Bool
    var init_mode: Int
    var init_size: Int
    var batch_size: Int
    var since_reassignment: Int
    var state_hi: Int
    var state_lo: Int
    var has_weights: Bool
    var reassignment_ratio: Float64
    var weights: Int  # as MiniBatchFitRequest's


struct BisectFitRequest(Copyable, Movable):
    var source: VariantsSpan
    var weights: VariantsSpan
    var rows: Int
    var features: Int
    var clusters: Int
    var n_init: Int
    var random_init: Bool
    var max_iter: Int
    var seed: Int
    var largest_cluster: Bool
    var tolerance: Float64
    # THE FIT HISTORY (lane w530-t11b, store_history): the member state's core FitHistory address, the entry's int
    # word 8 (x_cluster/bisect.mojo `bisect_fit`: one row per bisection); 0 (every other caller) keeps none
    var history: Int

    def __init__(out self, source: VariantsSpan, weights: VariantsSpan, rows: Int, features: Int, clusters: Int,
                 n_init: Int, random_init: Bool, max_iter: Int, seed: Int, largest_cluster: Bool,
                 tolerance: Float64, history: Int = 0):
        self.source = source
        self.weights = weights
        self.rows = rows
        self.features = features
        self.clusters = clusters
        self.n_init = n_init
        self.random_init = random_init
        self.max_iter = max_iter
        self.seed = seed
        self.largest_cluster = largest_cluster
        self.tolerance = tolerance
        self.history = history


@fieldwise_init
struct BisectPredictRequest(Copyable, Movable):
    var source: VariantsSpan
    var centers: VariantsSpan
    var nodes: VariantsSpan
    var rows: Int
    var features: Int


struct VariantsQueryRequest(Copyable, Movable):
    var source: VariantsSpan
    var centers: VariantsSpan
    var rows: Int
    var clusters: Int
    var features: Int
    var score: Bool
    var weights: Int  # a score's sample weights: the host address of `rows` float32 words; 0: none

    def __init__(out self, source: VariantsSpan, centers: VariantsSpan, rows: Int, clusters: Int, features: Int,
                 score: Bool, weights: Int = 0):
        self.source = source
        self.centers = centers
        self.rows = rows
        self.clusters = clusters
        self.features = features
        self.score = score
        self.weights = weights


struct VariantsResult(Movable):
    var centers: List[Float32]
    var counts: List[Float32]
    var labels: List[Int32]
    var tree_centers: List[Float32]
    var tree_nodes: List[Int32]
    var distances: List[Float32]
    var inertia: Float64
    var steps: Int
    var iterations: Int
    var since_reassignment: Int
    var state_hi: Int
    var state_lo: Int
    # MiniBatchKMeans' fit loop (`fit_loop_`; lane ab-loop-mode): the steps
    # and the step loop's nanoseconds; empty for every other operation.
    var loop: FitLoop
    # (lane w1149) a fit_predict into a hand-off slot. Given with the request: the slot's negative word (0: none); in the
    # answer: 1 when the fit left its int32 labels there on the device, 0 when `labels` alone has them
    var labels_there: Int

    def __init__(out self):
        self.labels_there = 0
        self.centers = List[Float32]()
        self.counts = List[Float32]()
        self.labels = List[Int32]()
        self.tree_centers = List[Float32]()
        self.tree_nodes = List[Int32]()
        self.distances = List[Float32]()
        self.inertia = 0
        self.steps = 0
        self.iterations = 0
        self.since_reassignment = 0
        self.state_hi = 0
        self.state_lo = 0
        self.loop = FitLoop.empty()


struct VariantsResultSlot(Movable):
    var storage: List[VariantsResult]

    def __init__(out self):
        self.storage = List[VariantsResult]()
        self.storage.append(VariantsResult())

    def address(self) -> Int:
        return Int(self.storage.unsafe_ptr())

    def pointer(mut self) -> MutPointer[VariantsResult, MutUntrackedOrigin]:
        return MutPointer[VariantsResult, MutUntrackedOrigin](unsafe_from_address=self.address())


@fieldwise_init
struct KMeansVariantsDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def metadata(self, operation: Int) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, operation, a, p, f)

    def minibatch_fit(self, r: MiniBatchFitRequest, mut output: VariantsResultSlot) raises:
        var a: Array[Int, VARIANTS_FIT_ADDRESSES] = [r.source.address, r.auxiliary.address, output.address()]
        var p: Array[Int, VARIANTS_MINIBATCH_FIT_INTS] = [r.source.count, r.auxiliary.count, r.rows, r.features,
            r.clusters, r.max_iter, r.batch_size, r.max_no_improvement, r.init_size, r.n_init,
            Int(r.has_init), r.seed, Int(r.random_init), Int(r.has_weights), Int(r.scan_input), r.history,
            Int(r.labels), r.weights]
        var f: Array[Float64, VARIANTS_MINIBATCH_FIT_FLOATS] = [r.tolerance, r.reassignment_ratio]
        _ = native_descriptor_call_fixed(self.entry, VARIANTS_MINIBATCH_FIT, a, p, f)
        _ = output

    def minibatch_partial(self, r: MiniBatchPartialRequest, mut output: VariantsResultSlot) raises:
        var a: Array[Int, VARIANTS_FIT_ADDRESSES] = [r.source.address, r.auxiliary.address, output.address()]
        var p: Array[Int, VARIANTS_MINIBATCH_PARTIAL_INTS] = [r.source.count, r.auxiliary.count, r.rows,
            r.features, r.clusters, Int(r.first), r.init_mode, r.init_size, r.batch_size,
            r.since_reassignment, r.state_hi, r.state_lo, Int(r.has_weights), r.weights]
        var f: Array[Float64, VARIANTS_MINIBATCH_PARTIAL_FLOATS] = [r.reassignment_ratio]
        _ = native_descriptor_call_fixed(self.entry, VARIANTS_MINIBATCH_PARTIAL, a, p, f)
        _ = output

    def bisect_fit(self, r: BisectFitRequest, mut output: VariantsResultSlot) raises:
        var a: Array[Int, VARIANTS_FIT_ADDRESSES] = [r.source.address, r.weights.address, output.address()]
        var p: Array[Int, VARIANTS_BISECT_FIT_INTS] = [r.source.count, r.weights.count, r.rows, r.features,
            r.clusters, r.n_init, Int(r.random_init), r.max_iter, r.seed, Int(r.largest_cluster), r.history]
        var f: Array[Float64, VARIANTS_BISECT_FIT_FLOATS] = [r.tolerance]
        _ = native_descriptor_call_fixed(self.entry, VARIANTS_BISECT_FIT, a, p, f)
        _ = output

    def bisect_predict(self, r: BisectPredictRequest, mut output: VariantsResultSlot, labels_word: Int = 0) raises:
        """`labels_word` (lane w1132b): a hand-off slot's negative word: the labels go there, and none into `output`."""
        var a: Array[Int, VARIANTS_BISECT_PREDICT_ADDRESSES] = [r.source.address, r.centers.address, r.nodes.address,
            output.address()]
        var p: Array[Int, VARIANTS_BISECT_PREDICT_INTS] = [r.source.count, r.centers.count, r.nodes.count, r.rows,
            r.features, labels_word]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, VARIANTS_BISECT_PREDICT, a, p, f)
        _ = output

    def query(self, r: VariantsQueryRequest, transform: Bool, mut output: VariantsResultSlot) raises:
        var a: Array[Int, VARIANTS_FIT_ADDRESSES] = [r.source.address, r.centers.address, output.address()]
        var p: Array[Int, VARIANTS_QUERY_INTS] = [r.source.count, r.centers.count, r.rows, r.clusters, r.features,
            Int(r.score), r.weights]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, VARIANTS_DISTANCES if transform else VARIANTS_NEAREST, a, p, f)
        _ = output

    def prepare(self, centers: Int, clusters: Int, features: Int) raises -> Int:
        var a: Array[Int, VARIANTS_PREPARE_ADDRESSES] = [centers]
        var p: Array[Int, VARIANTS_PREPARE_INTS] = [clusters, features]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, VARIANTS_PREPARE, a, p, f)

    def release(self, handle: Int) raises:
        var a: Array[Int, 0] = []
        var p: Array[Int, VARIANTS_RELEASE_INTS] = [handle]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, VARIANTS_RELEASE, a, p, f)

    def resident_query(self, handle: Int, kind: Int, source: Int, rows: Int,
                      clusters: Int, features: Int, destination: Int,
                      mut output: VariantsResultSlot) raises -> Float64:
        var a: Array[Int, VARIANTS_RESIDENT_QUERY_ADDRESSES] = [source, destination, output.address()]
        var p: Array[Int, VARIANTS_RESIDENT_QUERY_INTS] = [handle, kind, rows, clusters, features]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, VARIANTS_RESIDENT_QUERY, a, p, f)
        return output.storage[0].inertia
