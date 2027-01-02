# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed KMeans requests across compiled images; no Python values in RUN."""
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.fit_loop_clock import FitLoop

comptime KMEANS_NATIVE_COUNT = 9
comptime KMEANS_MODE = 0
comptime KMEANS_CAPABILITIES = 1
comptime KMEANS_FIT = 2
comptime KMEANS_QUERY = 3
comptime KMEANS_PREPARE = 4
comptime KMEANS_RELEASE = 5
# KMeans.score's inertia (lane mf-kmeans5): the fit's post-loop cost over the
# given rows and centers (cluster/estimator.mojo `kmeans_score_device`, host
# cluster/host/kmeans_oracle.mojo `host_kmeans_score`).
comptime KMEANS_SCORE = 6
# Several members' fits in one call (lane w1443): its one address is a `KMeansMembers` (cluster/kmeans_members_types.mojo),
# its answer 0, or 1 where it is not served. Asked only of an image whose capabilities hold KMEANS_CAP_MEMBERS
comptime KMEANS_FIT_MEMBERS = 7
# Several fitted models' KMEANS_SCORE over one set of rows in one call (lane w1445): its one address is a
# `KMeansScoreMembers` (the same file), its answer 0, or 1 where it is not served. Asked as KMEANS_FIT_MEMBERS is
comptime KMEANS_SCORE_MEMBERS = 8
comptime KMEANS_CAP_JOINT = 1
comptime KMEANS_CAP_RESIDENT = 2
comptime KMEANS_CAP_FOLD = 4
comptime KMEANS_CAP_HOST = 8
comptime KMEANS_CAP_MEMBERS = 16
# Every operation's word counts: THE one definition, read by the admission (kmeans_native_dispatch, its refusal
# text included), the driver's fixed-size request arrays (KMeansNativeDriver: a literal of another length does not
# compile) and the contract check (checks/native_tests/kmeans_contract.mojo). Lane w611 (2026-12-22): lane
# w530-t11 added the fit's seventh address (the history) to the admission and the driver while the contract
# fixture still expected the hand-written "6 addresses".
comptime KMREQ_FIT_ADDRESSES = 8  # (audit w1151a: the eighth, `labels_there`)
comptime KMREQ_FIT_INTS = 14
comptime KMREQ_FIT_FLOATS = 2
comptime KMREQ_QUERY_ADDRESSES = 4
comptime KMREQ_QUERY_INTS = 10
comptime KMREQ_SCORE_ADDRESSES = 4
comptime KMREQ_SCORE_INTS = 11
comptime KMREQ_PREPARE_ADDRESSES = 1
comptime KMREQ_PREPARE_INTS = 2
comptime KMREQ_RELEASE_INTS = 1


def kmeans_fit_refusal() -> String:
    return ("KMeans native ABI: fit requires " + String(KMREQ_FIT_ADDRESSES) + " addresses, "
            + String(KMREQ_FIT_INTS) + " integers and " + String(KMREQ_FIT_FLOATS) + " floats")


def kmeans_query_refusal() -> String:
    return ("KMeans native ABI: query requires " + String(KMREQ_QUERY_ADDRESSES) + " addresses and "
            + String(KMREQ_QUERY_INTS) + " integers")


def kmeans_score_refusal() -> String:
    return ("KMeans native ABI: score requires " + String(KMREQ_SCORE_ADDRESSES) + " addresses and "
            + String(KMREQ_SCORE_INTS) + " integers")


def kmeans_prepare_refusal() -> String:
    return ("KMeans native ABI: prepare requires " + String(KMREQ_PREPARE_ADDRESSES) + " address and "
            + String(KMREQ_PREPARE_INTS) + " integers")


def kmeans_release_refusal() -> String:
    return "KMeans native ABI: release requires " + String(KMREQ_RELEASE_INTS) + " integer"


def kmeans_members_refusal() -> String:
    return "KMeans native ABI: a request of several members requires 1 address"


struct KMeansFoldStore(ImplicitlyCopyable, Movable):
    var base: Int
    var rows: Int
    var indices: Int
    var weights: Int
    """THE WEIGHTED FOLD (lane vdf-scope-cluster2a, 2026-11-24): the fold
    store slot of the whole weight vector (`rows` x 1 float32), gathered on
    the device by `indices` beside X; -1 for unit weights. A fit or score
    with weights on a fold names it here (the request's host `weights`
    address is not read on a fold)."""

    def __init__(out self, base: Int = -1, rows: Int = 0, indices: Int = -1, weights: Int = -1):
        self.base = base
        self.rows = rows
        self.indices = indices
        self.weights = weights

    def active(self) -> Bool:
        return self.base >= 0 and self.indices >= 0


struct KMeansFitRequest(Copyable, Movable):
    var source: Int
    var centers: Int
    var labels: Int
    var weights: Int
    var distances: Int
    var rows: Int
    var features: Int
    var clusters: Int
    var weight_count: Int
    var max_iter: Int
    var seed: Int
    var n_init: Int
    var init: Int
    var metric: Int
    var test_finite: Bool
    var tolerance: Float64
    var oversampling: Float64
    var fold: KMeansFoldStore
    # THE FIT HISTORY (lane w530-t11, store_history): the host address of the member state's core FitHistory
    # (core/member_history.mojo); each restart appends one row per Lloyd iteration [centre shift, restart, its final
    # inertia] after its own inertia readback (lane w530-t11b). 0 (every other caller) keeps none.
    var history: Int
    # (audit w1151a) the address word (below 0) of a hand-off slot of `rows` int32 words that receives the labels too, device
    # to device: a session's fit_predict. 0: none.
    var labels_there: Int

    def __init__(out self, source: Int, centers: Int, labels: Int, weights: Int, distances: Int, rows: Int,
                 features: Int, clusters: Int, weight_count: Int, max_iter: Int, seed: Int, n_init: Int, init: Int,
                 metric: Int, test_finite: Bool, tolerance: Float64, oversampling: Float64, fold: KMeansFoldStore,
                 history: Int = 0, labels_there: Int = 0):
        self.source = source
        self.centers = centers
        self.labels = labels
        self.weights = weights
        self.distances = distances
        self.rows = rows
        self.features = features
        self.clusters = clusters
        self.weight_count = weight_count
        self.max_iter = max_iter
        self.seed = seed
        self.n_init = n_init
        self.init = init
        self.metric = metric
        self.test_finite = test_finite
        self.tolerance = tolerance
        self.oversampling = oversampling
        self.fold = fold
        self.history = history
        self.labels_there = labels_there


@fieldwise_init
struct KMeansFitResult(Copyable, Movable):
    var inertia: Float64
    var iterations: Int
    var sum_scale: Float64
    var weight_scale: Float64
    var finite: Int
    var range_error: Int
    # The fit loop (`KMeans.fit_loop_`; lane ab-loop-mode): Lloyd iterations
    # summed over the restarts and the loop region's nanoseconds. Wire words
    # 6, 7 and 8 of the fit output span.
    var loop: FitLoop


@fieldwise_init
struct KMeansQueryRequest(Copyable, Movable):
    var source: Int
    var centers: Int
    var dst: Int
    var rows: Int
    var features: Int
    var clusters: Int
    var metric: Int
    var test_finite: Bool
    var transform: Bool
    var handle: Int
    var fold: KMeansFoldStore


@fieldwise_init
struct KMeansQueryResult(Copyable, Movable):
    var finite: Int
    var range_error: Int


@fieldwise_init
struct KMeansScoreRequest(Copyable, Movable):
    """`weights` / `weight_count`: 0 / 0 for unit weights, else n_samples
    host float32 words; on a fold, the weights are the store slot
    `fold.weights` (lane vdf-scope-cluster2a) and `weights` is not read. `handle` >= 0: the
    resident centers of a GPU image (`centers` not read)."""
    var source: Int
    var centers: Int
    var weights: Int
    var rows: Int
    var features: Int
    var clusters: Int
    var weight_count: Int
    var metric: Int
    var test_finite: Bool
    var handle: Int
    var fold: KMeansFoldStore


@fieldwise_init
struct KMeansScoreResult(Copyable, Movable):
    """The inertia (scikit-learn's score is its negation) and X's status words."""
    var inertia: Float64
    var finite: Int
    var range_error: Int


trait KMeansNativeKernels:
    @staticmethod
    def mode() -> Int: ...
    @staticmethod
    def capabilities() -> Int: ...
    @staticmethod
    def fit(request: KMeansFitRequest) raises -> KMeansFitResult: ...
    @staticmethod
    def query(request: KMeansQueryRequest) raises -> KMeansQueryResult: ...
    @staticmethod
    def score(request: KMeansScoreRequest) raises -> KMeansScoreResult: ...
    @staticmethod
    def prepare(centers: Int, clusters: Int, features: Int) raises -> Int: ...
    @staticmethod
    def release(handle: Int) raises: ...
    @staticmethod
    def fit_members(address: Int) raises -> Int: ...
    @staticmethod
    def score_members(address: Int) raises -> Int:
        """KMEANS_SCORE_MEMBERS: 1, not served, but of an image that has it."""
        return 1


def kmeans_native_dispatch[K: KMeansNativeKernels](operation: Int,
    aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if result == 0:
            raise Error("KMeans native ABI: missing result span")
        var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
        var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
        var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
        var value = 0
        if operation == KMEANS_MODE or operation == KMEANS_CAPABILITIES:
            if na != 0 or np != 0 or nf != 0:
                raise Error("KMeans native ABI: metadata takes no arguments")
            value = K.mode() if operation == KMEANS_MODE else K.capabilities()
        elif operation == KMEANS_FIT:
            if (na != KMREQ_FIT_ADDRESSES or np != KMREQ_FIT_INTS or nf != KMREQ_FIT_FLOATS or aa == 0
                    or pp == 0 or ff == 0):
                raise Error(kmeans_fit_refusal())
            if a[unsafe_offset=5] == 0:
                raise Error("KMeans native ABI: missing fit output span")
            # address 6: THE FIT HISTORY (KMeansFitRequest.history, lane w530-t11; 0: none); 7: `labels_there`
            var answer = K.fit(KMeansFitRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4],
                p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7], p[unsafe_offset=8], p[unsafe_offset=9] != 0,
                f[unsafe_offset=0], f[unsafe_offset=1], KMeansFoldStore(p[unsafe_offset=10], p[unsafe_offset=11], p[unsafe_offset=12], p[unsafe_offset=13]), a[unsafe_offset=6], a[unsafe_offset=7]))
            var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=5])
            dst[unsafe_offset=0] = bitcast[DType.int64](answer.inertia)
            dst[unsafe_offset=1] = Int64(answer.iterations)
            dst[unsafe_offset=2] = bitcast[DType.int64](answer.sum_scale)
            dst[unsafe_offset=3] = bitcast[DType.int64](answer.weight_scale)
            dst[unsafe_offset=4] = Int64(answer.finite)
            dst[unsafe_offset=5] = Int64(answer.range_error)
            dst[unsafe_offset=6] = Int64(answer.loop.iterations)
            dst[unsafe_offset=7] = Int64(answer.loop.loop_ns)
            dst[unsafe_offset=8] = Int64(Int(answer.loop.recorded))
        elif operation == KMEANS_QUERY:
            if na != KMREQ_QUERY_ADDRESSES or np != KMREQ_QUERY_INTS or nf != 0 or aa == 0 or pp == 0:
                raise Error(kmeans_query_refusal())
            if a[unsafe_offset=3] == 0:
                raise Error("KMeans native ABI: missing query output span")
            var answer = K.query(KMeansQueryRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3],
                p[unsafe_offset=4] != 0, p[unsafe_offset=5] != 0, p[unsafe_offset=6], KMeansFoldStore(p[unsafe_offset=7], p[unsafe_offset=8], p[unsafe_offset=9])))
            var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=3])
            dst[unsafe_offset=0] = Int64(answer.finite)
            dst[unsafe_offset=1] = Int64(answer.range_error)
        elif operation == KMEANS_SCORE:
            if na != KMREQ_SCORE_ADDRESSES or np != KMREQ_SCORE_INTS or nf != 0 or aa == 0 or pp == 0:
                raise Error(kmeans_score_refusal())
            if a[unsafe_offset=3] == 0:
                raise Error("KMeans native ABI: missing score output span")
            var answer = K.score(KMeansScoreRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4],
                p[unsafe_offset=5] != 0, p[unsafe_offset=6], KMeansFoldStore(p[unsafe_offset=7], p[unsafe_offset=8], p[unsafe_offset=9], p[unsafe_offset=10])))
            var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=3])
            dst[unsafe_offset=0] = bitcast[DType.int64](answer.inertia)
            dst[unsafe_offset=1] = Int64(answer.finite)
            dst[unsafe_offset=2] = Int64(answer.range_error)
        elif operation == KMEANS_PREPARE:
            if na != KMREQ_PREPARE_ADDRESSES or np != KMREQ_PREPARE_INTS or nf != 0 or aa == 0 or pp == 0:
                raise Error(kmeans_prepare_refusal())
            value = K.prepare(a[unsafe_offset=0], p[unsafe_offset=0], p[unsafe_offset=1])
        elif operation == KMEANS_RELEASE:
            if na != 0 or np != KMREQ_RELEASE_INTS or nf != 0 or pp == 0:
                raise Error(kmeans_release_refusal())
            K.release(p[unsafe_offset=0])
        elif operation == KMEANS_FIT_MEMBERS:
            if na != 1 or np != 0 or nf != 0 or aa == 0 or a[unsafe_offset=0] == 0:
                raise Error(kmeans_members_refusal())
            value = K.fit_members(a[unsafe_offset=0])
        elif operation == KMEANS_SCORE_MEMBERS:
            if na != 1 or np != 0 or nf != 0 or aa == 0 or a[unsafe_offset=0] == 0:
                raise Error(kmeans_members_refusal())
            value = K.score_members(a[unsafe_offset=0])
        else:
            raise Error("KMeans native ABI: unknown operation")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


@fieldwise_init
struct KMeansNativeDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def metadata(self, operation: Int) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, operation, a, p, f)

    def fit(self, r: KMeansFitRequest) raises -> KMeansFitResult:
        var words = List[Int64](length=9, fill=0)
        var a: Array[Int, KMREQ_FIT_ADDRESSES] = [r.source, r.centers, r.labels, r.weights, r.distances,
            Int(words.unsafe_ptr()), r.history, r.labels_there]
        var p: Array[Int, KMREQ_FIT_INTS] = [r.rows, r.features, r.clusters, r.weight_count, r.max_iter,
            r.seed, r.n_init, r.init, r.metric, Int(r.test_finite), r.fold.base, r.fold.rows, r.fold.indices,
            r.fold.weights]
        var f: Array[Float64, KMREQ_FIT_FLOATS] = [r.tolerance, r.oversampling]
        _ = native_descriptor_call_fixed(self.entry, KMEANS_FIT, a, p, f)
        return KMeansFitResult(bitcast[DType.float64](words[0]), Int(words[1]),
            bitcast[DType.float64](words[2]), bitcast[DType.float64](words[3]), Int(words[4]), Int(words[5]),
            FitLoop(Int(words[6]), Int(words[7]), words[8] != 0))

    def fit_members(self, address: Int) raises -> Int:
        """KMEANS_FIT_MEMBERS: `address` is a `KMeansMembers` that is real memory across the call."""
        var a: Array[Int, 1] = [address]
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, KMEANS_FIT_MEMBERS, a, p, f)

    def score_members(self, address: Int) raises -> Int:
        """KMEANS_SCORE_MEMBERS: `address` is a `KMeansScoreMembers` that is real memory across the call."""
        var a: Array[Int, 1] = [address]
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, KMEANS_SCORE_MEMBERS, a, p, f)

    def query(self, r: KMeansQueryRequest) raises -> KMeansQueryResult:
        var words = List[Int64](length=2, fill=0)
        var a: Array[Int, KMREQ_QUERY_ADDRESSES] = [r.source, r.centers, r.dst, Int(words.unsafe_ptr())]
        var p: Array[Int, KMREQ_QUERY_INTS] = [r.rows, r.features, r.clusters, r.metric, Int(r.test_finite),
            Int(r.transform), r.handle, r.fold.base, r.fold.rows, r.fold.indices]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, KMEANS_QUERY, a, p, f)
        return KMeansQueryResult(Int(words[0]), Int(words[1]))

    def score(self, r: KMeansScoreRequest) raises -> KMeansScoreResult:
        var words = List[Int64](length=3, fill=0)
        var a: Array[Int, KMREQ_SCORE_ADDRESSES] = [r.source, r.centers, r.weights, Int(words.unsafe_ptr())]
        var p: Array[Int, KMREQ_SCORE_INTS] = [r.rows, r.features, r.clusters, r.weight_count, r.metric,
            Int(r.test_finite), r.handle, r.fold.base, r.fold.rows, r.fold.indices, r.fold.weights]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, KMEANS_SCORE, a, p, f)
        return KMeansScoreResult(bitcast[DType.float64](words[0]), Int(words[1]), Int(words[2]))

    def prepare(self, centers: Int, clusters: Int, features: Int) raises -> Int:
        var a: Array[Int, KMREQ_PREPARE_ADDRESSES] = [centers]
        var p: Array[Int, KMREQ_PREPARE_INTS] = [clusters, features]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, KMEANS_PREPARE, a, p, f)

    def release(self, handle: Int) raises:
        var a: Array[Int, 0] = []
        var p: Array[Int, KMREQ_RELEASE_INTS] = [handle]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, KMEANS_RELEASE, a, p, f)
