# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DBSCAN fixed native protocol: existing fit, core gather and reference kernels."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.admitted_weights import admitted_fill

comptime DBSCAN_NATIVE_COUNT = 16
comptime DBSCAN_MODE = 0
comptime DBSCAN_VENDOR = 1
comptime DBSCAN_CAPABILITIES = 2
comptime DBSCAN_CAP_RESIDENT = 1
comptime DBSCAN_FIT = 3
comptime DBSCAN_CORE_COUNT = 4
comptime DBSCAN_CORE_GATHER = 5
comptime DBSCAN_PREPARE = 6
comptime DBSCAN_RELEASE = 7
comptime DBSCAN_QUERY = 8
comptime DBSCAN_RESIDENT_QUERY = 9
# THE RESIDENT-STORE FORMS (lane vdf-scope-cluster4, 2026-11-24; GPU image only,
# capability DBSCAN_CAP_DEV_STORE): DBSCAN_FIT's and DBSCAN_CORE_GATHER's words
# with `x` the id of a slot of the estimators image's resident store
# (glm/estimators_store.mojo, a model-selection fold taken on the device)
# instead of a host address. The same kernels on the same words, so the same
# labels, core mask and core arrays as the host-address forms.
comptime DBSCAN_FIT_STORE = 10
comptime DBSCAN_CORE_GATHER_STORE = 11
# DBSCAN_RESIDENT_QUERY's words with `query` a slot id of the same store (lane vdf-scope-cluster6: a
# model-selection fold's test rows taken on the device; non-cosine metrics: the cosine query rows are made unit
# on the host by `cosine_unit_rows`, whose refusal words the member keeps on the gathered form).
comptime DBSCAN_RESIDENT_QUERY_STORE = 12
# Lane w709: the rows of a state with metric_params moved into its metric's space (neighbors/metric_space.mojo), both
# columns: a [rows, centre, map, moved rows], p [n, d, the map's kind] -> 1 when a moved value is not finite, else 0.
comptime DBSCAN_METRIC_SPACE = 13
# Lane w749b: THE FIT FROM NEIGHBOURS FOUND ELSEWHERE (algorithm='kd_tree' / 'ball_tree': the eps-neighbourhoods are
# the tree's, cluster/neighbor_search.mojo; DBSCAN's remaining stages run on the column, dbscan/impl/
# given_neighbors.mojo and dbscan/host/dbscan_oracle.mojo `host_dbscan_fit_given`), both columns: a [row starts
# (int32, rows + 1), neighbour rows (int32, edges), labels, weights (0: none), core mask (0: not wanted)],
# p [rows, features, edges, min_samples, max_iter, metric], f [eps] -> the propagation passes. DBSCAN_FIT's own
# request and kernels are unchanged.
comptime DBSCAN_FIT_GIVEN = 14
# Lane w1289d: predict from distances found elsewhere (a metric of pairwise_distances; dbscan/given_distances.mojo), both
# columns: a [distances (queries x core rows), core labels, labels out], p [queries, core rows], f [eps].
comptime DBSCAN_LABEL_GIVEN = 15
comptime DBSCAN_CAP_DEV_STORE = 2
#: DBSCAN_PREPARE's `refs` and DBSCAN_RESIDENT_QUERY's `query` may be NEGATIVE: a model-selection fold's slot of the
#: x_prep store (core/fold_x_word.mojo), copied device to device (lane vdf-scope-cluster8,
#: AgglomerativeClustering's fold fit and predict). GPU image only.
comptime DBSCAN_CAP_FOLD_X = 4


@fieldwise_init
struct DBSCANFitRequest(Copyable, Movable):
    var x: Int
    var labels: Int
    var weights: Int
    var core: Int
    var rows: Int
    var features: Int
    var min_samples: Int
    var budget_mb: Int
    var max_iter: Int
    var method: Int
    var metric: Int
    var eps: Float64


@fieldwise_init
struct DBSCANGivenRequest(Copyable, Movable):
    """DBSCAN_FIT_GIVEN's words (lane w749b)."""
    var starts: Int
    var cols: Int
    var labels: Int
    var weights: Int
    var core: Int
    var rows: Int
    var features: Int
    var edges: Int
    var min_samples: Int
    var max_iter: Int
    var metric: Int
    var eps: Float64


@fieldwise_init
struct DBSCANCoreRequest(Copyable, Movable):
    var x: Int
    var labels: Int
    var core: Int
    var rows: Int
    var features: Int


@fieldwise_init
struct DBSCANGatherRequest(Copyable, Movable):
    var x: Int
    var labels: Int
    var core: Int
    var indices: Int
    var components: Int
    var core_labels: Int
    var rows: Int
    var features: Int
    var count: Int


@fieldwise_init
struct DBSCANReferenceRequest(Copyable, Movable):
    var refs: Int
    var keys: Int
    var labels: Int
    var rows: Int
    var features: Int
    var metric: Int


@fieldwise_init
struct DBSCANQueryRequest(Copyable, Movable):
    var refs: Int
    var keys: Int
    var labels: Int
    var query: Int
    var dst: Int
    var chosen: Int
    var rows: Int
    var queries: Int
    var features: Int
    var metric: Int
    var has_threshold: Bool
    var eps: Float64


@fieldwise_init
struct DBSCANResidentQuery(Copyable, Movable):
    var query: Int
    var dst: Int
    var handle: Int
    var queries: Int
    var features: Int
    var metric: Int
    var has_threshold: Bool
    var eps: Float64


@fieldwise_init
struct DBSCANSpaceRequest(Copyable, Movable):
    """DBSCAN_METRIC_SPACE's words (lane w709)."""
    var x: Int
    var centre: Int
    var map_words: Int
    var dst: Int
    var rows: Int
    var features: Int
    var kind: Int


@fieldwise_init
struct DBSCANLabelRequest(Copyable, Movable):
    """DBSCAN_LABEL_GIVEN's words (lane w1289d)."""
    var distances: Int
    var labels: Int
    var dst: Int
    var queries: Int
    var rows: Int
    var eps: Float64


struct DBSCANFitWorkspace(Movable):
    """The private core mask was a Python Array; it is native scratch now."""
    var core: List[UInt8]

    def __init__(out self, rows: Int):
        self.core = List[UInt8](length=rows, fill=0)

    def address(mut self) -> Int:
        return Int(self.core.unsafe_ptr())


trait DBSCANNativeKernels:
    @staticmethod
    def mode() -> Int: ...
    @staticmethod
    def vendor() -> Int: ...
    @staticmethod
    def capabilities() -> Int: ...
    @staticmethod
    def fit(r: DBSCANFitRequest) raises -> Int: ...
    @staticmethod
    def core_count(r: DBSCANCoreRequest) raises -> Int: ...
    @staticmethod
    def core_gather(r: DBSCANGatherRequest) raises -> Int: ...
    @staticmethod
    def prepare(r: DBSCANReferenceRequest) raises -> Int: ...
    @staticmethod
    def release(handle: Int) raises -> Int: ...
    @staticmethod
    def query(r: DBSCANQueryRequest) raises -> Int: ...
    @staticmethod
    def resident(r: DBSCANResidentQuery) raises -> Int: ...
    @staticmethod
    def fit_store(r: DBSCANFitRequest) raises -> Int: ...
    @staticmethod
    def core_gather_store(r: DBSCANGatherRequest) raises -> Int: ...
    @staticmethod
    def resident_store(r: DBSCANResidentQuery) raises -> Int: ...
    @staticmethod
    def metric_space(r: DBSCANSpaceRequest) raises -> Int: ...
    @staticmethod
    def fit_given(r: DBSCANGivenRequest) raises -> Int: ...
    @staticmethod
    def label_given(r: DBSCANLabelRequest) raises -> Int: ...


def dbscan_native_dispatch[K: DBSCANNativeKernels](operation: Int, aa: Int, na: Int,
    pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if result == 0:
            raise Error("DBSCAN native ABI: missing result span")
        if (na != 0 and aa == 0) or (np != 0 and pp == 0) or (nf != 0 and ff == 0):
            raise Error("DBSCAN native ABI: missing argument span")
        var value = 0
        if operation >= DBSCAN_MODE and operation <= DBSCAN_CAPABILITIES:
            if na != 0 or np != 0 or nf != 0:
                raise Error("DBSCAN native ABI: metadata takes no arguments")
            if operation == DBSCAN_MODE:
                value = K.mode()
            elif operation == DBSCAN_VENDOR:
                value = K.vendor()
            else:
                value = K.capabilities()
        elif operation == DBSCAN_FIT or operation == DBSCAN_FIT_STORE:
            if na != 4 or np != 7 or nf != 1:
                raise Error("DBSCAN native ABI: fit span length mismatch")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            var request = DBSCANFitRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], f[unsafe_offset=0])
            value = K.fit(request) if operation == DBSCAN_FIT else K.fit_store(request)
        elif operation == DBSCAN_CORE_COUNT:
            if na != 3 or np != 2 or nf != 0:
                raise Error("DBSCAN native ABI: core_count span length mismatch")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var request = DBSCANCoreRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1])
            value = K.core_count(request)
        elif operation == DBSCAN_CORE_GATHER or operation == DBSCAN_CORE_GATHER_STORE:
            if na != 6 or np != 3 or nf != 0:
                raise Error("DBSCAN native ABI: core_gather span length mismatch")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var request = DBSCANGatherRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2])
            value = K.core_gather(request) if operation == DBSCAN_CORE_GATHER else K.core_gather_store(request)
        elif operation == DBSCAN_PREPARE:
            if na != 3 or np != 3 or nf != 0:
                raise Error("DBSCAN native ABI: prepare span length mismatch")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var request = DBSCANReferenceRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2])
            value = K.prepare(request)
        elif operation == DBSCAN_RELEASE:
            if na != 0 or np != 1 or nf != 0:
                raise Error("DBSCAN native ABI: release span length mismatch")
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            value = K.release(p[unsafe_offset=0])
        elif operation == DBSCAN_QUERY:
            if na != 6 or np != 5 or nf != 1:
                raise Error("DBSCAN native ABI: query span length mismatch")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            var request = DBSCANQueryRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], Bool(p[unsafe_offset=4]), f[unsafe_offset=0])
            value = K.query(request)
        elif operation == DBSCAN_RESIDENT_QUERY or operation == DBSCAN_RESIDENT_QUERY_STORE:
            if na != 2 or np != 5 or nf != 1:
                raise Error("DBSCAN native ABI: resident span length mismatch")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            var request = DBSCANResidentQuery(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], Bool(p[unsafe_offset=4]), f[unsafe_offset=0])
            value = K.resident(request) if operation == DBSCAN_RESIDENT_QUERY else K.resident_store(request)
        elif operation == DBSCAN_METRIC_SPACE:
            if na != 4 or np != 3 or nf != 0:
                raise Error("DBSCAN native ABI: metric space span length mismatch")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            value = K.metric_space(DBSCANSpaceRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2]))
        elif operation == DBSCAN_FIT_GIVEN:
            if na != 5 or np != 6 or nf != 1:
                raise Error("DBSCAN native ABI: fit from given neighbours span length mismatch")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            value = K.fit_given(DBSCANGivenRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5],
                                                   f[unsafe_offset=0]))
        elif operation == DBSCAN_LABEL_GIVEN:
            if na != 3 or np != 2 or nf != 1:
                raise Error("DBSCAN native ABI: labels from given distances span length mismatch")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
            value = K.label_given(DBSCANLabelRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2],
                                                     p[unsafe_offset=0], p[unsafe_offset=1], f[unsafe_offset=0]))
        else:
            raise Error("DBSCAN native ABI: unknown operation")
        Pointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def dbscan_native_v1[K: DBSCANNativeKernels](operation: Int, aa: Int, na: Int,
    pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return dbscan_native_dispatch[K](operation, aa, na, pp, np, ff, nf, result, context, sink)


@fieldwise_init
struct DBSCANNativeDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def metadata(self, operation: Int) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, operation, a, p, f)

    def fit(self, r: DBSCANFitRequest) raises -> Int:
        var a: Array[Int, 4] = [r.x, r.labels, r.weights, r.core]
        var p: Array[Int, 7] = [r.rows, r.features, r.min_samples, r.budget_mb, r.max_iter, r.method, r.metric]
        var f: Array[Float64, 1] = [r.eps]
        return native_descriptor_call_fixed(self.entry, DBSCAN_FIT, a, p, f)

    def fit_store(self, r: DBSCANFitRequest) raises -> Int:
        """`fit` with `r.x` a resident slot id (DBSCAN_CAP_DEV_STORE)."""
        var a: Array[Int, 4] = [r.x, r.labels, r.weights, r.core]
        var p: Array[Int, 7] = [r.rows, r.features, r.min_samples, r.budget_mb, r.max_iter, r.method, r.metric]
        var f: Array[Float64, 1] = [r.eps]
        return native_descriptor_call_fixed(self.entry, DBSCAN_FIT_STORE, a, p, f)

    def core_gather_store(self, r: DBSCANGatherRequest) raises -> Int:
        """`core_gather` with `r.x` a resident slot id (DBSCAN_CAP_DEV_STORE)."""
        var a: Array[Int, 6] = [r.x, r.labels, r.core, r.indices, r.components, r.core_labels]
        var p: Array[Int, 3] = [r.rows, r.features, r.count]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, DBSCAN_CORE_GATHER_STORE, a, p, f)

    def core_count(self, r: DBSCANCoreRequest) raises -> Int:
        var a: Array[Int, 3] = [r.x, r.labels, r.core]
        var p: Array[Int, 2] = [r.rows, r.features]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, DBSCAN_CORE_COUNT, a, p, f)

    def core_gather(self, r: DBSCANGatherRequest) raises -> Int:
        var a: Array[Int, 6] = [r.x, r.labels, r.core, r.indices, r.components, r.core_labels]
        var p: Array[Int, 3] = [r.rows, r.features, r.count]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, DBSCAN_CORE_GATHER, a, p, f)

    def prepare(self, r: DBSCANReferenceRequest) raises -> Int:
        var a: Array[Int, 3] = [r.refs, r.keys, r.labels]
        var p: Array[Int, 3] = [r.rows, r.features, r.metric]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, DBSCAN_PREPARE, a, p, f)

    def release(self, handle: Int) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 1] = [handle]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, DBSCAN_RELEASE, a, p, f)

    def query(self, r: DBSCANQueryRequest) raises -> Int:
        var a: Array[Int, 6] = [r.refs, r.keys, r.labels, r.query, r.dst, r.chosen]
        var p: Array[Int, 5] = [r.rows, r.queries, r.features, r.metric, Int(r.has_threshold)]
        var f: Array[Float64, 1] = [r.eps]
        return native_descriptor_call_fixed(self.entry, DBSCAN_QUERY, a, p, f)

    def resident(self, r: DBSCANResidentQuery) raises -> Int:
        var a: Array[Int, 2] = [r.query, r.dst]
        var p: Array[Int, 5] = [r.handle, r.queries, r.features, r.metric, Int(r.has_threshold)]
        var f: Array[Float64, 1] = [r.eps]
        return native_descriptor_call_fixed(self.entry, DBSCAN_RESIDENT_QUERY, a, p, f)

    def resident_store(self, r: DBSCANResidentQuery) raises -> Int:
        """`resident` with `r.query` a slot id of the image's resident store (DBSCAN_RESIDENT_QUERY_STORE)."""
        var a: Array[Int, 2] = [r.query, r.dst]
        var p: Array[Int, 5] = [r.handle, r.queries, r.features, r.metric, Int(r.has_threshold)]
        var f: Array[Float64, 1] = [r.eps]
        return native_descriptor_call_fixed(self.entry, DBSCAN_RESIDENT_QUERY_STORE, a, p, f)

    def metric_space(self, r: DBSCANSpaceRequest) raises -> Int:
        """The rows of a state with metric_params moved into its metric's space (DBSCAN_METRIC_SPACE)."""
        var a: Array[Int, 4] = [r.x, r.centre, r.map_words, r.dst]
        var p: Array[Int, 3] = [r.rows, r.features, r.kind]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, DBSCAN_METRIC_SPACE, a, p, f)

    def fit_given(self, r: DBSCANGivenRequest) raises -> Int:
        """The fit from neighbours found elsewhere (DBSCAN_FIT_GIVEN, lane w749b)."""
        var a: Array[Int, 5] = [r.starts, r.cols, r.labels, r.weights, r.core]
        var p: Array[Int, 6] = [r.rows, r.features, r.edges, r.min_samples, r.max_iter, r.metric]
        var f: Array[Float64, 1] = [r.eps]
        return native_descriptor_call_fixed(self.entry, DBSCAN_FIT_GIVEN, a, p, f)

    def label_given(self, r: DBSCANLabelRequest) raises -> Int:
        """The labels of new rows from their distances to the core rows (DBSCAN_LABEL_GIVEN, lane w1289d)."""
        var a: Array[Int, 3] = [r.distances, r.labels, r.dst]
        var p: Array[Int, 2] = [r.queries, r.rows]
        var f: Array[Float64, 1] = [r.eps]
        return native_descriptor_call_fixed(self.entry, DBSCAN_LABEL_GIVEN, a, p, f)


def dbscan_empty_labels(address: Int, queries: Int):
    """The existing empty-core prediction fill, using its parallel native op."""
    admitted_fill[DType.int32](MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address), queries, Int32(-1))
