# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed QN requests. Boundary owners pin storage and extension images."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_fixed_call import native_descriptor_call_fixed

comptime LOGISTIC_NATIVE_ABI = "mojolearn.logistic.native.v1"
comptime QN_NATIVE_FIT = 0
comptime QN_NATIVE_DECISION = 1
comptime QN_NATIVE_BINARY = 2
comptime QN_NATIVE_MULTICLASS = 3
comptime QN_NATIVE_PROBA = 4
# 5 and 6 were the stand-alone link operations (lane sab-missed-5, 2026-11-23:
# retired, no caller; the descriptor refuses them). The CPU binding's
# qn_sigmoid / qn_softmax exports still name their link by these two values.
comptime QN_NATIVE_SIGMOID = 5
comptime QN_NATIVE_SOFTMAX = 6
comptime QN_NATIVE_LOG = 7
comptime QN_NATIVE_MODE = 8
comptime QN_NATIVE_HOST = 9
comptime QN_NATIVE_MULTICLASS_AVAILABLE = 10
comptime QN_NATIVE_COUNT = 11
comptime LOGISTIC_FOLD_ABI = "mojolearn.logistic.fold.v1"
comptime QN_FOLD_COUNT = 5


struct QnFoldStore(Copyable, Movable):
    var base: Int
    var base_rows: Int
    var indices: Int

    def __init__(out self, base: Int = -1, base_rows: Int = 0, indices: Int = -1):
        self.base = base
        self.base_rows = base_rows
        self.indices = indices

    def active(self) -> Bool:
        return self.base >= 0 and self.indices >= 0


@fieldwise_init
struct QnFoldResult(Copyable, Movable):
    var iterations: Int
    var finite: Int
    var range_error: Int


struct QnFitRequest(Copyable, Movable):
    var x: Int
    var y: Int
    var coefficients: Int
    var info: Int
    var weights: Int
    var status: Int
    var rows: Int
    var features: Int
    var classes: Int
    var max_iter: Int
    var linesearch_max_iter: Int
    var memory: Int
    var intercept: Bool
    var normalized: Bool
    var loss: Int
    var l1: Float64
    var l2: Float64
    var gradient_tolerance: Float64
    var change_tolerance: Float64
    var svr_epsilon: Float64
    # THE WARM START (lane w520-s1, LogisticRegression's warm_start): the solver starts from the words already at
    # `coefficients` (its own layout, the previous fit's weight block) instead of zeros. False: the cold start every
    # caller had (cuML's `solvers/qn.pyx:552-554`).
    var warm: Bool
    # THE FIT HISTORY (lane w530-t11, store_history): the host address of the state's core FitHistory
    # (core/member_history.mojo) the solver loop appends one row per iteration to; 0 (every other caller) keeps none.
    var history: Int
    # THE PENALIZED INTERCEPT (glm/impl/linear_model/qn.mojo; scikit-learn's intercept_scaling): the value the solver's
    # bias word is the penalized weight of; 0 (every other caller): the intercept has no penalty.
    var intercept_scaling: Float64
    # THE SPARSE X: `x` is the address of the member's CSR block ([indptr, indices, data, nnz], core/member_abi.mojo
    # MEMBER_X_CSR) and the solver reads the stored entries alone (glm/impl/qn/sparse_x.mojo). False: dense rows.
    var csr: Bool

    def __init__(out self, x: Int, y: Int, coefficients: Int, info: Int, weights: Int, status: Int, rows: Int,
                 features: Int, classes: Int, max_iter: Int, linesearch_max_iter: Int, memory: Int, intercept: Bool,
                 normalized: Bool, loss: Int, l1: Float64, l2: Float64, gradient_tolerance: Float64,
                 change_tolerance: Float64, svr_epsilon: Float64, warm: Bool = False, history: Int = 0,
                 intercept_scaling: Float64 = 0.0, csr: Bool = False):
        self.x = x
        self.y = y
        self.coefficients = coefficients
        self.info = info
        self.weights = weights
        self.status = status
        self.rows = rows
        self.features = features
        self.classes = classes
        self.max_iter = max_iter
        self.linesearch_max_iter = linesearch_max_iter
        self.memory = memory
        self.intercept = intercept
        self.normalized = normalized
        self.loss = loss
        self.l1 = l1
        self.l2 = l2
        self.gradient_tolerance = gradient_tolerance
        self.change_tolerance = change_tolerance
        self.svr_epsilon = svr_epsilon
        self.warm = warm
        self.history = history
        self.intercept_scaling = intercept_scaling
        self.csr = csr


struct QnQueryRequest(Copyable, Movable):
    var x: Int
    var coefficients: Int
    var dst: Int
    var status: Int
    var rows: Int
    var features: Int
    var targets: Int
    var intercept: Bool
    var logarithm: Bool
    # THE SPARSE X (QnFitRequest.csr)
    var csr: Bool

    def __init__(out self, x: Int, coefficients: Int, dst: Int, status: Int, rows: Int, features: Int, targets: Int,
                 intercept: Bool, logarithm: Bool, csr: Bool = False):
        self.x = x
        self.coefficients = coefficients
        self.dst = dst
        self.status = status
        self.rows = rows
        self.features = features
        self.targets = targets
        self.intercept = intercept
        self.logarithm = logarithm
        self.csr = csr


@fieldwise_init
struct QnLinkRequest(Copyable, Movable):
    var scores: Int
    var dst: Int
    var rows: Int
    var classes: Int


trait QnNativeKernels:
    @staticmethod
    def fit(request: QnFitRequest) raises -> Int: ...
    @staticmethod
    def query(operation: Int, request: QnQueryRequest) raises: ...
    @staticmethod
    def logarithm(source: Int, dst: Int, count: Int) raises: ...
    @staticmethod
    def mode() -> Int: ...
    @staticmethod
    def host() -> Bool: ...
    @staticmethod
    def multiclass() -> Bool: ...


def qn_fold_f32_ptr(address: Int) raises -> MutPointer[Float32, MutUntrackedOrigin]:
    # The resident-fold ABI used bindings.msel_device._mdx_f32_ptr before
    # typed dispatch. Preserve its positivity/alignment refusal and text;
    # core.hostptr.f32_ptr alone only rejects a null pointer.
    if address <= 0 or address % 4 != 0:
        raise Error("pca_transform_fold: pointers must be positive and float32-aligned")
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)


def qn_native_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                    ff: Int, nf: Int, result: Int) raises:
    var addresses = 0
    var integers = 0
    var floats = 0
    if operation == QN_NATIVE_FIT:
        addresses = 7  # the seventh: THE FIT HISTORY (QnFitRequest.history, lane w530-t11; 0: none)
        integers = 11  # the tenth: THE WARM START (QnFitRequest.warm, lane w520-s1); the last: THE SPARSE X (`csr`)
        floats = 6  # the sixth: THE PENALIZED INTERCEPT (QnFitRequest.intercept_scaling; 0: none)
    elif QN_NATIVE_DECISION <= operation <= QN_NATIVE_PROBA:
        addresses = 4
        integers = 6  # the last: THE SPARSE X (QnQueryRequest.csr)
    elif operation == QN_NATIVE_SIGMOID or operation == QN_NATIVE_SOFTMAX:
        raise Error("logistic native ABI: the stand-alone link operations were retired; predict_proba is QN_NATIVE_PROBA")
    elif operation == QN_NATIVE_LOG:
        addresses = 2
        integers = 1
    elif operation < QN_NATIVE_MODE or operation >= QN_NATIVE_COUNT:
        raise Error("logistic native ABI: unknown operation")
    if na != addresses or np != integers or nf != floats or result <= 0 or result % 8:
        raise Error("logistic native ABI: invalid request spans")
    if (addresses and (aa <= 0 or aa % 8)) or (integers and (pp <= 0 or pp % 8)) or (floats and (ff <= 0 or ff % 8)):
        raise Error("logistic native ABI: invalid metadata address")


def qn_native_dispatch[K: QnNativeKernels](operation: Int, aa: Int, na: Int,
    pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
    sink: NativeDescriptorError) -> Int:
    try:
        qn_native_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var value = 0
        if operation == QN_NATIVE_FIT:
            value = K.fit(QnFitRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5],
                p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6] != 0, p[unsafe_offset=7] != 0,
                p[unsafe_offset=8], f[unsafe_offset=0], f[unsafe_offset=1], f[unsafe_offset=2], f[unsafe_offset=3], f[unsafe_offset=4], p[unsafe_offset=9] != 0, a[unsafe_offset=6], f[unsafe_offset=5],
                p[unsafe_offset=10] != 0))
        elif QN_NATIVE_DECISION <= operation <= QN_NATIVE_PROBA:
            K.query(operation, QnQueryRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3],
                p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3] != 0, p[unsafe_offset=4] != 0,
                p[unsafe_offset=5] != 0))
        elif operation == QN_NATIVE_LOG:
            K.logarithm(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0])
        elif operation == QN_NATIVE_MODE:
            value = K.mode()
        elif operation == QN_NATIVE_HOST:
            value = Int(K.host())
        else:
            value = Int(K.multiclass())
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


@fieldwise_init
struct QnNativeDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def fit(self, request: QnFitRequest) raises -> Int:
        var addresses: Array[Int, 7] = [request.x, request.y,
            request.coefficients, request.info, request.weights, request.status, request.history]
        var ints: Array[Int, 11] = [request.rows, request.features,
            request.classes, request.max_iter, request.linesearch_max_iter,
            request.memory, Int(request.intercept), Int(request.normalized), request.loss, Int(request.warm),
            Int(request.csr)]
        var floats: Array[Float64, 6] = [request.l1, request.l2,
            request.gradient_tolerance, request.change_tolerance, request.svr_epsilon, request.intercept_scaling]
        return native_descriptor_call_fixed(self.entry, QN_NATIVE_FIT, addresses, ints, floats)

    def query(self, operation: Int, request: QnQueryRequest) raises:
        var addresses: Array[Int, 4] = [request.x, request.coefficients, request.dst, request.status]
        var ints: Array[Int, 6] = [request.rows, request.features,
            request.targets, Int(request.intercept), Int(request.logarithm), Int(request.csr)]
        var floats: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, operation, addresses, ints, floats)

    def logarithm(self, source: Int, dst: Int, count: Int) raises:
        var addresses: Array[Int, 2] = [source, dst]
        var ints: Array[Int, 1] = [count]
        var floats: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, QN_NATIVE_LOG, addresses, ints, floats)


@fieldwise_init
struct QnFoldDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def fit(self, store: QnFoldStore, r: QnFitRequest, words: Int) raises -> Int:
        var addresses: Array[Int, 5] = [r.y, r.coefficients, r.info, r.weights, words]
        var ints: Array[Int, 12] = [store.base, store.base_rows,
            store.indices, r.rows, r.features, r.classes, r.max_iter,
            r.linesearch_max_iter, r.memory, Int(r.intercept), Int(r.normalized), r.loss]
        var floats: Array[Float64, 5] = [r.l1, r.l2,
            r.gradient_tolerance, r.change_tolerance, r.svr_epsilon]
        return native_descriptor_call_fixed(self.entry, QN_NATIVE_FIT, addresses, ints, floats)

    def query(self, operation: Int, store: QnFoldStore, r: QnQueryRequest, words: Int) raises:
        var addresses: Array[Int, 3] = [r.coefficients, r.dst, words]
        var ints: Array[Int, 8] = [store.base, store.base_rows,
            store.indices, r.rows, r.features, r.targets, Int(r.intercept), Int(r.logarithm)]
        var floats: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, operation, addresses, ints, floats)
