# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed QN requests. Boundary owners pin storage and extension images."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_fixed_call import native_descriptor_call_fixed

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
#: (lane w1431) the fits of several members in one call: one address, the request's (glm/qn_members_types.mojo
#: `QnMembers`); the value 0 with every member's status written, 1 where the image does not serve it. And whether the
#: image serves it, asked with a member's capabilities (`QnNativeKernels.members`)
comptime QN_NATIVE_FIT_MEMBERS = 11
comptime QN_NATIVE_MEMBERS_AVAILABLE = 12
#: (lane w1445) the class codes of several fitted models over one set of rows in one call: one address, the request's
#: (glm/qn_members_types.mojo `QnCodesMembers`); 0, or 1 where the image does not serve it
comptime QN_NATIVE_CODES_MEMBERS = 13
comptime QN_NATIVE_COUNT = 14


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
    # THE SOLVER (lane w1289; glm/impl/linear_model/qn.mojo QN_SOLVER_*): 0 (every other caller) the quasi-Newton one.
    var solver: Int

    def __init__(out self, x: Int, y: Int, coefficients: Int, info: Int, weights: Int, status: Int, rows: Int,
                 features: Int, classes: Int, max_iter: Int, linesearch_max_iter: Int, memory: Int, intercept: Bool,
                 normalized: Bool, loss: Int, l1: Float64, l2: Float64, gradient_tolerance: Float64,
                 change_tolerance: Float64, svr_epsilon: Float64, warm: Bool = False, history: Int = 0,
                 intercept_scaling: Float64 = 0.0, csr: Bool = False, solver: Int = 0):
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
        self.solver = solver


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
    @staticmethod
    def members() -> Bool: ...
    @staticmethod
    def fit_members(address: Int) raises -> Int: ...
    @staticmethod
    def codes_members(address: Int) raises -> Int:
        """QN_NATIVE_CODES_MEMBERS: 1, not served, but of an image that has it."""
        return 1


def qn_native_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                    ff: Int, nf: Int, result: Int) raises:
    var addresses = 0
    var integers = 0
    var floats = 0
    if operation == QN_NATIVE_FIT:
        addresses = 7  # the seventh: THE FIT HISTORY (QnFitRequest.history, lane w530-t11; 0: none)
        integers = 12  # the tenth: THE WARM START (QnFitRequest.warm, lane w520-s1); then THE SPARSE X (`csr`), THE SOLVER
        floats = 6  # the sixth: THE PENALIZED INTERCEPT (QnFitRequest.intercept_scaling; 0: none)
    elif QN_NATIVE_DECISION <= operation <= QN_NATIVE_PROBA:
        addresses = 4
        integers = 6  # the last: THE SPARSE X (QnQueryRequest.csr)
    elif operation == QN_NATIVE_SIGMOID or operation == QN_NATIVE_SOFTMAX:
        raise Error("logistic native ABI: the stand-alone link operations were retired; predict_proba is QN_NATIVE_PROBA")
    elif operation == QN_NATIVE_LOG:
        addresses = 2
        integers = 1
    elif operation == QN_NATIVE_FIT_MEMBERS or operation == QN_NATIVE_CODES_MEMBERS:
        addresses = 1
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
                p[unsafe_offset=10] != 0, p[unsafe_offset=11]))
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
        elif operation == QN_NATIVE_FIT_MEMBERS:
            value = K.fit_members(a[unsafe_offset=0])
        elif operation == QN_NATIVE_MEMBERS_AVAILABLE:
            value = Int(K.members())
        elif operation == QN_NATIVE_CODES_MEMBERS:
            value = K.codes_members(a[unsafe_offset=0])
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
        var ints: Array[Int, 12] = [request.rows, request.features,
            request.classes, request.max_iter, request.linesearch_max_iter,
            request.memory, Int(request.intercept), Int(request.normalized), request.loss, Int(request.warm),
            Int(request.csr), request.solver]
        var floats: Array[Float64, 6] = [request.l1, request.l2,
            request.gradient_tolerance, request.change_tolerance, request.svr_epsilon, request.intercept_scaling]
        return native_descriptor_call_fixed(self.entry, QN_NATIVE_FIT, addresses, ints, floats)

    def query(self, operation: Int, request: QnQueryRequest) raises:
        var addresses: Array[Int, 4] = [request.x, request.coefficients, request.dst, request.status]
        var ints: Array[Int, 6] = [request.rows, request.features,
            request.targets, Int(request.intercept), Int(request.logarithm), Int(request.csr)]
        var floats: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, operation, addresses, ints, floats)

    def fit_members(self, address: Int) raises -> Int:
        """QN_NATIVE_FIT_MEMBERS: `address` is a `QnMembers` (glm/qn_members_types.mojo) that is real memory across
        the call. 0: every member's status is written; 1: the image does not serve it."""
        var addresses: Array[Int, 1] = [address]
        var ints: Array[Int, 0] = []
        var floats: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, QN_NATIVE_FIT_MEMBERS, addresses, ints, floats)

    def codes_members(self, address: Int) raises -> Int:
        """QN_NATIVE_CODES_MEMBERS: `address` is a `QnCodesMembers` that is real memory across the call."""
        var addresses: Array[Int, 1] = [address]
        var ints: Array[Int, 0] = []
        var floats: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, QN_NATIVE_CODES_MEMBERS, addresses, ints, floats)

    def members(self) -> Bool:
        """Whether the image serves QN_NATIVE_FIT_MEMBERS. Asked with a member's capabilities only."""
        try:
            var addresses: Array[Int, 0] = []
            var ints: Array[Int, 0] = []
            var floats: Array[Float64, 0] = []
            return native_descriptor_call_fixed(self.entry, QN_NATIVE_MEMBERS_AVAILABLE, addresses, ints, floats) != 0
        except:
            return False

    def logarithm(self, source: Int, dst: Int, count: Int) raises:
        var addresses: Array[Int, 2] = [source, dst]
        var ints: Array[Int, 1] = [count]
        var floats: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, QN_NATIVE_LOG, addresses, ints, floats)
