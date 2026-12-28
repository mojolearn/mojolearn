# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed TruncatedSVD calls across estimator, decomposition and fold images."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from x_decomp.pca_native_api import PCAFoldStore

comptime TSVD_NATIVE_ABI = "mojolearn.tsvd.native.v1"
comptime TSVD_NATIVE_COUNT = 8
comptime TSVD_MODE = 0
comptime TSVD_VENDOR = 1
comptime TSVD_CAPABILITIES = 2
comptime TSVD_QFIX = 3
comptime TSVD_FIT = 4
comptime TSVD_QUERY = 5
comptime TSVD_OPEN = 6
comptime TSVD_CLOSE = 7
comptime TSVD_GRAM = 0
comptime TSVD_FUSED = 1
comptime TSVD_EXPLAINED = 2
comptime TSVD_RANDOMIZED = 3
comptime TSVD_TSQR = 4
comptime TSVD_FOLD = 5
# routes 6 .. 8 are the CSR fit routes of core/tsvd_csr_api.mojo
#: lane w520-s3a (2026-12-20): PCA's factor-model queries (get_covariance, get_precision, score_samples, score) on the
#: decomposition provider (x_decomp/tsvd_native_decomp.mojo `TSVDDecompKernels.fit`), ONE BODY with FactorAnalysis's
#: (x_decomp/fa_owner.mojo `pca_factor_query_run`). The fit request's words: source X (0 when unread), components
#: components_, singular explained_variance_, variance mean_, ratio the output (d x d or n words), rows n, features d,
#: count n_components_, oversamples the query (FA_COVARIANCE 1, FA_PRECISION 2, FA_SCORE_SAMPLES 3, FA_SCORE 4), seed
#: the address of three float64 words [noise_variance_, whiten (0 / 1), the score written back]
comptime TSVD_PCA_FACTOR = 9
comptime TSVD_CAP_FUSED = 1
comptime TSVD_CAP_RANDOMIZED = 2
comptime TSVD_CAP_TSQR = 4
comptime TSVD_CAP_RESIDENT = 8
comptime TSVD_CAP_FOLD = 16
comptime TSVD_CAP_HOST = 32


struct TSVDFitRequest(Copyable, Movable):
    var source: Int
    var components: Int
    var singular: Int
    var variance: Int
    var ratio: Int
    var rows: Int
    var features: Int
    var count: Int
    var oversamples: Int
    var iterations: Int
    var auto_iterations: Bool
    var seed: Int
    var test_finite: Bool
    var route: Int
    var fold: PCAFoldStore
    #: a randomized fit's power_iteration_normalizer (x_decomp/descriptor_schema.mojo RSVD_NORMALIZER_*; 0 'auto')
    var normalizer: Int

    def __init__(out self, source: Int, components: Int, singular: Int, variance: Int, ratio: Int, rows: Int,
                 features: Int, count: Int, oversamples: Int, iterations: Int, auto_iterations: Bool, seed: Int,
                 test_finite: Bool, route: Int, fold: PCAFoldStore, normalizer: Int = 0):
        self.source = source
        self.components = components
        self.singular = singular
        self.variance = variance
        self.ratio = ratio
        self.rows = rows
        self.features = features
        self.count = count
        self.oversamples = oversamples
        self.iterations = iterations
        self.auto_iterations = auto_iterations
        self.seed = seed
        self.test_finite = test_finite
        self.route = route
        self.fold = fold
        self.normalizer = normalizer


@fieldwise_init
struct TSVDFitResult(Copyable, Movable):
    var finite: Int
    var in_range: Int


struct TSVDQueryRequest(Copyable, Movable):
    var source: Int
    var components: Int
    var dst: Int
    var rows: Int
    var features: Int
    var count: Int
    var inverse: Bool
    var test_finite: Bool
    var resident: Bool
    var lease: Int
    #: Lane vdf-scope-neural4: a model-selection fold of the base image's resident store (inactive by default;
    #: set after construction). Only the fold entry (core/tsvd_native_fold.mojo) reads it; the ABI carries its
    #: three words after the seven integers only when it is active.
    var fold: PCAFoldStore

    def __init__(out self, source: Int, components: Int, dst: Int, rows: Int, features: Int, count: Int,
                 inverse: Bool, test_finite: Bool, resident: Bool, lease: Int):
        self.source = source
        self.components = components
        self.dst = dst
        self.rows = rows
        self.features = features
        self.count = count
        self.inverse = inverse
        self.test_finite = test_finite
        self.resident = resident
        self.lease = lease
        self.fold = PCAFoldStore()


trait TSVDNativeKernels:
    @staticmethod
    def mode() -> Int: ...
    @staticmethod
    def vendor() -> Int: ...
    @staticmethod
    def capabilities() -> Int: ...
    @staticmethod
    def qfix() -> Int: ...
    @staticmethod
    def fit(request: TSVDFitRequest) raises -> TSVDFitResult: ...
    @staticmethod
    def query(request: TSVDQueryRequest) raises -> Int: ...
    @staticmethod
    def open() raises -> Int: ...
    @staticmethod
    def close(lease: Int) raises: ...


def tsvd_native_dispatch[K: TSVDNativeKernels](operation: Int,
    aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if result == 0:
            raise Error("TruncatedSVD native ABI: missing result span")
        var value = 0
        if operation >= TSVD_MODE and operation <= TSVD_QFIX:
            if na != 0 or np != 0 or nf != 0:
                raise Error("TruncatedSVD native ABI: metadata takes no arguments")
            if operation == TSVD_MODE:
                value = K.mode()
            elif operation == TSVD_VENDOR:
                value = K.vendor()
            elif operation == TSVD_CAPABILITIES:
                value = K.capabilities()
            else:
                value = K.qfix()
        elif operation == TSVD_FIT:
            if na != 6 or np != 13 or nf != 0 or aa == 0 or pp == 0:
                raise Error("TruncatedSVD native ABI: fit requires 6 addresses and 13 integers")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            if a[unsafe_offset=5] == 0:
                raise Error("TruncatedSVD native ABI: missing fit output span")
            var answer = K.fit(TSVDFitRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4],
                p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5] != 0, p[unsafe_offset=6], p[unsafe_offset=7] != 0, p[unsafe_offset=8],
                PCAFoldStore(p[unsafe_offset=9], p[unsafe_offset=10], p[unsafe_offset=11]), p[unsafe_offset=12]))
            var dst = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=5])
            dst[unsafe_offset=0] = answer.finite
            dst[unsafe_offset=1] = answer.in_range
        elif operation == TSVD_QUERY:
            if na != 3 or (np != 7 and np != 10) or nf != 0 or aa == 0 or pp == 0:
                raise Error("TruncatedSVD native ABI: query requires 3 addresses and 7 integers")
            var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
            var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
            var request = TSVDQueryRequest(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2],
                p[unsafe_offset=3] != 0, p[unsafe_offset=4] != 0, p[unsafe_offset=5] != 0, p[unsafe_offset=6])
            if np == 10:
                # the fold's (base, rows, indices) words (lane vdf-scope-neural4)
                request.fold = PCAFoldStore(p[unsafe_offset=7], p[unsafe_offset=8], p[unsafe_offset=9])
            value = K.query(request^)
        elif operation == TSVD_OPEN:
            if na != 0 or np != 0 or nf != 0:
                raise Error("TruncatedSVD native ABI: lease open takes no arguments")
            value = K.open()
        elif operation == TSVD_CLOSE:
            if na != 0 or np != 1 or nf != 0 or pp == 0:
                raise Error("TruncatedSVD native ABI: lease close requires one integer")
            K.close(Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)[])
        else:
            raise Error("TruncatedSVD native ABI: unknown operation")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


@fieldwise_init
struct TSVDNativeDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def metadata(self, operation: Int) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, operation, a, p, f)

    def fit(self, r: TSVDFitRequest) raises -> TSVDFitResult:
        var words = List[Int](length=2, fill=0)
        var a: Array[Int, 6] = [r.source, r.components, r.singular, r.variance, r.ratio, Int(words.unsafe_ptr())]
        var p: Array[Int, 13] = [r.rows, r.features, r.count, r.oversamples, r.iterations,
            Int(r.auto_iterations), r.seed, Int(r.test_finite), r.route, r.fold.base, r.fold.rows, r.fold.indices,
            r.normalizer]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, TSVD_FIT, a, p, f)
        return TSVDFitResult(words[0], words[1])

    def query(self, r: TSVDQueryRequest) raises -> Int:
        var a: Array[Int, 3] = [r.source, r.components, r.dst]
        var f: Array[Float64, 0] = []
        if r.fold.active():
            var pf: Array[Int, 10] = [r.rows, r.features, r.count, Int(r.inverse), Int(r.test_finite), Int(r.resident),
                r.lease, r.fold.base, r.fold.rows, r.fold.indices]
            return native_descriptor_call_fixed(self.entry, TSVD_QUERY, a, pf, f)
        var p: Array[Int, 7] = [r.rows, r.features, r.count, Int(r.inverse), Int(r.test_finite), Int(r.resident), r.lease]
        return native_descriptor_call_fixed(self.entry, TSVD_QUERY, a, p, f)

    def open(self) raises -> Int:
        return self.metadata(TSVD_OPEN)

    def close(self, lease: Int) raises:
        var a: Array[Int, 0] = []
        var p: Array[Int, 1] = [lease]
        var f: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(self.entry, TSVD_CLOSE, a, p, f)
