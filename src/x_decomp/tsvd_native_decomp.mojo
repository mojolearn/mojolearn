# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native TSVD randomized/TSQR requests retain their decomposition executor."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR
from x_decomp.exec_trait import Exec
from x_decomp.cells import F32Ptr
from x_decomp.pca_randomized import RDev
from x_decomp.tsvd_owner import tsvd_randomized_fit_run, tsvd_tsqr_components_run
from x_decomp.csr_pca import tsvd_csr_fit
from x_decomp.qfix import TSVD_QFIX as TSVD_QFIX_ENABLED
from x_decomp.pca_native_api import pca_vendor_code
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from x_decomp.tsvd_native_api import (
    TSVD_NATIVE_ABI, TSVD_CAP_RANDOMIZED, TSVD_CAP_TSQR, TSVD_CAP_HOST,
    TSVD_RANDOMIZED, TSVD_TSQR, TSVDNativeKernels, TSVDFitRequest, TSVDFitResult,
    TSVDQueryRequest, tsvd_native_dispatch,
)
from core.tsvd_csr_api import TSVD_CAP_CSR, TSVD_CSR_COV, TSVD_CSR_FIT, TSVD_CSR_PROJECT
# lane w520-s3a: PCA's factor-model queries (TSVD_PCA_FACTOR), FactorAnalysis's body with the column's decomp routes
from x_decomp.tsvd_native_api import TSVD_PCA_FACTOR
from x_decomp.fa_owner import pca_factor_query_run, FA_SCORE, FA_SCORE_SAMPLES
from x_decomp.decomp_owner_host import HostDecomp
from x_decomp.decomp_owner_dev import DevDecomp


def _decomp_pointer(address: Int) raises -> F32Ptr:
    if address == 0:
        raise Error("x_decomp: null float32 buffer address")
    return F32Ptr(unsafe_from_address=address)


def _decomp_dimension(value: Int) raises:
    if value < 0 or value > 2147483647:
        raise Error("x_decomp: dimension out of range")


def _pca_factor[E: Exec, D: RDev, RES: Bool](r: TSVDFitRequest) raises:
    """TSVD_PCA_FACTOR (x_decomp/tsvd_native_api.mojo, the request's words): PCA's get_covariance, get_precision,
    score_samples or score through FactorAnalysis's query body (`pca_factor_query_run`), with the column's decomp
    routes (DevDecomp on a GPU column, HostDecomp on the CPU column: the routes FactorAnalysis's own x_decomp table
    instantiates). Once per query."""
    _decomp_dimension(r.rows)
    _decomp_dimension(r.features)
    _decomp_dimension(r.count)
    if r.seed == 0:
        raise Error("x_decomp: PCA factor query: null scalar words")
    var op = r.oversamples
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=r.seed)
    var cp = _decomp_pointer(r.components)
    var vp = _decomp_pointer(r.singular)
    var mp = _decomp_pointer(r.variance)
    # the score writes no output buffer (its value comes back in words[2]); X is unread by the two matrix queries
    var out = _decomp_pointer(r.ratio) if op != FA_SCORE else cp
    # a negative source (lane w833) is `-(id + 1)` of X's pool id (a hand-off slot the PCA member took into the pool)
    var x_dev = -(r.source + 1) if r.source < 0 else -1
    var xp = _decomp_pointer(r.source) if x_dev < 0 and (op == FA_SCORE_SAMPLES or op == FA_SCORE) else cp
    var answer = Float64(0)
    comptime if RES:
        answer = pca_factor_query_run[E, D, RES, DevDecomp](op, xp, r.rows, r.features, r.count, cp, vp, mp,
                                                            words[unsafe_offset=0], words[unsafe_offset=1] != 0.0, out, x_dev)
    else:
        answer = pca_factor_query_run[E, D, RES, HostDecomp](op, xp, r.rows, r.features, r.count, cp, vp, mp,
                                                             words[unsafe_offset=0], words[unsafe_offset=1] != 0.0, out)
    words[unsafe_offset=2] = answer


struct TSVDDecompKernels[E: Exec, D: RDev, RES: Bool](TSVDNativeKernels):
    @staticmethod
    def mode() -> Int:
        return Int(GLOBAL_NUMERIC_MODE)

    @staticmethod
    def vendor() -> Int:
        return pca_vendor_code(String(COMPILED_VENDOR)) if Self.RES else 1

    @staticmethod
    def capabilities() -> Int:
        # TSVD_CAP_CSR (lane sc-sparse-pca-1): the CSR fit and projection of x_decomp/csr_pca.mojo, both columns
        return TSVD_CAP_RANDOMIZED | (TSVD_CAP_TSQR if Self.RES else TSVD_CAP_HOST) | TSVD_CAP_CSR

    @staticmethod
    def qfix() -> Int:
        return 2 if Self.RES and TSVD_QFIX_ENABLED else 0

    @staticmethod
    def fit(r: TSVDFitRequest) raises -> TSVDFitResult:
        if r.route != TSVD_RANDOMIZED and r.route != TSVD_TSQR:
            # The CSR routes (lane sc-sparse-pca-1) sit inside the refusal branch: the randomized and TSQR
            # routes run exactly the compares they ran before.
            if r.route == TSVD_CSR_FIT or r.route == TSVD_CSR_PROJECT or r.route == TSVD_CSR_COV:
                return tsvd_csr_fit[Self.E, Self.D, Self.RES](r)
            if r.route == TSVD_PCA_FACTOR:
                # lane w520-s3a: PCA's factor-model queries, FactorAnalysis's body (inside the refusal branch: the
                # randomized and TSQR routes run exactly the compares they ran before)
                _pca_factor[Self.E, Self.D, Self.RES](r)
                return TSVDFitResult(0, 0)
            raise Error("TruncatedSVD decomposition provider does not provide this fit route")
        if r.route == TSVD_TSQR and not Self.RES:
            raise Error("TruncatedSVD host decomposition provider does not provide TSQR components")
        _decomp_dimension(r.rows)
        _decomp_dimension(r.features)
        _decomp_dimension(r.count)
        # Lane vdf-scope-neural5: a randomized fit's `source` may be `-(id + 1)` of a resident x_decomp pool id
        # (a fold the decomposition member took on the device; GPU image only).
        var x_dev = -1
        if r.source < 0:
            if r.route != TSVD_RANDOMIZED or not Self.RES:
                raise Error("TruncatedSVD decomposition provider reads a resident X only in a GPU randomized fit")
            x_dev = -(r.source + 1)
        var xp = _decomp_pointer(r.source) if x_dev < 0 else F32Ptr(unsafe_from_address=Int(0))
        var cp = _decomp_pointer(r.components)
        var sp = _decomp_pointer(r.singular)
        if r.route == TSVD_RANDOMIZED:
            var vp = _decomp_pointer(r.variance)
            var rp = _decomp_pointer(r.ratio)
            var word = List[Int32](length=1, fill=0)
            tsvd_randomized_fit_run[Self.E, Self.D, Self.RES](xp, cp, sp, vp, rp,
                r.rows, r.features, r.count, r.oversamples, r.iterations, r.auto_iterations, r.seed,
                Int(word.unsafe_ptr()) if r.test_finite else 0, x_dev, r.normalizer)
            return TSVDFitResult(Int(word[0]), 0)
        var word = List[Int32](length=1, fill=0)
        tsvd_tsqr_components_run[Self.E, Self.D, Self.RES](xp, cp, sp, r.rows, r.features, r.count,
            Int(word.unsafe_ptr()) if r.test_finite else 0)
        return TSVDFitResult(Int(word[0]), 0)

    @staticmethod
    def query(r: TSVDQueryRequest) raises -> Int:
        if r.fold.active():
            raise Error("TruncatedSVD estimator provider does not own resident folds")
        raise Error("TruncatedSVD decomposition provider does not provide queries")

    @staticmethod
    def open() raises -> Int:
        raise Error("TruncatedSVD decomposition provider does not own resident leases")

    @staticmethod
    def close(lease: Int) raises:
        raise Error("TruncatedSVD decomposition provider does not own resident leases")


def tsvd_decomp_native_v1[E: Exec, D: RDev, RES: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return tsvd_native_dispatch[TSVDDecompKernels[E, D, RES]](operation, aa, na, pp, np, ff, nf, result, context, sink)


struct TSVDDecompAPI[E: Exec, D: RDev, RES: Bool](Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(TSVD_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(tsvd_decomp_native_v1[Self.E, Self.D, Self.RES])
