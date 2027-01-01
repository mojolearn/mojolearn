# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native KMeans plumbing over the existing tuned device operations."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorError
from cluster.kmeans_native_api import (
    KMeansNativeKernels, KMeansFitRequest, KMeansFitResult, KMeansQueryRequest,
    KMeansQueryResult, KMeansScoreRequest, KMeansScoreResult, kmeans_native_dispatch,
    KMEANS_CAP_JOINT, KMEANS_CAP_RESIDENT, KMEANS_CAP_FOLD, KMEANS_CAP_MEMBERS,
)
from cluster.kmeans_members import KMEANS_MEMBERS_SERVED, kmeans_fit_members_device  # lane w1443
from cluster.kmeans_members_types import kmeans_members_at
from cluster.kmeans_members import kmeans_score_members_device  # lane w1445
from cluster.kmeans_members_types import kmeans_score_members_at
from core.neural_context import process_ctx
from core.fit_loop_clock import FitLoop
from model_selection.msel_device_x import msel_fold_entry_context
from cluster.estimator import kmeans_fit, kmeans_predict, kmeans_transform, kmeans_score
from cluster.kmeans_fold import kmeans_fit_fold, kmeans_query_fold, kmeans_score_fold
from cluster.resident_centers import (
    kmeans_centers_prepare, kmeans_centers_release,
    kmeans_predict_resident, kmeans_transform_resident, kmeans_score_resident,
)

comptime KMEANS_CONTEXT = "MojolearnCoreContextIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnCoreContextFastV3"


def _f32(address: Int) raises -> MutPointer[Float32, MutUntrackedOrigin]:
    if address == 0:
        raise Error("mojolearn: null buffer address")
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)


def _u32(address: Int) raises -> MutPointer[UInt32, MutUntrackedOrigin]:
    if address == 0:
        raise Error("mojolearn: null buffer address")
    return MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address)


comptime _NONFINITE_WEIGHTS = "Input sample_weight contains NaN or infinity."
"""The estimator's own words (bindings/admitted_family_door.mojo FAMILY_NONFINITE_WEIGHTS)."""


def _fold_weights_check(weight_count: Int, rows: Int, slot: Int, what: String) raises:
    """THE WEIGHTED FOLD (lane vdf-scope-cluster2a): a fold names its weights
    as a store slot (`fold.weights`, gathered on the device by the fold's
    index), with `weight_count` equal to the fold's rows; unit weights are
    count 0 and slot -1. Anything else is refused in words."""
    if weight_count == 0 and slot < 0:
        return
    if weight_count != rows or slot < 0:
        raise Error("kmeans_" + what + "_fold: fold weights are a store slot of the whole weight vector with"
            + " n_weights equal to the fold's rows")


struct KMeansDeviceKernels(KMeansNativeKernels):
    @staticmethod
    def mode() -> Int:
        return Int(GLOBAL_NUMERIC_MODE)

    @staticmethod
    def capabilities() -> Int:
        return KMEANS_CAP_JOINT | KMEANS_CAP_RESIDENT | KMEANS_CAP_FOLD | (KMEANS_CAP_MEMBERS if KMEANS_MEMBERS_SERVED else 0)

    @staticmethod
    def fit(r: KMeansFitRequest) raises -> KMeansFitResult:
        if r.fold.active():
            _fold_weights_check(r.weight_count, r.rows, r.fold.weights, "fit")
            var centers = _f32(r.centers)
            var labels = _u32(r.labels)
            var ctx = msel_fold_entry_context()
            var answer = kmeans_fit_fold(ctx, r.fold.base, r.fold.rows, r.fold.indices,
                r.rows, r.features, r.clusters, centers, labels, r.max_iter, r.tolerance,
                UInt64(r.seed), r.n_init, r.init, r.metric, r.oversampling, r.fold.weights)
            if answer.weights_finite != 0 and answer.finite == 0 and answer.in_range == 0:
                raise Error(_NONFINITE_WEIGHTS)
            return KMeansFitResult(answer.fit.inertia, answer.fit.n_iter,
                answer.fit.sum_scale, answer.fit.weight_scale, Int(answer.finite), Int(answer.in_range),
                FitLoop(answer.fit.loop_iterations, answer.fit.loop_ns, True))
        # Preserve the public entry's pointer admission order and its scratch.
        var source = _f32(r.source)
        var centers = _f32(r.centers)
        var labels = _u32(r.labels)
        # Unit weights are weight_count 0 with no address (the door passes 0
        # since 039e4ac50d; the member's _weights does too): kmeans_fit never
        # reads weights_ptr then (cluster/estimator.mojo rule 5), so the
        # source stands in, as in score below. A count with no address is
        # still refused.
        var weights = _f32(r.weights) if r.weight_count != 0 else source
        var distances = Optional[MutPointer[Float32, MutUntrackedOrigin]]()
        if r.distances != 0:
            distances = Optional[MutPointer[Float32, MutUntrackedOrigin]](_f32(r.distances))
        var word = List[Int32](length=1, fill=0)
        var finite_word = Int(word.unsafe_ptr()) if r.test_finite else 0
        var ctx = process_ctx[KMEANS_CONTEXT]()
        # Same measured kmeans_fit operation, including the fused final
        # transform when distances is supplied: X is still uploaded once.
        var answer = kmeans_fit(ctx, source, r.rows, r.features, r.clusters,
            centers, labels, weights, r.weight_count, r.max_iter, r.tolerance,
            UInt64(r.seed), r.n_init, r.init, r.metric, 0.0, r.oversampling,
            lazy_shift=False, transform_out=distances, finite_word=finite_word, history=r.history,
            relative_tol=True, labels_there=r.labels_there)
        ctx.synchronize()
        return KMeansFitResult(answer.inertia, answer.n_iter, answer.sum_scale,
            answer.weight_scale, Int(word[0]), 0,
            FitLoop(answer.loop_iterations, answer.loop_ns, True))

    @staticmethod
    def query(r: KMeansQueryRequest) raises -> KMeansQueryResult:
        if r.fold.active():
            var centers = _f32(r.centers)
            _ = _u32(r.dst)
            var ctx = msel_fold_entry_context()
            var words = kmeans_query_fold(ctx, r.fold.base, r.fold.rows, r.fold.indices,
                r.rows, r.features, r.clusters, centers, r.dst, r.metric, r.transform)
            return KMeansQueryResult(Int(words[0]), Int(words[1]))
        var source = _f32(r.source)
        var centers: Optional[MutPointer[Float32, MutUntrackedOrigin]] = None
        if r.handle < 0:
            centers = _f32(r.centers)
        var destination = _u32(r.dst)
        var word = List[Int32](length=1, fill=0)
        var finite_word = Int(word.unsafe_ptr()) if r.test_finite else 0
        if r.handle >= 0:
            if r.transform:
                kmeans_transform_resident(r.handle, source, r.rows, r.features,
                    r.clusters, _f32(r.dst), r.metric, finite_word=finite_word)
            else:
                kmeans_predict_resident(r.handle, source, r.rows, r.features,
                    r.clusters, destination, r.metric, finite_word=finite_word)
        else:
            var center_words = centers.value()
            var ctx = process_ctx[KMEANS_CONTEXT]()
            if r.transform:
                kmeans_transform(ctx, source, r.rows, r.features, r.clusters,
                    center_words, _f32(r.dst), r.metric, finite_word=finite_word)
            else:
                kmeans_predict(ctx, source, r.rows, r.features, r.clusters,
                    center_words, destination, r.metric, finite_word=finite_word)
            ctx.synchronize()
        return KMeansQueryResult(Int(word[0]), 0)

    @staticmethod
    def score(r: KMeansScoreRequest) raises -> KMeansScoreResult:
        # KMeans.score (lane mf-kmeans5): the fit's post-loop cost over the
        # given rows (cluster/estimator.mojo `kmeans_score_device`), on the
        # same three homes as a query: a resident fold, the resident centers
        # of a fitted state, or the host words uploaded per call.
        if r.fold.active():
            _fold_weights_check(r.weight_count, r.rows, r.fold.weights, "score")
            var centers = _f32(r.centers)
            var ctx = msel_fold_entry_context()
            var words = kmeans_score_fold(ctx, r.fold.base, r.fold.rows, r.fold.indices,
                r.rows, r.features, r.clusters, centers, r.metric, r.fold.weights)
            if words[3] != 0 and words[0] == 0 and words[1] == 0:
                raise Error(_NONFINITE_WEIGHTS)
            return KMeansScoreResult(words[2], Int(words[0]), Int(words[1]))
        var source = _f32(r.source)
        var weights = _f32(r.weights) if r.weight_count != 0 else source
        var word = List[Int32](length=1, fill=0)
        var finite_word = Int(word.unsafe_ptr()) if r.test_finite else 0
        var inertia: Float64
        if r.handle >= 0:
            inertia = kmeans_score_resident(r.handle, source, r.rows, r.features, r.clusters,
                weights, r.weight_count, r.metric, finite_word=finite_word)
        else:
            var centers = _f32(r.centers)
            var ctx = process_ctx[KMEANS_CONTEXT]()
            inertia = kmeans_score(ctx, source, r.rows, r.features, r.clusters, centers,
                weights, r.weight_count, r.metric, finite_word=finite_word)
            ctx.synchronize()
        return KMeansScoreResult(inertia, Int(word[0]), 0)

    @staticmethod
    def prepare(centers: Int, clusters: Int, features: Int) raises -> Int:
        return kmeans_centers_prepare(_f32(centers), clusters, features)

    @staticmethod
    def release(handle: Int) raises:
        kmeans_centers_release(handle)

    @staticmethod
    def fit_members(address: Int) raises -> Int:
        """KMEANS_FIT_MEMBERS (lane w1443; cluster/kmeans_members.mojo), on the context a lone fit of the same rows runs
        on: the fold store's where the first member names its rows, else the KMeans entry's."""
        var request = kmeans_members_at(address)
        if len(request[].requests) == 0:
            return 0
        if request[].requests[0].fold.active():
            var there = msel_fold_entry_context()
            return kmeans_fit_members_device(there, request)
        var ctx = process_ctx[KMEANS_CONTEXT]()
        return kmeans_fit_members_device(ctx, request)

    @staticmethod
    def score_members(address: Int) raises -> Int:
        """KMEANS_SCORE_MEMBERS (lane w1445; cluster/kmeans_members.mojo), on the context a lone score of the rows runs on."""
        var request = kmeans_score_members_at(address)
        if request[].shared.fold.active():
            var there = msel_fold_entry_context()
            return kmeans_score_members_device(there, request)
        var ctx = process_ctx[KMEANS_CONTEXT]()
        return kmeans_score_members_device(ctx, request)


from core.device_work_lock import DeviceWorkHold, device_work_entry


def kmeans_device_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _kmeans_device_native_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _kmeans_device_native_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return kmeans_native_dispatch[KMeansDeviceKernels](operation, aa, na, pp, np, ff, nf, result, context, sink)
