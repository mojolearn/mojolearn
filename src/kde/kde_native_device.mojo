# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KernelDensity typed device provider preserving resident and direct routes."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR
from x_decomp.pca_native_api import pca_vendor_code
from core.hostptr import f32_ptr, read_f32
from kde.kde_native_api import KDENativeKernels, KDEPrepareRequest, KDEQueryRequest, KDEResidentQuery, KDE_CAP_QUERY, KDE_CAP_RESIDENT
from kde.kde_native_api import KDE_CAP_DEV_STORE, KDESampleRequest
from kde.resident_fit import kde_sample_resident
from core.fold_x_device import fold_x_fill
from glm.estimators_store import estimators_store_buffer, estimators_store_ctx
from kde.estimator import kde_score_samples_host_ptr
from kde.resident_fit import kde_fit_prepare, kde_fit_release, kde_score_samples_resident
from kde.resident_fit import kde_fit_prepare_device, kde_score_samples_resident_device


struct KDEDeviceKernels(KDENativeKernels):
    @staticmethod
    def mode() -> Int:
        return Int(GLOBAL_NUMERIC_MODE)

    @staticmethod
    def vendor() -> Int:
        return pca_vendor_code(String(COMPILED_VENDOR))

    @staticmethod
    def capabilities() -> Int:
        # TOMBSTONE: MOJOLEARN_KDE_FAST_IMMUTABLE_FIT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 6b64b91b3f.
        # Restore: git apply experiments/removed/MOJOLEARN_KDE_FAST_IMMUTABLE_FIT.expdel2-04-base.patch; record in docs/TOMBSTONES.md.
        # KDE_CAP_DEV_STORE (lane vdf-scope-cluster2b): the image's resident store
        # (glm/estimators_store.mojo) and the two resident-store forms below.
        return KDE_CAP_QUERY | KDE_CAP_RESIDENT | KDE_CAP_DEV_STORE

    @staticmethod
    def prepare(r: KDEPrepareRequest) raises -> Int:
        if r.train < 0:  # (lane w1132b: the training rows in a slot of the state's own, copied on the device)
            var words = r.rows * r.features
            var ctx = estimators_store_ctx()
            var rows_there = ctx.enqueue_create_buffer[DType.float32](max(words, 1))
            fold_x_fill(ctx, rows_there, r.train, words)
            var host_weights = read_f32(r.weights, max(0, r.rows)) if r.has_weights else List[Float32]()
            var made = kde_fit_prepare_device(rows_there, r.rows, r.features, Float32(r.bandwidth), r.kernel, r.metric,
                host_weights, r.has_weights)
            _ = rows_there^
            return made
        var train = f32_ptr(r.train)
        var bandwidth = Float32(r.bandwidth)
        var weights = List[Float32]()
        if r.has_weights:
            var pointer = f32_ptr(r.weights)
            weights = read_f32(Int(pointer), max(0, r.rows))
        return kde_fit_prepare(train, r.rows, r.features, bandwidth, r.kernel, r.metric,
            weights, r.has_weights, r.finite_tested)

    @staticmethod
    def release(handle: Int) raises:
        kde_fit_release(handle)

    @staticmethod
    def query(r: KDEQueryRequest) raises -> Float64:
        if r.want_total:
            raise Error("kde_score_samples: want_total is served by kde_score_samples_resident on this binding")
        var train = f32_ptr(r.train)
        var query = f32_ptr(r.query)
        var dst = f32_ptr(r.dst)
        var bandwidth = Float32(r.bandwidth)
        var weights = List[Float32]()
        if r.has_weights:
            var pointer = f32_ptr(r.weights)
            weights = read_f32(Int(pointer), max(0, r.train_rows))
        kde_score_samples_host_ptr(train, r.train_rows, query, r.query_rows, r.features,
            bandwidth, r.kernel, r.metric, weights, r.has_weights, dst)
        return 0.0

    @staticmethod
    def prepare_store(r: KDEPrepareRequest) raises -> Int:
        """`prepare` over training rows in slot `r.train` of the resident store (a device-to-device copy)."""
        var weights = List[Float32]()
        if r.has_weights:
            weights = read_f32(r.weights, max(0, r.rows))
        var train = estimators_store_buffer(r.train, r.rows * r.features)
        var handle = kde_fit_prepare_device(train, r.rows, r.features, Float32(r.bandwidth), r.kernel, r.metric,
            weights, r.has_weights)
        _ = train^
        return handle

    @staticmethod
    def resident_store(r: KDEResidentQuery) raises -> Float64:
        """`resident` over queries in slot `r.query` of the resident store (no upload); a negative `r.query` (lane w833)
        is the word of a hand-off slot of the x_prep store, copied device to device first."""
        if r.status < 0 or r.status % 4 != 0:
            raise Error("kde_score_samples_resident: the status address must be a positive int32-aligned address")
        var words = r.rows * r.features
        var ctx = estimators_store_ctx()
        var query = (estimators_store_buffer(r.query, words) if r.query >= 0
                     else ctx.enqueue_create_buffer[DType.float32](max(words, 1)))
        if r.query < 0:
            fold_x_fill(ctx, query, r.query, words)
        var total = kde_score_samples_resident_device(r.handle, query, r.rows, r.features, Float32(r.bandwidth),
            r.kernel, r.metric, f32_ptr(r.dst), want_total=r.want_total, status_addr=r.status)
        _ = query^
        return Float64(total)

    @staticmethod
    def resident(r: KDEResidentQuery) raises -> Float64:
        if r.status < 0 or r.status % 4 != 0:
            raise Error("kde_score_samples_resident: the status address must be a positive int32-aligned address")
        var query = f32_ptr(r.query)
        var dst = f32_ptr(r.dst)
        var bandwidth = Float32(r.bandwidth)
        var total = kde_score_samples_resident(r.handle, query, r.rows, r.features,
            bandwidth, r.kernel, r.metric, dst, want_total=r.want_total, status_addr=r.status)
        return Float64(total)

    @staticmethod
    def sample(r: KDESampleRequest) raises:
        """KernelDensity.sample on the device, over the resident fit `r.handle` (the GPU path: no host draw)."""
        if r.handle < 0:
            raise Error("KDE device provider: sample draws over a resident fit; none was prepared")
        kde_sample_resident(r.handle, r.weights, r.n, r.features, r.gaussian, Float32(r.bandwidth),
            UInt32(r.seed_lo), UInt32(r.seed_hi), f32_ptr(r.dst))


from core.shared_slot import SharedSlot
from kde.kde_native_api import KDEProviderAPI

comptime _KDE_DEVICE_NAME = "MojolearnKDEDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnKDEDeviceFastV1"
comptime KDE_DEVICE_API = SharedSlot[KDEProviderAPI[KDEDeviceKernels], _KDE_DEVICE_NAME]
