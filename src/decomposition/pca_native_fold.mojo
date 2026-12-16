# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PCA resident folds execute in the base image that owns their device store."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from checks.vendor import COMPILED_VENDOR
from core.shared_slot import SharedSlot
from model_selection.msel_device_x import msel_fold_entry_context
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from decomposition.pca_fold import (
    pca_fit_fold, pca_transform_fold, pca_whiten_transform_fold, inverse_transform_fold,
    pca_whiten_inverse_transform_fold,
)
from x_decomp.pca_native_checks import pca_whiten_dimensions
from x_decomp.pca_native_api import (
    PCA_NATIVE_ABI, PCA_CAP_EXACT, PCA_CAP_FULL, PCA_CAP_FOLD,
    PCANativeKernels, PCAFitRequest, PCAFitResult, PCAQueryRequest, PCAQueryResult,
    pca_native_dispatch, pca_vendor_code,
)


def _fold_pointer(address: Int) raises -> MutPointer[Float32, MutUntrackedOrigin]:
    if address <= 0 or address % 4 != 0:
        raise Error("pca_transform_fold: pointers must be positive and float32-aligned")
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)


struct PCAFoldKernels(PCANativeKernels):
    @staticmethod
    def mode() -> Int:
        return Int(GLOBAL_NUMERIC_MODE)

    @staticmethod
    def vendor() -> Int:
        return pca_vendor_code(String(COMPILED_VENDOR))

    @staticmethod
    def capabilities() -> Int:
        return PCA_CAP_EXACT | PCA_CAP_FULL | PCA_CAP_FOLD

    @staticmethod
    def fit(r: PCAFitRequest) raises -> PCAFitResult:
        # Lane vdf-scope-neural4: the fit's projection (fit_transform, unwhitened or whitened) runs on the fit's
        # own gathered X (decomposition/impl/pca_owner.mojo `pca_project_x`).
        if not r.fold.active() or r.randomized:
            raise Error("PCA fold provider requires an exact resident fit")
        var project = r.projection != 0
        var op = _fold_pointer(r.projection) if project else MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(0))
        var cp = _fold_pointer(r.components)
        var mp = _fold_pointer(r.mean)
        var ep = _fold_pointer(r.variance)
        var rp = _fold_pointer(r.ratio)
        var sp = _fold_pointer(r.singular)
        var ctx = msel_fold_entry_context()
        var fitted = pca_fit_fold(ctx, r.fold.base, r.fold.rows, r.fold.indices,
            cp, mp, ep, rp, sp, r.rows, r.features, r.count, r.dense, r.keep_mode, r.fraction, op, project, r.whiten)
        return PCAFitResult(fitted.keep, fitted.noise, Int(fitted.finite), Int(fitted.in_range))

    @staticmethod
    def query(r: PCAQueryRequest) raises -> PCAQueryResult:
        if not r.fold.active():
            raise Error("PCA fold provider requires a resident fold")
        var mp = _fold_pointer(r.mean)
        var cp = _fold_pointer(r.components)
        var dst = _fold_pointer(r.dst)
        var ctx = msel_fold_entry_context()
        if r.inverse:
            # Lane vdf-scope-neural5: the unwhitened inverse_transform of a fold of scores (the host entry's
            # `inverse_transform_host` body over the gathered scores). Lane vdf-scope-neural6: the whitened
            # inverse the same way (`pca_whiten_inverse_transform_host`'s body), with the host route's dimension
            # refusals first.
            if r.whiten:
                pca_whiten_dimensions(r)
                var sp = _fold_pointer(r.singular)
                var range_word = pca_whiten_inverse_transform_fold(ctx, r.fold.base, r.fold.rows, r.fold.indices,
                    mp, cp, sp, dst, r.rows, r.features, r.count, r.fit_rows)
                return PCAQueryResult(0, Int(range_word))
            var components = ctx.enqueue_create_buffer[DType.float32](r.count * r.features)
            ctx.enqueue_copy(dst_buf=components, src_ptr=cp)
            var in_range = inverse_transform_fold(ctx, r.fold.base, r.fold.rows, r.fold.indices,
                components, mp, dst, r.rows, r.features, r.count, True)
            _ = components^
            return PCAQueryResult(0, Int(in_range))
        if r.whiten:
            # Lane vdf-scope-neural4: the whitened transform on the fold (the host entry's body).
            if r.fit_rows < 2:
                raise Error("PCA whitening requires fit rows >=2")
            var sp = _fold_pointer(r.singular)
            var whitened = pca_whiten_transform_fold(ctx, r.fold.base, r.fold.rows, r.fold.indices,
                mp, cp, sp, dst, r.rows, r.features, r.count, r.fit_rows)
            return PCAQueryResult(Int(whitened[0]), Int(whitened[1]))
        var words = pca_transform_fold(ctx, r.fold.base, r.fold.rows, r.fold.indices,
            mp, cp, dst, r.rows, r.features, r.count)
        return PCAQueryResult(Int(words[0]), Int(words[1]))


from core.device_work_lock import DeviceWorkHold, device_work_entry


def pca_fold_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body in a GPU binary (0,
    nothing, in a host one), for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _pca_fold_native_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _pca_fold_native_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return pca_native_dispatch[PCAFoldKernels](operation, aa, na, pp, np, ff, nf, result, context, sink)


struct PCAFoldAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(PCA_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(pca_fold_native_v1)


comptime PCA_FOLD_SLOT = "MojolearnPCAFoldIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnPCAFoldFastV1"
comptime PCA_FOLD_API = SharedSlot[PCAFoldAPI, PCA_FOLD_SLOT]
