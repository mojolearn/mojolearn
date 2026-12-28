# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device column of the PCA owned-fit table
(core/decomp_entry_table_pca.mojo): the body of the GPU estimators binding's
Python export `pca_fit_owned` (bindings/_mojolearn_estimators.mojo), which
now UNPACKs its arguments, releases the GIL and calls this same body: the
same pointers, the same owner (decomposition/impl/pca_owner.mojo) and the
same words, so the bits are unchanged. The table entry is called with the
GIL already released by its caller; nothing here touches Python.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.hostptr import f32_ptr, f64_ptr
from core.neural_context import process_ctx
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from x_decomp.decomp_entry_table_pca import (
    PCA_OP_FIT_DEVICE_X, PCA_OP_FIT_OWNED, pca_ops_check_spans, pca_owned_check_spans, pca_device_x_check_spans,
    pca_status_word,
)
from decomposition.impl.pca_owner import pca_fit_owned
# lane sc-scrublet-2: the device-view fit (PCA_OP_FIT_DEVICE_X) reads the caller's buffers on the x_prep context
from max.gpu.host import DeviceBuffer
from gemm.gram_splitk import gram_splitk_applies
from decomposition.estimator import PCA_FAST_POOL, pca_fit_cov_device_x
from x_prep.store_slot import x_prep_ctx
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0

comptime _DevF32 = MutPointer[Float32, MutAnyOrigin]

#: The estimators binding's ONE process-lifetime DeviceContext: the slot name
#: bindings/_mojolearn_estimators.mojo `_DEVCTX_SLOT` names, so the table
#: entry and the Python exports share the one context.
comptime PCA_DEVCTX_SLOT = "MojolearnEstimatorsContextIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnEstimatorsContextFastV3"


def pca_fit_owned_device_run(a: List[Int], p: List[Int], fraction: Float64) raises -> Tuple[Int, Float64]:
    """`pca_fit_owned`: a x, components, mean, explained, ratio, singular,
    out (0: none), noise (unused here), status (0: no finite test); p n_rows,
    n_features, n_components, dense, keep mode, whiten. Returns (kept count,
    noise variance); a flagged X returns (0, 0.0) with its status written."""
    var xp = f32_ptr(a[0])
    var cp = f32_ptr(a[1])
    var mp = f32_ptr(a[2])
    var ep = f32_ptr(a[3])
    var rp = f32_ptr(a[4])
    var sp = f32_ptr(a[5])
    var oa = a[6]
    var op = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=oa)  # read only when oa != 0
    var word_addr = pca_status_word(a[8])
    var ctx = process_ctx[PCA_DEVCTX_SLOT]()
    return pca_fit_owned(
        ctx, xp, cp, mp, ep, rp, sp, p[0], p[1], p[2], p[3] != 0, p[4], fraction, op, oa != 0, p[5] != 0,
        word_addr,
    )


def pca_fit_device_x_run(x_dev: Int, comp_dev: Int, mean_dev: Int, n_rows: Int, n_features: Int,
                         n_components: Int) raises -> Int:
    """PCA_OP_FIT_DEVICE_X (lane sc-scrublet-2): the owned fit's covariance arm (keep every component, no
    whitening, no projection, no finite test) over X already on the device. X (n_rows x n_features at `x_dev`,
    the caller's, read only) is copied device to device into the fit's own buffer, as `pca_fit_host` uploads into
    one (the fit overwrites it); then `pca_fit_cov_device_x` unchanged: the same kernels on the same words, so the
    same bits as PCA_OP_FIT_OWNED on those rows. Its eigen ordering and truncation run on the host by that body's
    design (decomposition/impl/linalg/detail/pca.mojo `eig_and_truncate`: the d x d solve is downloaded; the device
    truncation was measured and dropped, TOMBSTONE MOJOLEARN_IDN_PCA_DEVICE_TRUNCATE), so the fitted components
    and mean land in host words here and are uploaded into the caller's device `comp_dev` / `mean_dev`
    (n_components x n_features + n_features words: the model, independent of the row count). Every launch runs on
    the x_prep context, which owns the caller's buffers. The alias sizing is `pca_fit_host`'s (`pooled`: the MMA
    arm reads no alias buffer); the pool itself is not used (its buffers belong to this binding's context)."""
    if x_dev == 0 or comp_dev == 0 or mean_dev == 0:
        raise Error("pca_fit_device_x: null device address")
    if n_rows < 1 or n_features < 1 or n_components < 1:
        raise Error("pca_fit_device_x: n_rows, n_features and n_components must be positive")
    # THE DEVICE-WORK LOCK (lane pin-rest, core/device_work_lock.mojo DEVICE_WORK_ROOT0): this arm runs on the x_prep
    # context, fixed at device 0, while `pca_ops_device_v1` holds the caller's plan-root record only: hold device 0's
    # too (a nested pair). Given back after the synchronize.
    var hold = DeviceWorkHold(device_work_entry_root0())
    var ctx = x_prep_ctx()
    var big = n_rows * n_features
    var src = DeviceBuffer[DType.float32](ctx, _DevF32(unsafe_from_address=x_dev), big, owning=False)
    var x = ctx.enqueue_create_buffer[DType.float32](big)
    ctx.enqueue_copy(dst_buf=x, src_buf=src)
    var comp = List[Float32](length=n_components * n_features, fill=Float32(0))
    var mean = List[Float32](length=n_features, fill=Float32(0))
    var explained = List[Float32](length=n_components, fill=Float32(0))
    var ratio = List[Float32](length=n_components, fill=Float32(0))
    var singular = List[Float32](length=n_components, fill=Float32(0))
    var pooled = False
    comptime if PCA_FAST_POOL:
        pooled = not gram_splitk_applies(n_features, n_features, n_rows)
    _ = pca_fit_cov_device_x(
        ctx, x, f32_ptr(Int(comp.unsafe_ptr())), f32_ptr(Int(mean.unsafe_ptr())),
        f32_ptr(Int(explained.unsafe_ptr())), f32_ptr(Int(ratio.unsafe_ptr())), f32_ptr(Int(singular.unsafe_ptr())),
        n_rows, n_features, n_components, pooled,
    )
    var dcomp = DeviceBuffer[DType.float32](ctx, _DevF32(unsafe_from_address=comp_dev), n_components * n_features,
                                            owning=False)
    var dmean = DeviceBuffer[DType.float32](ctx, _DevF32(unsafe_from_address=mean_dev), n_features, owning=False)
    ctx.enqueue_copy(dst_buf=dcomp, src_ptr=f32_ptr(Int(comp.unsafe_ptr())))
    ctx.enqueue_copy(dst_buf=dmean, src_ptr=f32_ptr(Int(mean.unsafe_ptr())))
    ctx.synchronize()
    # the host words and both views outlive the queued copies (the synchronize drains them)
    _ = src^
    _ = x^
    _ = dcomp^
    _ = dmean^
    _ = comp^
    _ = mean^
    _ = explained^
    _ = ratio^
    _ = singular^
    hold.give()
    return n_components


from core.device_work_lock import device_work_entry


def pca_ops_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _pca_ops_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _pca_ops_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation != PCA_OP_FIT_OWNED:
            # audit-9: every id but the owned fit leaves here, so the owned fit makes the one id compare it made
            # before (the test pca_ops_check_spans made); the device-view fit (lane sc-scrublet-2) is decided on
            # this path, and any other id is refused by pca_ops_check_spans in its words and order
            if operation == PCA_OP_FIT_DEVICE_X:
                pca_device_x_check_spans(aa, na, pp, np, ff, nf, result)
                var dw = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
                var dp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = pca_fit_device_x_run(
                    dw[unsafe_offset=0], dw[unsafe_offset=1], dw[unsafe_offset=2], dp[unsafe_offset=0], dp[unsafe_offset=1], dp[unsafe_offset=2])
                return 0
            pca_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        pca_owned_check_spans(aa, na, pp, np, ff, nf, result)
        var pa = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var pw = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var pf = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var a = List[Int](capacity=na)
        for i in range(na):  # small-loop(no: nine buffer addresses): metadata, not data
            a.append(pa[unsafe_offset=i])
        var p = List[Int](capacity=np)
        for i in range(np):  # small-loop(no: six settings words): metadata, not data
            p.append(pw[unsafe_offset=i])
        var noise_out = f64_ptr(a[7])
        var fitted = pca_fit_owned_device_run(a, p, pf[unsafe_offset=0])
        noise_out[] = fitted[1]
        var r = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        r[] = fitted[0]
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct PcaOpsDeviceAPI(Defaultable, Movable):
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(pca_ops_device_v1)


comptime _OPS_SLOT = "MojolearnPcaOwnedOpsDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnPcaOwnedOpsDeviceFastV1"
# The publisher identity of this image's table (its entry list's address).
comptime PCA_OPS_DEVICE_API = SharedSlot[PcaOpsDeviceAPI, _OPS_SLOT]
