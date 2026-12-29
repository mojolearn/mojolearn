# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`svcFit` / `svcPredict`: the C-SVC entry points, dense FP32.

Reference: `cuml/cpp/src/svm/svc_impl.cuh` + `svc.cu` (cuML v26.08.00):
`svcFitX` (dense), `svcPredictX` (dense, dense support), `applyPrediction`,
`computeBatchDecisionFunction`, and the `SVC` class's `fit` / `predict` /
`decisionFunction`. NOT implemented: `svcFitSparse` / `svcPredictSparse` and the
CSR arms, the PRECOMPUTED arm, multiclass (the reference `ASSERT(model.n_classes
== 2, "Only binary classification is implemented at the moment")` is kept
as a raise), `svmFreeBuffers` (host lists).

    raft::label::getUniquelabels   -> host sort + unique of the labels
                                     (control plane; the device sort they
                                     use is thrust's, the labels are tiny)
    raft::label::getOvrlabels      -> ovr_labels_kernel: y = +1 where label
                                     == unique_labels[1] (the LARGER label),
                                     else -1 -- `getOvrlabels(..., idx=1)`
    raft::linalg::gemv (predict)   -> decision_kernel, one thread per query
                                     row, ascending over the support vectors
                                     (DEVIATION 634's rule again; the reference
                                     uses cuBLAS)
    applyPrediction                -> the same kernel's epilogue:
                                     `val + b < 0 ? labels[0] : labels[1]`
                                     or `val + b`

The training matrix is ROW-MAJOR here (theirs `layout_f_contiguous`); a
layout, not an arithmetic, and.
"""

from std.builtin.sort import sort
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.classical_fast_nvamd import CF_SVC_FUSED_DECISION
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from std.memory import bitcast, stack_allocation
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from core.identity_trace import IdentityTrace
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, ftz, identical_mul_add
from svm.checks.device_select import SEL_TPB, upload_f32
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_emit, fold_x_fill
from model_selection.device_query_x import DeviceQueryX, QueryFold
from kernel_methods.scale_gamma_exact import scale_gamma_from_limbs
from svm.impl.scale_gamma_device import scale_gamma_limbs_resident
from svm.impl.scale_gamma_limbs import SG_SLOTS
from core.device_plan import DevicePlan, plan_for_single
from svm.multi_gpu import kernel_matrix_dispatch
from svm.impl.distance.kernel_matrices import (
    kernel_workspace_floats,
    row_norms_l2sq,
)
from svm.impl.nu_rule import nu_svc_start
from svm.impl.nu_start_device import nu_svc_start_there
from svm.impl.smosolver import SmoSolver, SmoThere, SmoTrace
from svm.impl.svm_parameter import (
    KERNEL_LINEAR,
    KERNEL_PRECOMPUTED,
    KERNEL_RBF,
    NU_SVC,
    KernelParams,
    SvmModel,
    SvmParameter,
    check_finite_list,
    check_kernel_shape,
    check_rung1_scope,
)


def _grid(n: Int) -> Int:
    return (n + SEL_TPB - 1) // SEL_TPB


@always_inline
def ovr_label(v: Float32, positive: Float32) -> Float32:
    """`getOvrlabels`' cell: +1 where the label equals the positive (larger) one, else -1. The one body of
    `ovr_labels_kernel` and the host column."""
    return Float32(1.0) if v == positive else Float32(-1.0)


def ovr_labels_kernel(
    y_out: MutPointer[Float32, MutAnyOrigin],
    labels: MutPointer[Float32, MutAnyOrigin],
    positive: Float32,
    n_in: Int32,
):
    """`getOvrlabels`: `y == y_unique[idx] ? +1 : -1` at `idx = 1`."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        y_out.unsafe_store(i, ovr_label(labels.unsafe_load(i), positive))


def decision_kernel(
    preds: MutPointer[Float32, MutAnyOrigin],
    tile: MutPointer[Float32, MutAnyOrigin],
    dual_coefs: MutPointer[Float32, MutAnyOrigin],
    n_support_in: Int32,
    batch_in: Int32,
    b: Float32,
    label0: Float32,
    label1: Float32,
    predict_class_in: Int32,
):
    """`computeBatchDecisionFunction` + `applyPrediction` for one batch:
    `val = sum_j K[i, j] * dual_coefs[j]` ascending over `j`, then `val +
    b` (decision function) or the label lookup. `tile` is `[batch x
    n_support]` row-major."""
    var ns = Int(n_support_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(batch_in):
        var acc = Float32(0.0)
        for j in range(ns):
            acc = ftz(
                identical_mul_add(
                    tile.unsafe_load(i * ns + j), dual_coefs.unsafe_load(j), acc
                )
            )
        var val = ftz(acc + b)
        if predict_class_in != 0:
            preds.unsafe_store(i, label0 if val < Float32(0.0) else label1)
        else:
            preds.unsafe_store(i, val)


def unique_labels_sorted(labels: List[Float32]) raises -> List[Float32]:
    """`raft::label::getUniquelabels`: sorted distinct values."""
    var keys = List[Float64]()
    for v in labels:
        keys.append(Float64(v))
    sort(keys)
    var out = List[Float32]()
    for i in range(len(keys)):
        if i == 0 or keys[i] != keys[i - 1]:
            out.append(Float32(keys[i]))
    return out^


def svc_fit(
    ctx: DeviceContext,
    x_host: List[Float32],
    labels_host: List[Float32],
    n_rows: Int,
    n_cols: Int,
    param: SvmParameter,
    kp: KernelParams,
    mut card: IdentityTrace,
    mut trace: SmoTrace,
    kernel_tile_byte_limit: Int = 1 << 30,
    block_solve_threads: Int = 0,
    record_iterations: Bool = False,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
    plan: DevicePlan = plan_for_single(),
) raises -> SvmModel:
    """`svcFit(handle, input, n_rows, n_cols, labels, param, kernel_params,
    model)` of a host X, unweighted (the per-row bounds are `svc_fit_borrowed`'s
    `c_rows`). Returns the model (host); `trace` receives the
    iteration record (empty unless `record_iterations`)."""
    if n_cols <= 0:
        raise Error("Parameter n_cols: number of columns cannot be less than one")
    if n_rows <= 0:
        raise Error("Parameter n_rows: number of rows cannot be less than one")
    if len(x_host) != n_rows * n_cols or len(labels_host) != n_rows:
        raise Error("svc_fit: x / labels sizes do not match n_rows x n_cols")
    check_rung1_scope(param, kp)
    check_kernel_shape(kp, n_rows, n_cols)
    # DEVIATION 636 (row 39, FACT 2): no NaN/inf may enter; see svm_parameter.mojo
    check_finite_list(x_host, "X")
    var model = _svc_label_model(labels_host, n_rows, n_cols, param, kp, card)
    var x = upload_f32(ctx, x_host)
    var fitted = _svc_fit_staged(
        ctx, plan, x, labels_host, n_rows, n_cols, param, kp, model^, card, trace,
        kernel_tile_byte_limit, block_solve_threads, record_iterations,
        scratch_pad, scratch_poison,
    )
    _ = x^
    return fitted^


def svm_fit_rows[SLOTS: Bool](
    ctx: DeviceContext, host: List[Float32], word: Int, n: Int
) raises -> DeviceBuffer[DType.float32]:
    """A fit's `n` labels or targets on the device: the host list's, or (`SLOTS`, lane w1090f) those of the slot the
    negative `word` names (THE FOLD X WORD, core/fold_x_device.mojo): one device copy."""
    comptime if SLOTS:
        var d = ctx.enqueue_create_buffer[DType.float32](n)
        fold_x_fill(ctx, d, word, n)
        return d^
    else:
        return upload_f32(ctx, host)


def svm_fit_bounds(ctx: DeviceContext, word: Int, each: Float32, n: Int) raises -> DeviceBuffer[DType.float32]:
    """The per-row bounds of a fit in device slots (lane w1090f), in a buffer of `ctx`: the slot's the negative `word`
    names (tested by the caller), or with 0 the one bound `each` a row."""
    var d = ctx.enqueue_create_buffer[DType.float32](n)
    if word < 0:
        fold_x_fill(ctx, d, word, n)
    else:
        enqueue_fill[DType.float32](ctx, d, each)
    return d^


def svm_fit_device_x(
    ctx: DeviceContext,
    x_addr: Int,
    fold: QueryFold,
    n_rows: Int,
    n_cols: Int,
    mut kp: KernelParams,
    scale_gamma: Bool,
) raises -> DeviceQueryX:
    """The fit X of a kernel SVM on the device (lane a8a): the caller's
    row-major words at `x_addr` copied once, or the cross-validation fold
    `fold` gathered out of model selection's resident base (`ctx` is then
    the fold store's context), with X's two status words read back on the
    stream (core/device_query_x.mojo; no synchronising scan).

    `scale_gamma`: gamma='scale' is resolved here from this device copy
    (`scale_gamma_limbs_resident`, the exact integer limbs; the same words
    as the door's host-address form, so the same gamma) into `kp.gamma`;
    its drain makes the status words valid, and a flagged X keeps the
    caller's placeholder gamma (the fit is refused, never solved)."""
    var qx = DeviceQueryX(ctx, x_addr, n_rows, n_cols, fold)
    if scale_gamma:
        var limbs = List[Int64](length=SG_SLOTS, fill=Int64(0))
        scale_gamma_limbs_resident(ctx, qx.x, n_rows * n_cols, Int(limbs.unsafe_ptr()))
        if qx.finite_word() == 0 and qx.range_word() == 0:
            kp.gamma = scale_gamma_from_limbs(limbs, n_rows * n_cols, n_cols)
    return qx^


def svc_fit_borrowed[SLOTS: Bool = False](
    ctx: DeviceContext,
    x_addr: Int,
    fold: QueryFold,
    labels_host: List[Float32],
    n_rows: Int,
    n_cols: Int,
    param: SvmParameter,
    mut kp: KernelParams,
    mut card: IdentityTrace,
    mut trace: SmoTrace,
    mut status: List[Int32],
    scale_gamma: Bool,
    c_rows: List[Float32] = List[Float32](),
    plan: DevicePlan = plan_for_single(),
    labels_word: Int = 0,
    c_word: Int = 0,
) raises -> SvmModel:
    """`svc_fit` on the caller's borrowed row-major X (DEVIATION 2665,
    2026-09-11) or a cross-validation fold (lane a8a): X reaches the device
    once (`svm_fit_device_x`: one copy from the address or the fold's
    device gather; gamma='scale' resolved from that copy when asked), and
    its finite and range words come back on the stream with the labels'
    staging drain. A flagged X is not solved: `status` receives [finite
    word, range word] (0, 0: finite and in range) and the door refuses a
    flagged X in admit_x's wording. Everything after the upload is
    `_svc_fit_staged`, shared with `svc_fit`. The caller keeps the buffer
    alive and unmodified for the call.

    `SLOTS` (lane w1090f): the labels are in the device slot `labels_word`
    names, the codes 0.0 and 1.0, both present, and the per-row bounds in
    `c_word`'s (0: C each), tested; the caller did both there. The lists are
    empty, and without `SLOTS` the two words are not read."""
    if n_cols <= 0:
        raise Error("Parameter n_cols: number of columns cannot be less than one")
    if n_rows <= 0:
        raise Error("Parameter n_rows: number of rows cannot be less than one")
    comptime if not SLOTS:
        if len(labels_host) != n_rows:
            raise Error("svc_fit: x / labels sizes do not match n_rows x n_cols")
    if x_addr == 0 and not fold.active():
        raise Error("svc_fit: X has a null address")
    check_rung1_scope(param, kp)
    check_kernel_shape(kp, n_rows, n_cols)
    # TOMBSTONE: check_finite_device on the fit X (synchronising first-non-finite scan, DEVIATION 636 text) removed 2026-11-09 by lane a8a-device-x-fit-svm-gp-krr; recoverable at 0ce88411d3 (docs/TOMBSTONES.md).
    var qx = svm_fit_device_x(ctx, x_addr, fold, n_rows, n_cols, kp, scale_gamma)
    var model = _svc_label_model[SLOTS](labels_host, n_rows, n_cols, param, kp, card)
    var status_addr = qx.words_addr()
    var fitted = _svc_fit_staged[SLOTS](
        ctx, plan, qx.x, labels_host, n_rows, n_cols, param, kp, model^, card, trace,
        1 << 30, 0, False, 0, Float32(0.0), c_rows, status_addr, labels_word, c_word,
    )
    status = [qx.finite_word(), qx.range_word()]
    _ = qx^
    return fitted^


def _svc_label_model[SLOTS: Bool = False](
    labels_host: List[Float32],
    n_rows: Int,
    n_cols: Int,
    param: SvmParameter,
    kp: KernelParams,
    mut card: IdentityTrace,
) raises -> SvmModel:
    """The host half of `svcFit` after X's check: the labels' finiteness,
    their sorted distinct pair, and the card header. Labels in a slot
    (`SLOTS`) are the codes 0.0 and 1.0: that pair, nothing read."""
    var model = SvmModel()
    comptime if SLOTS:
        var codes: List[Float32] = [Float32(0.0), Float32(1.0)]
        model.unique_labels = codes^
    else:
        check_finite_list(labels_host, "labels")
        model.unique_labels = unique_labels_sorted(labels_host)
    model.n_classes = len(model.unique_labels)
    if model.n_classes != 2:
        raise Error(
            "Only binary classification is implemented at the moment (got "
            + String(model.n_classes) + " classes)"
        )
    card.header(
        "svm.svc_fit n_rows=" + String(n_rows) + " n_cols=" + String(n_cols)
        + " kernel=" + String(kp.kernel) + " C=" + String(param.C) + " nu=" + String(param.nu)
        + " tol=" + String(param.tol)
    )
    return model^


def _svc_fit_staged[SLOTS: Bool = False](
    ctx: DeviceContext,
    plan: DevicePlan,
    mut x: DeviceBuffer[DType.float32],
    labels_host: List[Float32],
    n_rows: Int,
    n_cols: Int,
    param: SvmParameter,
    kp: KernelParams,
    var model: SvmModel,
    mut card: IdentityTrace,
    mut trace: SmoTrace,
    kernel_tile_byte_limit: Int,
    block_solve_threads: Int,
    record_iterations: Bool,
    scratch_pad: Int,
    scratch_poison: Float32,
    c_rows: List[Float32] = List[Float32](),
    status_addr: Int = 0,
    labels_word: Int = 0,
    c_word: Int = 0,
) raises -> SvmModel:
    """`svcFit` from the uploaded X on: the labels, the one-vs-rest targets,
    the card's input stages and the solve. `status_addr` nonzero holds X's
    two status words (a `DeviceQueryX`'s host words, lane a8a), valid after
    the staging drain below: a flagged X returns the unsolved model."""
    var labels = svm_fit_rows[SLOTS](ctx, labels_host, labels_word, n_rows)
    var y = ctx.enqueue_create_buffer[DType.float32](n_rows)
    ctx.synchronize()
    if status_addr != 0:
        var words = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=status_addr)
        if words[unsafe_offset=0] != 0 or words[unsafe_offset=1] != 0:
            _ = labels^
            _ = y^
            return model^
    ctx.enqueue_function[ovr_labels_kernel](
        y.unsafe_ptr(), labels.unsafe_ptr(), model.unique_labels[1], Int32(n_rows),
        grid_dim=_grid(n_rows), block_dim=SEL_TPB,
    )
    ctx.synchronize()
    card.record_device[DType.float32](ctx, "svm.input.x", x, n_rows * n_cols)
    card.record_device[DType.float32](ctx, "svm.input.y", y, n_rows)

    var smo = SmoSolver(
        ctx, plan, param, kp, n_rows, n_cols, kernel_tile_byte_limit,
        block_solve_threads, record_iterations, scratch_pad, scratch_poison,
        c_rows,
    )
    comptime if SLOTS:
        # (lane w1090f) the bounds, and a nu problem's start, in device buffers
        var bounds = svm_fit_bounds(ctx, c_word, Float32(param.C), n_rows)
        smo.there.append(SmoThere(bounds.copy()))
        if param.svmType == NU_SVC:
            smo.there[0].start.append(nu_svc_start_there(ctx, y, bounds, n_rows, param.nu))
            smo.solve[True, True](ctx, x, y, model, card, param.max_iter, param.max_outer_iter)
        else:
            smo.solve[False, True](ctx, x, y, model, card, param.max_iter, param.max_outer_iter)
        _ = bounds^
    else:
        if param.svmType == NU_SVC:
            smo.start = nu_svc_start(labels_host, model.unique_labels[1], c_rows, param.nu)
            smo.solve[True](ctx, x, y, model, card, param.max_iter, param.max_outer_iter)
        else:
            smo.solve[False](ctx, x, y, model, card, param.max_iter, param.max_outer_iter)
    model.n_cols = n_cols
    ctx.synchronize()
    trace = smo.trace^
    smo.trace = SmoTrace()
    _ = labels^
    _ = y^
    return model^



# ---------------------------------------------------------------------------
# DEVIATION 2493 (2026-09-10): THE FUSED FAST DECISION PASS
# ---------------------------------------------------------------------------
# The fast kernel, its launch, its dispatch (`svc_fused_decision_kernel`, `_svc_fused_launch`,
# `svc_fused_decision`), its three shape constants and the text of the deviation are in
# svm/impl/svc_impl_fast.mojo (fast-only): `svc_predict_dev_into` imports `svc_fused_decision` and
# `SVC_FUSED_KREG` inside its fast branch, never at module level.


def _flushed(v: List[Float32]) -> List[Float32]:
    var out = List[Float32](capacity=len(v))
    for i in range(len(v)):
        out.append(ftz(v[i]))
    return out^


def svc_predict_batch_rows(n_rows: Int, n_support: Int, buffer_size_mib: Float64) -> Int:
    """The query rows one decision batch holds: their `buffer_size`
    (`param.cache_size` MiB) over `n_support` float32 kernel cells per row,
    at least one row."""
    var n_batch = n_rows
    var buffer_bytes = buffer_size_mib * 1024.0 * 1024.0
    if n_support > 0 and Float64(n_batch * n_support * 4) > buffer_bytes:
        n_batch = Int(buffer_bytes / Float64(n_support * 4))
        if n_batch < 1:
            n_batch = 1
    return n_batch


def svc_predict(
    ctx: DeviceContext,
    model: SvmModel,
    x_host: List[Float32],
    n_rows: Int,
    n_cols: Int,
    kp: KernelParams,
    buffer_size_mib: Float64,
    predict_class: Bool,
    mut card: IdentityTrace,
    plan: DevicePlan = plan_for_single(),
    out_word: Int = 0,
) raises -> List[Float32]:
    """`svcPredict(handle, input, n_rows, n_cols, kernel_params, model,
    preds, buffer_size, predict_class)`, dense input and dense support.
    `out_word` (audit w1041a; core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT):
    a negative word names a slot of the hand-off store; the decisions of a
    machine with support rows stay there and the List is empty.
    `buffer_size` is `param.cache_size` at their `SVC::predict` call site;
    here it is a parameter, and it is the n_rows BATCH knob the launch-
    invariance gate turns."""
    if n_cols != model.n_cols:
        raise Error("Parameter n_cols: shall be the same that was used for fitting")
    if len(x_host) != n_rows * n_cols:
        raise Error("svc_predict: x size does not match n_rows x n_cols")
    if n_rows <= 0:
        return List[Float32]()
    check_finite_list(x_host, "predict X")  # DEVIATION 636
    var n_support = model.n_support
    var n_batch = svc_predict_batch_rows(n_rows, n_support, buffer_size_mib)

    var preds = List[Float32]()
    if n_support == 0:
        # cudaMemsetAsync(y, 0): the decision function is `0 + b`.
        var v = ftz(Float32(0.0) + model.b)
        for _ in range(n_rows):
            if predict_class:
                preds.append(
                    model.unique_labels[0] if v < Float32(0.0) else model.unique_labels[1]
                )
            else:
                preds.append(v)
        return preds^

    var precomputed = kp.kernel == KERNEL_PRECOMPUTED
    if precomputed and n_cols != n_support:
        raise Error("svc_predict: kernel='precomputed' needs one X column per support vector")
    # kernel='precomputed' reads no support rows: X is the cross-kernel,
    # its subnormal cells flushed here (a computed kernel cell already is).
    var x = upload_f32(ctx, _flushed(x_host)) if precomputed else upload_f32(ctx, x_host)
    var sv = upload_f32(ctx, List[Float32](length=1, fill=Float32(0.0))) if precomputed else upload_f32(ctx, model.support_matrix)
    var dual = upload_f32(ctx, model.dual_coefs)
    var decided = svc_predict_dev(
        ctx, model, x, sv, dual, n_rows, n_cols, n_batch, kp, predict_class, card, plan, out_word,
    )
    _ = x^
    _ = sv^
    _ = dual^
    _ = preds^
    return decided^


# The NaN test of a predict's decisions (DEVIATION 637) on the device (lane
# flag-svc-infer, 2026-11-15). Before, svc_predict_dev synchronised after its
# allocations, after the row norms and after every batch, then downloaded the
# decisions through a pinned host buffer created and freed per call, appended
# them one by one to a host List, scanned every row for a NaN on the host, and
# the resident caller copied the List into its output: five synchronisations,
# a page-lock allocation, two host passes over the rows and a host copy per
# predict. One device stream orders every launch, so the single-device form
# now enqueues the batches with no wait between them, tests the decisions on
# the device into a status word, and copies the decisions straight into the
# caller's memory behind ONE synchronisation. A plan over several devices
# keeps the original waits (its shards read this context's buffers from other
# contexts). Numerics: none; the same kernels in the same order write the
# same words; only waits, the download route and the host scan change.
comptime _SVC_NAN_BLOCKS = 1024


def svc_nan_status_kernel(src: MutPointer[Float32, MutAnyOrigin], n_: Int32,
                          status: MutPointer[Int32, MutAnyOrigin], slot_: Int32, mark: Int32):
    """status[slot] = mark when any of src[0:n] is a NaN (by bits: an
    infinity passes, exactly as the host test `v != v` it replaces)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var n = Int(n_)
    var hit = False
    while i < n:
        if (bitcast[DType.uint32](src.unsafe_load(i)) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
            hit = True
            break
        i += stride
    if hit:
        status.unsafe_store(Int(slot_), mark)


def svc_nan_decision_error(addr: Int, n_rows: Int) -> Error:
    """DEVIATION 637's refusal, naming the first NaN row of the decisions
    already copied to host memory at `addr`. Error path only (after the
    device test flagged them): never run on a finite prediction."""
    var p = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=addr)
    for i in range(n_rows):  # error path only: the first flagged row for the message
        if p[unsafe_offset=i] != p[unsafe_offset=i]:
            return Error(
                "svm predict: NaN decision value at row " + String(i)
                + " (floating point overflow; rescale X or lower gamma)"
            )
    return Error("svm predict: NaN decision value (floating point overflow; rescale X or lower gamma)")


def _svc_preds_out(
    ctx: DeviceContext,
    mut d_preds: DeviceBuffer[DType.float32],
    n_rows: Int,
    dst_addr: Int,
    mut status: DeviceBuffer[DType.int32],
    words_addr: Int,
    slot: Int,
    mark: Int32,
    mut card: IdentityTrace,
    tag: String,
) raises -> Bool:
    """The predict's tail: the NaN test into `status[slot]`, the status
    words to pinned `words_addr`, the decisions to `dst_addr` (any host
    memory), then the call's one synchronisation. True: a NaN decision
    (the caller refuses; `dst_addr` holds the decisions for the message)."""
    var grid = max(1, min(_SVC_NAN_BLOCKS, _grid(n_rows)))
    ctx.enqueue_function[svc_nan_status_kernel](
        d_preds.unsafe_ptr(), Int32(n_rows), status.unsafe_ptr(), Int32(slot), mark,
        grid_dim=grid, block_dim=SEL_TPB,
    )
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words_addr), src_buf=status)
    # to the host address, or device to device into the hand-off slot a negative one names (lane w1041;
    # core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT); the one wait
    fold_x_emit(ctx, d_preds, dst_addr, n_rows)
    if MutPointer[Int32, MutAnyOrigin](unsafe_from_address=words_addr)[unsafe_offset=slot] == mark:
        return True
    card.record_device[DType.float32](ctx, tag + "out", d_preds, n_rows)
    return False


def svc_predict_dev_into(
    ctx: DeviceContext,
    model: SvmModel,
    mut x: DeviceBuffer[DType.float32],
    mut sv: DeviceBuffer[DType.float32],
    mut dual: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    n_batch: Int,
    kp: KernelParams,
    predict_class: Bool,
    mut card: IdentityTrace,
    plan: DevicePlan,
    dst_addr: Int,
    mut status: DeviceBuffer[DType.int32],
    words_addr: Int,
    slot: Int,
    mark: Int32,
) raises -> Bool:
    """The decision launches of `svc_predict` over device copies of the
    checked query `x` (n_rows x n_cols; for kernel='precomputed' the flushed
    cross-kernel), the support rows `sv` and the dual coefficients `dual`,
    with `model`'s scalars (n_support, b, the label pair), written as
    n_rows float32 at host address `dst_addr`. `status[slot]` (filled with 0
    by its owner, or a held word compared with this call's `mark`) receives
    `mark` on a NaN decision; the whole `status` buffer is copied to the
    pinned words at `words_addr` behind the call's one synchronisation, so a
    caller's other status words (a DeviceQueryX's) are valid on return.
    Returns True on a NaN decision (DEVIATION 637: the caller refuses with
    `svc_nan_decision_error`). `svc_predict` runs it after its own uploads
    and the resident predicts (svm/svm_resident_state.mojo) over the kept
    copies of the same bytes, so both give the same bits. The caller keeps
    the buffers."""
    var n_support = model.n_support
    var precomputed = kp.kernel == KERNEL_PRECOMPUTED
    # Several devices: their shards read this context's buffers, so the
    # original waits stay (see the note above _SVC_NAN_BLOCKS).
    var wait = not plan.single()
    var ptag = String("svm.predict.class.") if predict_class else String("svm.predict.decision.")
    var d_preds = ctx.enqueue_create_buffer[DType.float32](n_rows)
    # DEVIATION 2493: FAST with no card recording folds the decision inside
    # the kernel evaluation; no tile, no batch loop. Apple only, like the
    # other FAST SVM paths: the width-unrolled kernels never finished
    # compiling for NVPTX or AMDGPU (0.8.19); elsewhere the tiled path runs.
    # lane fast-3-classical (2026-12-02): `or CF_SVC_FUSED_DECISION`, the NVIDIA/AMD fast default too (Andrew, no A/B).
    comptime if (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_SVC_FUSED_DECISION:
        from svm.impl.svc_impl_fast import SVC_FUSED_KREG, svc_fused_decision
        if not card.enabled and n_cols <= SVC_FUSED_KREG and (
            kp.kernel == KERNEL_RBF or kp.kernel == KERNEL_LINEAR
        ):
            ctx.synchronize()
            if svc_fused_decision(
                ctx, d_preds, x, sv, dual, n_rows, n_support, n_cols,
                kp.kernel == KERNEL_RBF, Float32(kp.gamma), model.b,
                model.unique_labels[0], model.unique_labels[1], predict_class,
            ):
                var fused_nan = _svc_preds_out(ctx, d_preds, n_rows, dst_addr, status, words_addr, slot, mark,
                                               card, ptag)
                _ = d_preds^
                return fused_nan
    var K = ctx.enqueue_create_buffer[DType.float32](n_batch * n_support)
    var nl2 = n_rows if kp.kernel == KERNEL_RBF else 1
    var l2_input = ctx.enqueue_create_buffer[DType.float32](nl2)
    var l2_support = ctx.enqueue_create_buffer[DType.float32](
        n_support if kp.kernel == KERNEL_RBF else 1
    )
    var wsf = kernel_workspace_floats(n_batch, n_support, n_cols)
    if wsf < 1:
        wsf = 1
    var ws = ctx.enqueue_create_buffer[DType.float32](wsf)
    if wait:
        ctx.synchronize()
    if kp.kernel == KERNEL_RBF:
        row_norms_l2sq(ctx, l2_input, x, n_rows, n_cols)
        row_norms_l2sq(ctx, l2_support, sv, n_support, n_cols)
        if wait:
            ctx.synchronize()
    card.record_device[DType.float32](ctx, ptag + "x", x, n_rows * n_cols)

    var i = 0
    var nb = n_batch
    while i < n_rows:  # driver-loop: over the query's row batches (the cache_size buffer knob)
        if i + nb >= n_rows:
            nb = n_rows - i
        var xb = x.create_sub_buffer[DType.float32](i * n_cols, nb * n_cols)
        var l2b = l2_input.create_sub_buffer[DType.float32](
            i if kp.kernel == KERNEL_RBF else 0,
            nb if kp.kernel == KERNEL_RBF else 1,
        )
        if not precomputed:
            kernel_matrix_dispatch(plan, ctx, kp, K, xb, sv, nb, n_support, n_cols, l2b, l2_support, ws)
        var pb = d_preds.create_sub_buffer[DType.float32](i, nb)
        ctx.enqueue_function[decision_kernel](
            pb.unsafe_ptr(), xb.unsafe_ptr() if precomputed else K.unsafe_ptr(), dual.unsafe_ptr(),
            Int32(n_support), Int32(nb), model.b,
            model.unique_labels[0], model.unique_labels[1],
            Int32(1) if predict_class else Int32(0),
            grid_dim=_grid(nb), block_dim=SEL_TPB,
        )
        # One stream orders the next batch's kernel matrix (it rewrites K)
        # after this decision launch; the views are handles of buffers this
        # call keeps until its final synchronisation.
        if wait:
            ctx.synchronize()
        _ = xb^
        _ = l2b^
        _ = pb^
        i += nb
    var nan = _svc_preds_out(ctx, d_preds, n_rows, dst_addr, status, words_addr, slot, mark, card, ptag)
    # Named after the call's synchronisation (_svc_preds_out): the launches
    # above read every one of them.
    _ = K^
    _ = l2_input^
    _ = l2_support^
    _ = ws^
    _ = d_preds^
    return nan


def svc_predict_dev(
    ctx: DeviceContext,
    model: SvmModel,
    mut x: DeviceBuffer[DType.float32],
    mut sv: DeviceBuffer[DType.float32],
    mut dual: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    n_batch: Int,
    kp: KernelParams,
    predict_class: Bool,
    mut card: IdentityTrace,
    plan: DevicePlan,
    out_word: Int = 0,
) raises -> List[Float32]:
    """`svc_predict_dev_into` as a host List (the per-call `svc_predict`
    route): the decisions are copied straight into the List's storage and
    a NaN decision raises DEVIATION 637's refusal. With a negative
    `out_word` they go into the hand-off slot it names and the List is
    empty (the refusal then names no row)."""
    var kept = n_rows if out_word >= 0 else 0
    var preds = List[Float32](length=kept, fill=Float32(0.0))
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill[DType.int32](ctx, status, Int32(0))
    var words = ctx.enqueue_create_host_buffer[DType.int32](1)
    var nan = svc_predict_dev_into(
        ctx, model, x, sv, dual, n_rows, n_cols, n_batch, kp, predict_class, card, plan,
        Int(preds.unsafe_ptr()) if out_word >= 0 else out_word, status, Int(words.unsafe_ptr()), 0, Int32(1),
    )
    _ = status^
    _ = words^
    if nan:
        raise svc_nan_decision_error(Int(preds.unsafe_ptr()), kept)
    return preds^
