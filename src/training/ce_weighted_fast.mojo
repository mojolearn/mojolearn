# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""cross_entropy(weight=...) in a `fast` GPU library (lane fast-kernels2,
2026-12-07): torch.nn.functional.cross_entropy with a per-class weight vector
over class-index targets, PyTorch's semantics:

    p_i      = softmax(x_i)            lse_i = log sum_c exp(x_ic)
    nll_i    = -w[t_i] (x_i,t_i - lse_i)
    smooth_i = -(1 / C) sum_c w_c (x_ic - lse_i)      (label_smoothing eps)
    l_i      = (1 - eps) nll_i + eps smooth_i,  0 where t_i == ignore_index
    'none' l;  'sum' sum_i l_i;  'mean' sum_i l_i / sum_{i kept} w[t_i]
    (num_items given: sum_i l_i / num_items, the unweighted path's rule)

and the gradient of the reduced loss with respect to the logits:

    d l_i / d x_ic = (1 - eps) w[t_i] (p_ic - [c == t_i]) + (eps / C) (p_ic W - w_c),  W = sum_c w_c

times 1 / D under 'mean' (D the divisor above), 0 on an ignored row. A `fast`
kernel: free reduction order, no pinned rounding. One block per row for the
row's max, sum of exponentials and weighted logit sum; one thread per
element for the gradient; the three sums over rows / classes are
core/device_fold.mojo `device_sum_f32_fixed` on the device (only the
scalars come back). An identical library refuses weight= in its old words
(training/fn_entry_nn2b.mojo `_cross_entropy`); nothing here is on the
unweighted path."""

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.math import exp, log
from std.memory import bitcast, stack_allocation

from core.device_fold import device_sum_f32_fixed
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.neural_context import neural_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

#: the training primitives' context name (training/native_primitive_dispatch.mojo PRIMITIVE_CONTEXT, restated here so
#: the CPU library's import of this module pulls in no device-only training module): the same process context
comptime _CEW_CONTEXT = "MojolearnNeuralTrainingContextIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnNeuralTrainingContextFastV3"
comptime CEW_TPB = 256
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def ce_weighted_row_kernel(
    logits: MutPointer[Float32, MutAnyOrigin],
    targets: MutPointer[Int32, MutAnyOrigin],
    weight: MutPointer[Float32, MutAnyOrigin],
    row_loss: MutPointer[Float32, MutAnyOrigin],
    row_w: MutPointer[Float32, MutAnyOrigin],
    lse_out: MutPointer[Float32, MutAnyOrigin],
    status: MutPointer[Int32, MutAnyOrigin],
    vocab_in: Int32,
    ignore_in: Int32,
    smoothing: Float32,
    wsum: Float32,
):
    """One block per row: l_i, w[t_i] (0 when ignored) and lse_i. A target
    outside [0, C) that is not ignore_index sets status[0]."""
    var row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var v = Int(vocab_in)
    var base = row * v
    var sh = stack_allocation[
        CEW_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var m = bitcast[DType.float32](UInt32(0xFF800000))
    var c = tid
    while c < v:
        var x = logits.unsafe_load(base + c)
        if x > m:
            m = x
        c += CEW_TPB
    # the row's max (tree over the block)
    sh.unsafe_store(tid, m)
    barrier()
    var active = CEW_TPB // 2
    while active > 0:
        if tid < active:
            var o = sh.unsafe_load(tid + active)
            if o > sh.unsafe_load(tid):
                sh.unsafe_store(tid, o)
        barrier()
        active = active // 2
    var mx = sh.unsafe_load(0)
    barrier()
    var s = Float32(0.0)
    var sw = Float32(0.0)
    c = tid
    while c < v:
        var x = logits.unsafe_load(base + c)
        s += exp(x - mx)
        sw += weight.unsafe_load(c) * x
        c += CEW_TPB
    # the sum of exponentials
    sh.unsafe_store(tid, s)
    barrier()
    active = CEW_TPB // 2
    while active > 0:
        if tid < active:
            sh.unsafe_store(tid, sh.unsafe_load(tid) + sh.unsafe_load(tid + active))
        barrier()
        active = active // 2
    var total = sh.unsafe_load(0)
    barrier()
    # the weighted logit sum (label smoothing's term)
    sh.unsafe_store(tid, sw)
    barrier()
    active = CEW_TPB // 2
    while active > 0:
        if tid < active:
            sh.unsafe_store(tid, sh.unsafe_load(tid) + sh.unsafe_load(tid + active))
        barrier()
        active = active // 2
    var wx = sh.unsafe_load(0)
    if tid == 0:
        var lse = mx + log(total)
        lse_out.unsafe_store(row, lse)
        var t = Int(targets.unsafe_load(row))
        if t == Int(ignore_in):
            row_loss.unsafe_store(row, Float32(0.0))
            row_w.unsafe_store(row, Float32(0.0))
        elif t < 0 or t >= v:
            status.unsafe_store(0, Int32(1))
            row_loss.unsafe_store(row, Float32(0.0))
            row_w.unsafe_store(row, Float32(0.0))
        else:
            var wt = weight.unsafe_load(t)
            var loss = (Float32(1.0) - smoothing) * (-wt * (logits.unsafe_load(base + t) - lse))
            if smoothing != Float32(0.0):
                loss += smoothing * (-(wx - wsum * lse) / Float32(v))
            row_loss.unsafe_store(row, loss)
            row_w.unsafe_store(row, wt)


def ce_weighted_grad_kernel(
    logits: MutPointer[Float32, MutAnyOrigin],
    targets: MutPointer[Int32, MutAnyOrigin],
    weight: MutPointer[Float32, MutAnyOrigin],
    lse: MutPointer[Float32, MutAnyOrigin],
    grad: MutPointer[Float32, MutAnyOrigin],
    rows_in: Int32,
    vocab_in: Int32,
    ignore_in: Int32,
    smoothing: Float32,
    wsum: Float32,
    scale: Float32,
):
    """One thread per logit: the module docstring's gradient times `scale`."""
    var v = Int(vocab_in)
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx >= Int(rows_in) * v:
        return
    var i = idx // v
    var c = idx % v
    var t = Int(targets.unsafe_load(i))
    if t == Int(ignore_in) or t < 0 or t >= v:
        grad.unsafe_store(idx, Float32(0.0))
        return
    var p = exp(logits.unsafe_load(idx) - lse.unsafe_load(i))
    var hot = Float32(1.0) if c == t else Float32(0.0)
    var g = (Float32(1.0) - smoothing) * weight.unsafe_load(t) * (p - hot)
    if smoothing != Float32(0.0):
        g += (smoothing / Float32(v)) * (p * wsum - weight.unsafe_load(c))
    grad.unsafe_store(idx, scale * g)


def ce_weighted_fast(
    logits_addr: Int,
    targets_addr: Int,
    weight_addr: Int,
    rows: Int,
    vocab: Int,
    ignore: Int,
    reduction: Int,
    divisor: Int,
    smoothing: Float64,
    want_grad: Bool,
    rows_out: Int,
    grad_out: Int,
) raises -> Float32:
    """The weighted loss (reduction 0 'none' writes the rows to `rows_out`
    and returns 0; 1 'sum'; 2 'mean') and, with `want_grad`, dlogits into
    `grad_out` (rows x vocab float32, host). Host arrays in and out; the
    work on the training context under the device lock."""
    var hold = DeviceWorkHold(device_work_entry())
    var ctx = neural_ctx[_CEW_CONTEXT]()
    var n = rows * vocab
    var dx = ctx.enqueue_create_buffer[DType.float32](n)
    var dt = ctx.enqueue_create_buffer[DType.int32](rows)
    var dw = ctx.enqueue_create_buffer[DType.float32](vocab)
    var loss_rows = ctx.enqueue_create_buffer[DType.float32](rows)
    var w_rows = ctx.enqueue_create_buffer[DType.float32](rows)
    var lse = ctx.enqueue_create_buffer[DType.float32](rows)
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_buf=dx, src_ptr=_F32P(unsafe_from_address=logits_addr))
    ctx.enqueue_copy(dst_buf=dt, src_ptr=_I32P(unsafe_from_address=targets_addr))
    ctx.enqueue_copy(dst_buf=dw, src_ptr=_F32P(unsafe_from_address=weight_addr))
    status.enqueue_fill(Int32(0))
    var wsum = device_sum_f32_fixed(ctx, dw, vocab)
    var eps = Float32(smoothing)
    ctx.enqueue_function[ce_weighted_row_kernel](
        dx.unsafe_ptr(), dt.unsafe_ptr(), dw.unsafe_ptr(), loss_rows.unsafe_ptr(), w_rows.unsafe_ptr(),
        lse.unsafe_ptr(), status.unsafe_ptr(), Int32(vocab), Int32(ignore), eps, wsum,
        grid_dim=(rows, 1, 1), block_dim=(CEW_TPB, 1, 1),
    )
    var bad = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=bad.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), src_buf=status)
    ctx.synchronize()
    if bad[0] != Int32(0):
        raise Error("IndexError: cross_entropy: a target is outside [0, " + String(vocab)
                    + ") and is not ignore_index")
    var result = Float32(0.0)
    var denom = Float32(1.0)
    if reduction == 0:
        ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=rows_out), src_buf=loss_rows)
    else:
        var total = device_sum_f32_fixed(ctx, loss_rows, rows)
        if reduction == 2:
            denom = Float32(divisor) if divisor > 0 else device_sum_f32_fixed(ctx, w_rows, rows)
            result = total / denom
        else:
            result = total
    if want_grad:
        var dg = ctx.enqueue_create_buffer[DType.float32](n)
        var scale = Float32(1.0) / denom if reduction == 2 else Float32(1.0)
        ctx.enqueue_function[ce_weighted_grad_kernel](
            dx.unsafe_ptr(), dt.unsafe_ptr(), dw.unsafe_ptr(), lse.unsafe_ptr(), dg.unsafe_ptr(),
            Int32(rows), Int32(vocab), Int32(ignore), eps, wsum, scale,
            grid_dim=(max((n + CEW_TPB - 1) // CEW_TPB, 1), 1, 1), block_dim=(CEW_TPB, 1, 1),
        )
        ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=grad_out), src_buf=dg)
        ctx.synchronize()
        _ = dg^
    ctx.synchronize()
    _ = bad^
    _ = dx^
    _ = dt^
    _ = dw^
    _ = loss_rows^
    _ = w_rows^
    _ = lse^
    _ = status^
    hold.give()
    return result
