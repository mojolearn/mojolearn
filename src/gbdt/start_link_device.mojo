# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""XG_START_LINK on the device (lane w1072): gbdt/start_link_body.mojo's rows, one a thread. The probabilities and the
score planes are each host words or a hand-off slot's (core/fold_x_device.mojo), so an estimator that leaves its
probabilities in a slot starts the boosting without a word of them on the host. gbdt/start_link_host.mojo is the host
column. One launch per nested prediction, one kernel per link."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.fold_x_device import fold_x_emit, fold_x_fill
from core.neural_context import process_ctx
from gbdt.start_link_body import (
    GB_START_HALF_LOGIT, GB_START_LOGIT, GB_START_MULTINOMIAL, gb_start_columns, gb_start_row,
)

#: the gbdt image's one process context (gbdt/binary_prediction.mojo `_DEVCTX_SLOT`: the same slots)
comptime _DEVCTX_SLOT = (
    "MojolearnGbdtContextIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnGbdtContextFastV3"
)
comptime _BLOCK = 256


def gb_start_link_kernel[code: Int](
    proba: MutPointer[Float32, MutAnyOrigin], planes: MutPointer[Float32, MutAnyOrigin], n: Int32, cols: Int32,
):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        gb_start_row[code](proba, planes, i, Int(n), Int(cols))


def gb_start_link_device(proba: Int, planes: Int, n: Int, cols: Int, code: Int) raises -> Int:
    """`gb_start_link_host` on the device; an address below 0 names a hand-off slot. Waits for its own work."""
    var width = gb_start_columns(code, cols)
    if width == 0 or n < 1 or n > 2147483647 or proba == 0 or planes == 0:
        raise Error("gbdt starting scores: link " + String(code) + " takes no block of " + String(n) + " rows by "
                    + String(cols) + " class probabilities")
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var d_proba = ctx.enqueue_create_buffer[DType.float32](n * cols)
    var d_planes = ctx.enqueue_create_buffer[DType.float32](n * width)
    fold_x_fill(ctx, d_proba, proba, n * cols)
    var blocks = (n + _BLOCK - 1) // _BLOCK
    if code == GB_START_LOGIT:
        ctx.enqueue_function[gb_start_link_kernel[GB_START_LOGIT]](
            d_proba.unsafe_ptr(), d_planes.unsafe_ptr(), Int32(n), Int32(cols), grid_dim=blocks, block_dim=_BLOCK)
    elif code == GB_START_HALF_LOGIT:
        ctx.enqueue_function[gb_start_link_kernel[GB_START_HALF_LOGIT]](
            d_proba.unsafe_ptr(), d_planes.unsafe_ptr(), Int32(n), Int32(cols), grid_dim=blocks, block_dim=_BLOCK)
    else:
        ctx.enqueue_function[gb_start_link_kernel[GB_START_MULTINOMIAL]](
            d_proba.unsafe_ptr(), d_planes.unsafe_ptr(), Int32(n), Int32(cols), grid_dim=blocks, block_dim=_BLOCK)
    fold_x_emit(ctx, d_planes, planes, n * width)  # (waits: past it the two buffers are read by nothing)
    _ = d_proba^
    _ = d_planes^
    return width
