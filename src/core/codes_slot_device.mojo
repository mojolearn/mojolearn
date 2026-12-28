# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CLASS CODES FROM SCORES IN A SLOT (lane w1041; core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT): the scores a
prediction left in one slot of the hand-off store, decided on the device into int32 codes in another. The deciding
kernels are the host-word doors' own (core/label_rows_device.mojo `_argmax_rows_*_kernel`: the first largest, a leading
NaN class 0; core/hotpath_device.mojo `_thr_*_kernel`: p > 0.5, a NaN class 0): the same rule on the same words, without
the upload and the download around it. One slot copy, one launch of the rule, one narrowing; waits once."""
from std.memory import bitcast
from max.gpu.host import DeviceContext

from core.fold_x_device import fold_x_fill
from core.fold_x_wide import fold_x_ints_store
from core.hotpath_device import HPD_MAX_N, HPD_TPB, _thr_f32_kernel, _thr_f64_kernel
from core.label_rows_device import LRD_MAX_N, LRD_TPB, _argmax_rows_u32_kernel, _argmax_rows_u64_kernel


def codes_slot_device(ctx: DeviceContext, x_word: Int, dst_word: Int, rows: Int, cols: Int, wide: Bool) raises:
    """`rows` codes into the slot `dst_word` names from the rows x cols scores the slot `x_word` names holds (`wide`:
    float64, two of the slot's words each): `cols` 1 is the threshold 1/2, else the row's argmax."""
    if rows < 1:
        return
    if x_word >= 0 or dst_word >= 0 or cols < 1 or rows > min(LRD_MAX_N, HPD_MAX_N) or cols > LRD_MAX_N:
        raise Error("class codes: the scores and the codes are slots of the hand-off store")
    var total = rows * cols
    var words = 2 * total if wide else total
    var scores = ctx.enqueue_create_buffer[DType.float32](words)
    fold_x_fill(ctx, scores, x_word, words)
    var codes = ctx.enqueue_create_buffer[DType.int64](rows)
    var blocks = (rows + LRD_TPB - 1) // LRD_TPB
    if cols == 1:
        var half = bitcast[DType.uint64](Float64(0.5))
        blocks = (rows + HPD_TPB - 1) // HPD_TPB
        if wide:
            var s64 = scores.create_sub_buffer[DType.uint64](0, total)
            ctx.enqueue_function[_thr_f64_kernel](
                s64.unsafe_ptr(), Int32(rows), half, Int32(1), Int64(0), Int64(1), codes.unsafe_ptr(),
                grid_dim=blocks, block_dim=HPD_TPB)
            _ = s64^
        else:
            ctx.enqueue_function[_thr_f32_kernel](
                scores.unsafe_ptr(), Int32(rows), half, Int32(1), Int64(0), Int64(1), codes.unsafe_ptr(),
                grid_dim=blocks, block_dim=HPD_TPB)
    elif wide:
        var r64 = scores.create_sub_buffer[DType.uint64](0, total)
        ctx.enqueue_function[_argmax_rows_u64_kernel](
            r64.unsafe_ptr(), Int32(rows), Int32(cols), codes.unsafe_ptr(), grid_dim=blocks, block_dim=LRD_TPB)
        _ = r64^
    else:
        var r32 = scores.create_sub_buffer[DType.uint32](0, total)
        ctx.enqueue_function[_argmax_rows_u32_kernel](
            r32.unsafe_ptr(), Int32(rows), Int32(cols), codes.unsafe_ptr(), grid_dim=blocks, block_dim=LRD_TPB)
        _ = r32^
    fold_x_ints_store(ctx, codes, dst_word, rows)  # (waits)
    _ = codes^
    _ = scores^
