# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FOLD X WORD (core/fold_x_device.mojo) for an entry that computes in float64 words (lane w833, 2026-12-24): the
float32 rows of a slot widened exactly into the entry's uint64 word buffer, on the device. The host column's member
widens the same float32 rows with a cast (exact too), so both columns compute on the same words. One device copy and one
launch, a thread a word; nothing waits (stream order): the caller names the returned buffer after its own wait."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.fold_x_device import fold_x_fill
from core.soft_f64 import sf64_from_f32

comptime _TPB = 256
comptime _MAX_BLOCKS = 65535


def fold_x_wide_kernel(src: MutPointer[Float32, MutAnyOrigin], dst: MutPointer[UInt64, MutAnyOrigin], words: Int64):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while t < Int(words):
        dst[unsafe_offset=t] = sf64_from_f32(src[unsafe_offset=t])
        t += Int(grid_dim.x) * Int(block_dim.x)


def fold_x_wide_fill(ctx: DeviceContext, d: DeviceBuffer[DType.uint64], x_word: Int,
                     words: Int) raises -> DeviceBuffer[DType.float32]:
    """The first `words` float32 words of the slot the negative word `x_word` names, as float64 words in `d`. Answers
    the float32 copy the launch reads: the caller keeps it past its wait."""
    var narrow = ctx.enqueue_create_buffer[DType.float32](max(words, 1))
    if words > 0:
        fold_x_fill(ctx, narrow, x_word, words)
        ctx.enqueue_function[fold_x_wide_kernel](
            narrow.unsafe_ptr(), d.unsafe_ptr(), Int64(words),
            grid_dim=max(1, min((words + _TPB - 1) // _TPB, _MAX_BLOCKS)), block_dim=_TPB)
    return narrow^
