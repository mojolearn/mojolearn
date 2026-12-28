# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FOLD X WORD (core/fold_x_device.mojo) for an entry that computes in float64 words (lane w833, 2026-12-24): the
float32 rows of a slot widened exactly into the entry's uint64 word buffer, on the device. The host column's member
widens the same float32 rows with a cast (exact too), so both columns compute on the same words. One device copy and one
launch, a thread a word; nothing waits (stream order): the caller names the returned buffer after its own wait.

And the way back (lane w1041): an answer of eight-byte words left in a slot of four-byte words, each word rounded or
narrowed as the host's cast does (`fold_x_wide_store`, `fold_x_ints_store`)."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.fold_x_device import fold_x_fill, fold_x_store_into
from core.fold_x_word import LEAVE_CANON, LEAVE_INTS, LEAVE_ROUNDED
from core.nan_canon import nan_canon_value_f32
from core.soft_f64 import sf64_from_f32, sf64_to_f32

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


def fold_x_narrow_kernel(src: MutPointer[UInt64, MutAnyOrigin], dst: MutPointer[Float32, MutAnyOrigin], words: Int64):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while t < Int(words):
        dst[unsafe_offset=t] = sf64_to_f32(src[unsafe_offset=t])
        t += Int(grid_dim.x) * Int(block_dim.x)


def fold_x_wide_store(ctx: DeviceContext, src: DeviceBuffer[DType.uint64], dst_word: Int, words: Int) raises:
    """THE DEVICE HAND-OFF's dst (core/fold_x_device.mojo `fold_x_store_into`) of an entry whose answer is float64 words:
    the first `words` words of `src`, each rounded once to float32 (to nearest even, the host's cast), into the slot the
    negative word names. One launch and one device copy; waits. An entry calls it where it downloaded those words for a
    host address."""
    if words <= 0:
        ctx.synchronize()
        return
    var narrow = ctx.enqueue_create_buffer[DType.float32](words)
    ctx.enqueue_function[fold_x_narrow_kernel](
        src.unsafe_ptr(), narrow.unsafe_ptr(), Int64(words),
        grid_dim=max(1, min((words + _TPB - 1) // _TPB, _MAX_BLOCKS)), block_dim=_TPB)
    fold_x_store_into(ctx, dst_word, narrow, words)  # (waits)
    _ = narrow^


def fold_x_canon_kernel(src: MutPointer[Float32, MutAnyOrigin], dst: MutPointer[Float32, MutAnyOrigin], words: Int64):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while t < Int(words):
        dst[unsafe_offset=t] = nan_canon_value_f32(src[unsafe_offset=t])
        t += Int(grid_dim.x) * Int(block_dim.x)


def fold_x_canon_store(ctx: DeviceContext, src: DeviceBuffer[DType.float32], dst_word: Int, words: Int) raises:
    """`fold_x_wide_store` for float32 answers whose NaN words the host's pass makes the one canonical word after the
    download (core/nan_canon.mojo `nan_canon_f32`): the same words, in the slot."""
    if words <= 0:
        ctx.synchronize()
        return
    var canon = ctx.enqueue_create_buffer[DType.float32](words)
    ctx.enqueue_function[fold_x_canon_kernel](
        src.unsafe_ptr(), canon.unsafe_ptr(), Int64(words),
        grid_dim=max(1, min((words + _TPB - 1) // _TPB, _MAX_BLOCKS)), block_dim=_TPB)
    fold_x_store_into(ctx, dst_word, canon, words)  # (waits)
    _ = canon^


def fold_x_leave(ctx: DeviceContext, src: DeviceBuffer[DType.float32], dst_word: Int, n: Int, form: Int) raises:
    """The first `n` answers of `src`, in the form `form` (core/fold_x_word.mojo LEAVE_*), into the slot the negative
    word names; waits."""
    if form == LEAVE_CANON:
        fold_x_canon_store(ctx, src, dst_word, n)
    elif form == LEAVE_ROUNDED:
        fold_x_wide_store(ctx, src.create_sub_buffer[DType.uint64](0, n), dst_word, n)
    elif form == LEAVE_INTS:
        fold_x_ints_store(ctx, src.create_sub_buffer[DType.int64](0, n), dst_word, n)
    else:
        fold_x_store_into(ctx, dst_word, src, n)


def fold_x_ints_kernel(src: MutPointer[Int64, MutAnyOrigin], dst: MutPointer[Int32, MutAnyOrigin], words: Int64):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while t < Int(words):
        dst[unsafe_offset=t] = Int32(src[unsafe_offset=t])
        t += Int(grid_dim.x) * Int(block_dim.x)


def fold_x_ints_store(ctx: DeviceContext, src: DeviceBuffer[DType.int64], dst_word: Int, words: Int) raises:
    """`fold_x_wide_store` for int64 class codes or integer answers: int32 words in the slot (each fits)."""
    if words <= 0:
        ctx.synchronize()
        return
    var narrow = ctx.enqueue_create_buffer[DType.int32](words)
    ctx.enqueue_function[fold_x_ints_kernel](
        src.unsafe_ptr(), narrow.unsafe_ptr(), Int64(words),
        grid_dim=max(1, min((words + _TPB - 1) // _TPB, _MAX_BLOCKS)), block_dim=_TPB)
    fold_x_store_into(ctx, dst_word, narrow.create_sub_buffer[DType.float32](0, words), words)  # (waits)
    _ = narrow^
