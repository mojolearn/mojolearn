# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""INT32 WORDS HANDED ON IN A SLOT, read back on the reader's own context (lane w997, 2026-12-28; OPEN_WORK E2 (1):
"a tree's answer for another stage ... comes to host words and goes up again").

A neighbour search that leaves its answer on the device (cluster/space_tree_device.mojo THE ANSWER STAYS ON THE
DEVICE) writes it into slots of the fold store (core/fold_x_device.mojo), whose slots hold 4-byte words in float32
buffers. Float32 parts (distances, the manifold kit's float row numbers) are read by the reader's existing upload
(`fold_x_fill`: a negative address word). INT32 parts (a CSR's row starts and columns, a search's int32 row numbers)
are kept as their BITS in those words, and a stage whose kernels take int32 buffers reads them through
`handed_i32_fill`: one device-to-device copy of the slot into a float32 buffer of the reader's context, then one
launch that stores each word's bits into the reader's int32 buffer. No value is made: the kernel loads a word and
stores the same bits, so no float arithmetic touches it (a row number's bits are a subnormal float, which an
arithmetic operand could not be on every vendor).

COST: one launch over the words and one buffer of their size, on the device, in place of the download and the
upload of the same words that the host form makes. Nothing on the host but the launch.

LIFETIME: the float32 buffer is read by the launch through its address, so `handed_i32_fill` RETURNS it and the
caller names it after the wait that ends the launch (the form every buffer of a stage takes); the int32 buffer is
the caller's own.

UNSAFE OPERATIONS: none beyond the kernel arguments (a buffer's own pointer). The host form this stands beside
makes two address casts per array (the caller's `unsafe_ptr()` as an Int, the copy's pointer from it)."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fold_x_device import fold_x_fill

comptime HANDED_TPB = 256


def handed_words_kernel(words: MutPointer[Float32, MutAnyOrigin], dst: MutPointer[Int32, MutAnyOrigin], n: Int32):
    """Unit word: the bits of a slot's word as the int32 it was written from."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        dst.unsafe_store(i, bitcast[DType.int32](words.unsafe_load(i)))


def handed_i32_fill(ctx: DeviceContext, mut dst: DeviceBuffer[DType.int32], word: Int,
                    count: Int) raises -> DeviceBuffer[DType.float32]:
    """The first `count` >= 1 int32 words of the slot THE FOLD X WORD `word` (negative) names into `dst[0, count)`,
    enqueued on `ctx` (no wait: stream order; the slot was complete when its writer returned). Returns the float32
    buffer the launch reads: the caller names it after its next wait. `count` is at most 2**31 - 1 (one launch's
    word count)."""
    var held = ctx.enqueue_create_buffer[DType.float32](count if count > 0 else 1)
    if count > 0:
        fold_x_fill(ctx, held, word, count)
        ctx.enqueue_function[handed_words_kernel](
            held.unsafe_ptr(), dst.unsafe_ptr(), Int32(count), grid_dim=((count + HANDED_TPB - 1) // HANDED_TPB, 1, 1),
            block_dim=(HANDED_TPB, 1, 1))
    return held^
