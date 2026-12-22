# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PUBLISHING PASS ON THE DEVICE (core/nan_canon.mojo's one NaN word, over float32 words that stay in device memory):
a Program's float32 output in the caller's or the core's device array (autograd/program_device_execution.mojo) and a
caller's device tensor nn.init writes in place (training/nn_init_run.mojo). Lane w701a: moved unchanged out of
autograd/program_device_execution.mojo, so the training functions reach the one kernel without the session registry.
CARE: one launch per output per call, of `identical` libraries only (each caller asks NAN_CANON_ON at compile time)."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.nan_canon import NAN_CANON_BITS

comptime _NAN_TPB = 256
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]


def _nan_word_kernel(words: _U32P, count: Int64):
    """THE PUBLISHING PASS (core/nan_canon.mojo) over a float32 output in the CALLER'S device array: a word whose bits
    are a NaN of any payload becomes 0x7FC00000; every other word is untouched. An integer test and an integer store,
    so no float arithmetic touches the word (NVIDIA rewrites any NaN an arithmetic op returns to 0x7FFFFFFF)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    var w = words.unsafe_load(i)
    if (w & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
        words.unsafe_store(i, NAN_CANON_BITS)


def device_nan_words(ctx: DeviceContext, address: Int, count: Int) raises:
    """`_nan_word_kernel` over `count` float32 words at device `address`, enqueued on `ctx` (in its queue order: after
    the copy that wrote them). One thread a word; nothing for `count` <= 0. The one launch of the kernel (its native
    check: checks/native_tests/publish_nan_words.mojo)."""
    if count <= 0:
        return
    ctx.enqueue_function[_nan_word_kernel](
        _U32P(unsafe_from_address=address), Int64(count),
        grid_dim=((count + _NAN_TPB - 1) // _NAN_TPB, 1, 1), block_dim=(_NAN_TPB, 1, 1),
    )
