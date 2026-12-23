# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PUBLISHING PASS ON THE DEVICE (core/nan_canon.mojo's one NaN word a float format, over words that stay in device
memory): a Program's float32 output in the caller's or the core's device array (autograd/program_device_execution.mojo)
and a caller's device tensor a function writes in place (core/device_write.mojo: float32 or float64 words, a complex64 as
its float32 halves). Lane w701a: moved unchanged out of autograd/program_device_execution.mojo, so the functions reach
the one kernel without the session registry; lane w701b: the word's type a compile-time parameter (float64 results).
CARE: one launch per output per call, of `identical` libraries only (each caller asks NAN_CANON_ON at compile time)."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.nan_canon import NAN_CANON_BITS, NAN_CANON_BITS64

comptime _NAN_TPB = 256


def _nan_word_kernel[U: DType](words: MutPointer[Scalar[U], MutAnyOrigin], count: Int64):
    """THE PUBLISHING PASS (core/nan_canon.mojo) over an output in device memory, one float word a thread (U uint32: the
    bits of a float32; uint64: of a float64): a word whose bits are a NaN of any payload becomes 0x7FC00000 /
    0x7FF8000000000000; every other word is untouched. An integer test and an integer store, so no float arithmetic
    touches the word (NVIDIA rewrites any NaN an arithmetic op returns to 0x7FFFFFFF; an Apple GPU has no float64)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    var w = words.unsafe_load(i)
    comptime if U == DType.uint64:
        if (w & Scalar[U](0x7FFFFFFFFFFFFFFF)) > Scalar[U](0x7FF0000000000000):
            words.unsafe_store(i, rebind[Scalar[U]](NAN_CANON_BITS64))
    else:
        if (w & Scalar[U](0x7FFFFFFF)) > Scalar[U](0x7F800000):
            words.unsafe_store(i, rebind[Scalar[U]](NAN_CANON_BITS))


def device_nan_words[U: DType = DType.uint32](ctx: DeviceContext, address: Int, count: Int) raises:
    """`_nan_word_kernel` over `count` float words (U uint32: float32; uint64: float64) at device `address`, enqueued on
    `ctx` (in its queue order: after the work that wrote them). One thread a word; nothing for `count` <= 0. The one
    launch of the kernel (its native check: checks/native_tests/publish_nan_words.mojo)."""
    if count <= 0:
        return
    ctx.enqueue_function[_nan_word_kernel[U]](
        MutPointer[Scalar[U], MutAnyOrigin](unsafe_from_address=address), Int64(count),
        grid_dim=((count + _NAN_TPB - 1) // _NAN_TPB, 1, 1), block_dim=(_NAN_TPB, 1, 1),
    )
