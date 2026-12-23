# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CALLER'S DEVICE ARRAY WRITTEN BY A FUNCTION (lane w701b): the one path from the device buffer a function's kernels
filled into the memory its caller gave: mojolearn.nn.init's tensor (lane w701a, training/nn_init_run.mojo) and the
`out=` of mojolearn.special (its tails included), mojolearn.fft and spatial.distance. clip_grad_norm_'s gradients, read
AND written, keep the clip's own device body (training/estimator.mojo `identical_clip_grad_norm_device`) under the same
admission and the same publishing pass.

WHO GIVES ONE. A function opts in by its schema: an "inplace" array marked `"device_write": true`
(core/function_call.mojo FunctionArraySpec.device_write). `_device_views` there admits a CUDA / ROCm DLPack tensor for
such an array only (this library's vendor, device 0: core/device_array_rule.mojo; writable, a dtype the array takes as
given, C order), and the entry finds DEVICE_ARRAY_BIT in the array's dtype word: its address is then device memory.
Every other array and function refuses a device tensor in words. A CPU library never sees one.

WHAT IS WRITTEN. The words a host array would have received, bit for bit: in `identical` the publishing pass
(core/nan_canon.mojo's one NaN word) runs on the device before the copy, where a host array's runs on the host after it.
Device to device; nothing crosses the host. The caller synchronizes its context once, after its last copy, and names the
source buffer after that (AGENTS.md part 6).

CARE: once per array per call. One bit test for a host array (`land_words`); no launch, copy or allocation is added to
it. No state: a second binary compiling this file holds nothing."""
from std.sys.info import size_of
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_nan_words import device_nan_words
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_C64
from core.nan_canon import NAN_CANON_ON

#: capi MOJOLEARN_LAYOUT_DEVICE in an array's dtype word (core/member_host_door.mojo MEMBER_LAYOUT_DEVICE, restated so a
#: function's entry imports no member layer): the array's address is device memory
comptime DEVICE_ARRAY_BIT = 16384


@always_inline
def on_device(dtype_word: Int) -> Bool:
    """Whether an array's dtype word says its address is device memory."""
    return (dtype_word & DEVICE_ARRAY_BIT) != 0


@always_inline
def publish_device_f32(ctx: DeviceContext, address: Int, count: Int) raises:
    """THE PUBLISHING PASS over `count` float32 words in device memory at `address`, enqueued on `ctx` after the work that
    wrote them, before the copy that hands them to a caller: an optimizer's stepped parameters (lane w703c; a gradient's
    clip and a function's `out=` before it). A computed NaN is then the ONE NaN word whichever device made it, as the CPU
    column's pass over the same parameters writes it (training/optim_member.mojo `_publish_host_params`). One launch per
    published buffer, once per step that publishes it (a step whose parameters stay in the optimizer's slot, after
    params_to_device, publishes at params_to_host instead); nothing in a `fast` library."""
    comptime if NAN_CANON_ON:
        device_nan_words(ctx, address, count)


def device_write[D: DType](ctx: DeviceContext, mut words: DeviceBuffer[D], address: Int, count: Int,
                           dtype: Int) raises:
    """The `count` elements of `words` (of storage type D, holding member dtype `dtype`: float32, float64, or complex64
    as its float32 halves) published and copied into device memory at `address`, both enqueued on `ctx`. `words` holds
    exactly `count` elements. Nothing for `count` <= 0."""
    if count <= 0:
        return
    comptime if NAN_CANON_ON:
        var bytes = count * size_of[Scalar[D]]()
        if dtype == MEMBER_F64:
            device_nan_words[DType.uint64](ctx, Int(words.unsafe_ptr()), bytes // 8)
        elif dtype == MEMBER_F32 or dtype == MEMBER_C64:
            device_nan_words(ctx, Int(words.unsafe_ptr()), bytes // 4)
    var theirs = DeviceBuffer[D](ctx, MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=address), count,
                                 owning=False)
    ctx.enqueue_copy(dst_buf=theirs, src_buf=words)
    _ = theirs^  # a view: the memory is the caller's, alive until the function call returns


def land_words[D: DType](ctx: DeviceContext, mut words: DeviceBuffer[D], address: Int, count: Int,
                         dtype_word: Int) raises:
    """A function's finished output handed to its caller, enqueued on `ctx`: `device_write` when `dtype_word` says the
    address is device memory, else the one download into host memory (the host publishing pass runs over it after the
    call, core/function_call.mojo `_held_write_back`)."""
    if on_device(dtype_word):
        device_write[D](ctx, words, address, count, dtype_word & ~DEVICE_ARRAY_BIT)
        return
    ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=address), src_buf=words)
