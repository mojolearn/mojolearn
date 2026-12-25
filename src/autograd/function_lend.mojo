# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SESSION'S DEVICE WORDS LENT TO A FUNCTION, AND A FUNCTION'S DEVICE ANSWER HELD BY THE SESSION (lane w880, 2026-12-25;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2): what a function node (autograd/function_node.mojo) does on a device
executor so that a chain of functions stays on the device.

LENT. An array the function reads in device memory (its schema's "device_read") is given as the record
core/dlpack_in.mojo makes of a caller's device tensor (`fn_lend_record`), under the word DEVICE_ARRAY_OWN: the call's
own admission takes it (core/function_call.mojo `_device_views`). Nothing is copied.

ONE QUEUE. The session's executor and the entry that reads a lent array run on one context
(sequence/seq_context.mojo `sequence_ctx`), so the entry's kernels are queued behind the work that writes the words and
nothing waits between them, and a Metal kernel reads a buffer of its own context. `fn_lends` is False for an executor on
another context, which then downloads.

HELD. The answer is a RESULT device field (core/device_result.mojo). The session keeps the RESULT; the executor names the
field's words as one of its buffers (`fn_adopt`: DeviceExec.adopt) and forgets them, after its queue drained, before the
RESULT is freed (`fn_disown`).

CARE: reached from function nodes only; every step once per array of one node. A host executor compiles none of it. No
state."""
from max.gpu.host import DeviceBuffer
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.ops import FP
from core.device_array_rule import DEVICE_ARRAY_OWN
from core.device_route import DEVICE_ARRAY_WORDS
from core.device_write import DEVICE_ARRAY_BIT
from core.member_dtypes import member_dtype_bytes
from core.member_route_rule import MEMBER_ROUTE_VENDOR

#: where a device record holds its extents and its byte strides (core/device_route.mojo DEVICE_ARRAY_WORDS)
comptime FN_LEND_EXTENTS = 6
comptime _STRIDES = 14


def fn_lend_word(dtype: Int) -> Int:
    """The dtype word of an array of MEMBER dtype `dtype` lent where it lies."""
    return dtype | DEVICE_ARRAY_BIT | DEVICE_ARRAY_OWN


def fn_lend_record(address: Int, dtype: Int, dims: List[Int]) -> List[Int64]:
    """The device record of the C-order array of `dims` at device `address` (this library's device 0)."""
    var words = List[Int64](length=DEVICE_ARRAY_WORDS, fill=Int64(0))
    words[0] = Int64(address)
    words[1] = Int64(dtype)
    words[2] = Int64(len(dims))
    words[3] = Int64(MEMBER_ROUTE_VENDOR)
    var step = member_dtype_bytes(dtype)
    for back in range(len(dims)):  # small-loop(one array's axes, last first: at most 8)
        var axis = len(dims) - 1 - back
        words[FN_LEND_EXTENTS + axis] = Int64(dims[axis])
        words[_STRIDES + axis] = Int64(step)
        step *= dims[axis]
    return words^


def fn_lends[E: Exec](ex: E) -> Bool:
    """Whether this executor's words may be lent (module note, ONE QUEUE): a device executor on the shared context."""
    comptime if E.IS_DEVICE:
        return rebind[DeviceExec](ex).pooled
    else:
        return False


def fn_adopt[E: Exec](mut ex: E, p: FP, n: Int) raises:
    """The n words of a RESULT's device field at p named as a buffer of the executor."""
    comptime if E.IS_DEVICE:
        rebind[DeviceExec](ex).adopt(p, n)


def fn_disown[E: Exec](mut ex: E, adopted: List[Int]) raises:
    """The fields' words at the addresses `adopted` forgotten by the executor, whose queue the caller drained."""
    comptime if E.IS_DEVICE:
        for k in range(len(adopted)):  # small-loop(one node's outputs that an operation could read: one or two)
            rebind[DeviceExec](ex).disown(FP(unsafe_from_address=adopted[k]))


def fn_fetch[E: Exec](mut ex: E, address: Int, dst: Int, nbytes: Int) raises:
    """A RESULT device field's `nbytes` bytes at device `address` into host memory at `dst`; waits inside. The one
    download of a field that a host-reading function or Session.function_value asks for."""
    comptime if E.IS_DEVICE:
        if nbytes <= 0:
            return
        var ctx = rebind[DeviceExec](ex).ctx.copy()
        var view = DeviceBuffer[DType.uint8](
            ctx, MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=address), nbytes, owning=False)
        ctx.enqueue_copy(dst_ptr=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst), src_buf=view)
        ex.sync()
        _ = view^  # a view: the RESULT owns the words
