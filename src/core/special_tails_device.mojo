# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PUBLIC TAIL FUNCTIONS ON A GPU COLUMN (lane w530-t2, 2026-12-20): the companion entry
`special_tails_device_v1` the route row names on a GPU library (metricsfn/function_rows_special_tails.mojo), called once per
public call by core/special_tails_entry.mojo with the plan it made. The request is core/special_tails_host.mojo's.

THE DEVICE WORK. One upload of the plan (TAILS_PLAN_WORDS words) and of each present operand's elements as lent (its
bytes: a broadcast operand is never expanded), ONE launch of `k_special_tails[OP]` (grid-stride, one thread per
element, each element the one element step `tails_element[OP]` that the host loop calls, the binary64 words in the
device's double unit on NVIDIA and AMD and in the soft binary64 of core/soft_f64.mojo on Apple), one download of the
result's bytes. The operation is a compile-time parameter of the kernel (one formula per kernel: AGENTS.md part 6,
Apple's shader compiler and run-time formula codes), chosen here once per call. No host step touches an element.

The core's process device context (core/core_devctx_slot.mojo CORE_DEVCTX_SLOT) under the device-work lock
(core/device_work_lock.mojo, re-entrant: the function call already holds it). No state: a second binary compiling
this file holds nothing.
"""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.core_devctx_slot import CORE_DEVCTX_SLOT
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.special_tails_eval import (
    TailsP, tails_element, dist_discrete, TAILS_PLAN_WORDS, TP_N, TP_OUT_F32, TP_OPS, TP_OP_WORDS, TP_MODE,
    TP_DTYPE, TP_COUNT, TM_ABSENT, TD_F32, ST_SPECIAL_COUNT, ST_DIST_BASE, ST_DIST_COUNT, ST_METHOD_COUNT,
    ST_ISF, ST_LOGCDF,
)
from core.special_tails_host import SPECIAL_TAILS_RUN_ADDRESSES, SPECIAL_TAILS_RUN_INTS
from core.device_write import land_words

comptime _TPB = 128
#: the grid's block bound (the kernel strides over the rest)
comptime _MAX_BLOCKS = 65535


def k_special_tails[OP: Int](plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP,
                             o5: TailsP, dst: TailsP, n: Int64):
    """One element per thread, grid-stride: `tails_element[OP]`."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        tails_element[OP](plan, i, o0, o1, o2, o3, o4, o5, dst)
        i += stride


def _bytes_up(ctx: DeviceContext, address: Int, nbytes: Int) raises -> DeviceBuffer[DType.uint8]:
    """`nbytes` host bytes at `address` in a new device buffer of a whole number of 64-bit words."""
    var buf = ctx.enqueue_create_buffer[DType.uint8](max(((nbytes + 7) // 8) * 8, 8))
    if nbytes > 0:
        var view = buf.create_sub_buffer[DType.uint8](0, nbytes)
        ctx.enqueue_copy(dst_buf=view, src_ptr=MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=address))
        _ = view^
    return buf^


@always_inline
def _operand_bytes(plan_host: TailsP, aa: MutPointer[Int, MutUntrackedOrigin], k: Int) -> Int:
    """Operand k's lent bytes (0 when absent)."""
    var base = TP_OPS + k * TP_OP_WORDS
    if Int(plan_host[base + TP_MODE]) == TM_ABSENT or aa[1 + k] == 0:
        return 0
    var item = 4 if Int(plan_host[base + TP_DTYPE]) == TD_F32 else 8
    return Int(plan_host[base + TP_COUNT]) * item


def _device_run[OP: Int](ctx: DeviceContext, aa: Int, out_word: Int) raises:
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var plan_host = TailsP(unsafe_from_address=a[0])
    var n = Int(plan_host[TP_N])
    if n <= 0:
        return
    var plan = _bytes_up(ctx, a[0], TAILS_PLAN_WORDS * 8)
    # driver work: the six operand slots, each held in its own var for the launch (AGENTS.md part 6); the sixth is lent
    # by ncf alone (one empty word otherwise)
    var b5 = _bytes_up(ctx, a[6], _operand_bytes(plan_host, a, 5))
    var b0 = _bytes_up(ctx, a[1], _operand_bytes(plan_host, a, 0))
    var b1 = _bytes_up(ctx, a[2], _operand_bytes(plan_host, a, 1))
    var b2 = _bytes_up(ctx, a[3], _operand_bytes(plan_host, a, 2))
    var b3 = _bytes_up(ctx, a[4], _operand_bytes(plan_host, a, 3))
    var b4 = _bytes_up(ctx, a[5], _operand_bytes(plan_host, a, 4))
    var out_bytes = n * (4 if Int(plan_host[TP_OUT_F32]) != 0 else 8)
    var dst = ctx.enqueue_create_buffer[DType.uint8](max(((out_bytes + 7) // 8) * 8, 8))
    var blocks = max(1, min(_MAX_BLOCKS, (n + _TPB - 1) // _TPB))
    ctx.enqueue_function[k_special_tails[OP]](
        plan.unsafe_ptr().bitcast[UInt64](), b0.unsafe_ptr().bitcast[UInt64](), b1.unsafe_ptr().bitcast[UInt64](),
        b2.unsafe_ptr().bitcast[UInt64](), b3.unsafe_ptr().bitcast[UInt64](), b4.unsafe_ptr().bitcast[UInt64](),
        b5.unsafe_ptr().bitcast[UInt64](), dst.unsafe_ptr().bitcast[UInt64](), Int64(n),
        grid_dim=blocks, block_dim=_TPB,
    )
    var view = dst.create_sub_buffer[DType.uint8](0, out_bytes)
    # (lane w701b: down into host memory, or device to device into a caller's device `out`)
    land_words[DType.uint8](ctx, view, a[7], out_bytes, out_word)
    ctx.synchronize()
    # the buffers the launch and the copy read, named past the wait (AGENTS.md part 6)
    _ = view^
    _ = dst^
    _ = plan^
    _ = b0^
    _ = b1^
    _ = b2^
    _ = b3^
    _ = b4^
    _ = b5^


def _device_dispatch(operation: Int, aa: Int, out_word: Int) raises:
    """The instantiated kernel of `operation` (one compare per code, once per call)."""
    var ctx = process_ctx[CORE_DEVCTX_SLOT]()
    comptime for k in range(ST_SPECIAL_COUNT):
        if operation == k:
            _device_run[k](ctx, aa, out_word)
            return
    comptime for d in range(ST_DIST_COUNT):
        comptime for m in range(ST_METHOD_COUNT):
            # (lane w731) the discrete distributions have no isf, logcdf or logsf (special_tails_eval `disc_method`)
            comptime if not dist_discrete(d) or (m != ST_ISF and m < ST_LOGCDF):
                if operation == ST_DIST_BASE + 8 * d + m:
                    _device_run[ST_DIST_BASE + 8 * d + m](ctx, aa, out_word)
                    return
    raise Error("RuntimeError: mojolearn.special tails (device): unknown operation " + String(operation))


def special_tails_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (core/device_work_lock.mojo): held around the body."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _special_tails_device_body(operation, aa, na, pp, np, result, context, sink)
    hold.give()
    return status


def _special_tails_device_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int, context: Int,
                               sink: NativeDescriptorError) -> Int:
    try:
        if na != SPECIAL_TAILS_RUN_ADDRESSES or np != SPECIAL_TAILS_RUN_INTS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn.special tails (device): the request layout differs")
        _device_dispatch(operation, aa, MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[1])
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = Int(TailsP(unsafe_from_address=a[0])[TP_N])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
