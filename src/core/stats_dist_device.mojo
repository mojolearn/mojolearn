# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTRIBUTIONS' SUMMARIES ON A GPU COLUMN (lane w705b, 2026-12-23): the companion entry `stats_dist_device_v1` the
route row names on a GPU library (metricsfn/function_rows_special_tails.mojo), called by core/stats_dist_entry.mojo once
per answered array with the plan it made. The request is core/stats_dist_host.mojo's.

THE DEVICE WORK, core/special_tails_device.mojo's form: one upload of the plan and of each present operand's elements as
lent, ONE launch of `k_stats_dist[OP]` (grid-stride, one thread per element, `dist_element[OP]`, the host loop's step),
one download of the result. The code is a compile-time parameter of the kernel, chosen here once per call. No host step
touches an element. The core's process device context under the device-work lock; no state.
"""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.core_devctx_slot import CORE_DEVCTX_SLOT
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.device_write import land_words
from core.special_tails_device import _bytes_up, _operand_bytes
from core.special_tails_eval import TailsP, TP_N, TP_OUT_F32, ST_DIST_COUNT, ST_CONTINUOUS
from core.stats_dist_eval import dist_element, DIST_PLAN_WORDS, DK_STRIDE, DK_COUNT, DK_KURT
from core.stats_dist_host import STATS_DIST_RUN_ADDRESSES, STATS_DIST_RUN_INTS

comptime _TPB = 128
#: the grid's block bound (the kernel strides over the rest)
comptime _MAX_BLOCKS = 65535


def k_stats_dist[OP: Int](plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP, o5: TailsP,
                          dst: TailsP, n: Int64):
    """One element per thread, grid-stride: `dist_element[OP]`."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        dist_element[OP](plan, i, o0, o1, o2, o3, o4, o5, dst)
        i += stride


def _device_run[OP: Int](ctx: DeviceContext, aa: Int) raises:
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var plan_host = TailsP(unsafe_from_address=a[0])
    var n = Int(plan_host[TP_N])
    if n <= 0:
        return
    var plan = _bytes_up(ctx, a[0], DIST_PLAN_WORDS * 8)
    # driver work: the six operand slots, each held in its own var for the launch (AGENTS.md part 6)
    var b0 = _bytes_up(ctx, a[1], _operand_bytes(plan_host, a, 0))
    var b1 = _bytes_up(ctx, a[2], _operand_bytes(plan_host, a, 1))
    var b2 = _bytes_up(ctx, a[3], _operand_bytes(plan_host, a, 2))
    var b3 = _bytes_up(ctx, a[4], _operand_bytes(plan_host, a, 3))
    var b4 = _bytes_up(ctx, a[5], _operand_bytes(plan_host, a, 4))
    var b5 = _bytes_up(ctx, a[6], _operand_bytes(plan_host, a, 5))
    var out_bytes = n * (4 if Int(plan_host[TP_OUT_F32]) != 0 else 8)
    var dst = ctx.enqueue_create_buffer[DType.uint8](max(((out_bytes + 7) // 8) * 8, 8))
    var blocks = max(1, min(_MAX_BLOCKS, (n + _TPB - 1) // _TPB))
    ctx.enqueue_function[k_stats_dist[OP]](
        plan.unsafe_ptr().bitcast[UInt64](), b0.unsafe_ptr().bitcast[UInt64](), b1.unsafe_ptr().bitcast[UInt64](),
        b2.unsafe_ptr().bitcast[UInt64](), b3.unsafe_ptr().bitcast[UInt64](), b4.unsafe_ptr().bitcast[UInt64](),
        b5.unsafe_ptr().bitcast[UInt64](), dst.unsafe_ptr().bitcast[UInt64](), Int64(n),
        grid_dim=blocks, block_dim=_TPB,
    )
    var view = dst.create_sub_buffer[DType.uint8](0, out_bytes)
    land_words[DType.uint8](ctx, view, a[7], out_bytes, 0)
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


def _device_dispatch(operation: Int, aa: Int) raises:
    """The instantiated kernel of `operation` (one compare per code, once per call)."""
    var ctx = process_ctx[CORE_DEVCTX_SLOT]()
    comptime for d in range(ST_DIST_COUNT):
        comptime for k in range(DK_COUNT):
            # (lane w731) a discrete distribution has the moments only (core/stats_dist_eval.mojo)
            comptime if d < ST_CONTINUOUS or k <= DK_KURT:
                if operation == DK_STRIDE * d + k:
                    _device_run[DK_STRIDE * d + k](ctx, aa)
                    return
    raise Error("RuntimeError: mojolearn.stats distributions (device): unknown operation " + String(operation))


def stats_dist_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (core/device_work_lock.mojo): held around the body."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _stats_dist_device_body(operation, aa, na, np, result, context, sink)
    hold.give()
    return status


def _stats_dist_device_body(operation: Int, aa: Int, na: Int, np: Int, result: Int, context: Int,
                            sink: NativeDescriptorError) -> Int:
    try:
        if na != STATS_DIST_RUN_ADDRESSES or np != STATS_DIST_RUN_INTS or not aa or not result:
            raise Error("RuntimeError: mojolearn.stats distributions (device): the request layout differs")
        _device_dispatch(operation, aa)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = Int(TailsP(unsafe_from_address=a[0])[TP_N])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
