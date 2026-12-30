# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The GPU column's entry of the parallel base operations
(layouts core/parallel_entry_table.mojo, family PARALLEL_TABLE_BASE; lane
calltable-parallel-archive, 2026-11-11): the ordered fold, the offset
rebase and the shard top-k merge, each with its switch and host fallback.
The cross-vendor members (training/cross_vendor_trainer_member.mojo) name it.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.parallel_entry_table import PARALLEL_TABLE_BASE, PB_ORDERED_FOLD_F32, PB_REBASE_OFFSETS, parallel_check_spans
from parallel.shard_merge_device import device_shard_topk_merge_f32
from core.hotpath_device_run import ordered_fold_f32_device_run
from model_selection.msel_device_run import msel_rebase_offsets_i32_device_run

# CORE_DEVCTX_SLOT (the process DeviceContext slot's name): core/core_devctx_slot.mojo (lane untangle3, moved
# unchanged: the series family names it too), imported back
from core.core_devctx_slot import CORE_DEVCTX_SLOT


def shard_topk_merge_f32_device_run(ta: Int, s_count: Int, nq: Int, kk: Int, od: Int, oi: Int) raises -> Int:
    """`shard_topk_merge_f32` (bindings/array_helpers.mojo's contract: 0, 1
    a local id outside its shard, 2 fewer than k candidates) on the device
    (lane cpu4-python, core/shard_merge_device.mojo); the host loop is the
    core host image's (`shard_topk_merge_f32_host_run`). Moved here from the
    former Python door of `_mojolearn` unchanged."""
    if s_count < 1 or nq < 0 or kk < 1:
        raise Error("shard_topk_merge_f32: bad dimensions")
    if nq == 0:
        return 0
    if ta == 0 or od == 0 or oi == 0:
        raise Error("shard_topk_merge_f32: null buffer address")
    var tp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ta)
    var ctx = process_ctx[CORE_DEVCTX_SLOT]()
    return device_shard_topk_merge_f32(ctx, tp, s_count, nq, kk, od, oi)


from core.device_work_lock import DeviceWorkHold, device_work_entry


def parallel_base_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter
    (the calling thread's plan root's lock; rank workers open their own contexts and take nothing)."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _parallel_base_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _parallel_base_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        parallel_check_spans(PARALLEL_TABLE_BASE, operation, aa, na, pp, np, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var r = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        if operation == PB_ORDERED_FOLD_F32:
            r[] = ordered_fold_f32_device_run(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=1], p[unsafe_offset=0])
        elif operation == PB_REBASE_OFFSETS:
            msel_rebase_offsets_i32_device_run(a[unsafe_offset=0], p[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=1], p[unsafe_offset=2], a[unsafe_offset=2])
            r[] = 0
        else:
            r[] = shard_topk_merge_f32_device_run(a[unsafe_offset=0], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], a[unsafe_offset=1], a[unsafe_offset=2])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
