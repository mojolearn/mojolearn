# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The GPU column's entry of the parallel base operations
(layouts core/parallel_entry_table.mojo, family PARALLEL_TABLE_BASE; lane
calltable-parallel-archive, 2026-11-11): the ordered fold and the offset
rebase.
The cross-vendor members (training/cross_vendor_trainer_member.mojo) name it.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.parallel_entry_table import PARALLEL_TABLE_BASE, PB_ORDERED_FOLD_F32, parallel_check_spans
from core.hotpath_device_run import ordered_fold_f32_device_run
from model_selection.msel_device_run import msel_rebase_offsets_i32_device_run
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
        else:  # PB_REBASE_OFFSETS (`parallel_check_spans` refused any other id)
            msel_rebase_offsets_i32_device_run(a[unsafe_offset=0], p[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=1], p[unsafe_offset=2], a[unsafe_offset=2])
            r[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
