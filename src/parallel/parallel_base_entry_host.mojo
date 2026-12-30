# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column's entry of the parallel base operations
(layouts core/parallel_entry_table.mojo, family PARALLEL_TABLE_BASE; lane
calltable-parallel-archive, 2026-11-11): the ordered fold, the offset rebase
and the shard top-k merge. The cross-vendor members
(training/cross_vendor_trainer_member.mojo) name it.
"""
from core.hotpath_impl_rows import ordered_fold_f32
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.parallel_entry_table import PARALLEL_TABLE_BASE, PB_ORDERED_FOLD_F32, PB_REBASE_OFFSETS, parallel_check_spans
from parallel.array_helpers_run import shard_topk_merge_f32_host_run
from model_selection.msel_host_run import msel_rebase_offsets_i32_host_run


def parallel_base_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        parallel_check_spans(PARALLEL_TABLE_BASE, operation, aa, na, pp, np, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var r = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        if operation == PB_ORDERED_FOLD_F32:
            r[] = ordered_fold_f32(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=1], p[unsafe_offset=0])
        elif operation == PB_REBASE_OFFSETS:
            msel_rebase_offsets_i32_host_run(a[unsafe_offset=0], p[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=1], p[unsafe_offset=2], a[unsafe_offset=2])
            r[] = 0
        else:
            r[] = shard_topk_merge_f32_host_run(a[unsafe_offset=0], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], a[unsafe_offset=1], a[unsafe_offset=2])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
