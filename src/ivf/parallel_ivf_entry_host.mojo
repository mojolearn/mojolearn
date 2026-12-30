# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column's entry of the parallel IVF operations
(layouts core/parallel_entry_table.mojo, family PARALLEL_TABLE_IVF; lane
calltable-parallel-archive, 2026-11-11): the shard plan, the shard merge and the distances' finalization.
Its caller is the check parallel_archive_entry; the several-device index (parallel/parallel_devices_kept.mojo) calls
the same host bodies directly.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.parallel_entry_table import PARALLEL_TABLE_IVF, PI_SHARD_PLAN, PI_MERGE_SHARDS, parallel_check_spans
from ivf.ivf_index_arrays_run import ivf_merge_shards_host_run, ivf_shard_plan_host_run
from ivf.index_arrays_impl import ivf_finalize_distances_host


def parallel_ivf_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        parallel_check_spans(PARALLEL_TABLE_IVF, operation, aa, na, pp, np, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var r = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        if operation == PI_SHARD_PLAN:
            r[] = ivf_shard_plan_host_run(a[0], a[1], a[2], a[3], a[4], p[0], p[1], p[2])
        elif operation == PI_MERGE_SHARDS:
            r[] = ivf_merge_shards_host_run(aa, pp)
        else:
            if p[0] < 0:
                raise Error("distance count must be nonnegative")
            ivf_finalize_distances_host(a[0], p[0], p[1])
            r[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
