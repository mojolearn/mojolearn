# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column's parallel base and parallel IVF entries, reached natively (lane
calltable-parallel-archive, 2026-11-11).

A malformed request refuses. Then one case per operation through the typed callers of
core/parallel_entry_table.mojo, with literal expected values.

The cases are independent units and run across the native host worker pool.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from std.memory import bitcast
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.entry_table import EntryRef, entry_ref_word
from core.native_descriptor_call import native_descriptor_call
from core.parallel_entry_table import (
    PB_OPERATION_COUNT, PB_TOPK_MERGE_F32, PI_OPERATION_COUNT, parallel_fold_pair_f32, parallel_ivf_finalize,
    parallel_ivf_merge_shards, parallel_ivf_shard_plan, parallel_rebase_offsets_i32, parallel_topk_merge_f32,
)
from parallel.parallel_base_entry_host import parallel_base_host_v1
from ivf.parallel_ivf_entry_host import parallel_ivf_host_v1
from ivf.index_arrays_impl import ivf_finalize_distances_host

comptime PARALLEL_ARCHIVE_CASES = 6


def _base() -> EntryRef:
    return EntryRef(parallel_base_host_v1, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, PB_OPERATION_COUNT))


def _ivf() -> EntryRef:
    return EntryRef(parallel_ivf_host_v1, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, PI_OPERATION_COUNT))


def _refuses(problem: Error, text: String) raises:
    require(text in String(problem), "unexpected refusal: " + String(problem))


def malformed_request() raises:
    """A request whose spans do not match its operation refuses before any word is read."""
    var dst: List[Float32] = [1.0]
    try:
        var addrs: List[Int] = [Int(dst.unsafe_ptr())]
        var ints: List[Int] = [1]
        _ = native_descriptor_call(parallel_base_host_v1, PB_TOPK_MERGE_F32, addrs, ints, List[Float64]())
        raise Error("a malformed request did not refuse")
    except problem:
        _refuses(problem, "request spans differ")
    _ = dst


def case_fold_pair() raises:
    var dst: List[Float32] = [1.0, 2.0, -0.5]
    var src: List[Float32] = [0.5, -2.0, 0.25]
    _ = parallel_fold_pair_f32(_base(), Int(dst.unsafe_ptr()), Int(src.unsafe_ptr()), 3)
    require(dst[0] == 1.5 and dst[1] == 0.0 and dst[2] == -0.25, "fold_pair_f32 values")
    _ = src


def case_rebase_offsets() raises:
    var raw: List[Int32] = [0, 2, 5, 0, 3]
    var lens: List[Int64] = [3, 2]
    var out: List[Int32] = [-1, -1, -1, -1]
    _ = parallel_rebase_offsets_i32(_base(), Int(raw.unsafe_ptr()), 5, Int(lens.unsafe_ptr()), 2, 4,
                                    Int(out.unsafe_ptr()))
    require(out[0] == 0 and out[1] == 2 and out[2] == 5 and out[3] == 8, "rebased offsets")
    try:
        _ = parallel_rebase_offsets_i32(_base(), Int(raw.unsafe_ptr()), 5, Int(lens.unsafe_ptr()), 2, 3,
                                        Int(out.unsafe_ptr()))
        raise Error("disagreeing sizes did not refuse")
    except problem:
        _refuses(problem, "part lengths disagree")
    _ = out  # the second call takes its address
    _ = raw
    _ = lens


def case_topk_merge() raises:
    # Two reference shards of one query row, width 2: shard 0 rows [0, 2), shard 1 rows [2, 4).
    var d0: List[Float32] = [0.5, 0.1]
    var i0: List[Int64] = [0, 1]
    var d1: List[Float32] = [0.3, 0.9]
    var i1: List[Int64] = [1, 0]
    var table: List[Int64] = [Int64(Int(d0.unsafe_ptr())), Int64(Int(i0.unsafe_ptr())), 0, 2, 2,
                              Int64(Int(d1.unsafe_ptr())), Int64(Int(i1.unsafe_ptr())), 2, 4, 2]
    var od: List[UInt32] = [0, 0]
    var oi: List[UInt32] = [9, 9]
    var rc = parallel_topk_merge_f32(_base(), Int(table.unsafe_ptr()), 2, 1, 2, Int(od.unsafe_ptr()),
                                     Int(oi.unsafe_ptr()))
    require(rc == 0, "top-k merge status " + String(rc))
    require(bitcast[DType.float32](od[0]) == 0.1 and bitcast[DType.float32](od[1]) == 0.3, "top-k distances")
    require(oi[0] == 1 and oi[1] == 3, "top-k global indices")
    _ = d0
    _ = i0
    _ = d1
    _ = i1
    _ = table


def case_ivf_shard_plan() raises:
    var ind: List[Int32] = [2, 0, 3, 1]
    var offs: List[Int32] = [0, 2, 4]
    var soff = List[Int32](length=6, fill=-1)
    var loc = List[Int32](length=4, fill=-1)
    var mp = List[Int32](length=4, fill=-1)
    var status = parallel_ivf_shard_plan(_ivf(), Int(ind.unsafe_ptr()), Int(offs.unsafe_ptr()),
                                         Int(soff.unsafe_ptr()), Int(loc.unsafe_ptr()), Int(mp.unsafe_ptr()), 4, 2, 2)
    require(status == 0, "shard plan status " + String(status))
    require(soff[0] == 0 and soff[1] == 2 and soff[2] == 2 and soff[3] == 0 and soff[4] == 0 and soff[5] == 2,
            "shard offsets")
    require(loc[0] == 1 and loc[1] == 0 and loc[2] == 1 and loc[3] == 0, "local ids")
    require(mp[0] == 0 and mp[1] == 2 and mp[2] == 1 and mp[3] == 3, "shard id maps")
    var dup: List[Int32] = [0, 0, 3, 1]
    require(parallel_ivf_shard_plan(_ivf(), Int(dup.unsafe_ptr()), Int(offs.unsafe_ptr()), Int(soff.unsafe_ptr()),
                                    Int(loc.unsafe_ptr()), Int(mp.unsafe_ptr()), 4, 2, 2) == 1,
            "a repeated id is not a permutation")
    _ = soff  # written through their addresses by the call above
    _ = loc
    _ = mp
    _ = ind
    _ = offs
    _ = dup


def case_ivf_merge() raises:
    var od: List[Float32] = [-1.0, -1.0]
    var oi: List[Int32] = [-9, -9]
    var oc: List[Int32] = [-9]
    var sd: List[Float32] = [0.4, 0.2]
    var si: List[Int32] = [0, 1]
    var sc: List[Int32] = [2]
    var sm: List[Int32] = [7, 5]
    var addrs: List[Int] = [Int(od.unsafe_ptr()), Int(oi.unsafe_ptr()), Int(oc.unsafe_ptr()),
                            Int(sd.unsafe_ptr()), Int(si.unsafe_ptr()), Int(sc.unsafe_ptr()), Int(sm.unsafe_ptr())]
    var ints: List[Int] = [1, 1, 2, 2]
    var status = parallel_ivf_merge_shards(_ivf(), addrs, ints)
    require(status == 0, "ivf merge status " + String(status))
    require(od[0] == 0.2 and od[1] == 0.4 and oi[0] == 5 and oi[1] == 7 and oc[0] == 2, "ivf merged row")
    _ = sd
    _ = si
    _ = sc
    _ = sm


def case_ivf_finalize() raises:
    var values: List[Float32] = [4.0, 9.0, 0.25]
    var expected: List[Float32] = [4.0, 9.0, 0.25]
    ivf_finalize_distances_host(Int(expected.unsafe_ptr()), 3, 1)
    _ = parallel_ivf_finalize(_ivf(), Int(values.unsafe_ptr()), 3, 1)
    for i in range(3):  # small-loop(three words)
        require(values[i] == expected[i], "finalized distance " + String(i))
    try:
        _ = parallel_ivf_finalize(_ivf(), Int(values.unsafe_ptr()), -1, 1)
        raise Error("a negative count did not refuse")
    except problem:
        _refuses(problem, "nonnegative")
    _ = values  # the refused call takes its address


def run_case(unit: Int) raises:
    if unit == 0:
        case_fold_pair()
    elif unit == 1:
        case_rebase_offsets()
    elif unit == 2:
        case_topk_merge()
    elif unit == 3:
        case_ivf_shard_plan()
    elif unit == 4:
        case_ivf_merge()
    else:
        case_ivf_finalize()


def test_entry_cases() raises:
    malformed_request()
    check_cases("parallel_archive_entry", PARALLEL_ARCHIVE_CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
