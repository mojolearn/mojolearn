# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column's parallel base entry, reached natively (lane
calltable-parallel-archive, 2026-11-11).

A malformed request refuses. Then one case per operation through the typed callers of
core/parallel_entry_table.mojo, with literal expected values.

The cases are independent units and run across the native host worker pool.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.entry_table import EntryRef, entry_ref_word
from core.native_descriptor_call import native_descriptor_call
from core.parallel_entry_table import (
    PB_OPERATION_COUNT, PB_REBASE_OFFSETS, parallel_fold_pair_f32, parallel_rebase_offsets_i32,
)
from parallel.parallel_base_entry_host import parallel_base_host_v1

comptime PARALLEL_ARCHIVE_CASES = 2


def _base() -> EntryRef:
    return EntryRef(parallel_base_host_v1, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, PB_OPERATION_COUNT))


def _refuses(problem: Error, text: String) raises:
    require(text in String(problem), "unexpected refusal: " + String(problem))


def malformed_request() raises:
    """A request whose spans do not match its operation refuses before any word is read."""
    var dst: List[Float32] = [1.0]
    try:
        var addrs: List[Int] = [Int(dst.unsafe_ptr())]
        var ints: List[Int] = [1]
        _ = native_descriptor_call(parallel_base_host_v1, PB_REBASE_OFFSETS, addrs, ints, List[Float64]())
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


def run_case(unit: Int) raises:
    if unit == 0:
        case_fold_pair()
    else:
        case_rebase_offsets()


def test_entry_cases() raises:
    malformed_request()
    check_cases("parallel_archive_entry", PARALLEL_ARCHIVE_CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
