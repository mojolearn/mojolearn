# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The x_prep transport entry of the CPU column (x_prep/transport_host.mojo `x_prep_transport_host_v1`).

An arity mismatch and an unknown operation refuse. Then one case per transport
operation of core/transport_abi.mojo through `xp_transport_call`: XP_RUN runs
(an empty program returns its stage count; null buffers refuse with the
entry's text), and every device-only operation refuses. The device column's
operations are exercised by the preprocessing tests on a GPU column.

The cases are independent units: on the host column they run across the
native host worker pool; on a device column they run one after another.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.entry_table import EntryRef, entry_ref_word
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.prep_entry_table import xp_transport_call
from core.transport_abi import (
    XP_OP_COUNT, XP_RUN, XP_RUN_SCRATCH, XP_RUN_OUT, XP_RUN_RANGES, XP_DEV_PUT, XP_DEV_FREE, XP_DEV_TAKE_ROWS,
)
from x_prep.transport_host import x_prep_transport_host_v1

comptime PREP_TABLE_CASES = 8


def _entry() -> EntryRef:
    return EntryRef(x_prep_transport_host_v1, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, XP_OP_COUNT))


def _refuses(problem: Error, text: String) raises:
    require(text in String(problem), "unexpected refusal: " + String(problem))


def malformed_requests() raises:
    try:
        _ = xp_transport_call(_entry(), XP_RUN, List[Int](), [0, 0])
        raise Error("a wrong arity did not refuse")
    except problem:
        _refuses(problem, "takes 2 addresses")
    try:
        _ = xp_transport_call(_entry(), XP_OP_COUNT, List[Int](), List[Int]())
        raise Error("an unknown operation did not refuse")
    except problem:
        _refuses(problem, "unknown operation")


def _device_refuses(op: Int, na: Int, ni: Int) raises:
    var a = List[Int](length=na, fill=0)
    var i = List[Int](length=ni, fill=0)
    try:
        _ = xp_transport_call(_entry(), op, a, i)
    except problem:
        _refuses(problem, "host binding has no device operation")
        return
    raise Error("the CPU entry ran device operation " + String(op))


def run_case(unit: Int) raises:
    if unit == 0:
        # An empty program on a one-word arena: nothing runs, the stage count returns.
        var arena: List[Float32] = [7.0]
        var program = List[Int32](length=16, fill=0)
        var addresses: List[Int] = [Int(arena.unsafe_ptr()), Int(program.unsafe_ptr())]
        require(xp_transport_call(_entry(), XP_RUN, addresses, [1, 0]) == 0, "empty program")
        require(arena[0] == 7.0, "empty program left the arena")
        _ = program
    elif unit == 1:
        try:
            _ = xp_transport_call(_entry(), XP_RUN, [0, 0], [1, 0])
            raise Error("null program buffers did not refuse")
        except problem:
            _refuses(problem, "x_prep: invalid program buffers")
    elif unit == 2:
        _device_refuses(XP_RUN_SCRATCH, 2, 3)
    elif unit == 3:
        _device_refuses(XP_RUN_OUT, 3, 4)
    elif unit == 4:
        _device_refuses(XP_RUN_RANGES, 5, 6)
    elif unit == 5:
        _device_refuses(XP_DEV_PUT, 1, 1)
    elif unit == 6:
        _device_refuses(XP_DEV_FREE, 0, 1)
    elif unit == 7:
        _device_refuses(XP_DEV_TAKE_ROWS, 1, 3)


def _cases_in_order() raises:
    var failed = 0
    for unit in range(PREP_TABLE_CASES):  # driver-loop: cases share one device context
        try:
            run_case(unit)
        except problem:
            failed += 1
            print("FAIL prep entry table case", unit, String(problem))
    require(failed == 0, "prep entry table cases failed: " + String(failed))


def test_transport_entry() raises:
    """The malformed requests, then the cases: across the host cores on the host column, one after another on a
    device column."""
    malformed_requests()
    comptime if TARGET_COLUMN == COLUMN_CPU:
        check_cases("case", PREP_TABLE_CASES, run_case)
    else:
        _cases_in_order()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
