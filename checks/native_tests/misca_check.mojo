# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Lane misc-a's pure steps (2026-12-07), against values worked by hand (no expected number comes from Mojolearn):

  * the group order of permutation_test_score's permuted targets (core/msel_group_order.mojo): codes
    [1, 0, 2, 1, 0, 1] -> groups 0: rows 1, 4; 1: rows 0, 3, 5; 2: row 2. A stable sort by code gives the order
    [1, 4, 0, 3, 5, 2], the offsets [0, 2, 5, 6] and the inverse (each row's position) [2, 0, 5, 3, 1, 4];
  * a whole file's bytes as the host model functions read a saved model (core/host_file_read.mojo): the bytes written
    are the bytes read, and a path that does not exist is refused in Python's open() words.

The fault arms of tools/identity_lanes/native_faults.checks (misca-*) each change one step these tests read.

    pixi run mojo run -I . checks/native_tests/misca_check.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.msel_group_order import msel_group_order
from core.host_file_read import host_file_bytes


def test_group_order_is_the_stable_sort_by_code() raises:
    var codes: List[Int32] = [1, 0, 2, 1, 0, 1]
    var got = msel_group_order(codes, 6)
    require(got.m == 3, "three groups")
    var order: List[Int32] = [1, 4, 0, 3, 5, 2]
    var offsets: List[Int32] = [0, 2, 5, 6]
    var inverse: List[Int32] = [2, 0, 5, 3, 1, 4]
    for i in range(6):
        require(got.order[i] == order[i], "order[" + String(i) + "] is " + String(got.order[i]))
        require(got.inverse[i] == inverse[i], "inverse[" + String(i) + "] is " + String(got.inverse[i]))
    for g in range(4):
        require(got.offsets[g] == offsets[g], "offsets[" + String(g) + "] is " + String(got.offsets[g]))


def test_host_file_bytes_reads_what_was_written() raises:
    var path = String("misca_check_host_file.bin")
    var bytes: List[UInt8] = [80, 75, 3, 4, 0, 255, 7]
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))
    var got = host_file_bytes(path)
    require(len(got) == len(bytes), "read " + String(len(got)) + " bytes of " + String(len(bytes)))
    for i in range(len(bytes)):
        require(got[i] == bytes[i], "byte " + String(i) + " is " + String(Int(got[i])))


def test_host_file_bytes_refuses_a_missing_file() raises:
    var refused = String("")
    try:
        _ = host_file_bytes(String("/nonexistent/misca_check_missing.npz"))
    except error:
        refused = String(error)
    require(refused == "FileNotFoundError: [Errno 2] No such file or directory: '/nonexistent/misca_check_missing.npz'",
            "refusal: " + refused)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
