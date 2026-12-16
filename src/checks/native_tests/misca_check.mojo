# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Lane misc-a's pure steps (2026-12-07), against values worked by hand (no expected number comes from Mojolearn):

  * the group order of permutation_test_score's permuted targets (core/msel_group_order.mojo): codes
    [1, 0, 2, 1, 0, 1] -> groups 0: rows 1, 4; 1: rows 0, 3, 5; 2: row 2. A stable sort by code gives the order
    [1, 4, 0, 3, 5, 2], the offsets [0, 2, 5, 6] and the inverse (each row's position) [2, 0, 5, 3, 1, 4];
  * a whole file's bytes as the host model functions read a saved model (core/host_file_read.mojo): the bytes written
    are the bytes read, and a path that does not exist is refused in Python's open() words;
  * (lane misc-a2) learning_curve's size-major units (core/msel_cv_units.mojo): sizes [2, 3] over fold orders [7, 5, 3]
    and [4, 6] give [7, 5], [4, 6], [7, 5, 3], [4, 6]; and train_sizes [1] as integers is one row, [1.0] a fraction.

The fault arms of tools/identity_lanes/native_faults.checks (misca-*) each change one step these tests read.

    pixi run mojo run -I . checks/native_tests/misca_check.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from model_selection.msel_group_order import msel_group_order
from core.host_file_read import host_file_bytes
from model_selection.msel_cv_units import msel_size_major, msel_requested_sizes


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


def test_learning_units_are_size_major_prefixes() raises:
    # lane misc-a2: sizes [2, 3] over two folds whose orders are [7, 5, 3] and [4, 6] -> units (size-major)
    # [7, 5], [4, 6], [7, 5, 3], [4, 6] (a fold shorter than the size gives all its rows)
    var sizes: List[Int] = [2, 3]
    var orders = List[List[Int64]]()
    var first: List[Int64] = [7, 5, 3]
    var second: List[Int64] = [4, 6]
    orders.append(first^)
    orders.append(second^)
    var units = msel_size_major(sizes, orders)
    require(len(units) == 4, "four units, got " + String(len(units)))
    var want: List[Int64] = [7, 5, 4, 6, 7, 5, 3, 4, 6]
    var lengths: List[Int] = [2, 2, 3, 2]
    var at = 0
    for u in range(4):
        require(len(units[u]) == lengths[u], "unit " + String(u) + " holds " + String(len(units[u])) + " rows")
        for i in range(len(units[u])):
            require(units[u][i] == want[at], "unit " + String(u) + " row " + String(i) + " is " + String(units[u][i]))
            at += 1


def test_requested_sizes_keep_int_and_float_kinds() raises:
    # lane misc-a2 (D-MSEL-1): [1] given as integers is one row (absolute), [1.0] given as floats a fraction
    var ints: List[Int64] = [1]
    var by_int = msel_requested_sizes(Int(ints.unsafe_ptr()), 1, True)
    require(not by_int.fractions, "an int list is absolute")
    require(len(by_int.counts) == 1 and by_int.counts[0] == 1, "the count is 1")
    var floats: List[Float64] = [1.0]
    var by_float = msel_requested_sizes(Int(floats.unsafe_ptr()), 1, False)
    require(by_float.fractions, "a float list is fractions")
    require(len(by_float.counts) == 0 and by_float.values[0] == 1.0, "the fraction is 1.0")
    _ = len(ints)
    _ = len(floats)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
