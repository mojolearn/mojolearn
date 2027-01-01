# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""UMAP(unique=True)'s first equal rows (umap/distinct_rows.mojo) against every pair compared: rows with many equals, with 0
and -0, which are one number, and with a NaN, which equals nothing; and rows that all share one hash, where the compare
alone tells them apart."""
from std.math import nan
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from umap.distinct_rows import DR_FP, DR_IP, DR_UP, dr_row_first
from umap.host.distinct_rows_host import host_umap_distinct

comptime _N = 1500


def _rows() -> List[Float32]:
    """1,500 rows of two small whole numbers: 7 x 11 different ones, 0 written as -0 in every other row, and a NaN in every
    hundredth."""
    var x = List[Float32]()
    for i in range(_N):  # small-loop(fixture)
        var a = Float32((i * i + 3 * i) % 7)
        x.append(Float32(-0.0) if a == Float32(0.0) and i % 2 == 1 else a)
        x.append(nan[DType.float32]() if i % 100 == 99 else Float32((i * 5 + i // 13) % 11))
    return x^


def _first(x: List[Float32], i: Int) -> Int:
    for j in range(i):  # small-loop(every row before)
        if x[2 * j] == x[2 * i] and x[2 * j + 1] == x[2 * i + 1]:
            return j
    return i


def test_against_every_pair() raises:
    var x = _rows()
    var found = List[Int32](length=_N, fill=Int32(-1))
    host_umap_distinct(Int(x.unsafe_ptr()), _N, 2, Int(found.unsafe_ptr()))
    for i in range(_N):  # small-loop(the rows)
        require(Int(found[i]) == _first(x, i), "row " + String(i) + ": " + String(found[i]))


def test_one_hash() raises:
    var x = _rows()
    var keys = List[UInt32](length=_N, fill=UInt32(7))
    var order = List[UInt32]()
    for i in range(_N):  # small-loop(the rows in their order)
        order.append(UInt32(i))
    var found = List[Int32](length=_N, fill=Int32(-1))
    for i in range(_N):  # small-loop(the rows)
        dr_row_first(DR_FP(unsafe_from_address=Int(x.unsafe_ptr())), 2, DR_UP(unsafe_from_address=Int(keys.unsafe_ptr())),
                     DR_UP(unsafe_from_address=Int(order.unsafe_ptr())), i, DR_IP(unsafe_from_address=Int(found.unsafe_ptr())))
    for i in range(_N):  # small-loop(the rows)
        require(Int(found[i]) == _first(x, i), "row " + String(i) + " of one hash: " + String(found[i]))
    _ = len(keys) + len(order)  # read through their addresses above


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
