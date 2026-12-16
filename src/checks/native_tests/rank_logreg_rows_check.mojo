# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The typed host steps of rank_genes_groups(method='logreg') (core/rank_logreg_rows.mojo, lane ref-gaps-1,
2026-11-29) on hand-computed cases. NOT RUN by the lane (lanes do not compile).

  tested     codes [0, 2, 1, 2, 0, 1] with groups 0 and 2 tested (remap [0, -1, 1]): cells [0, 1, 3, 4], codes
             [0, 1, 1, 0]; 10000 cells (three chunks) with every third tested: the cells 0, 3, 6, ... in order.
  csr        rows [[1, 0, 2], [0, 0, 0], [0, 3, 0]] (and a duplicate column 2 entry 0.5 in row 0, which adds):
             [[1, 0, 2.5], [0, 0, 0], [0, 3, 0]]; rows [2, 0] picked: [[0, 3, 0], [1, 0, 2.5]].
  ranked     row [0.5, -2, 0.5, 1]: by score [3, 0, 2, 1] (the tie 0 / 2 by the lower index), scores
             [1, 0.5, 0.5, -2]; by |score| [1, 3, 0, 2] with the signed scores [-2, 1, 0.5, 0.5]; width 2 keeps the
             first two.
"""
from x_prep.rank_logreg_rows import rank_tested_rows, rank_csr_dense, rank_rows_sorted
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require


def test_tested_rows() raises:
    var codes: List[Int32] = [0, 2, 1, 2, 0, 1]
    var remap: List[Int32] = [0, -1, 1]
    var rows = List[Int32]()
    var sub = List[Int32]()
    rank_tested_rows(Int(codes.unsafe_ptr()), 6, remap, rows, sub)
    var want_rows: List[Int32] = [0, 1, 3, 4]
    var want_codes: List[Int32] = [0, 1, 1, 0]
    require(len(rows) == 4 and len(sub) == 4, "tested: 4 cells")
    for i in range(4):  # small-loop(fixture)
        require(rows[i] == want_rows[i], "tested row " + String(i))
        require(sub[i] == want_codes[i], "tested code " + String(i))
    # three chunks of cells: every third cell is of the tested group 0
    var many = List[Int32](length=10000, fill=Int32(1))
    for i in range(0, 10000, 3):  # small-loop(fixture)
        many[i] = 0
    var only: List[Int32] = [0, -1]
    rank_tested_rows(Int(many.unsafe_ptr()), 10000, only, rows, sub)
    require(len(rows) == 3334, "chunked: 3334 cells, got " + String(len(rows)))
    for i in range(len(rows)):  # small-loop(fixture)
        require(Int(rows[i]) == 3 * i and sub[i] == 0, "chunked row " + String(i))
    # the steps take addresses: each buffer stays alive past the call that reads it
    _ = codes^
    _ = many^


def test_csr_dense() raises:
    var indptr: List[Int32] = [0, 3, 3, 4]
    var indices: List[Int32] = [0, 2, 2, 1]
    var data: List[Float32] = [1.0, 2.0, 0.5, 3.0]
    var out = List[Float32](length=9, fill=Float32(-7))
    rank_csr_dense(Int(indptr.unsafe_ptr()), Int(indices.unsafe_ptr()), Int(data.unsafe_ptr()), 3, 0, 3,
                   Int(out.unsafe_ptr()))
    var want: List[Float32] = [1.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0]
    for i in range(9):  # small-loop(fixture)
        require(out[i] == want[i], "csr word " + String(i))
    var picked: List[Int32] = [2, 0]
    var two = List[Float32](length=6, fill=Float32(-7))
    rank_csr_dense(Int(indptr.unsafe_ptr()), Int(indices.unsafe_ptr()), Int(data.unsafe_ptr()), 3,
                   Int(picked.unsafe_ptr()), 2, Int(two.unsafe_ptr()))
    var want_two: List[Float32] = [0.0, 3.0, 0.0, 1.0, 0.0, 2.5]
    for i in range(6):  # small-loop(fixture)
        require(two[i] == want_two[i], "picked csr word " + String(i))
    _ = indptr^
    _ = indices^
    _ = data^
    _ = picked^


def test_ranked_rows() raises:
    var scores: List[Float32] = [0.5, -2.0, 0.5, 1.0]
    var names = List[Int32](length=4, fill=Int32(-1))
    var vals = List[Float32](length=4, fill=Float32(0))
    rank_rows_sorted(Int(scores.unsafe_ptr()), 1, 4, False, 4, Int(names.unsafe_ptr()), Int(vals.unsafe_ptr()))
    var want_n: List[Int32] = [3, 0, 2, 1]
    var want_v: List[Float32] = [1.0, 0.5, 0.5, -2.0]
    for i in range(4):  # small-loop(fixture)
        require(names[i] == want_n[i] and vals[i] == want_v[i], "by score " + String(i))
    rank_rows_sorted(Int(scores.unsafe_ptr()), 1, 4, True, 4, Int(names.unsafe_ptr()), Int(vals.unsafe_ptr()))
    var abs_n: List[Int32] = [1, 3, 0, 2]
    var abs_v: List[Float32] = [-2.0, 1.0, 0.5, 0.5]
    for i in range(4):  # small-loop(fixture)
        require(names[i] == abs_n[i] and vals[i] == abs_v[i], "by |score| " + String(i))
    var top = List[Int32](length=2, fill=Int32(-1))
    var topv = List[Float32](length=2, fill=Float32(0))
    rank_rows_sorted(Int(scores.unsafe_ptr()), 1, 4, False, 2, Int(top.unsafe_ptr()), Int(topv.unsafe_ptr()))
    require(top[0] == 3 and top[1] == 0, "width 2")
    _ = scores^
    _ = topv^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
