# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPARSE MATRIX WRITTEN IN THE CALLER'S OWN FORM (lane w712; core/sparse_write.mojo, capi mojolearn_sparse_write).

The matrix of every case, by hand (2 x 3):   [ 5  0  6 ]
                                             [ 0  7  0 ]
its CSR: offsets 0 2 3, columns 0 2 1, values 5 6 7; its CSC: offsets 0 1 2 3, rows 0 1 0, values 5 7 6.

  julia     the 0-based int64 / float32 CSR the core answers -> 1-based int64 CSC of float64
  matlab    the same CSR with a stored zero -> 0-based CSC without it
  same      a 1-based int32 CSC -> the same layout, 0-based int64
  empty     nothing stored: every offset is the base
  refusals  a shape, an offset or an index that is wrong, too short a destination: in words, nothing written

Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.sparse_write import sparse_write

comptime F32 = 0
comptime F64 = 1
comptime I32 = 2
comptime I64 = 3
comptime CSR = 1
comptime CSC = 2


def _desc(layout: Int, rows: Int, cols: Int, nnz: Int, data: Int, data_dtype: Int, indices: Int, pointers: Int,
          index_dtype: Int, base: Int) -> List[Int64]:
    """The twelve words of a mojolearn_sparse."""
    var given: List[Int] = [layout, rows, cols, nnz, data, data_dtype, indices, index_dtype, pointers, index_dtype,
                            base, 0]
    var w = List[Int64](capacity=12)
    for k in range(12):  # small-loop(the twelve words)
        w.append(Int64(given[k]))
    return w^


def _is(got: List[Int64], want: List[Int64], what: String) raises:
    require(len(got) == len(want), what + ": the length")
    for k in range(len(want)):  # small-loop(a fixture's values)
        require(got[k] == want[k], what + " at " + String(k) + ": " + String(got[k]) + ", expected " + String(want[k]))


def _are(got: List[Float64], want: List[Float64], what: String) raises:
    for k in range(len(want)):  # small-loop(a fixture's values)
        require(got[k] == want[k], what + " at " + String(k) + ": " + String(got[k]) + ", expected " + String(want[k]))


def test_a_csr_answer_as_a_one_based_csc() raises:
    var data: List[Float32] = [5.0, 6.0, 7.0]
    var columns: List[Int64] = [0, 2, 1]
    var offsets: List[Int64] = [0, 2, 3]
    var src = _desc(CSR, 2, 3, 3, Int(data.unsafe_ptr()), F32, Int(columns.unsafe_ptr()), Int(offsets.unsafe_ptr()), I64, 0)
    var colptr = List[Int64](length=4, fill=Int64(-9))
    var rowval = List[Int64](length=3, fill=Int64(-9))
    var nzval = List[Float64](length=3, fill=-9.0)
    var dst = _desc(CSC, 2, 3, 3, Int(nzval.unsafe_ptr()), F64, Int(rowval.unsafe_ptr()), Int(colptr.unsafe_ptr()), I64, 1)
    var n = sparse_write(Int(src.unsafe_ptr()), Int(dst.unsafe_ptr()), 0)
    require(n == 3, "three values written")
    _is(colptr, [1, 2, 3, 4], "the column offsets, from 1")
    _is(rowval, [1, 2, 1], "the rows, from 1")
    _are(nzval, [5.0, 7.0, 6.0], "the values in column order")
    _ = len(data) + len(columns) + len(offsets) + len(src) + len(dst)


def test_a_stored_zero_is_left_out() raises:
    # the same matrix with a stored 0 at (1, 0): CSR offsets 0 2 4, columns 0 2 0 1, values 5 6 0 7
    var data: List[Float64] = [5.0, 6.0, 0.0, 7.0]
    var columns: List[Int32] = [0, 2, 0, 1]
    var offsets: List[Int32] = [0, 2, 4]
    var src = _desc(CSR, 2, 3, 4, Int(data.unsafe_ptr()), F64, Int(columns.unsafe_ptr()), Int(offsets.unsafe_ptr()), I32, 0)
    var colptr = List[Int64](length=4, fill=Int64(-9))
    var rowval = List[Int64](length=4, fill=Int64(-9))
    var nzval = List[Float64](length=4, fill=-9.0)
    var dst = _desc(CSC, 2, 3, 4, Int(nzval.unsafe_ptr()), F64, Int(rowval.unsafe_ptr()), Int(colptr.unsafe_ptr()), I64, 0)
    require(sparse_write(Int(src.unsafe_ptr()), Int(dst.unsafe_ptr()), 1) == 3, "three values that are not zero")
    _is(colptr, [0, 1, 2, 3], "the column offsets without the zero")
    _is(rowval, [0, 1, 0, -9], "the rows without the zero, the room after them untouched")
    _are(nzval, [5.0, 7.0, 6.0, -9.0], "the values without the zero")
    require(sparse_write(Int(src.unsafe_ptr()), Int(dst.unsafe_ptr()), 0) == 4, "without the flag it is kept")
    _is(colptr, [0, 2, 3, 4], "the column offsets with the stored zero")
    _is(rowval, [0, 1, 1, 0], "the rows with the stored zero")
    _are(nzval, [5.0, 0.0, 7.0, 6.0], "the values with the stored zero")
    _ = len(data) + len(columns) + len(offsets) + len(src) + len(dst)


def test_the_same_layout_changes_base_and_dtypes_alone() raises:
    var data: List[Float32] = [5.0, 7.0, 6.0]
    var rows: List[Int32] = [1, 2, 1]
    var offsets: List[Int32] = [1, 2, 3, 4]
    var src = _desc(CSC, 2, 3, 3, Int(data.unsafe_ptr()), F32, Int(rows.unsafe_ptr()), Int(offsets.unsafe_ptr()), I32, 1)
    var colptr = List[Int64](length=4, fill=Int64(-9))
    var rowval = List[Int64](length=3, fill=Int64(-9))
    var nzval = List[Float64](length=3, fill=-9.0)
    var dst = _desc(CSC, 2, 3, 3, Int(nzval.unsafe_ptr()), F64, Int(rowval.unsafe_ptr()), Int(colptr.unsafe_ptr()), I64, 0)
    require(sparse_write(Int(src.unsafe_ptr()), Int(dst.unsafe_ptr()), 0) == 3, "three values written")
    _is(colptr, [0, 1, 2, 3], "the offsets, from 0")
    _is(rowval, [0, 1, 0], "the rows, from 0")
    _are(nzval, [5.0, 7.0, 6.0], "the values as stored")
    # a pattern (no values): every stored value is 1
    src[4] = 0
    require(sparse_write(Int(src.unsafe_ptr()), Int(dst.unsafe_ptr()), 0) == 3, "a pattern's three entries")
    _are(nzval, [1.0, 1.0, 1.0], "a pattern's values")
    _is(colptr, [0, 1, 2, 3], "a pattern's offsets, from 0")
    _is(rowval, [0, 1, 0], "a pattern's rows, from 0")
    # (lane w855: the second call writes through colptr's and rowval's addresses too; both were freed at the reads
    # before it, and that call wrote into freed memory: the reads just above keep them)
    _ = len(data) + len(rows) + len(offsets) + len(src) + len(dst)


def test_nothing_stored() raises:
    var offsets: List[Int64] = [0, 0, 0]
    var src = _desc(CSR, 2, 3, 0, 0, F32, 0, Int(offsets.unsafe_ptr()), I64, 0)
    var colptr = List[Int64](length=4, fill=Int64(-9))
    var dst = _desc(CSC, 2, 3, 0, 0, F64, 0, Int(colptr.unsafe_ptr()), I64, 1)
    require(sparse_write(Int(src.unsafe_ptr()), Int(dst.unsafe_ptr()), 0) == 0, "no value written")
    _is(colptr, [1, 1, 1, 1], "every offset the base")
    _ = len(offsets) + len(src) + len(dst)


def _said(src: List[Int64], dst: List[Int64]) -> String:
    try:
        _ = sparse_write(Int(src.unsafe_ptr()), Int(dst.unsafe_ptr()), 0)
    except error:
        return String(error)
    return String("")


def test_refused_in_words_before_a_word_is_written() raises:
    var data: List[Float32] = [5.0, 6.0, 7.0]
    var columns: List[Int64] = [0, 2, 1]
    var offsets: List[Int64] = [0, 2, 3]
    var colptr = List[Int64](length=4, fill=Int64(-9))
    var rowval = List[Int64](length=3, fill=Int64(-9))
    var nzval = List[Float64](length=3, fill=-9.0)
    var src = _desc(CSR, 2, 3, 3, Int(data.unsafe_ptr()), F32, Int(columns.unsafe_ptr()), Int(offsets.unsafe_ptr()), I64, 0)
    var dst = _desc(CSC, 2, 3, 3, Int(nzval.unsafe_ptr()), F64, Int(rowval.unsafe_ptr()), Int(colptr.unsafe_ptr()), I64, 1)
    var short = dst.copy()
    short[3] = 2
    require(_said(src, short).find("src has 3 stored values, dst holds 2") >= 0, "too short a destination")
    var other = dst.copy()
    other[1] = 3
    require(_said(src, other).startswith("ValueError"), "a destination of another shape")
    columns[1] = 3  # a column past the matrix's three
    require(_said(src, dst).startswith("ValueError"), "a column outside the matrix")
    columns[1] = 2
    offsets[1] = 4  # an offset past the stored entries
    require(_said(src, dst).startswith("ValueError"), "an offset past the stored entries")
    _is(colptr, [-9, -9, -9, -9], "the destination's offsets untouched")
    _are(nzval, [-9.0, -9.0, -9.0], "the destination's values untouched")
    _ = len(data) + len(columns) + len(offsets) + len(rowval) + len(src) + len(dst)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
