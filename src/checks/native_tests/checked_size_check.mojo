# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The checked arithmetic of outside numbers (core/checked_size.mojo) at its edges, and the damaged-bytes helper of the
safe_input_* checks: each accepted value, each refusal, the range check of every integer type both below and above the
size where it splits over the cores, and that the damaged cases are the same every time. Host only; rows run over the
host cores.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.damaged_bytes import damaged_cases
from core.checked_size import (
    checked_add, checked_count, checked_index, checked_indices, checked_int, checked_mul, checked_span,
)
from core.host_predict_threads import HOST_MIN_TASK_WORK

comptime _MAX = 9223372036854775807


def _answer(which: Int) raises -> Int:
    """The accepted rows: what each call returns."""
    if which == 0:
        return checked_mul(0, _MAX, "x")
    if which == 1:
        return checked_mul(_MAX, 1, "x")
    if which == 2:
        return checked_mul(3037000499, 3037000499, "x")
    if which == 3:
        return checked_add(_MAX, 0, "x")
    if which == 4:
        return checked_count(List[Int](), "x")
    if which == 5:
        var dims: List[Int] = [2, 3, 4]
        return checked_count(dims, "x")
    if which == 6:
        var dims: List[Int] = [0, 1 << 40, 4]
        return checked_count(dims, "x")
    if which == 7:
        checked_span(4, 0, 4, "x")
        checked_span(0, 4, 4, "x")
        checked_span(_MAX - 1, 1, _MAX, "x")
        return 0
    if which == 8:
        return checked_index(6, 7, "x")
    if which == 9:
        return checked_int(Int64(_MAX), "x")
    return checked_int(UInt64(_MAX), "x")


def _accepts(which: Int) raises:
    var want: List[Int] = [0, _MAX, 9223372030926249001, _MAX, 1, 24, 0, 0, 6, _MAX, _MAX]
    require(_answer(which) == want[which], "accepted row " + String(which))


def _refused(which: Int) raises:
    if which == 0:
        _ = checked_mul(2, (_MAX // 2) + 1, "the table")
    elif which == 1:
        _ = checked_mul(-1, 0, "the table")
    elif which == 2:
        _ = checked_mul(0, -1, "the table")
    elif which == 3:
        _ = checked_add(_MAX, 1, "the table")
    elif which == 4:
        _ = checked_add(-1, 5, "the table")
    elif which == 5:
        var dims: List[Int] = [1 << 32, 1 << 32]
        _ = checked_count(dims, "the table")
    elif which == 6:
        var dims: List[Int] = [0, -1]
        _ = checked_count(dims, "the table")
    elif which == 7:  # a zero dimension does not hide a product that wraps, in either order
        var dims: List[Int] = [0, 1 << 32, 1 << 32]
        _ = checked_count(dims, "the table")
    elif which == 8:
        var dims: List[Int] = [1 << 32, 1 << 32, 0]
        _ = checked_count(dims, "the table")
    elif which == 9:
        checked_span(5, 0, 4, "the table")
    elif which == 10:
        checked_span(_MAX, _MAX, 4, "the table")
    elif which == 11:
        checked_span(-1, 1, 4, "the table")
    elif which == 12:
        checked_span(1, -1, 4, "the table")
    elif which == 13:
        checked_span(0, 0, -1, "the table")
    elif which == 14:
        _ = checked_index(7, 7, "the table")
    elif which == 15:
        _ = checked_index(-1, 7, "the table")
    elif which == 16:
        _ = checked_int(Int64(-1), "the table")
    else:
        _ = checked_int(UInt64(1) << 63, "the table")


def _refuses(which: Int) raises:
    var words = String("")
    try:
        _refused(which)
    except problem:
        words = String(problem)
    require(words.startswith("ValueError: the table "), "refused row " + String(which) + ": " + words)


def _in_range[dt: DType](values: List[Scalar[dt]], low: Int, high: Int) -> Bool:
    var held = values.copy()
    var p = held.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var fits = True
    try:
        checked_indices[dt](p, len(held), low, high, "the ids")
    except:
        fits = False
    _ = len(held)
    return fits


def _ranges[dt: DType](large: Bool) raises:
    """Type dt: the bounds themselves, a word just outside each, bounds past the type, and the last word of the array
    (the last task's, when large)."""
    var n = 2 * HOST_MIN_TASK_WORK + 3 if large else 5
    var values = List[Scalar[dt]](length=n, fill=Scalar[dt](3))
    values[0] = Scalar[dt](1)
    values[n - 1] = Scalar[dt](9)
    require(_in_range[dt](values, 1, 10), "both bounds inside")
    require(_in_range[dt](values, -1, _MAX), "bounds past the type")
    require(not _in_range[dt](values, 2, 10), "a word below")
    require(not _in_range[dt](values, 1, 9), "the last word above")
    require(not _in_range[dt](values, 5, 5), "an empty range")
    require(not _in_range[dt](values, -9, 0), "a range below every word")
    require(_in_range[dt](List[Scalar[dt]](), 5, 5), "no words")
    values[n - 1] = Scalar[dt].MAX_FINITE
    require(not _in_range[dt](values, 0, 100), "the type's greatest word")


def _indices(which: Int) raises:
    var large = which >= 8
    var kind = which % 8
    if kind == 0:
        _ranges[DType.int8](large)
    elif kind == 1:
        _ranges[DType.uint8](large)
    elif kind == 2:
        _ranges[DType.int16](large)
    elif kind == 3:
        _ranges[DType.uint16](large)
    elif kind == 4:
        _ranges[DType.int32](large)
    elif kind == 5:
        _ranges[DType.uint32](large)
    elif kind == 6:
        _ranges[DType.int64](large)
    else:
        _ranges[DType.uint64](large)



def _same(a: List[UInt8], b: List[UInt8]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _damaged(which: Int) raises:
    """The helper is deterministic, gives n cases, keeps a changed copy's length and starts at the empty file."""
    var size = 1 + which * 337
    var bytes = List[UInt8](capacity=size)
    for i in range(size):
        bytes.append(UInt8(i * 7 & 255))
    var first = damaged_cases(bytes, which, 41)
    var again = damaged_cases(bytes, which, 41)
    require(len(first) == 41 and len(first[0]) == 0, "the case count and the empty truncation")
    var differ = 0
    for k in range(41):
        require(len(first[k]) < size if k % 4 == 0 else len(first[k]) == size, "case length " + String(k))
        require(_same(first[k], again[k]), "case " + String(k) + " differs between two calls")
        if not _same(first[k], bytes):
            differ += 1
    require(differ >= 21, "every truncation and every byte change differs from the valid bytes")


def test_accepts() raises:
    check_cases("checked sizes accepted", 11, _accepts)


def test_refuses() raises:
    check_cases("checked sizes refused", 18, _refuses)


def test_indices() raises:
    check_cases("integer ranges by type", 16, _indices)


def test_negative_marker() raises:
    var ids: List[Int32] = [-1, 0, 4]
    require(_in_range[DType.int32](ids, -1, 5), "a -1 marker admitted by low = -1")
    require(not _in_range[DType.int32](ids, 0, 5), "a -1 marker refused by low = 0")


def test_damaged_cases() raises:
    check_cases("damaged cases", 6, _damaged)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
