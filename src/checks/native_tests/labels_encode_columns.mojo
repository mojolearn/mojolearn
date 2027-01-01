# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/member_labels.mojo `member_labels_encode_columns` (lane labels-2d): a multi-output classifier's rows x outputs
labels, each output encoded on its own (its sorted classes, its codes), the codes laid out rows x outputs row-major,
each output's class count kept. Cases (independent, across the host cores by `check_cases`):

  0  a 2-column int64 y, row-major, with a different class set per column ({3, 5, 9} and {-1, 2, 7})
  1  the same y column-major (dtype | 256): read in place, the same answer
  2  a 2-column int32 y whose second column holds ONE class (count 1)
  3  a float64 y whose second column holds 2.5: refused in scikit-learn's "continuous" words
  4  a TEXT column (one output) holding the EMPTY label "" twice: classes "", "a", "b" in code-point order, no counts
  5  two TEXT columns, row by row (b, U+00E9) (a, b) (B, z) (b, b): each output's own classes by code point (B a b and
     b z U+00E9), the codes rows x outputs; a score's labels looked up in their own output's classes (z is a class of
     output 1 only); the labels of the codes are y again
  6  the same y column by column (dtype | 256): the same answer
  7  two TEXT columns with a missing label in the second: refused in np.unique's words
  8  `member_labels_encode_text_rows` (StratifiedShuffleSplit's 2-D y): each row's texts joined by one space are one
     label, so (a, "b c") and ("a b", c) are one class
  9  the same rows column by column: the same codes

`test_encode_columns_split` (audit labels-2d G; run from the top, outside `check_cases`, so the outputs split across
the cores): a 65536 x 3 int64 y (above the grain, so it takes several threads where the host has them) encoded at the
top and again inside a host task (the nested rule: one thread), the same codes and classes both times and the codes
the fixture's own values; and a 65536 x 3 float64 y whose column 1 holds a NaN in its LAST row and column 2 a 2.5 in
its first: column 1's refusal (the first refused output in column order), whichever task finishes first.
"""
from std.memory import bitcast
from std.math import nan
from std.testing import TestSuite
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_I32, MEMBER_I64, MEMBER_F64
from core.member_labels import (
    MemberLabels, member_labels_encode_columns, member_labels_codes_columns, member_labels_text_values, MEMBER_LABELS_TEXT,
    MEMBER_LABELS_TEXT_NA_TEXT, member_labels_encode_text_rows,
)
from core.label_storage_impl import LABELS_CONTINUOUS_WORDS
from core.admitted_refusals import admitted_finite_wording
from core.host_parallel import host_parallelize
from checks.native_tests.testsuite_cases import check_cases, require


comptime ENCODE_COLUMNS_CASES = 10


def _same_codes(codes: List[Int32], want: List[Int32], what: String) raises:
    require(len(codes) == len(want), what + ": " + String(len(codes)) + " codes, " + String(len(want)) + " expected")
    for i in range(len(want)):  # small-loop(a fixture's codes)
        require(Bool(codes[i] == want[i]), what + ": code " + String(i) + " is " + String(codes[i]) + ", expected "
            + String(want[i]))


def _same_int_classes(labels: MemberLabels, want: List[Int64], what: String) raises:
    require(labels.dtype == MEMBER_I64, what + ": classes dtype " + String(labels.dtype) + ", int64 expected")
    require(labels.count() == len(want), what + ": " + String(labels.count()) + " classes, " + String(len(want))
        + " expected")
    for c in range(len(want)):  # small-loop(a fixture's classes)
        var got = bitcast[DType.int64](labels.words[c])
        require(Bool(got == want[c]), what + ": class " + String(c) + " is " + String(got) + ", expected " + String(want[c]))


def _two_int64(column_major: Bool) raises:
    # rows (5, -1) (3, 7) (5, 7) (9, -1) (3, 7) (3, 2)
    var data: List[Int64] = [5, -1, 3, 7, 5, 7, 9, -1, 3, 7, 3, 2]
    if column_major:
        data = [5, 3, 5, 9, 3, 3, -1, 7, 7, -1, 7, 2]
    var y = MemberMatrix(Int(data.unsafe_ptr()), 6, 2, MEMBER_I64 | (256 if column_major else 0))
    var codes = List[Int32]()
    var classes = List[MemberLabels]()
    var counts = List[Int]()
    member_labels_encode_columns(y, String("KNeighborsClassifier"), codes, classes, counts)
    _ = len(data)  # read through `y` above
    var what = String("column-major int64") if column_major else String("row-major int64")
    require(len(classes) == 2 and len(counts) == 2, what + ": two outputs expected")
    require(counts[0] == 3 and counts[1] == 3, what + ": class counts " + String(counts[0]) + ", " + String(counts[1]))
    var c0: List[Int64] = [3, 5, 9]
    var c1: List[Int64] = [-1, 2, 7]
    _same_int_classes(classes[0], c0, what + " output 0")
    _same_int_classes(classes[1], c1, what + " output 1")
    var want: List[Int32] = [1, 0, 0, 2, 1, 2, 2, 0, 0, 2, 0, 1]
    _same_codes(codes, want, what)


def _one_class_column() raises:
    var data: List[Int32] = [0, 4, 1, 4, 0, 4]
    var y = MemberMatrix(Int(data.unsafe_ptr()), 3, 2, MEMBER_I32)
    var codes = List[Int32]()
    var classes = List[MemberLabels]()
    var counts = List[Int]()
    member_labels_encode_columns(y, String("RadiusNeighborsClassifier"), codes, classes, counts)
    _ = len(data)
    require(len(counts) == 2 and counts[0] == 2 and counts[1] == 1, "int32: class counts 2 and 1 expected")
    var c0: List[Int64] = [0, 1]
    var c1: List[Int64] = [4]
    _same_int_classes(classes[0], c0, "int32 output 0")
    _same_int_classes(classes[1], c1, "int32 output 1 (one class)")
    var want: List[Int32] = [0, 0, 1, 0, 0, 0]
    _same_codes(codes, want, "int32")


def _continuous_refused() raises:
    var data: List[Float64] = [1.0, 0.0, 0.0, 2.5, 1.0, 1.0]
    var y = MemberMatrix(Int(data.unsafe_ptr()), 3, 2, MEMBER_F64)
    var codes = List[Int32]()
    var classes = List[MemberLabels]()
    var counts = List[Int]()
    var said = String("")
    try:
        member_labels_encode_columns(y, String("KNeighborsClassifier"), codes, classes, counts)
    except problem:
        said = String(problem)
    _ = len(data)
    require(said == String(LABELS_CONTINUOUS_WORDS), "float64 2.5: the continuous refusal expected, got '" + said + "'")
    require(len(classes) == 0 and len(counts) == 0, "float64 2.5: nothing kept from a refused encode")


def _text(values: List[String]) -> List[UInt8]:
    var bytes = List[UInt8]()
    for i in range(len(values)):  # small-loop(a fixture's labels)
        var span = values[i].as_bytes()
        for b in range(len(span)):  # small-loop(one label's bytes)
            bytes.append(span[b])
        bytes.append(UInt8(0))
    return bytes^


def _text_column() raises:
    var values: List[String] = [String("b"), String(""), String("a"), String("")]
    var bytes = _text(values)
    var y = MemberMatrix(Int(bytes.unsafe_ptr()), 4, 1, MEMBER_LABELS_TEXT)
    var codes = List[Int32]()
    var classes = List[MemberLabels]()
    var counts = List[Int]()
    member_labels_encode_columns(y, String("KNeighborsClassifier"), codes, classes, counts)
    _ = len(bytes)
    require(len(classes) == 1 and len(counts) == 0, "TEXT column: one output's classes and no counts expected")
    require(classes[0].is_text() and classes[0].count() == 3, "TEXT column: three TEXT classes expected")
    # "", "a", "b" in code-point order: offsets 0, 1, 3 into "\0a\0b\0"
    var text: List[UInt8] = [0, 97, 0, 98, 0]
    require(len(classes[0].text) == len(text), "TEXT column: the classes' bytes")
    for b in range(len(text)):  # small-loop(the classes' bytes)
        require(Bool(classes[0].text[b] == text[b]), "TEXT column: class byte " + String(b))
    require(Int(classes[0].words[0]) == 0 and Int(classes[0].words[1]) == 1 and Int(classes[0].words[2]) == 3,
            "TEXT column: class offsets 0, 1, 3 expected")
    var want: List[Int32] = [2, 0, 1, 0]
    _same_codes(codes, want, "TEXT column")


def _same_bytes(got: List[UInt8], want: List[UInt8], what: String) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " bytes, " + String(len(want)) + " expected")
    for b in range(len(want)):  # small-loop(a fixture's bytes)
        require(Bool(got[b] == want[b]), what + ": byte " + String(b))


def _text_columns(column_major: Bool) raises:
    var by_row: List[String] = [String("b"), String("é"), String("a"), String("b"), String("B"), String("z"),
                                String("b"), String("b")]
    var given = by_row.copy()
    if column_major:
        given = [String("b"), String("a"), String("B"), String("b"), String("é"), String("b"), String("z"), String("b")]
    var bytes = _text(given)
    var layout = 256 if column_major else 0
    var y = MemberMatrix(Int(bytes.unsafe_ptr()), 4, 2, MEMBER_LABELS_TEXT | layout)
    var codes = List[Int32]()
    var classes = List[MemberLabels]()
    var counts = List[Int]()
    member_labels_encode_columns(y, String("KNeighborsClassifier"), codes, classes, counts)
    _ = len(bytes)
    var what = String("column-major TEXT columns") if column_major else String("row-major TEXT columns")
    require(len(classes) == 2 and len(counts) == 2 and counts[0] == 3 and counts[1] == 3,
            what + ": two outputs of three classes expected")
    var first: List[String] = [String("B"), String("a"), String("b")]
    var second: List[String] = [String("b"), String("z"), String("é")]
    _same_bytes(classes[0].text, _text(first), what + " output 0")
    _same_bytes(classes[1].text, _text(second), what + " output 1")
    var want: List[Int32] = [2, 2, 1, 0, 0, 1, 2, 0]
    _same_codes(codes, want, what)
    var again = member_labels_text_values(classes, Int(codes.unsafe_ptr()), MEMBER_I32, 4, 2)
    _ = len(codes)
    _same_bytes(again, _text(by_row), what + " labels of the codes")
    # a score's rows (b, z) and (z, b)
    var asked: List[String] = [String("b"), String("z"), String("z"), String("b")]  # by row and by column alike
    var asked_bytes = _text(asked)
    var scored = List[Int32]()
    member_labels_codes_columns(classes, MemberMatrix(Int(asked_bytes.unsafe_ptr()), 2, 2, MEMBER_LABELS_TEXT | layout),
                                String("KNeighborsClassifier"), scored)
    _ = len(asked_bytes)
    var want_scored: List[Int32] = [2, 1, -1, 0]
    _same_codes(scored, want_scored, what + " score")


def _text_columns_missing() raises:
    var values: List[String] = [String("a"), String("b"), String("c")]
    var bytes = _text(values)
    bytes.append(UInt8(255))  # the missing label's byte and its NUL
    bytes.append(UInt8(0))
    var y = MemberMatrix(Int(bytes.unsafe_ptr()), 2, 2, MEMBER_LABELS_TEXT)
    var codes = List[Int32]()
    var classes = List[MemberLabels]()
    var counts = List[Int]()
    var said = String("")
    try:
        member_labels_encode_columns(y, String("KNeighborsClassifier"), codes, classes, counts)
    except problem:
        said = String(problem)
    _ = len(bytes)
    require(said == String(MEMBER_LABELS_TEXT_NA_TEXT), "a missing label: np.unique's words expected, got '" + said + "'")
    require(len(classes) == 0 and len(counts) == 0, "a missing label: nothing kept from a refused encode")


def _joined_rows(column_major: Bool) raises:
    # rows (a, "b c") ("a b", c) (B, z) (a, "b c"): joined "a b c", "a b c", "B z", "a b c"; B is before a by code point
    var given: List[String] = [String("a"), String("b c"), String("a b"), String("c"), String("B"), String("z"),
                               String("a"), String("b c")]
    if column_major:
        given = [String("a"), String("a b"), String("B"), String("a"), String("b c"), String("c"), String("z"), String("b c")]
    var bytes = _text(given)
    var y = MemberMatrix(Int(bytes.unsafe_ptr()), 4, 2, MEMBER_LABELS_TEXT | (256 if column_major else 0))
    var codes = List[Int32]()
    var k = member_labels_encode_text_rows(y, codes)
    _ = len(bytes)  # read through `y` above
    var what = String("column-major joined rows") if column_major else String("row-major joined rows")
    require(k == 2, what + ": " + String(k) + " classes, 2 expected")
    var want: List[Int32] = [1, 1, 0, 1]
    _same_codes(codes, want, what)


def _case(unit: Int) raises:
    if unit == 0:
        _two_int64(False)
    elif unit == 1:
        _two_int64(True)
    elif unit == 2:
        _one_class_column()
    elif unit == 3:
        _continuous_refused()
    elif unit == 4:
        _text_column()
    elif unit == 5:
        _text_columns(False)
    elif unit == 6:
        _text_columns(True)
    elif unit == 8 or unit == 9:
        _joined_rows(unit == 9)
    else:
        _text_columns_missing()


def test_encode_columns() raises:
    check_cases("encode_columns", ENCODE_COLUMNS_CASES, _case)


comptime SPLIT_ROWS = 1 << 16  # x 3 outputs x 8: above twice the grain (core/host_predict_threads.mojo HOST_MIN_TASK_WORK)
comptime SPLIT_OUTPUTS = 3


def _split_value(i: Int, j: Int) -> Int64:
    """The fixture's label of row i, output j: classes 0 .. 2 + j, each present, so a label is its own code."""
    return Int64((i * 7 + j) % (3 + j))


def test_encode_columns_split() raises:
    # (1) the same answer whatever the worker count: at the top (several threads where the host has them), then inside
    # a host task (the nested rule runs the outputs one after another on that task's thread)
    var data = List[Int64](capacity=SPLIT_ROWS * SPLIT_OUTPUTS)
    for i in range(SPLIT_ROWS):  # small-loop(the fixture's rows)
        for j in range(SPLIT_OUTPUTS):  # small-loop(the fixture's outputs)
            data.append(_split_value(i, j))
    var y = MemberMatrix(Int(data.unsafe_ptr()), SPLIT_ROWS, SPLIT_OUTPUTS, MEMBER_I64)
    var codes = List[Int32]()
    var classes = List[MemberLabels]()
    var counts = List[Int]()
    member_labels_encode_columns(y, String("KNeighborsClassifier"), codes, classes, counts)
    var nested_codes = List[Int32]()
    var nested_classes = List[MemberLabels]()
    var nested_counts = List[Int]()
    var y_at = Int(Pointer(to=y))
    var nc_at = Int(Pointer(to=nested_codes))
    var nl_at = Int(Pointer(to=nested_classes))
    var nn_at = Int(Pointer(to=nested_counts))
    var said = List[String](length=2, fill=String(""))
    var said_at = Int(said.unsafe_ptr())

    def _nested(unit: Int) {imm y_at, imm nc_at, imm nl_at, imm nn_at, imm said_at}:
        if unit != 0:
            return
        try:
            member_labels_encode_columns(MutPointer[MemberMatrix, MutUntrackedOrigin](unsafe_from_address=y_at)[],
                                         String("KNeighborsClassifier"),
                                         MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=nc_at)[],
                                         MutPointer[List[MemberLabels], MutUntrackedOrigin](unsafe_from_address=nl_at)[],
                                         MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=nn_at)[])
        except problem:
            MutPointer[String, MutUntrackedOrigin](unsafe_from_address=said_at)[0] = String(problem)

    host_parallelize(_nested, 2)
    _ = y  # read by the nested task through `y_at`
    _ = len(data)  # read through `y` by both encodes
    require(said[0].byte_length() == 0, "split: the nested encode refused: " + said[0])
    require(len(classes) == SPLIT_OUTPUTS and len(counts) == SPLIT_OUTPUTS, "split: three outputs expected")
    require(len(nested_classes) == SPLIT_OUTPUTS and len(nested_counts) == SPLIT_OUTPUTS,
            "split: three nested outputs expected")
    for j in range(SPLIT_OUTPUTS):  # small-loop(the outputs)
        require(counts[j] == 3 + j and nested_counts[j] == counts[j], "split: output " + String(j) + " class count")
        var want = List[Int64]()
        for c in range(3 + j):  # small-loop(one output's classes)
            want.append(Int64(c))
        _same_int_classes(classes[j], want, "split top output " + String(j))
        _same_int_classes(nested_classes[j], want, "split nested output " + String(j))
    var expected = List[Int32](capacity=SPLIT_ROWS * SPLIT_OUTPUTS)
    for i in range(SPLIT_ROWS):  # small-loop(the fixture's rows)
        for j in range(SPLIT_OUTPUTS):  # small-loop(the fixture's outputs)
            expected.append(Int32(_split_value(i, j)))
    _same_codes(codes, expected, "split top")
    _same_codes(nested_codes, codes, "split nested against top")
    # (2) the first refused output in column order, whichever task ends first: column 1 a NaN in its last row (a long
    # scan), column 2 a 2.5 in its first
    var reals = List[Float64](capacity=SPLIT_ROWS * SPLIT_OUTPUTS)
    for i in range(SPLIT_ROWS):  # small-loop(the fixture's rows)
        for j in range(SPLIT_OUTPUTS):  # small-loop(the fixture's outputs)
            var v = Float64(_split_value(i, j))
            if j == 1 and i == SPLIT_ROWS - 1:
                v = nan[DType.float64]()
            if j == 2 and i == 0:
                v = 2.5
            reals.append(v)
    var bad = MemberMatrix(Int(reals.unsafe_ptr()), SPLIT_ROWS, SPLIT_OUTPUTS, MEMBER_F64)
    var refused = String("")
    var c2 = List[Int32]()
    var l2 = List[MemberLabels]()
    var n2 = List[Int]()
    try:
        member_labels_encode_columns(bad, String("KNeighborsClassifier"), c2, l2, n2)
    except problem:
        refused = String(problem)
    _ = len(reals)
    var first = "ValueError: " + admitted_finite_wording(String("KNeighborsClassifier"), "y")
    require(refused == first, "split: column 1's refusal expected ('" + first + "'), got '" + refused + "'")
    require(len(l2) == 0 and len(n2) == 0, "split: nothing kept from a refused encode")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
