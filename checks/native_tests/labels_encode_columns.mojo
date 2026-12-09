# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""core/member_labels.mojo `member_labels_encode_columns` (lane labels-2d): a multi-output classifier's rows x outputs
labels, each output encoded on its own (its sorted classes, its codes), the codes laid out rows x outputs row-major,
each output's class count kept. Cases (independent, across the host cores by `check_cases`):

  0  a 2-column int64 y, row-major, with a different class set per column ({3, 5, 9} and {-1, 2, 7})
  1  the same y column-major (dtype | 256): read in place, the same answer
  2  a 2-column int32 y whose second column holds ONE class (count 1)
  3  a float64 y whose second column holds 2.5: refused in scikit-learn's "continuous" words
  4  a TEXT column (one output) holding the EMPTY label "" twice: classes "", "a", "b" in code-point order, no counts
  5  two TEXT columns: refused in words (TEXT labels are one column)
"""
from std.memory import bitcast
from std.testing import TestSuite
from core.member_abi import MemberMatrix, MEMBER_I32, MEMBER_I64, MEMBER_F64
from core.member_labels import MemberLabels, member_labels_encode_columns, MEMBER_LABELS_TEXT
from core.label_storage_impl import LABELS_CONTINUOUS_WORDS
from checks.native_tests.testsuite_cases import check_cases, require


comptime ENCODE_COLUMNS_CASES = 6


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


def _text_columns_refused() raises:
    var values: List[String] = [String("a"), String("b"), String("c"), String("d")]
    var bytes = _text(values)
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
    require(said.find("TEXT labels are one column") >= 0, "two TEXT columns: refusal expected, got '" + said + "'")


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
    else:
        _text_columns_refused()


def test_encode_columns() raises:
    check_cases("encode_columns", ENCODE_COLUMNS_CASES, _case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
