# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The one store of a promoted number and the refusal of its promotion (core/sequential_input_plan.mojo
`_sequence_store`, `sequence_promote`), which the Arrow and pandas inputs run: the words every width and kind is written
as, the item before and the item after untouched, and the kinds and widths that no column has. The words were judged by
sequence_plan_metadata.mojo through the list input plan deleted with it (lane w908, 2026-12-25); the plan is gone, the
store is not. The joins of two dtypes: pandas_input_plan_check.mojo `_promotion`.

Expected words from IEEE 754, by hand: a floating target is written through float64, so an integer is rounded to float64
and then to float32 (2^62 + 2^38 + 1 is a tie after the first step and goes to the even 2^62). A few words in memory, no
library, no device; independent cases, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.cast_in import CAST_KIND_UNSIGNED, CAST_KIND_SIGNED, CAST_KIND_FLOAT, CAST_KIND_BOOL
from core.sequential_input_plan import _sequence_store, sequence_kind_code, sequence_promote

comptime FLOAT32_CASES = 15
comptime WHOLE_CASES = 8
comptime REFUSED_CASES = 7


def _float32_word(case_id: Int) raises:
    var source: List[UInt64] = [0, 0x8000000000000000, 0x3FF0000010000000, 0x3FF0000030000000, 0x3FF0000010000001,
        0x3690000000000000, 0x3690000000000001, 0x47EFFFFFE0000000, 0x47F0000000000000, 0x7FF8000000000001,
        0x4000004000000001, 0xBFFFFFBFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0x8000000000000000, 1]
    var expected: List[UInt32] = [0, 0x80000000, 0x3F800000, 0x3F800002, 0x3F800001, 0, 1, 0x7F7FFFFF, 0x7F800000,
        0x7FC00000, 0x5E800000, 0xDE800000, 0x5F800000, 0xDF000000, 0x3F800000]
    var kind = CAST_KIND_FLOAT
    if case_id >= 10:
        kind = CAST_KIND_SIGNED if case_id != 12 and case_id != 14 else (
            CAST_KIND_UNSIGNED if case_id == 12 else CAST_KIND_BOOL)
    var words: List[UInt32] = [0xDEADBEEF, 0xDEADBEEF, 0xDEADBEEF]
    _sequence_store(source[case_id], kind, CAST_KIND_FLOAT, 4, Int(words.unsafe_ptr()), 1)
    require(words[0] == 0xDEADBEEF and words[2] == 0xDEADBEEF, "a float32 item's neighbours are untouched")
    require(words[1] == expected[case_id], "the float32 word of case " + String(case_id))


def _whole_word(case_id: Int) raises:
    """Eight-byte targets: a floating one (an integer's nearest float64) and an int64 one (the word itself)."""
    var source: List[UInt64] = [0x7FF8000000000001, 0x3FF8000000000000, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF,
        0xFFFFFFFFFFFFFFFF, 1, 0xFFFFFFFFFFFFFFFE, 0x7FFFFFFFFFFFFFFF]
    var kinds: List[Int] = [CAST_KIND_FLOAT, CAST_KIND_FLOAT, CAST_KIND_SIGNED, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED,
        CAST_KIND_BOOL, CAST_KIND_SIGNED, CAST_KIND_SIGNED]
    # NaN and 1.5 as they are, -2^63, -1, 2^64 (the largest uint64 rounds up), 1; then -2 and 2^63 - 1 as int64
    var expected: List[UInt64] = [0x7FF8000000000001, 0x3FF8000000000000, 0xC3E0000000000000, 0xBFF0000000000000,
        0x43F0000000000000, 0x3FF0000000000000, 0xFFFFFFFFFFFFFFFE, 0x7FFFFFFFFFFFFFFF]
    var target = CAST_KIND_FLOAT if case_id < 6 else CAST_KIND_SIGNED
    var words: List[UInt64] = [0xABABABABABABABAB, 0xABABABABABABABAB, 0xABABABABABABABAB]
    _sequence_store(source[case_id], kinds[case_id], target, 8, Int(words.unsafe_ptr()), 1)
    require(words[0] == 0xABABABABABABABAB and words[2] == 0xABABABABABABABAB,
            "an eight-byte item's neighbours are untouched")
    require(words[1] == expected[case_id], "the eight-byte word of case " + String(case_id))


def _refused(case_id: Int) raises:
    var kinds: List[String] = ["c", "O", "", "f", "f", "i", "b"]
    var widths: List[Int] = [8, 8, 8, 1, 16, 3, 0]
    var kind = String("i")
    var width = 4
    var refused = False
    try:
        sequence_promote(kind, width, kinds[case_id], widths[case_id])
    except error:
        refused = String(error).find("TypeError: inputs must contain supported numeric scalars") >= 0
    require(refused, "a kind or width no numeric column has is refused: case " + String(case_id))
    require(kind == "i" and width == 4, "a refused column leaves the promotion as it was")


def test_a_float32_target() raises:
    check_cases("float32", FLOAT32_CASES, _float32_word)


def test_an_eight_byte_target() raises:
    check_cases("whole", WHOLE_CASES, _whole_word)


def test_an_unsupported_column() raises:
    check_cases("refused", REFUSED_CASES, _refused)


def test_kind_codes() raises:
    require(sequence_kind_code("f") == CAST_KIND_FLOAT and sequence_kind_code("i") == CAST_KIND_SIGNED
            and sequence_kind_code("b") == CAST_KIND_BOOL and sequence_kind_code("u") == CAST_KIND_UNSIGNED,
            "the code of each kind letter")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
