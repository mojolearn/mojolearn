# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane w711 (what the Python and R adapters computed, now one core body for every language). Every
expected value is written out by hand from the inputs here:

  fixed-width texts   (core/text_fixed.mojo) NumPy's UCS4 and bytes cells, in either byte order, stepped forward and
                      back: the UTF-8 bytes of one-, two-, three- and four-byte characters, an empty value, padding
                      dropped, the offsets, the NUL-ended form; refused: a NUL inside a value (NUL-ended only), a
                      surrogate, bytes that are no UTF-8, a buffer one byte short, another column kind
  text lengths        (core/text_column.mojo) a column's offsets from its values' byte lengths; a negative length refused
  nested lists        (core/array_nested.mojo) a 2 x 3 list's extents and int32 elements, float16 halves rounded to
                      even, an empty list of lists, a bare number; refused: lists that are not rectangular, real numbers
                      for an integer dtype, a number out of range
  a table of numbers  (core/table_matrix.mojo) columns of an R data frame as one column-major matrix in their own type,
                      NA as NaN beside a real column and its own word among integers; one column by pointer
  date-times out      (core/result_store.mojo `result_copy_times`) nanoseconds as float64 seconds: a fraction kept, a
                      time before 1970, NaT as NaN"""
from std.memory import unsafe_memcpy
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.array_nested import array_nested
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_DATETIME_NS, MEMBER_BOOL32
from core.table_matrix import table_matrix, TABLE_MATRIX_NUMBERS
from core.result_array import ResultArray
from core.result_store import result_copy_times
from core.text_column import text_column_lengths
from core.text_fixed import (
    TextFixed, text_fixed_open, text_fixed_column, text_fixed_values, TEXT_FIXED_KIND, TEXT_FIXED_UCS4,
    TEXT_FIXED_SWAPPED,
)

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _column(kind: Int, rows: Int, flags: Int, data: Int, itemsize: Int, stride: Int) -> List[Int64]:
    """The twelve words of a `mojolearn_column`."""
    var w = List[Int64](length=12, fill=Int64(0))
    w[0] = Int64(kind)
    w[2] = Int64(rows)
    w[3] = Int64(flags)
    w[4] = Int64(data)
    w[8] = Int64(itemsize)
    w[9] = Int64(stride)
    return w^


def _cells() -> List[UInt32]:
    """Four cells of three characters: "a", "é中" (U+00E9 U+4E2D), "" and U+1F600 "bz"."""
    return [97, 0, 0, 0xE9, 0x4E2D, 0, 0, 0, 0, 0x1F600, 98, 122]


def _want_bytes() -> List[UInt8]:
    return [97, 0xC3, 0xA9, 0xE4, 0xB8, 0xAD, 0xF0, 0x9F, 0x98, 0x80, 98, 122]


def _swapped(v: UInt32) -> UInt32:
    return (v >> 24) | ((v >> 8) & 0xFF00) | ((v << 8) & 0xFF0000) | (v << 24)


def _check_column(desc: List[Int64], ends: List[Int], bytes: List[UInt8], what: String) raises:
    var held = List[Int64]()
    text_fixed_column(text_fixed_open(Int(desc.unsafe_ptr()), String("names")), held, String("names"))
    require(Int(held[0]) == 0, what + ": the first offset")
    for k in range(len(ends)):
        require(Int(held[k + 1]) == ends[k], what + ": the end of value " + String(k))
    var p = _U8P(unsafe_from_address=Int(held.unsafe_ptr()) + 8 * (len(ends) + 1))
    for b in range(len(bytes)):
        require(p[b] == bytes[b], what + ": byte " + String(b))
    _ = len(held)
    _ = len(desc)


def test_fixed_width_texts_as_a_column() raises:
    var cells = _cells()
    var desc = _column(TEXT_FIXED_KIND, 4, TEXT_FIXED_UCS4, Int(cells.unsafe_ptr()), 12, 12)
    _check_column(desc, [1, 6, 6, 12], _want_bytes(), String("UCS4"))
    # backwards: the last cell first, a step of -12 bytes
    var back = _column(TEXT_FIXED_KIND, 4, TEXT_FIXED_UCS4, Int(cells.unsafe_ptr()) + 36, 12, -12)
    _check_column(back, [6, 6, 11, 12], [0xF0, 0x9F, 0x98, 0x80, 98, 122, 0xC3, 0xA9, 0xE4, 0xB8, 0xAD, 97],
                  String("UCS4 reversed"))
    var turned = List[UInt32](length=12, fill=UInt32(0))
    for i in range(12):
        turned[i] = _swapped(cells[i])
    var other = _column(TEXT_FIXED_KIND, 4, TEXT_FIXED_UCS4 | TEXT_FIXED_SWAPPED, Int(turned.unsafe_ptr()), 12, 12)
    _check_column(other, [1, 6, 6, 12], _want_bytes(), String("UCS4 of the other byte order"))
    # NumPy 'S3' cells: "ab", "", "xyz"; every second one of them is "ab", "xyz"
    var raw: List[UInt8] = [97, 98, 0, 0, 0, 0, 120, 121, 122]
    var narrow = _column(TEXT_FIXED_KIND, 3, 0, Int(raw.unsafe_ptr()), 3, 3)
    _check_column(narrow, [2, 2, 5], [97, 98, 120, 121, 122], String("bytes"))
    var stepped = _column(TEXT_FIXED_KIND, 2, 0, Int(raw.unsafe_ptr()), 3, 6)
    _check_column(stepped, [2, 5], [97, 98, 120, 121, 122], String("bytes, every second"))
    _ = len(cells)
    _ = len(turned)
    _ = len(raw)


def test_many_values_are_placed_across_the_tasks() raises:
    # 40000 cells of two characters: value k is "a" when k is even, else "bc", so value k ends at k + k // 2 + 1 when k is
    # even and 3 (k + 1) / 2 when it is odd; the split over the cores moves no byte
    var n = 40000
    var cells = List[UInt32](length=2 * n, fill=UInt32(0))
    for k in range(n):
        cells[2 * k] = UInt32(97 if k % 2 == 0 else 98)
        cells[2 * k + 1] = UInt32(0 if k % 2 == 0 else 99)
    var desc = _column(TEXT_FIXED_KIND, n, TEXT_FIXED_UCS4, Int(cells.unsafe_ptr()), 8, 8)
    var held = List[Int64]()
    text_fixed_column(text_fixed_open(Int(desc.unsafe_ptr()), String("v")), held, String("v"))
    var p = _U8P(unsafe_from_address=Int(held.unsafe_ptr()) + 8 * (n + 1))
    for k in range(n):
        var end = k + k // 2 + 1 if k % 2 == 0 else 3 * (k + 1) // 2
        require(Int(held[k + 1]) == end, "the end of value " + String(k))
        require(p[end - 1] == UInt8(97 if k % 2 == 0 else 99), "the last byte of value " + String(k))
    _ = len(held)
    _ = len(cells)
    _ = len(desc)


def test_fixed_width_texts_nul_ended_and_their_refusals() raises:
    var cells = _cells()
    var desc = _column(TEXT_FIXED_KIND, 4, TEXT_FIXED_UCS4, Int(cells.unsafe_ptr()), 12, 12)
    var f = text_fixed_open(Int(desc.unsafe_ptr()), String("y"))
    var dst = List[UInt8](length=16, fill=UInt8(255))
    require(text_fixed_values(f, Int(dst.unsafe_ptr()), 16, String("y")) == 16, "the 12 bytes and four NULs")
    var want: List[UInt8] = [97, 0, 0xC3, 0xA9, 0xE4, 0xB8, 0xAD, 0, 0, 0xF0, 0x9F, 0x98, 0x80, 98, 122, 0]
    for b in range(16):
        require(dst[b] == want[b], "NUL-ended byte " + String(b))
    require(_refusal(f, 15).find("need 16 bytes") >= 0, "a buffer one byte short: " + _refusal(f, 15))
    # "a", then "b" NUL "c" (a NUL inside), then a lone surrogate
    var bad: List[UInt32] = [97, 0, 0, 98, 0, 99, 0xD800, 0, 0]
    var inside = _column(TEXT_FIXED_KIND, 2, TEXT_FIXED_UCS4, Int(bad.unsafe_ptr()), 12, 12)
    var g = text_fixed_open(Int(inside.unsafe_ptr()), String("y"))
    require(_refusal(g, 64).find("y holds a text value with a NUL character (value 1)") >= 0, _refusal(g, 64))
    var lone = _column(TEXT_FIXED_KIND, 1, TEXT_FIXED_UCS4, Int(bad.unsafe_ptr()) + 24, 12, 12)
    var s = text_fixed_open(Int(lone.unsafe_ptr()), String("y"))
    require(_refusal(s, 64).find("value 0 is not valid Unicode") >= 0, _refusal(s, 64))
    var raw: List[UInt8] = [97, 255]
    var bytes = _column(TEXT_FIXED_KIND, 2, 0, Int(raw.unsafe_ptr()), 1, 1)
    var r = text_fixed_open(Int(bytes.unsafe_ptr()), String("y"))
    require(_refusal(r, 64).find("value 1 is not valid UTF-8") >= 0, _refusal(r, 64))
    var refused = String("")
    var numbers = _column(1, 2, 0, Int(raw.unsafe_ptr()), 1, 1)
    try:
        _ = text_fixed_open(Int(numbers.unsafe_ptr()), String("y"))
    except error:
        refused = String(error)
    require(refused.find("MOJOLEARN_COLUMN_FIXED_TEXT") >= 0, "a column of numbers: " + refused)
    _ = len(cells)
    _ = len(desc)
    _ = len(bad)
    _ = len(inside)
    _ = len(lone)
    _ = len(raw)
    _ = len(bytes)
    _ = len(numbers)


def _refusal(f: TextFixed, room: Int) -> String:
    var dst = List[UInt8](length=64, fill=UInt8(0))
    try:
        _ = text_fixed_values(f, Int(dst.unsafe_ptr()), room, String("y"))
    except error:
        return String(error)
    _ = len(dst)
    return String("(not refused)")


def test_a_columns_offsets_from_its_lengths() raises:
    var lengths: List[Int64] = [3, 0, 2, 5]
    var offsets = List[Int64]()
    text_column_lengths(Int(lengths.unsafe_ptr()), 4, offsets, String("names"))
    var want: List[Int64] = [0, 3, 3, 5, 10]
    require(len(offsets) == 5, "count + 1 offsets")
    for k in range(5):
        require(offsets[k] == want[k], "offset " + String(k))
    lengths[2] = Int64(-1)
    var refused = String("")
    try:
        text_column_lengths(Int(lengths.unsafe_ptr()), 4, offsets, String("names"))
    except error:
        refused = String(error)
    require(refused.find("value 2 has the length -1") >= 0, "a negative length: " + refused)
    _ = len(lengths)


def _nested(levels: List[List[Int64]], values: Int, count: Int, dtype: Int, target: Int, dst: Int, dst_bytes: Int,
            mut shape: List[Int64]) -> String:
    """`array_nested` of the given counts: its extents into `shape`, "" or its refusal."""
    var at = List[Int](length=max(len(levels), 1), fill=0)
    var widths = List[Int64](length=max(len(levels), 1), fill=Int64(0))
    for k in range(len(levels)):
        at[k] = Int(levels[k].unsafe_ptr())
        widths[k] = Int64(len(levels[k]))
    shape = List[Int64](length=8, fill=Int64(-7))
    try:
        array_nested(len(levels), Int(at.unsafe_ptr()), Int(widths.unsafe_ptr()), values, count, dtype, target, dst,
                     dst_bytes, Int(shape.unsafe_ptr()))
    except error:
        return String(error)
    _ = len(at)
    _ = len(widths)
    _ = levels
    return String("")


def _levels(outer: List[Int64], inner: List[Int64]) -> List[List[Int64]]:
    """The counts of one level, or of two (`inner` not empty)."""
    var levels = List[List[Int64]]()
    levels.append(outer.copy())
    if len(inner) > 0:
        levels.append(inner.copy())
    return levels^


def test_a_nested_list_is_one_array() raises:
    var whole: List[Int64] = [1, 2, 3, 4, 5, 6]
    var ints = List[Int32](length=6, fill=Int32(0))
    var shape = List[Int64]()
    var at_ints = Int(ints.unsafe_ptr())
    var said = _nested(_levels([2], [3, 3]), Int(whole.unsafe_ptr()), 6, MEMBER_I64, MEMBER_I32, at_ints, 24, shape)
    require(said == "" and shape[0] == 2 and shape[1] == 3 and ints[0] == 1 and ints[5] == 6, "[[1,2,3],[4,5,6]]: " + said)
    # 1/3 is 0x3555 as float16; 1 + 2^-11 lies between 0x3C00 and 0x3C01 and rounds to the even one
    var reals: List[Float64] = [0.3333333333333333, 1.00048828125]
    var halves = List[UInt16](length=2, fill=UInt16(0))
    var pair = _levels([2], List[Int64]())
    said = _nested(pair, Int(reals.unsafe_ptr()), 2, MEMBER_F64, 6, Int(halves.unsafe_ptr()), 4, shape)
    require(said == "" and halves[0] == 0x3555 and halves[1] == 0x3C00, "float16: " + said)
    said = _nested(_levels([2], [0, 0]), 0, 0, MEMBER_I64, MEMBER_I32, 0, 0, shape)
    require(said == "" and shape[0] == 2 and shape[1] == 0, "[[], []]: " + said)
    said = _nested(List[List[Int64]](), Int(whole.unsafe_ptr()), 1, MEMBER_I64, MEMBER_I32, at_ints, 24, shape)
    require(said == "" and ints[0] == 1, "a bare number: " + said)
    # refused: [[1, 2], [3]], [1, [2]] (a value that is no list beside one), [1.5] as int32, 2^40 as int32
    said = _nested(_levels([2], [2, 1]), Int(whole.unsafe_ptr()), 3, MEMBER_I64, MEMBER_I32, at_ints, 24, shape)
    require(said.find("not rectangular") >= 0, "[[1,2],[3]]: " + said)
    # [[1, 2], [3], [4, 5, 6]] holds the six numbers a 3 x 2 list would: only its counts tell
    said = _nested(_levels([3], [2, 1, 3]), Int(whole.unsafe_ptr()), 6, MEMBER_I64, MEMBER_I32, at_ints, 24, shape)
    require(said.find("not rectangular") >= 0, "[[1,2],[3],[4,5,6]]: " + said)
    said = _nested(_levels([2], [-1, 1]), Int(whole.unsafe_ptr()), 1, MEMBER_I64, MEMBER_I32, at_ints, 24, shape)
    require(said.find("not rectangular") >= 0, "[1,[2]]: " + said)
    said = _nested(pair, Int(reals.unsafe_ptr()), 2, MEMBER_F64, MEMBER_I32, at_ints, 24, shape)
    require(said.find("TypeError") == 0 and said.find("int32") >= 0, "real numbers as int32: " + said)
    whole[1] = Int64(1099511627776)
    said = _nested(pair, Int(whole.unsafe_ptr()), 2, MEMBER_I64, MEMBER_I32, at_ints, 24, shape)
    require(said.find("OverflowError") == 0 and said.find("1099511627776") >= 0, "2^40 as int32: " + said)
    _ = len(whole)
    _ = len(reals)
    _ = len(halves)
    _ = len(ints)


def test_date_times_leave_as_seconds() raises:
    # 1.5 s, one quarter of a second before 1970, NaT
    var ns: List[Int64] = [1500000000, -250000000, Int64(-9223372036854775807) - Int64(1)]
    var raw = List[UInt8](length=24, fill=UInt8(0))
    unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(raw.unsafe_ptr())),
                  src=_U8P(unsafe_from_address=Int(ns.unsafe_ptr())), count=24)
    _ = len(ns)
    var field = ResultArray(String("when"), MEMBER_DATETIME_NS, 1, 3, 0, raw^)
    var out = List[Float64](length=3, fill=0.0)
    var desc = List[Int64](length=22, fill=Int64(0))
    desc[0] = Int64(Int(out.unsafe_ptr()))
    desc[2] = Int64(1)
    desc[6] = Int64(3)
    desc[14] = Int64(8)
    result_copy_times(field, Int(desc.unsafe_ptr()), Int64(1000000000))
    require(out[0] == 1.5 and out[1] == -0.25 and out[2] != out[2], "seconds: " + String(out[0]) + ", " + String(out[1]))
    _ = len(desc)
    _ = len(out)


comptime _INT_MIN = Int32(-2147483647) - Int32(1)


def _numbers_table(columns: List[List[Int]], rows: Int, mut words: List[Int64]) -> Int:
    """A `mojolearn_table` of one NUMBERS piece a column, each given as {address, dtype, flags, stride}, laid out in
    `words` (the table's six, twelve a piece, a rank-1 descriptor's twenty-two each); its address."""
    var n = len(columns)
    words = List[Int64](length=6 + 34 * n, fill=Int64(0))
    var base = Int(words.unsafe_ptr())
    words[0] = Int64(rows)
    words[1] = Int64(n)
    words[2] = Int64(n)
    words[3] = Int64(base + 8 * 6)
    for j in range(n):
        var at = 6 + 12 * j
        var d = 6 + 12 * n + 22 * j
        words[at] = Int64(TABLE_MATRIX_NUMBERS)
        words[at + 1] = Int64(j)
        words[at + 2] = Int64(rows)
        words[at + 4] = Int64(base + 8 * d)
        words[d] = Int64(columns[j][0])
        words[d + 1] = Int64(columns[j][1])
        words[d + 2] = Int64(1)
        words[d + 4] = Int64(columns[j][2])
        words[d + 6] = Int64(rows)
        words[d + 14] = Int64(columns[j][3])
    return base


def test_a_table_of_numbers_is_the_matrix_its_columns_spell() raises:
    # R's data.frame(a = c(1L, NA, 3L), b = c(0.5, 1, 2), c = c(TRUE, FALSE, TRUE)); 4: the NA mark
    var a: List[Int32] = [1, _INT_MIN, 3]
    var b: List[Float64] = [0.5, 1.0, 2.0]
    var c: List[Int32] = [1, 0, 1]
    var ints: List[Int] = [Int(a.unsafe_ptr()), MEMBER_I32, 4, 4]
    var reals: List[Int] = [Int(b.unsafe_ptr()), MEMBER_F64, 0, 8]
    var flags: List[Int] = [Int(c.unsafe_ptr()), MEMBER_BOOL32, 4, 4]
    var table = List[Int64]()
    var desc = List[Int64]()
    var held = List[UInt64]()
    # with a real column: float64, NA as NaN, column after column
    var three: List[List[Int]] = [ints.copy(), reals.copy(), flags.copy()]
    require(table_matrix(_numbers_table(three, 3, table), False, desc, held), "three number columns are a matrix")
    require(Int(desc[1]) == MEMBER_F64 and Int(desc[2]) == 2 and Int(desc[4]) == 0 and Int(desc[6]) == 3
            and Int(desc[7]) == 3 and Int(desc[14]) == 8 and Int(desc[15]) == 24, "the float64 matrix's words")
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(desc[0]))
    require(p[0] == 1.0 and p[1] != p[1] and p[2] == 3.0, "the integers, NA as NaN")
    require(p[3] == 0.5 and p[4] == 1.0 and p[5] == 2.0, "the doubles")
    require(p[6] == 1.0 and p[7] == 0.0 and p[8] == 1.0, "the logicals")
    # integers and logicals: int32, NA its own word and the mark kept
    var two: List[List[Int]] = [ints.copy(), flags.copy()]
    require(table_matrix(_numbers_table(two, 3, table), False, desc, held), "two whole-number columns are a matrix")
    require(Int(desc[1]) == MEMBER_I32 and Int(desc[4]) == 4 and Int(desc[15]) == 12, "the int32 matrix's words")
    var q = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(desc[0]))
    require(q[0] == 1 and q[1] == _INT_MIN and q[2] == 3 and q[3] == 1 and q[4] == 0 and q[5] == 1, "the int32 matrix")
    # (lane w855: the matrix is `held`'s memory; the assignment below ends that value, so without this line it was freed
    # at the call above, before the reads through its address)
    _ = len(held)
    # one column is its own memory, here every second element of b read backwards: 2, 0.5
    held = List[UInt64]()
    var back: List[Int] = [Int(b.unsafe_ptr()) + 16, MEMBER_F64, 0, -16]
    var one: List[List[Int]] = [back.copy()]
    require(table_matrix(_numbers_table(one, 2, table), False, desc, held), "one number column is a matrix")
    require(Int(desc[0]) == Int(b.unsafe_ptr()) + 16 and Int(desc[14]) == -16 and Int(desc[7]) == 1 and len(held) == 0,
            "one column by pointer")
    # beside another column it is copied by its stride
    var pair: List[List[Int]] = [back.copy(), back.copy()]
    require(table_matrix(_numbers_table(pair, 2, table), False, desc, held), "two stepped columns are a matrix")
    var r = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(desc[0]))
    require(r[0] == 2.0 and r[1] == 0.5 and r[2] == 2.0 and r[3] == 0.5, "stepped columns")
    _ = len(held)  # (the same: read through its address just above)
    # a sizing question copies nothing; a column of cells, or fewer rows than the table's, is not this body's
    held = List[UInt64]()
    require(table_matrix(_numbers_table(three, 3, table), True, desc, held) and len(held) == 0, "a sizing question")
    table[6] = Int64(2)
    require(not table_matrix(Int(table.unsafe_ptr()), False, desc, held), "a table with a column of cells")
    table[6] = Int64(TABLE_MATRIX_NUMBERS)
    table[0] = Int64(4)
    require(not table_matrix(Int(table.unsafe_ptr()), False, desc, held), "columns shorter than the table")
    _ = len(a)
    _ = len(b)
    _ = len(c)
    _ = len(table)
    _ = len(held)


def test_a_wide_split_of_a_number_table_moves_no_value() raises:
    # 3 columns of 30000 rows, value 100000 j + r: float32, float64, float32, so the matrix is float64
    var rows = 30000
    var narrow = List[Float32](length=2 * rows, fill=Float32(0.0))
    var wide = List[Float64](length=rows, fill=0.0)
    for r in range(rows):
        narrow[r] = Float32(r)
        wide[r] = Float64(100000 + r)
        narrow[rows + r] = Float32(200000 + r)
    var first: List[Int] = [Int(narrow.unsafe_ptr()), MEMBER_F32, 0, 4]
    var second: List[Int] = [Int(wide.unsafe_ptr()), MEMBER_F64, 0, 8]
    var third: List[Int] = [Int(narrow.unsafe_ptr()) + 4 * rows, MEMBER_F32, 0, 4]
    var columns: List[List[Int]] = [first.copy(), second.copy(), third.copy()]
    var table = List[Int64]()
    var desc = List[Int64]()
    var held = List[UInt64]()
    require(table_matrix(_numbers_table(columns, rows, table), False, desc, held), "three real columns are a matrix")
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(desc[0]))
    for j in range(3):
        for r in range(rows):
            require(p[j * rows + r] == Float64(100000 * j + r), "column " + String(j) + ", row " + String(r))
    _ = len(narrow)
    _ = len(wide)
    _ = len(table)
    _ = len(held)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
