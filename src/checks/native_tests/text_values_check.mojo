# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TEXT VALUES NATIVE CHECK (lane caps2-core, 2026-12-10): core/text_values.mojo, the variable-width gather of
resample's text column (resample/fn_entry.mojo) and the sizing of its output (core/function_call.mojo).

  extent     rank-1 TEXT [values]: the bytes up to the count-th NUL
  longest    the longest value with its NUL, an empty value counted as its NUL, trailing bytes as one more value
  starts     each value's first byte and the end; a NUL count that is not the value count refused in words
  gather     drawn rows (repeats, any order) written one after another; the bytes written; too small an output refused

Expected values from the definitions (the bytes written by hand). No fit, no device: a few bytes in memory.
Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.dlpack_in import dlpack_lower_block, dlpack_lower_one
from core.text_values import text_extent, text_longest_value, text_value_starts, text_gather


def _text(values: List[String]) -> List[UInt8]:
    """The values NUL-ended back to back (the MOJOLEARN_DTYPE_TEXT form)."""
    var out = List[UInt8]()
    for i in range(len(values)):  # small-loop(a fixture's values)
        var b = values[i].as_bytes()
        for k in range(len(b)):  # small-loop(a value's bytes)
            out.append(b[k])
        out.append(UInt8(0))
    return out^


def _value(bytes: List[UInt8], lo: Int, hi: Int) -> String:
    """The text of bytes[lo, hi) without its NUL."""
    var s = String()
    for k in range(lo, hi - 1):  # small-loop(a value's bytes)
        s += chr(Int(bytes[k]))
    return s^


def test_extent_stops_at_the_count_th_nul() raises:
    var words: List[String] = ["ab", "", "cde"]
    var t = _text(words)
    # lane nf-rest (2026-12-12): 2 + 1, 0 + 1 and 3 + 1 bytes are 8 (was 7: miscounted; the starts case below ends at 8)
    require(text_extent(Int(t.unsafe_ptr()), 3) == 8, "ab\\0 \\0 cde\\0 is 8 bytes")
    require(text_extent(Int(t.unsafe_ptr()), 2) == 4, "the first two values are 4 bytes")
    _ = len(t)


def test_longest_counts_the_nul_and_empty_values() raises:
    var words: List[String] = ["ab", "", "cdef", "g"]
    var t = _text(words)
    require(text_longest_value(Int(t.unsafe_ptr()), len(t)) == 5, "cdef with its NUL")
    var empties: List[String] = ["", ""]
    var e = _text(empties)
    require(text_longest_value(Int(e.unsafe_ptr()), len(e)) == 1, "an empty value is its NUL")
    require(text_longest_value(0, 0) == 0, "no bytes, no value")
    _ = len(t)
    _ = len(e)


def test_starts_mark_each_value_and_the_end() raises:
    var words: List[String] = ["ab", "", "cde"]
    var t = _text(words)
    var s = text_value_starts("x", Int(t.unsafe_ptr()), len(t), 3)
    require(len(s) == 4 and s[0] == 0 and s[1] == 3 and s[2] == 4 and s[3] == 8, "starts 0, 3, 4 and the end 8")
    var refused = False
    try:
        _ = text_value_starts("x", Int(t.unsafe_ptr()), len(t), 2)
    except e:
        refused = String(e).find("hold 3 NUL-ended values") >= 0
    require(refused, "two values claimed of bytes holding three: refused in words")
    _ = len(t)


def _strided_texts(t: List[UInt8], values: Int) -> List[Int64]:
    """The `mojolearn_strided` words of the packed texts `t` said to hold `values` values."""
    var w = List[Int64](length=22, fill=Int64(0))
    w[0] = Int64(Int(t.unsafe_ptr()))
    w[1] = 5
    w[2] = 1
    w[5] = Int64(len(t))
    w[6] = Int64(values)
    return w^


def test_described_texts_are_held_to_their_count() raises:
    # lane w712 (core/dlpack_in.mojo DESCRIBED TEXTS): y and a block's array of texts, lowered to the plain TEXT array;
    # a text holding a NUL refused in the one set of words; a sizing ask reads no byte
    comptime WORD = 2048 | 5
    var words: List[String] = ["ab", "", "cde"]
    var t = _text(words)
    var w = _strided_texts(t, 3)
    var one = dlpack_lower_one(Int(w.unsafe_ptr()), WORD, "y")
    require(one.word == 5 and one.data == Int(t.unsafe_ptr()), "y: the values' address and the TEXT word")
    var bad = _strided_texts(t, 2)  # three NULs for two values: a text held one
    var said = String("")
    try:
        _ = dlpack_lower_one(Int(bad.unsafe_ptr()), WORD, "y")
    except e:
        said = String(e)
    require(said.startswith("ValueError: y: a text holds a NUL character"), "refused in words, got " + said)
    require(dlpack_lower_one(Int(bad.unsafe_ptr()), WORD, "y", False).word == 5, "a sizing ask checks no text")
    var short = _strided_texts(t, 4)
    said = String("")
    try:
        _ = dlpack_lower_one(Int(short.unsafe_ptr()), WORD, "y")
    except e:
        said = String(e)
    require(said.find("4 texts were given, but their 8 bytes hold 3") >= 0, "too few texts refused, got " + said)
    var pointers: List[Int] = [Int(w.unsafe_ptr())]
    var dtypes: List[Int64] = [Int64(WORD)]
    var low = dlpack_lower_block(1, 0, Int(pointers.unsafe_ptr()), 0, 0, Int(dtypes.unsafe_ptr()))
    require(low.dtype_copy[0] == 5 and low.ptr_copy[0] == Int(t.unsafe_ptr()) and low.rank_copy[0] == 1
            and MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=low.shape_copy[0])[] == 3,
            "a block's array of texts: its address, TEXT, rank 1, three values")
    _ = low.kept()
    _ = len(pointers)
    _ = len(dtypes)
    _ = len(w)
    _ = len(bad)
    _ = len(short)
    _ = len(t)


def test_gather_writes_the_drawn_rows_in_order() raises:
    var words: List[String] = ["red", "", "green"]
    var t = _text(words)
    var s = text_value_starts("x", Int(t.unsafe_ptr()), len(t), 3)
    var idx: List[Int32] = [2, 0, 2, 1]
    var longest = text_longest_value(Int(t.unsafe_ptr()), len(t))
    var dst = List[UInt8](length=4 * longest, fill=UInt8(255))
    var used = text_gather("x", Int(t.unsafe_ptr()), s, 3, Int(idx.unsafe_ptr()), 4, Int(dst.unsafe_ptr()), len(dst))
    require(used == 6 + 4 + 6 + 1, "green, red, green and the empty value: 17 bytes")
    require(_value(dst, 0, 6) == "green" and _value(dst, 6, 10) == "red" and _value(dst, 10, 16) == "green"
            and dst[16] == 0, "the values in the drawn order, each NUL-ended")
    var refused = False
    var small = List[UInt8](length=8, fill=UInt8(0))
    try:
        _ = text_gather("x", Int(t.unsafe_ptr()), s, 3, Int(idx.unsafe_ptr()), 4, Int(small.unsafe_ptr()), len(small))
    except e:
        refused = String(e).find("need 17 bytes") >= 0
    require(refused, "an output too small for the drawn values is refused in words")
    _ = len(t)
    _ = len(idx)
    _ = len(small)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
