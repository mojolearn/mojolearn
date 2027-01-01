# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SAFE INPUT AT THE C INTERFACE (lane w461, 2026-12-17; ~/mojolearn-evidence/briefs-20261217/_common.md): no
descriptor, table, Arrow struct, block shape or DLPack tensor a caller hands the core can crash it, read outside what
it states, or wrap a size. Every reader lane w461 touched is given a small valid input (it still loads), then the
damaged forms of its words (checks/native_tests/damaged_bytes.mojo `damaged_cases`: truncations, byte flips, 0xFF /
0x00 / 0x7F runs), each answered with an error or an answer, never a crash; then one hand-made case per gap fixed,
its refusal asserted.

WHAT IS DAMAGED. The words that are numbers (dtype, rank, extents, counts, lengths, offsets, kinds). An ADDRESS word
(data, buffers, a piece's pointers) and a stride are the caller's statement about its own memory, which no reader can
prove: each damaged case has them put back, and a case whose numbers still claim more of the caller's buffer than the
fixture holds (a caller lying about its memory) is not run; every case whose words alone must be refused is run and
its refusal asserted (a negative extent or count, a rank outside 0 .. 8, a size that wraps, pieces that do not cover
the rows).

PARALLEL: the damaged cases of each reader are independent rows across the host's cores (`check_cases`). Light: a few
hundred cases of words, tens of values each; the hand cases are single calls.

The fault arms (tools/identity_lanes/native_faults.checks, faults-safe-admission-*):
  core/sabotage/safe_admission_extents_wrap.patch    (sizes: the extents' product wraps: test_hand_admission_array)
  core/sabotage/safe_admission_null_data.patch       (NULL with a count: test_hand_admission_array)
  core/sabotage/safe_admission_arrow_span.patch      (spans: an Arrow offset past int64: test_hand_arrow)
  core/sabotage/safe_admission_block_extent.patch    (a negative block extent: test_hand_block_extents)
"""
from std.testing import TestSuite
from std.memory import bitcast
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.damaged_bytes import damaged_cases
from core.admission_array import admission_array, admission_item_bytes, ADMIT_STRIDED_WORDS
from core.admission_array import admission_dst_described, ADMIT_LAYOUT_COLUMN_MAJOR
from core.admission_table import table_admit
from core.arrow_table_plan import arrow_column_strided, table_numeric_array
from core.category_map import category_keys_from_arrow_text, CategoryKeyPtr
from core.member_array_block import member_array_extents_check
from core.array_contiguous import array_contiguous_bytes
from core.dlpack_in import dlpack_describe
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I8

comptime _CASES = 400
comptime _BIG = 6148914691236517206  # three of them sum to 2 modulo 2^64
comptime _NEAR_MAX = 9223372036854775805  # Int.MAX - 2
comptime _TWO_59 = 576460752303423488


# ---- words <-> bytes (little-endian), the damaged cases' carrier


def _bytes_of(words: List[Int64]) -> List[UInt8]:
    var out = List[UInt8](capacity=len(words) * 8)
    for k in range(len(words)):  # small-loop(a fixture's words)
        var u = bitcast[DType.uint64](words[k])
        for b in range(8):  # small-loop(one word's bytes)
            out.append(UInt8(Int((u >> UInt64(8 * b)) & UInt64(255))))
    return out^


def _words_of(bytes: List[UInt8], count: Int) -> List[Int64]:
    """`count` little-endian words of `bytes` (a truncated case: the missing bytes 0, extra bytes dropped)."""
    var out = List[Int64](length=count, fill=Int64(0))
    for k in range(count):  # small-loop(a fixture's words)
        var u = UInt64(0)
        for b in range(8):  # small-loop(one word's bytes)
            var at = 8 * k + b
            if at < len(bytes):
                u |= UInt64(Int(bytes[at])) << UInt64(8 * b)
        out[k] = bitcast[DType.int64](u)
    return out^


def _abs(v: Int) -> Int:
    return v if v >= 0 else -v


def _refused(problem: String, ok: Bool, what: String) raises:
    """`ok` is True when the call answered; the case must have been refused."""
    if ok:
        raise Error(what + ": answered where its words must be refused")
    _ = problem


# ---- the strided descriptor (core/admission_array.mojo)


def _desc(data: Int, dtype: Int, extents: List[Int], strides: List[Int]) -> List[Int64]:
    var w = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
    w[0] = Int64(data)
    w[1] = Int64(dtype)
    w[2] = Int64(len(extents))
    for a in range(len(extents)):  # small-loop(the fixture's axes)
        w[6 + a] = Int64(extents[a])
        w[14 + a] = Int64(strides[a])
    return w^


def test_admission_array_damaged() raises:
    var values: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var data = Int(values.unsafe_ptr())
    var shape: List[Int] = [2, 3]
    var strides: List[Int] = [24, 8]
    var good = _desc(data, MEMBER_F64, shape, strides)
    var held = List[UInt64]()
    var a = admission_array(Int(good.unsafe_ptr()), 15, 511, String("X"), False, False, held)
    require(a.rows == 2 and a.cols == 3 and not a.copied, "the valid descriptor is taken by pointer")
    var cases = damaged_cases(_bytes_of(good), 461, _CASES)
    var cp = cases.unsafe_ptr()
    var held_bytes = 48

    def one_case(i: Int) raises {imm cp, imm data, imm held_bytes}:
        var w = _words_of(cp[i], ADMIT_STRIDED_WORDS)
        w[0] = Int64(data)  # the caller's address, its flags and its count word put back (module note)
        w[4] = 0
        w[5] = 0
        w[14] = 24
        w[15] = 8
        for k in range(16, 22):  # small-loop(the unused stride words)
            w[k] = 0
        var rank = Int(w[2])
        var must_refuse = rank < 0 or rank > 8
        var reach = 0.0
        var any_zero = False
        if not must_refuse:
            var item = admission_item_bytes(Int(w[1]))
            # the core's own order: the trailing axes' product, then times the first extent, then its bytes
            # (core/admission_array.mojo); a step past 9.3e18 surely wraps int64
            var outer = Int(w[6]) if rank >= 1 else 1
            var inner = 1.0
            if outer < 0:
                must_refuse = True
            for ax in range(rank):  # small-loop(the case's axes)
                var ext = Int(w[6 + ax])
                if ext < 0:
                    must_refuse = True
                if ext == 0:
                    any_zero = True
                if ax >= 1:
                    inner *= Float64(ext)
                    if inner > 9.3e18:
                        must_refuse = True
                reach += Float64(max(ext - 1, 0)) * Float64(_abs(Int(w[14 + ax])))
            if Float64(outer) * inner > 9.3e18 or Float64(outer) * inner * 16.0 > 9.3e18:
                must_refuse = True
            reach += Float64(item)
        if not must_refuse and not any_zero and reach > Float64(held_bytes):
            return  # its numbers claim more of the caller's buffer than it holds: a lie about memory, not run
        var mine = List[UInt64]()
        var ok = False
        var problem = String("")
        try:
            _ = admission_array(Int(w.unsafe_ptr()), 15, 511, String("X"), False, False, mine)
            ok = True
        except err:
            problem = String(err)
        if must_refuse:
            _refused(problem, ok, "admission_array case " + String(i))
        _ = len(w)

    check_cases("admission_array damaged", len(cases), one_case)
    _ = len(cases)
    _ = len(values)


def test_hand_admission_array() raises:
    var values: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var data = Int(values.unsafe_ptr())
    var held = List[UInt64]()
    # two negative extents whose product is positive (was taken: their product 1 passed the negative test)
    var neg: List[Int] = [2, -1, -1]
    var st: List[Int] = [4, 4, 4]
    var d1 = _desc(data, MEMBER_F32, neg, st)
    var got = String("(admitted)")
    try:
        _ = admission_array(Int(d1.unsafe_ptr()), 15, 511, String("X"), False, False, held)
    except e:
        got = String(e)
    require(got.find("negative extent") >= 0, "two negative extents: " + got)
    # extents whose product wraps to 0 (2^32 x 2^32 x 2^32)
    var wide: List[Int] = [4294967296, 4294967296, 4294967296]
    var d2 = _desc(data, MEMBER_F32, wide, st)
    got = String("(admitted)")
    try:
        _ = admission_array(Int(d2.unsafe_ptr()), 15, 511, String("X"), False, False, held)
    except e:
        got = String(e)
    require(got.startswith("ValueError"), "a wrapping element count: " + got)
    # NULL data with elements (was taken by pointer: address 0 handed to the member)
    var three: List[Int] = [3]
    var s4: List[Int] = [4]
    var d3 = _desc(0, MEMBER_F32, three, s4)
    got = String("(admitted)")
    try:
        _ = admission_array(Int(d3.unsafe_ptr()), 15, 511, String("X"), False, False, held)
    except e:
        got = String(e)
    require(got.find("NULL") >= 0, "NULL data with 3 elements: " + got)
    _ = len(d1)
    _ = len(d2)
    _ = len(d3)
    _ = len(values)



def test_hand_dst_described() raises:
    """A dst given as a writable descriptor (core/admission_array.mojo `admission_dst_described`, the C root's
    `_dst_described`; lane w461a): the valid C- and F-dense matrices and a NULL of no elements are taken as before; a
    count that wraps (2^32 x 2^32: was 0, so the NULL test passed and the write was sized by it) is refused."""
    var values: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var data = Int(values.unsafe_ptr())
    var rows = -1
    var cols = -1
    var shape: List[Int] = [3, 2]
    var c_st: List[Int] = [16, 8]
    var dc = _desc(data, MEMBER_F64, shape, c_st)
    var word = admission_dst_described(Int(dc.unsafe_ptr()), String("output 0"), rows, cols)
    require(word == MEMBER_F64 and rows == 3 and cols == 2, "a C-dense 3 x 2 dst")
    var f_st: List[Int] = [8, 24]
    var df = _desc(data, MEMBER_F64, shape, f_st)
    word = admission_dst_described(Int(df.unsafe_ptr()), String("output 0"), rows, cols)
    require(word == (MEMBER_F64 | ADMIT_LAYOUT_COLUMN_MAJOR) and rows == 3 and cols == 2, "an F-dense 3 x 2 dst")
    var none: List[Int] = [0, 2]
    var dn = _desc(0, MEMBER_F64, none, c_st)
    word = admission_dst_described(Int(dn.unsafe_ptr()), String("output 0"), rows, cols)
    require(word == MEMBER_F64 and rows == 0 and cols == 2, "a NULL dst of no rows is taken")
    var wide: List[Int] = [4294967296, 4294967296]
    var w_st: List[Int] = [34359738368, 8]
    var dw = _desc(data, MEMBER_F64, wide, w_st)
    var got = String("(taken)")
    try:
        _ = admission_dst_described(Int(dw.unsafe_ptr()), String("output 0"), rows, cols)
    except e:
        got = String(e)
    require(got.find("larger than any memory") >= 0, "a dst whose count wraps: " + got)
    _ = len(dc)
    _ = len(df)
    _ = len(dn)
    _ = len(dw)
    _ = len(values)

# ---- the table X (core/admission_table.mojo): table words + two pieces (NUMBERS, CELLS)

comptime _T = 6        # table words
comptime _P = 12       # piece words


def test_table_damaged() raises:
    var nums: List[Float64] = [1.0, 2.0, 3.0]
    var n_shape: List[Int] = [3]
    var n_strides: List[Int] = [8]
    var ndesc = _desc(Int(nums.unsafe_ptr()), MEMBER_F64, n_shape, n_strides)
    var tags: List[UInt8] = [3, 1, 0]  # TEXT, INTEGER, NONE
    var cell_words: List[Int64] = [0, 7, 0]
    var text: List[UInt8] = [97, 98, 99, 0]
    var offsets: List[Int64] = [0, 3, 3, 3]
    var words = List[Int64](length=_T + 2 * _P, fill=Int64(0))
    words[0] = 3  # rows
    words[1] = 2  # cols
    words[2] = 2  # pieces
    var pieces_at = Int(words.unsafe_ptr()) + 8 * _T
    words[3] = Int64(pieces_at)
    # piece 0: NUMBERS, feature 0, 3 rows
    words[_T + 0] = 1
    words[_T + 1] = 0
    words[_T + 2] = 3
    words[_T + 4] = Int64(Int(ndesc.unsafe_ptr()))
    # piece 1: CELLS, feature 1, 3 rows
    words[_T + _P + 0] = 2
    words[_T + _P + 1] = 1
    words[_T + _P + 2] = 3
    words[_T + _P + 4] = Int64(Int(tags.unsafe_ptr()))
    words[_T + _P + 5] = Int64(Int(cell_words.unsafe_ptr()))
    words[_T + _P + 6] = Int64(Int(text.unsafe_ptr()))
    words[_T + _P + 7] = Int64(Int(offsets.unsafe_ptr()))
    var held = List[UInt64]()
    var t = table_admit(String("X"), Int(words.unsafe_ptr()), held)
    require(t.rows == 3 and t.cols == 2 and t.keyed == 1, "the valid table loads")
    var cases = damaged_cases(_bytes_of(words), 4612, _CASES)
    var cp = cases.unsafe_ptr()
    var good_p = words.unsafe_ptr()

    def one_case(i: Int) raises {imm cp, imm good_p}:
        var w = _words_of(cp[i], _T + 2 * _P)
        var pieces = Int(w.unsafe_ptr()) + 8 * _T
        w[3] = Int64(pieces)  # every address put back; the piece words beyond kind, feature and rows too
        for p in range(2):  # small-loop(the fixture's pieces)
            for k in range(3, _P):  # small-loop(one piece's other words)
                w[_T + p * _P + k] = good_p[_T + p * _P + k]
        var rows = Int(w[0])
        var cols = Int(w[1])
        var n_pieces = Int(w[2])
        # what core/admission_table.mojo `table_admit` refuses from the words alone, before any piece's buffer is read
        var must_refuse = rows < 0 or cols <= 0 or n_pieces < 0 or (rows > 0 and cols > n_pieces)
        if not must_refuse and (n_pieces > 2 or cols > 64):
            return  # pieces past the two the caller holds, or a width no piece backs: not run
        if not must_refuse:
            var covered = List[Int](length=cols, fill=0)
            var wraps = False
            for p in range(n_pieces):  # small-loop(the case's pieces)
                var kind = Int(w[_T + p * _P])
                var feature = Int(w[_T + p * _P + 1])
                var n = Int(w[_T + p * _P + 2])
                if kind < 1 or kind > 5:
                    must_refuse = True
                    break
                if kind != Int(good_p[_T + p * _P]):
                    return  # another kind reads its pointers as another struct: a lie about memory, not run
                if feature < 0 or feature >= cols or n < 0:
                    must_refuse = True
                    break
                if n > Int.MAX - covered[feature]:
                    wraps = True  # the core's checked sum refuses it
                    break
                covered[feature] += n
            if wraps:
                must_refuse = True
            elif not must_refuse:
                for j in range(cols):  # small-loop(the case's columns)
                    if covered[j] != rows:
                        must_refuse = True
                if not must_refuse:
                    for p in range(n_pieces):  # small-loop(the case's pieces)
                        if Int(w[_T + p * _P + 2]) > 3:
                            return  # more rows than the fixture's buffers hold: a lie about memory, not run
        var mine = List[UInt64]()
        var ok = False
        var problem = String("")
        try:
            _ = table_admit(String("X"), Int(w.unsafe_ptr()), mine)
            ok = True
        except err:
            problem = String(err)
        if must_refuse:
            _refused(problem, ok, "table case " + String(i))
        _ = len(w)

    check_cases("table damaged", len(cases), one_case)
    _ = len(cases)
    _ = len(words)
    _ = len(ndesc)
    _ = len(nums)
    _ = len(tags)
    _ = len(cell_words)
    _ = len(text)
    _ = len(offsets)


def _table_refusal(words: List[Int64]) -> String:
    var held = List[UInt64]()
    try:
        _ = table_admit(String("X"), Int(words.unsafe_ptr()), held)
    except e:
        return String(e)
    return String("(admitted)")


def test_hand_table() raises:
    var dummy: List[Int64] = [0, 0, 0, 0]
    # three pieces of one column whose rows sum to 2 modulo 2^64 (was taken, then the pieces wrote past the X)
    var w = List[Int64](length=_T + 3 * _P, fill=Int64(0))
    w[0] = 2
    w[1] = 1
    w[2] = 3
    w[3] = Int64(Int(w.unsafe_ptr()) + 8 * _T)
    for p in range(3):  # small-loop(the case's pieces)
        w[_T + p * _P] = 1
        w[_T + p * _P + 2] = _BIG
        w[_T + p * _P + 4] = Int64(Int(dummy.unsafe_ptr()))
    var got = _table_refusal(w)
    require(got.startswith("ValueError"), "piece rows that wrap: " + got)
    # a CELLS piece of one row with NULL tags
    var c = List[Int64](length=_T + _P, fill=Int64(0))
    c[0] = 1
    c[1] = 1
    c[2] = 1
    c[3] = Int64(Int(c.unsafe_ptr()) + 8 * _T)
    c[_T] = 2
    c[_T + 2] = 1
    var words1: List[Int64] = [0]
    var offs: List[Int64] = [0, 3]
    var text: List[UInt8] = [97, 98, 99]
    c[_T + 5] = Int64(Int(words1.unsafe_ptr()))
    c[_T + 6] = Int64(Int(text.unsafe_ptr()))
    c[_T + 7] = Int64(Int(offs.unsafe_ptr()))
    got = _table_refusal(c)
    require(got.find("NULL") >= 0, "a cells piece with NULL tags: " + got)
    # the same piece with its tags and NULL text under a 3-byte text cell
    var tag: List[UInt8] = [3]
    c[_T + 4] = Int64(Int(tag.unsafe_ptr()))
    c[_T + 6] = 0
    got = _table_refusal(c)
    require(got.find("NULL") >= 0, "NULL text under a text cell: " + got)
    # NULL text under an EMPTY text cell is no corrupt piece (lane w461a: the NULL-text rows variant takes it; any
    # refusal left is the column's own words, never the NULL one)
    var empty_offs: List[Int64] = [0, 0]
    c[_T + 7] = Int64(Int(empty_offs.unsafe_ptr()))
    got = _table_refusal(c)
    require(got.find("NULL") < 0, "NULL text under an empty text cell: " + got)
    _ = len(empty_offs)
    # a CODES piece whose codes are NULL
    var ext: List[Int] = [2]
    var one: List[Int] = [1]
    var codes = _desc(0, MEMBER_I8, ext, one)
    var k = List[Int64](length=_T + _P, fill=Int64(0))
    k[0] = 2
    k[1] = 1
    k[2] = 1
    k[3] = Int64(Int(k.unsafe_ptr()) + 8 * _T)
    k[_T] = 5
    k[_T + 2] = 2
    k[_T + 4] = Int64(Int(codes.unsafe_ptr()))
    got = _table_refusal(k)
    require(got.find("NULL") >= 0, "codes at NULL: " + got)
    # a FIXED_TEXT piece whose row offsets wrap (4 rows x 2^62 bytes)
    var f = List[Int64](length=_T + _P, fill=Int64(0))
    f[0] = 4
    f[1] = 1
    f[2] = 1
    f[3] = Int64(Int(f.unsafe_ptr()) + 8 * _T)
    f[_T] = 3
    f[_T + 2] = 4
    f[_T + 4] = Int64(Int(text.unsafe_ptr()))
    f[_T + 8] = 1
    f[_T + 9] = 4611686018427387904
    got = _table_refusal(f)
    require(got.startswith("ValueError"), "fixed-width row offsets that wrap: " + got)
    _ = len(w)
    _ = len(c)
    _ = len(k)
    _ = len(f)
    _ = len(dummy)
    _ = len(words1)
    _ = len(offs)
    _ = len(text)
    _ = len(tag)
    _ = len(codes)


# ---- Arrow (core/admission_table.mojo `_arrow`, core/arrow_table_plan.mojo, core/category_map.mojo)


def _schema(format_at: Int) -> List[Int64]:
    var s = List[Int64](length=9, fill=Int64(0))
    s[0] = Int64(format_at)
    s[7] = 1  # release: not released (never called)
    return s^


def _array(length: Int, offset: Int, n_buffers: Int, buffers_at: Int) -> List[Int64]:
    var a = List[Int64](length=10, fill=Int64(0))
    a[0] = Int64(length)
    a[2] = Int64(offset)
    a[3] = Int64(n_buffers)
    a[5] = Int64(buffers_at)
    a[8] = 1  # release
    return a^


def _arrow_table(rows: Int, array_at: Int, schema_at: Int) -> List[Int64]:
    var t = List[Int64](length=_T + _P, fill=Int64(0))
    t[0] = Int64(rows)
    t[1] = 1
    t[2] = 1
    t[3] = Int64(Int(t.unsafe_ptr()) + 8 * _T)
    t[_T] = 4
    t[_T + 2] = Int64(rows)
    t[_T + 4] = Int64(array_at)
    t[_T + 5] = Int64(schema_at)
    return t^


def test_hand_arrow() raises:
    var g: List[UInt8] = [103, 0]  # "g": float64
    var values: List[Float64] = [1.5, 2.5]
    var buffers: List[Int64] = [0, Int64(Int(values.unsafe_ptr()))]
    var s = _schema(Int(g.unsafe_ptr()))
    # a clean float64 column is served by pointer (the valid input)
    var a = _array(2, 0, 2, Int(buffers.unsafe_ptr()))
    var t = _arrow_table(2, Int(a.unsafe_ptr()), Int(s.unsafe_ptr()))
    var listed = List[Int64]()
    require(arrow_column_strided(Int(t.unsafe_ptr()), listed), "a clean float64 column is served by pointer")
    var held = List[UInt64]()
    var arr = table_numeric_array(String("y"), Int(t.unsafe_ptr()), 0, held)
    require(arr.rows == 2, "the valid table array loads")
    # an offset whose span wraps: not served by pointer (was: an address past int64)
    var far = _array(1, _NEAR_MAX, 2, Int(buffers.unsafe_ptr()))
    var tf = _arrow_table(1, Int(far.unsafe_ptr()), Int(s.unsafe_ptr()))
    var listed2 = List[Int64]()
    require(not arrow_column_strided(Int(tf.unsafe_ptr()), listed2), "a wrapping Arrow span is not served by pointer")
    var got = String("(admitted)")
    try:
        _ = table_numeric_array(String("y"), Int(tf.unsafe_ptr()), 0, held)
    except e:
        got = String(e)
    require(got.startswith("ValueError"), "a wrapping Arrow span as an array: " + got)
    # a string column whose span wraps, as a table X
    var u: List[UInt8] = [117, 0]  # "u": utf8
    var su = _schema(Int(u.unsafe_ptr()))
    var offs: List[Int32] = [0, 1]
    var sbuf: List[Int64] = [0, Int64(Int(offs.unsafe_ptr())), Int64(Int(u.unsafe_ptr()))]
    var sa = _array(1, _NEAR_MAX, 3, Int(sbuf.unsafe_ptr()))
    var st = _arrow_table(1, Int(sa.unsafe_ptr()), Int(su.unsafe_ptr()))
    got = _table_refusal(st)
    require(got.startswith("ValueError"), "a wrapping Arrow string span: " + got)
    # an Arrow string array whose data buffer is NULL under a 2-byte string; and one of empty strings
    var two: List[Int32] = [0, 2]
    var keys = List[UInt64](length=1, fill=UInt64(0))
    got = String("(keyed)")
    try:
        category_keys_from_arrow_text(0, Int(two.unsafe_ptr()), 0, False, 0, 1,
                                      CategoryKeyPtr(unsafe_from_address=Int(keys.unsafe_ptr())))
    except e:
        got = String(e)
    require(got.find("NULL") >= 0, "a NULL data buffer under a string: " + got)
    var empty: List[Int32] = [0, 0]
    category_keys_from_arrow_text(0, Int(empty.unsafe_ptr()), 0, False, 0, 1,
                                  CategoryKeyPtr(unsafe_from_address=Int(keys.unsafe_ptr())))
    # a fixed-size list ("+w:2") without its child array
    var fl: List[UInt8] = [43, 119, 58, 50, 0]
    var sl = _schema(Int(fl.unsafe_ptr()))
    sl[4] = 1  # one child, its children array NULL
    var al = _array(1, 0, 1, Int(buffers.unsafe_ptr()))
    al[4] = 1
    var tl = _arrow_table(1, Int(al.unsafe_ptr()), Int(sl.unsafe_ptr()))
    tl[1] = 2
    got = String("(admitted)")
    try:
        _ = table_numeric_array(String("X"), Int(tl.unsafe_ptr()), 0, held)
    except e:
        got = String(e)
    require(got.find("child") >= 0, "a fixed-size list without its child: " + got)
    _ = len(g)
    _ = len(values)
    _ = len(buffers)
    _ = len(s)
    _ = len(a)
    _ = len(t)
    _ = len(far)
    _ = len(tf)
    _ = len(u)
    _ = len(su)
    _ = len(offs)
    _ = len(sbuf)
    _ = len(sa)
    _ = len(st)
    _ = len(two)
    _ = len(keys)
    _ = len(empty)
    _ = len(fl)
    _ = len(sl)
    _ = len(al)
    _ = len(tl)


# ---- a block array's rank and extents (core/member_array_block.mojo), the copy's size, a DLPack tensor


def test_block_extents_damaged() raises:
    var good = List[Int64](length=9, fill=Int64(0))  # the rank, then the 8 extents
    good[0] = 2
    good[1] = 2
    good[2] = 3
    member_array_extents_check(1, 2, Int(good.unsafe_ptr()) + 8, MEMBER_F32, String("w"), 0)
    var cases = damaged_cases(_bytes_of(good), 4613, _CASES)
    var cp = cases.unsafe_ptr()

    def one_case(i: Int) raises {imm cp}:
        var w = _words_of(cp[i], 9)
        var rank = Int(w[0])
        var must_refuse = rank < 0 or rank > 8
        var unsure = False
        if not must_refuse:
            # the core's order: a running product, then its bytes; a step past 9.3e18 surely wraps int64, one past
            # 9.1e18 may (not asserted either way)
            var running = 1.0
            for ax in range(rank):  # small-loop(the case's axes)
                var ext = Int(w[1 + ax])
                if ext < 0:
                    must_refuse = True
                running *= Float64(_abs(ext))
                if running > 9.3e18:
                    must_refuse = True
                elif running > 9.1e18:
                    unsure = True
            if running * 16.0 > 9.3e18:
                must_refuse = True
            elif running * 16.0 > 9.1e18:
                unsure = True
        var ok = False
        var problem = String("")
        try:
            member_array_extents_check(1, rank, Int(w.unsafe_ptr()) + 8, MEMBER_F32, String(), i)
            ok = True
        except err:
            problem = String(err)
        if must_refuse:
            _refused(problem, ok, "block case " + String(i))
        elif not ok and not unsure:
            raise Error("block case " + String(i) + ": refused a valid shape: " + problem)
        _ = len(w)

    check_cases("block extents damaged", len(cases), one_case)
    _ = len(cases)


def test_hand_block_extents() raises:
    var neg: List[Int64] = [3, -2]
    var got = String("(admitted)")
    try:
        member_array_extents_check(1, 2, Int(neg.unsafe_ptr()), MEMBER_F32, String("w"), 0)
    except e:
        got = String(e)
    require(got.find("extent 1 is -2") >= 0, "a negative block extent: " + got)
    got = String("(admitted)")
    try:
        member_array_extents_check(1, 9, Int(neg.unsafe_ptr()), MEMBER_F32, String(), 4)
    except e:
        got = String(e)
    require(got.find("array 4") >= 0 and got.find("rank 9") >= 0, "rank 9: " + got)
    got = String("(admitted)")
    try:
        member_array_extents_check(1, 2, 0, MEMBER_F32, String("w"), 0)
    except e:
        got = String(e)
    require(got.find("needs its shape") >= 0, "a NULL shape: " + got)
    var wide: List[Int64] = [4294967296, 4294967296]
    got = String("(admitted)")
    try:
        member_array_extents_check(1, 2, Int(wide.unsafe_ptr()), MEMBER_F32, String("w"), 0)
    except e:
        got = String(e)
    require(got.startswith("ValueError"), "a block size that wraps: " + got)
    _ = len(neg)
    _ = len(wide)


def test_contiguous_and_dlpack() raises:
    var st: List[Int] = [8, 8, 8]
    var wide: List[Int] = [4294967296, 4294967296, 4294967296]
    var d = _desc(1, MEMBER_F64, wide, st)
    var got = String("(sized)")
    try:
        _ = array_contiguous_bytes(Int(d.unsafe_ptr()))
    except e:
        got = String(e)
    require(got.startswith("ValueError"), "a copy whose size wraps: " + got)
    var small: List[Int] = [2, 3]
    var s2: List[Int] = [24, 8]
    var d2 = _desc(1, MEMBER_F64, small, s2)
    require(array_contiguous_bytes(Int(d2.unsafe_ptr())) == 48, "the valid copy's size")
    # an unversioned DLPack tensor (DLManagedTensor: the DLTensor first): float32, 2 x 2^40 x 2^40
    var shape: List[Int64] = [2, 1099511627776, 1099511627776]
    var values: List[Float32] = [1.0]
    var t = List[Int64](length=8, fill=Int64(0))
    t[0] = Int64(Int(values.unsafe_ptr()))
    t[1] = 1  # kDLCPU, device 0
    t[2] = Int64(3) | (Int64(2) << 32) | (Int64(32) << 40) | (Int64(1) << 48)  # ndim 3, kDLFloat, 32 bits, 1 lane
    t[3] = Int64(Int(shape.unsafe_ptr()))
    var dst = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
    var info = List[Int64](length=4, fill=Int64(0))
    got = String("(described)")
    try:
        dlpack_describe(Int(t.unsafe_ptr()), 0, Int(dst.unsafe_ptr()), Int(info.unsafe_ptr()))
    except e:
        got = String(e)
    require(got.startswith("ValueError"), "a DLPack tensor whose count wraps: " + got)
    shape[1] = 1
    shape[2] = 1
    dlpack_describe(Int(t.unsafe_ptr()), 0, Int(dst.unsafe_ptr()), Int(info.unsafe_ptr()))
    require(Int(dst[6]) == 2, "the valid tensor is described")
    _ = len(d)
    _ = len(d2)
    _ = len(shape)
    _ = len(values)
    _ = len(t)
    _ = len(dst)
    _ = len(info)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
