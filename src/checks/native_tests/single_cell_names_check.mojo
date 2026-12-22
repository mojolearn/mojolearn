# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane extras-into-core (formats/single_cell_names.mojo): the AnnData / MuData front-ends' name and
layout work now in core. Every expectation is written out by hand from the inputs here (light fixtures: a handful of
names, a 3 x 4 table), as pandas' get_indexer / Index.intersection / isin and NumPy's tile / repeat / reshape give them,
not taken from a run of the old Python or of the code under test:

  name_positions   names found in order; a mask's set entries; every position; the refusal naming the first unknown
                   name and the first five ({first}, {unknown})
  text columns     (lane w663, task L2) a column as Arrow lends it (int32 offsets from 2, a NUL inside a value, an
                   empty value, a two-byte character): its keys over the caller's bytes, its items and their chr(31)
                   join, a lookup of a name holding a NUL; refused: a decreasing offset, a value starting inside a
                   character, a byte that is no UTF-8, a width of 2, a negative count
  intersect_names  three lists with a duplicate: the common names (pandas' unique intersection), each name's keep
                   flag, the starts and the subset flags; an empty list keeps nothing
  long_frame       every cell of a 3 x 4 table (bins tiled, the row index repeated, the values in C order), each
                   output in its input's dtype (float32 values with float64 bins, and the other pairing)

The planner's checks are checks/native_tests/single_cell_plan_check.mojo (split, audit 2026-12-09, so the two files run
as two processes side by side). The core verify's lanes for the same functions are
core/schema/verify_lanes.d/G23.json."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.labels_score_keys import ScoreLabelKey
from formats.single_cell_names import (
    names_column_keys, name_positions, intersect_names, long_frame_into, NAMES_F32, NAMES_F64,
)
from core.text_column import text_column_pack, text_column_admit, text_column_items, TEXT_COLUMN_WIDE


struct _Column(Movable):
    """A light fixture's names as a TEXT COLUMN (lane w663, task L2: the one form the name functions read): the bytes
    back to back and the int64 offsets, packed by the call's own body (core/text_column.mojo `text_column_pack`)."""
    var bytes: List[UInt8]
    var offsets: List[Int64]
    var count: Int

    def __init__(out self, items: List[String]):
        self.bytes = List[UInt8]()
        self.offsets = List[Int64]()
        text_column_pack(items, self.bytes, self.offsets)
        self.count = len(items)


def _keys(c: _Column) -> List[ScoreLabelKey]:
    return names_column_keys(Int(c.bytes.unsafe_ptr()), Int(c.offsets.unsafe_ptr()), TEXT_COLUMN_WIDE, c.count)


def _texts(items: List[String]) -> _Column:
    return _Column(items)


def test_name_positions_names() raises:
    var index: List[String] = [String("a"), String("bb"), String("c")]
    var names: List[String] = [String("c"), String("a"), String("bb")]
    var ib = _texts(index)
    var nb = _texts(names)
    var got = name_positions(_keys(ib), _keys(nb), True, 0, 0, False, String("unused {first}"))
    require(len(got) == 3 and got[0] == 2 and got[1] == 0 and got[2] == 1, "the names' positions, in their order")
    _ = ib^
    _ = nb^


def test_name_positions_mask_and_every() raises:
    var index: List[String] = [String("g1"), String("g2"), String("g3"), String("g4")]
    var ib = _texts(index)
    var mask: List[UInt8] = [0, 1, 0, 1]
    var none = List[ScoreLabelKey]()
    var got = name_positions(_keys(ib), none, False, Int(mask.unsafe_ptr()), 4, True, String(""))
    require(len(got) == 2 and got[0] == 1 and got[1] == 3, "a mask's set entries")
    var every = name_positions(_keys(ib), none, False, 0, 0, False, String(""))
    require(len(every) == 4 and every[3] == 3, "every position when neither names nor a mask is given")
    var refused = False
    try:
        _ = name_positions(_keys(ib), none, False, Int(mask.unsafe_ptr()), 3, True, String(""))
    except error:
        refused = String(error).find("the mask has 3 entries, the index 4") >= 0
    require(refused, "a mask of another length is refused")
    _ = ib^
    _ = mask^


def test_name_positions_refused() raises:
    var index: List[String] = [String("a"), String("b")]
    var names: List[String] = [String("z"), String("a"), String("y")]
    var ib = _texts(index)
    var nb = _texts(names)
    var words = String("")
    try:
        _ = name_positions(_keys(ib), _keys(nb), True, 0, 0, False,
                           String("ValueError: first {first}; unknown {unknown}"))
    except error:
        words = String(error)
    require(words.find("first 'z'; unknown ['z', 'y']") >= 0, "the refusal names the first and the unknown names: "
        + words)
    _ = ib^
    _ = nb^


def _refused_with(bytes: List[UInt8], offsets: List[Int32], width: Int, count: Int, words: String) -> Bool:
    """Whether admitting the column is refused with `words` in its text."""
    try:
        text_column_admit(Int(bytes.unsafe_ptr()), Int(offsets.unsafe_ptr()), width, count, String("check: names"))
    except error:
        return String(error).find(words) >= 0
    return False


def test_text_column() raises:
    # lane w663 (task L2): a caller's column as Arrow lends it, written out by hand: int32 offsets that start at 2 (an
    # Arrow slice), a value holding a NUL, an empty value, a two-byte character (U+00E9, C3 A9) and an ASCII value.
    # bytes: "zz" (before the slice), "a\0b", "", "\xc3\xa9", "c"
    var bytes: List[UInt8] = [0x7A, 0x7A, 0x61, 0x00, 0x62, 0xC3, 0xA9, 0x63]
    var offsets: List[Int32] = [2, 5, 5, 7, 8]
    text_column_admit(Int(bytes.unsafe_ptr()), Int(offsets.unsafe_ptr()), 4, 4, String("check: names"))
    var keys = names_column_keys(Int(bytes.unsafe_ptr()), Int(offsets.unsafe_ptr()), 4, 4)
    require(len(keys) == 4 and keys[0].count == 3 and keys[1].count == 0 and keys[2].count == 2 and keys[3].count == 1,
            "one key per value, each its offsets' span (the NUL an ordinary byte, the empty value empty)")
    require(keys[0].address == Int(bytes.unsafe_ptr()) + 2 and keys[3].address == Int(bytes.unsafe_ptr()) + 7,
            "the keys point into the caller's bytes (no copy)")
    # lane w663a: the TEXTS form (a parameter that reads items, not the column) refuses a value holding a NUL, naming it
    var items = List[String]()
    var nul_refused = False
    try:
        _ = text_column_items(Int(bytes.unsafe_ptr()), Int(offsets.unsafe_ptr()), 4, 4, items, String("check: names"))
    except error:
        nul_refused = String(error).find("value 0 holds a NUL character") >= 0
    require(nul_refused, "the items form refuses a value holding a NUL (value 0, \"a\\0b\")")
    # the same column from its offset 1 on (offsets 5, 5, 7, 8: "", "\xc3\xa9", "c"): the items as TEXTS holds them
    var tail: List[Int32] = [5, 5, 7, 8]
    var joined = text_column_items(Int(bytes.unsafe_ptr()), Int(tail.unsafe_ptr()), 4, 3, items, String("check: names"))
    require(len(items) == 3 and items[0].byte_length() == 0 and items[1].byte_length() == 2
            and items[1].as_bytes()[0] == 0xC3 and items[2] == "c", "the items as the TEXTS form holds them")
    # 0 + 2 + 1 value bytes and two chr(31) separators: 1F C3 A9 1F 63
    require(joined.byte_length() == 5 and joined.as_bytes()[0] == 31 and joined.as_bytes()[3] == 31
            and joined.as_bytes()[4] == 0x63, "the items joined by chr(31)")
    _ = tail^
    # the name lookup over the column: "c" is value 3, "a\0b" value 0
    var nul_bytes: List[UInt8] = [0x61, 0x00, 0x62]
    var find = List[String]()
    find.append(String("c"))
    find.append(String(StringSlice(unsafe_from_utf8=Span(nul_bytes))))
    _ = len(nul_bytes)  # named again after the copy (AGENTS.md part 6)
    var fb = _texts(find)
    var got = name_positions(keys, _keys(fb), True, 0, 0, False, String("unused {first}"))
    require(len(got) == 2 and got[0] == 3 and got[1] == 0, "names found in a column, a NUL inside a name included")
    # refusals: an offset below the one before it; a value starting inside a character; a byte that is no UTF-8; a
    # width other than 4 / 8; a negative count
    var down: List[Int32] = [2, 5, 4, 7, 8]
    require(_refused_with(bytes, down, 4, 4, "offset 2 (4) is below offset 1 (5)"), "a decreasing offset is refused")
    var split: List[Int32] = [2, 5, 5, 6, 8]
    require(_refused_with(bytes, split, 4, 4, "value 3 is not valid UTF-8"), "a value inside a character is refused")
    var bad: List[UInt8] = [0x61, 0xFF, 0x62]
    var two: List[Int32] = [0, 1, 3]
    require(_refused_with(bad, two, 4, 2, "value 1 is not valid UTF-8"), "a byte that is no UTF-8 is refused")
    require(_refused_with(bytes, offsets, 2, 4, "offsets are 2 bytes wide"), "a width of 2 is refused")
    require(_refused_with(bytes, offsets, 4, -1, "a text column of -1 values"), "a negative count is refused")
    # an empty column: no keys; one empty value: one key of no bytes (the call's pack of [""])
    var none = names_column_keys(0, 0, 8, 0)
    require(len(none) == 0, "an empty column is no names")
    var one: List[String] = [String("")]
    var empty = _texts(one)
    var ek = _keys(empty)
    require(len(ek) == 1 and ek[0].count == 0, "one empty name")
    _ = bytes^
    _ = offsets^
    _ = fb^
    _ = empty^


def test_text_column_thousand() raises:
    # lane w663 (task L2): 1,000 names "n0" .. "n999" as one column (int64 offsets, the call's pack), found in reverse
    # order: name k is at position k, so the positions of n999 .. n0 are 999 .. 0 (worked by hand: the index is the
    # names in order)
    var index = List[String](capacity=1000)
    var names = List[String](capacity=1000)
    for k in range(1000):  # small-loop(a light fixture's 1,000 names)
        index.append("n" + String(k))
        names.append("n" + String(999 - k))
    var ic = _texts(index)
    var nc = _texts(names)
    require(ic.count == 1000 and Int(ic.offsets[1000]) == len(ic.bytes),
            "the packed column's last offset is its byte count")
    # its bytes: 10 one-digit, 90 two-digit and 900 three-digit numbers, each after an "n"
    require(len(ic.bytes) == 10 * 2 + 90 * 3 + 900 * 4, "1,000 names' bytes back to back, no separator")
    var got = name_positions(_keys(ic), _keys(nc), True, 0, 0, False, String("unused {first}"))
    var ok = len(got) == 1000
    for k in range(len(got)):  # small-loop(the 1,000 positions)
        if got[k] != Int64(999 - k):
            ok = False
    require(ok, "the positions of n999 .. n0 are 999 .. 0")
    _ = ic^
    _ = nc^


def test_intersect_names() raises:
    var names: List[String] = [String("c1"), String("c2"), String("c3"), String("c1"), String("c3"), String("c1"),
                               String("c9"), String("c1"), String("c3"), String("c2")]
    var bytes = _texts(names)
    var counts: List[Int] = [4, 3, 3]
    var got = intersect_names(_keys(bytes), counts)
    var want: List[UInt8] = [1, 0, 1, 1, 1, 1, 0, 1, 1, 0]
    for i in range(len(want)):  # small-loop(ten fixture names)
        require(got.keep[i] == want[i], "keep flag of name " + String(i))
    require(got.common == 2, "two distinct common names (c1, c3)")
    require(got.starts[0] == 0 and got.starts[1] == 4 and got.starts[2] == 7 and got.starts[3] == 10, "the starts")
    require(got.subset[0] == 1 and got.subset[1] == 1 and got.subset[2] == 1, "every list loses names")
    var two: List[Int] = [4, 0]
    var short: List[String] = [String("c1"), String("c2"), String("c3"), String("c1")]
    var sb = _texts(short)
    var none = intersect_names(_keys(sb), two)
    require(none.common == 0 and none.keep[0] == 0 and none.subset[0] == 1 and none.subset[1] == 0,
            "an empty list leaves nothing common")
    _ = bytes^
    _ = sb^


def test_long_frame() raises:
    # float32 values and float64 bins: each output keeps its input's dtype (the old np.tile / np.repeat / reshape)
    var values: List[Float32] = [0.5, 1.5, 2.5, 3.5, 0.25, 0.75, 1.25, 1.75, 4.0, 3.0, 2.0, 1.0]
    var bins: List[Float64] = [0.0, 10.0, 20.0, 30.0]
    var bo = List[Float64](length=12, fill=-1.0)
    var ro = List[Int64](length=12, fill=-1)
    var vo = List[Float32](length=12, fill=-1.0)
    long_frame_into(Int(values.unsafe_ptr()), NAMES_F32, 3, 4, Int(bins.unsafe_ptr()), NAMES_F64,
                    Int(bo.unsafe_ptr()), Int(ro.unsafe_ptr()), Int(vo.unsafe_ptr()))
    # the expected columns written out by hand (np.tile(bins, 3), np.repeat([0, 1, 2], 4), values.reshape(-1))
    var want_bins: List[Float64] = [0.0, 10.0, 20.0, 30.0, 0.0, 10.0, 20.0, 30.0, 0.0, 10.0, 20.0, 30.0]
    var want_rows: List[Int64] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
    var want_values: List[Float32] = [0.5, 1.5, 2.5, 3.5, 0.25, 0.75, 1.25, 1.75, 4.0, 3.0, 2.0, 1.0]
    for i in range(12):  # small-loop(twelve cells)
        require(bo[i] == want_bins[i], "the bins tiled, cell " + String(i))
        require(ro[i] == want_rows[i], "the row index repeated, cell " + String(i))
        require(vo[i] == want_values[i], "the values in C order, cell " + String(i))
    # float64 values and float32 bins: the other pairing
    var values64: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var bins32: List[Float32] = [5.0, 6.0]
    var bo32 = List[Float32](length=4, fill=-1.0)
    var ro2 = List[Int64](length=4, fill=-1)
    var vo64 = List[Float64](length=4, fill=-1.0)
    long_frame_into(Int(values64.unsafe_ptr()), NAMES_F64, 2, 2, Int(bins32.unsafe_ptr()), NAMES_F32,
                    Int(bo32.unsafe_ptr()), Int(ro2.unsafe_ptr()), Int(vo64.unsafe_ptr()))
    require(bo32[0] == 5.0 and bo32[1] == 6.0 and bo32[2] == 5.0 and bo32[3] == 6.0, "float32 bins tiled")
    require(ro2[0] == 0 and ro2[1] == 0 and ro2[2] == 1 and ro2[3] == 1, "two rows repeated")
    require(vo64[0] == 1.0 and vo64[3] == 4.0, "float64 values in C order")
    _ = values^
    _ = bins^
    _ = values64^
    _ = bins32^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
