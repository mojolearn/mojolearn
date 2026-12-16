# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane extras-into-core (formats/single_cell_names.mojo): the AnnData / MuData front-ends' name and
layout work now in core. Every expectation is written out by hand from the inputs here (light fixtures: a handful of
names, a 3 x 4 table), as pandas' get_indexer / Index.intersection / isin and NumPy's tile / repeat / reshape give them,
not taken from a run of the old Python or of the code under test:

  name_positions   names found in order; a mask's set entries; every position; the refusal naming the first unknown
                   name and the first five ({first}, {unknown}); a TEXTS whose separators disagree with its count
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
from formats.single_cell_names import names_keys, name_positions, intersect_names, long_frame_into, NAMES_F32, NAMES_F64


def _texts(items: List[String]) -> List[UInt8]:
    """A TEXTS value's bytes: the items' UTF-8 bytes joined by chr(31)."""
    var out = List[UInt8]()
    for i in range(len(items)):  # small-loop(a light fixture's names)
        if i:
            out.append(UInt8(31))
        var bytes = items[i].as_bytes()
        for k in range(len(bytes)):  # small-loop(one name's bytes)
            out.append(bytes[k])
    if len(out) == 0:
        out.append(UInt8(0))  # an address to lend; its length says 0
    return out^


def _length(items: List[String]) -> Int:
    var n = 0
    for i in range(len(items)):  # small-loop(a light fixture's names)
        n += items[i].byte_length()
    return n + max(len(items) - 1, 0)


def _keys(items: List[String], bytes: List[UInt8]) raises -> List[ScoreLabelKey]:
    return names_keys(Int(bytes.unsafe_ptr()), _length(items), len(items))


def test_name_positions_names() raises:
    var index: List[String] = [String("a"), String("bb"), String("c")]
    var names: List[String] = [String("c"), String("a"), String("bb")]
    var ib = _texts(index)
    var nb = _texts(names)
    var got = name_positions(_keys(index, ib), _keys(names, nb), True, 0, 0, False, String("unused {first}"))
    require(len(got) == 3 and got[0] == 2 and got[1] == 0 and got[2] == 1, "the names' positions, in their order")
    _ = ib^
    _ = nb^


def test_name_positions_mask_and_every() raises:
    var index: List[String] = [String("g1"), String("g2"), String("g3"), String("g4")]
    var ib = _texts(index)
    var mask: List[UInt8] = [0, 1, 0, 1]
    var none = List[ScoreLabelKey]()
    var got = name_positions(_keys(index, ib), none, False, Int(mask.unsafe_ptr()), 4, True, String(""))
    require(len(got) == 2 and got[0] == 1 and got[1] == 3, "a mask's set entries")
    var every = name_positions(_keys(index, ib), none, False, 0, 0, False, String(""))
    require(len(every) == 4 and every[3] == 3, "every position when neither names nor a mask is given")
    var refused = False
    try:
        _ = name_positions(_keys(index, ib), none, False, Int(mask.unsafe_ptr()), 3, True, String(""))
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
        _ = name_positions(_keys(index, ib), _keys(names, nb), True, 0, 0, False,
                           String("ValueError: first {first}; unknown {unknown}"))
    except error:
        words = String(error)
    require(words.find("first 'z'; unknown ['z', 'y']") >= 0, "the refusal names the first and the unknown names: "
        + words)
    _ = ib^
    _ = nb^


def test_names_keys_count() raises:
    var items: List[String] = [String("a"), String("b")]
    var bytes = _texts(items)
    var refused = False
    try:
        _ = names_keys(Int(bytes.unsafe_ptr()), _length(items), 3)
    except error:
        refused = String(error).find("lent 2 items, its count says 3") >= 0
    require(refused, "a TEXTS value whose separators disagree with its count is refused")
    var one: List[String] = [String("")]
    var empty = _texts(one)
    var keys = names_keys(Int(empty.unsafe_ptr()), 0, 1)
    require(len(keys) == 1 and keys[0].count == 0, "one empty name")
    # one name given as a plain str (names="g3": a TEXT value, its bytes and no item count) is the list of that name;
    # was refused "a TEXTS value lent 2 bytes and no items"
    var g3: List[String] = [String("g3")]
    var single = _texts(g3)
    var named = names_keys(Int(single.unsafe_ptr()), 2, 0)
    require(len(named) == 1 and named[0].count == 2, "one str name is a list of one name")
    var nothing = names_keys(Int(single.unsafe_ptr()), 0, 0)
    require(len(nothing) == 0, "an empty list is no names")
    _ = bytes^
    _ = empty^
    _ = single^


def test_intersect_names() raises:
    var names: List[String] = [String("c1"), String("c2"), String("c3"), String("c1"), String("c3"), String("c1"),
                               String("c9"), String("c1"), String("c3"), String("c2")]
    var bytes = _texts(names)
    var counts: List[Int] = [4, 3, 3]
    var got = intersect_names(_keys(names, bytes), counts)
    var want: List[UInt8] = [1, 0, 1, 1, 1, 1, 0, 1, 1, 0]
    for i in range(len(want)):  # small-loop(ten fixture names)
        require(got.keep[i] == want[i], "keep flag of name " + String(i))
    require(got.common == 2, "two distinct common names (c1, c3)")
    require(got.starts[0] == 0 and got.starts[1] == 4 and got.starts[2] == 7 and got.starts[3] == 10, "the starts")
    require(got.subset[0] == 1 and got.subset[1] == 1 and got.subset[2] == 1, "every list loses names")
    var two: List[Int] = [4, 0]
    var short: List[String] = [String("c1"), String("c2"), String("c3"), String("c1")]
    var sb = _texts(short)
    var none = intersect_names(_keys(short, sb), two)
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
