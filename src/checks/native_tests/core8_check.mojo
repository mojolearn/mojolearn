# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE8 NATIVE CHECK (lane core8, 2026-12-09): the core mechanisms lane core8 finished, each reached directly.

  RFE'S FIT EXTRAS (core/member_set_run.mojo `member_fit_extras_apply`): group ids and pairs handed to the member in
  the dtype the caller gave them (int64 kept int64, never narrowed); a held-out TABLE X's keys and info rows handed as
  `eval_x_text` / `_info` on every column, refused in the user's words on a column selection; cleared after.
  THE LABEL SETS (core/member_call_forms.mojo `member_call_label_sets`, MultiLabelBinarizer's y as an array list):
  numbers and TEXT joined into y with X the counts; an empty sample; two dtypes refused; one label set; label sets
  that are all empty; no sample (lane core-audit2).
  A TREE of depth 1 and of the maximum depth (128) written as JSON; one level more refused (lane core-audit2).

Cost: no fit, no device: a few words in memory. Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.device_route import DeviceRoute, DEVICE_CPU
from core.member_abi import MemberCall, MEMBER_I64, MEMBER_I32, MEMBER_F32, MEMBER_F64
from core.member_set_run import MemberFitExtras, member_fit_extras_apply, member_fit_extras_clear
from core.member_call_forms import member_call_label_sets
from core.member_schema_types import SCHEMA_DTYPE_TEXT, SchemaValue, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT
from core.member_param_tree import tree_node_value, tree_json_text, TREE_LIST, SCHEMA_VALUE_TREE
from core.member_untyped import UNTYPED_MARK, untyped_marked


def test_extras_keep_the_given_id_dtypes() raises:
    var groups: List[Int64] = [0, 0, 1, 1]
    var pairs: List[Int64] = [0, 1, 2, 3]
    var extras = MemberFitExtras()
    extras.rows = 4
    extras.groups = Int(groups.unsafe_ptr())
    extras.groups_dtype = MEMBER_I64
    extras.pairs = Int(pairs.unsafe_ptr())
    extras.pair_count = 2
    extras.pairs_dtype = MEMBER_I64
    var call = MemberCall(DeviceRoute(DEVICE_CPU))
    var held = List[Float32]()
    member_fit_extras_apply(extras, call, 0, 0, False, held)
    require(call.groups.dtype == MEMBER_I64 and call.groups.rows == 4, "int64 group ids are handed as int64")
    require(call.pairs.dtype == MEMBER_I64 and call.pairs.rows == 2 and call.pairs.cols == 2,
            "int64 pairs are handed as int64, pairs x 2")
    var plain = MemberFitExtras()
    require(plain.groups_dtype == MEMBER_I32 and plain.pairs_dtype == MEMBER_I32, "the default stays int32")
    _ = len(groups)
    _ = len(pairs)


def test_extras_table_eval_x() raises:
    var eval_x = List[Float32](length=6, fill=Float32(0.5))  # 2 rows x 3 columns
    var eval_y: List[Float32] = [1.0, 0.0]
    var keys = List[Int64](length=2, fill=Int64(7))  # one keyed column x 2 rows
    var info = List[Int64](length=4, fill=Int64(0))  # one keyed column x 4 info words
    var extras = MemberFitExtras()
    extras.eval_x = Int(eval_x.unsafe_ptr())
    extras.eval_rows = 2
    extras.eval_cols = 3
    extras.eval_y = Int(eval_y.unsafe_ptr())
    extras.eval_text = Int(keys.unsafe_ptr())
    extras.eval_text_keyed = 1
    extras.eval_text_info = Int(info.unsafe_ptr())
    extras.eval_text_info_cols = 4
    var call = MemberCall(DeviceRoute(DEVICE_CPU))
    var held = List[Float32]()
    member_fit_extras_apply(extras, call, 0, 0, False, held)
    require(call.eval_x_text.rows == 1 and call.eval_x_text.cols == 2 and call.eval_x_text.dtype == MEMBER_I64,
            "a table eval X's keys are handed whole (keyed columns x eval rows)")
    require(call.eval_x_text_info.cols == 4, "its info rows are handed whole")
    member_fit_extras_clear(call)
    require(call.eval_x_text.rows == 0 and call.eval_x_text_info.rows == 0, "cleared after the fit")
    # a round on two of the three columns cannot read keys that cover every column
    var columns: List[Int32] = [0, 2]
    var refused = String("")
    try:
        member_fit_extras_apply(extras, call, Int(columns.unsafe_ptr()), 2, False, held)
    except error:
        refused = String(error)
    require(refused.startswith("NotImplementedError: an eval_set whose X is a table") and "on 2 of its 3 columns" in refused,
            "a selection refuses the table's keys: " + refused)
    _ = len(eval_x)
    _ = len(eval_y)
    _ = len(keys)
    _ = len(info)
    _ = len(columns)


def _sets_call(dtypes: List[Int64], datas: List[Int], ranks: List[Int64], shapes: List[Int], mut call: MemberCall,
               mut held_x: List[Float32], mut held_y: List[UInt8]) raises -> Bool:
    return member_call_label_sets(String("MultiLabelBinarizer"), len(datas), 0, Int(datas.unsafe_ptr()),
                                  Int(ranks.unsafe_ptr()), Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()), call,
                                  held_x, held_y)


def test_label_sets_numbers() raises:
    # three samples: {1, 2}, {}, {3} as int64 vectors; the empty one has no data
    var a: List[Int64] = [1, 2]
    var c: List[Int64] = [3]
    var sa: List[Int64] = [2]
    var sb: List[Int64] = [0]
    var sc: List[Int64] = [1]
    var datas: List[Int] = [Int(a.unsafe_ptr()), 0, Int(c.unsafe_ptr())]
    var ranks: List[Int64] = [1, 1, 1]
    var shapes: List[Int] = [Int(sa.unsafe_ptr()), Int(sb.unsafe_ptr()), Int(sc.unsafe_ptr())]
    var dtypes: List[Int64] = [Int64(MEMBER_I64), Int64(MEMBER_I64), Int64(MEMBER_I64)]
    var call = MemberCall(DeviceRoute(DEVICE_CPU))
    var hx = List[Float32]()
    var hy = List[UInt8]()
    require(_sets_call(dtypes, datas, ranks, shapes, call, hx, hy), "the label sets are taken")
    require(call.x.rows == 3 and call.x.cols == 1 and call.x.dtype == MEMBER_F32, "X is n x 1 float32 counts")
    require(hx[0] == 2.0 and hx[1] == 0.0 and hx[2] == 1.0, "X holds each sample's label count")
    require(call.y.rows == 3 and call.y.dtype == MEMBER_I64, "y holds every label, int64")
    var ys = hy.unsafe_ptr().unsafe_bitcast[Int64]()
    require(ys[0] == 1 and ys[1] == 2 and ys[2] == 3, "y's labels sample after sample")
    _ = len(datas)
    _ = len(a)
    _ = len(c)
    _ = len(sa)
    _ = len(sb)
    _ = len(sc)
    _ = len(hx)
    _ = len(hy)


def test_label_sets_texts_and_refusals() raises:
    var a: List[UInt8] = [97, 0, 98, 99, 0]  # "a", "bc"
    var b: List[UInt8] = [100, 0]  # "d"
    var sa: List[Int64] = [2]
    var sb: List[Int64] = [1]
    var datas: List[Int] = [Int(a.unsafe_ptr()), Int(b.unsafe_ptr())]
    var ranks: List[Int64] = [1, 1]
    var shapes: List[Int] = [Int(sa.unsafe_ptr()), Int(sb.unsafe_ptr())]
    var dtypes: List[Int64] = [Int64(SCHEMA_DTYPE_TEXT), Int64(SCHEMA_DTYPE_TEXT)]
    var call = MemberCall(DeviceRoute(DEVICE_CPU))
    var hx = List[Float32]()
    var hy = List[UInt8]()
    require(_sets_call(dtypes, datas, ranks, shapes, call, hx, hy), "TEXT label sets are taken")
    require(call.y.rows == 3 and call.y.dtype == SCHEMA_DTYPE_TEXT, "y holds the three texts")
    var want: List[UInt8] = [97, 0, 98, 99, 0, 100, 0]
    for i in range(len(want)):
        require(hy[i] == want[i], "the texts joined back to back, each NUL-ended")
    # two dtypes are refused in words
    var mixed: List[Int64] = [Int64(SCHEMA_DTYPE_TEXT), Int64(MEMBER_I64)]
    var other = MemberCall(DeviceRoute(DEVICE_CPU))
    var text = String("")
    try:
        _ = _sets_call(mixed, datas, ranks, shapes, other, hx, hy)
    except error:
        text = String(error)
    require("another dtype" in text, "label sets of two dtypes are refused: " + text)
    _ = len(datas)
    _ = len(a)
    _ = len(b)
    _ = len(sa)
    _ = len(sb)


def test_label_sets_one_set_and_empty_sets() raises:
    # lane core-audit2: ONE label set ({7.5} as float64: y is that one label, X its count 1) and label sets that are all
    # EMPTY (two samples, no label: X the counts 0, 0; y no label, float64 by the rule for no dtype seen)
    var a: List[Float64] = [7.5]
    var sa: List[Int64] = [1]
    var datas: List[Int] = [Int(a.unsafe_ptr())]
    var ranks: List[Int64] = [1]
    var shapes: List[Int] = [Int(sa.unsafe_ptr())]
    var dtypes: List[Int64] = [Int64(MEMBER_F64)]
    var call = MemberCall(DeviceRoute(DEVICE_CPU))
    var hx = List[Float32]()
    var hy = List[UInt8]()
    require(_sets_call(dtypes, datas, ranks, shapes, call, hx, hy), "one label set is taken")
    require(call.x.rows == 1 and hx[0] == 1.0, "X is the one sample's count, 1")
    require(call.y.rows == 1 and call.y.dtype == MEMBER_F64, "y is the one label, float64")
    require(hy.unsafe_ptr().unsafe_bitcast[Float64]()[unsafe_offset=0] == 7.5, "y's label kept")
    var s0: List[Int64] = [0]
    var none_datas: List[Int] = [0, 0]
    var none_ranks: List[Int64] = [1, 1]
    var none_shapes: List[Int] = [Int(s0.unsafe_ptr()), Int(s0.unsafe_ptr())]
    var none_dtypes: List[Int64] = [Int64(MEMBER_I64), Int64(MEMBER_I64)]
    var empty = MemberCall(DeviceRoute(DEVICE_CPU))
    var ex = List[Float32]()
    var ey = List[UInt8]()
    require(_sets_call(none_dtypes, none_datas, none_ranks, none_shapes, empty, ex, ey), "empty label sets are taken")
    require(empty.x.rows == 2 and ex[0] == 0.0 and ex[1] == 0.0, "X holds the two zero counts")
    require(empty.y.rows == 0 and empty.y.dtype == MEMBER_F64, "y holds no label (float64: no dtype seen)")
    # no sample at all: the block is not label sets (the caller's own refusal stands)
    var nothing = MemberCall(DeviceRoute(DEVICE_CPU))
    require(not member_call_label_sets(String("MultiLabelBinarizer"), 0, 0, 0, 0, 0, 0, nothing, ex, ey),
            "no sample: nothing taken")
    _ = len(a)
    _ = len(sa)
    _ = len(s0)
    _ = len(hx)
    _ = len(hy)
    _ = len(ex)
    _ = len(ey)


def _nested_lists(depth: Int) -> SchemaValue:
    """A TREE of `depth` lists, each holding the next, the innermost empty ([[...[]...]]), laid out as
    core/member_param_tree.mojo reads it: node j a TREE_LIST of one child (the last of none)."""
    var value = SchemaValue(SCHEMA_VALUE_FLOAT, 0.0, String(""))
    var exact = List[Int64](capacity=2 * depth)
    var numbers = List[Float64](capacity=depth)
    var texts = List[String](capacity=depth)
    for j in range(depth):  # small-loop(the nodes of one check value)
        var count = 1 if j + 1 < depth else 0
        exact.append(Int64(TREE_LIST | (count << 8)))
        exact.append(Int64(0))
        numbers.append(0.0)
        texts.append(String(""))
    value.kind = SCHEMA_VALUE_TREE
    value.exact = exact^
    value.numbers = numbers^
    value.texts = texts^
    return value^


def test_tree_depth_one_and_the_maximum() raises:
    # lane core-audit2: a TREE of depth 1 (one list of one int) and of the maximum depth (128 nested lists, the JSON
    # writer's bound) are written; one level more is refused in the core's words
    var one = SchemaValue(SCHEMA_VALUE_FLOAT, 0.0, String(""))
    one.kind = SCHEMA_VALUE_TREE
    one.exact = [Int64(TREE_LIST | (1 << 8)), Int64(0), Int64(SCHEMA_VALUE_INT), Int64(4)]
    one.numbers = [0.0, 4.0]
    one.texts = [String(""), String("")]
    var text = tree_json_text(one)
    require("4" in text and "[" in text and "]" in text, "a depth-1 TREE is its one list: " + text)
    var deepest = tree_json_text(_nested_lists(128))
    require(deepest.count("[") == 128 and deepest.count("]") == 128, "128 nested lists are written whole")
    var said = String("")
    try:
        _ = tree_json_text(_nested_lists(129))
    except error:
        said = String(error)
    require("nests deeper than 128" in said, "one level past the maximum is refused: " + said)


def test_untyped_tree_leaf_stays_marked() raises:
    # one FLOAT node whose second word carries the untyped mark (capi `_c_named_into` writes it) and one plain FLOAT
    var tree = SchemaValue(SCHEMA_VALUE_FLOAT, 0.0, String(""))
    tree.exact = [Int64(SCHEMA_VALUE_FLOAT), UNTYPED_MARK, Int64(SCHEMA_VALUE_FLOAT), Int64(0)]
    tree.numbers = [3.0, 3.0]
    tree.texts = [String(""), String("")]
    var marked = tree_node_value(tree, 0, String("grid"))
    require(untyped_marked(marked) and marked.number == 3.0, "an untyped FLOAT leaf is a marked FLOAT")
    var plain = tree_node_value(tree, 1, String("grid"))
    require(not untyped_marked(plain) and plain.kind == SCHEMA_VALUE_FLOAT, "a plain FLOAT leaf stays a FLOAT")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
