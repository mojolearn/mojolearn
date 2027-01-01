# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE10 NATIVE CHECK (lane core10, 2026-12-09): the core mechanisms that take the last decisions out of the
adapters' runtimes (core-audit-RESULT.md "FOR the next core lane"), one test per mechanism:

  2. an import refusal carries each refused construct as a field line "@problem: <name>\\t<op>\\t<why>" (graph order,
     op empty for a value), before its "@source" field; the message before the fields is the old words unchanged.
  5. a list / tuple param with item words reads a TREE of numbers as NUMBERS and refuses a bool or str item.
  item 4. int64 ids given as float64 / int32 are cast once; a non-whole float and an int32 NA are refused.

Cost: no fit, no device: a few words in memory. Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from std.math import nan
from checks.native_tests.testsuite_cases import require
from core.refusal_fields import refusal_message, refusal_field_value
from autograd.import_refusal import import_problems_text, import_problem_fields
from core.member_schema_types import (SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL,
                                      SCHEMA_VALUE_TEXT)
from core.member_schema import _tree_numbers
from core.abi.abi_core import MemberCall, MemberMatrix
from core.member_dtypes import MEMBER_F64, MEMBER_I64, MEMBER_I32, MEMBER_F32
from core.device_route import DeviceRoute
from core.member_call_forms import member_call_ids_x


def test_import_problems_are_field_lines() raises:
    var names: List[String] = ["n1", "w"]
    var ops: List[String] = ["Foo", ""]
    var has_op: List[Bool] = [True, False]
    var whys: List[String] = ["no rule", "no shape"]
    var message = import_problems_text(names, ops, has_op, whys, String("/m/net.onnx"))
    var full = message + import_problem_fields(names, ops, has_op, whys)
    require(refusal_message(full) == message, "the message before the field lines is unchanged")
    require(message == "UnsupportedModel: 2 items of net.onnx cannot be imported:\n  n1 (Foo): no rule\n  w: no shape",
            "the old words: " + message)
    require(refusal_field_value(full, "problem") == "n1\tFoo\tno rule", "the first problem field, graph order")
    var second = full.find("\n@problem: ", full.find("\n@problem: ") + 1)
    require(second > 0 and String(full[byte=second:]) == "\n@problem: w\t\tno shape",
            "the second problem field, op empty for a value: " + full)


def _tree_of(kinds: List[Int], ints: List[Int64], floats: List[Float64]) -> SchemaValue:
    """A TREE tuple of leaves as core/member_param_tree.mojo lays it out: node 0 the root (count << 8 | TREE_TUPLE),
    node j the j-th leaf (kind word, its int), `numbers[j]` its float."""
    var exact: List[Int64] = [Int64((len(kinds) << 8) | 21), Int64(0)]
    var numbers: List[Float64] = [0.0]
    for k in range(len(kinds)):  # small-loop(the leaves of one check value)
        exact.append(Int64(kinds[k]))
        exact.append(ints[k])
        numbers.append(floats[k])
    var value = SchemaValue(numbers^)
    value.kind = 16  # MOJOLEARN_VALUE_TREE
    value.exact = exact^
    return value^


def test_item_numbers_read_from_a_tree() raises:
    # mechanism 5: (1, 2.5) read as NUMBERS; (1, True) and (1, 'a') refused (the caller uses the param's item_text)
    var good = _tree_numbers(_tree_of([SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT], [Int64(1), Int64(0)], [1.0, 2.5]))
    require(good.ok and len(good.value.numbers) == 2 and good.value.numbers[1] == 2.5, "a tuple of numbers is NUMBERS")
    var with_bool = _tree_numbers(_tree_of([SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL], [Int64(1), Int64(1)], [1.0, 1.0]))
    require(not with_bool.ok, "a bool item is no number")
    var with_text = _tree_numbers(_tree_of([SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT], [Int64(1), Int64(0)], [1.0, 0.0]))
    require(not with_text.ok, "a str item is no number")


def test_ids_given_as_float64_cast_once() raises:
    # item 4: whole float64 ids become int64; a non-whole one is refused naming its element; int32 NA refused
    var ids: List[Float64] = [3.0, 0.0, 41.0]
    var call = MemberCall(DeviceRoute(0))
    call.x = MemberMatrix(Int(ids.unsafe_ptr()), 1, 3, MEMBER_F64)
    var held = List[Int64]()
    member_call_ids_x(String("Tokenizer"), call, held)
    _ = len(ids)
    require(call.x.dtype == MEMBER_I64 and call.x.cols == 3, "the ids are int64 now")
    require(held[0] == 3 and held[1] == 0 and held[2] == 41, "the ids' values kept")
    var odd: List[Float64] = [1.0, 2.5]
    var refused = String("")
    var c2 = MemberCall(DeviceRoute(0))
    c2.x = MemberMatrix(Int(odd.unsafe_ptr()), 1, 2, MEMBER_F64)
    try:
        member_call_ids_x(String("Tokenizer"), c2, held)
    except e:
        refused = String(e)
    _ = len(odd)
    require(refused == "ValueError: Tokenizer: X, element 1, is not a whole number; ids are whole numbers",
            "a non-whole id refused: " + refused)
    var na: List[Int32] = [7, Int32.MIN]
    var c3 = MemberCall(DeviceRoute(0))
    c3.x = MemberMatrix(Int(na.unsafe_ptr()), 1, 2, MEMBER_I32)
    refused = String("")
    try:
        member_call_ids_x(String("Tokenizer"), c3, held)
    except e:
        refused = String(e)
    _ = len(na)
    require(refused.find("NA (a missing integer)") > 0, "an int32 NA refused: " + refused)


def test_ids_edge_cases() raises:
    # lane core-audit2: an EMPTY id list (1 x 0 float64) casts nothing and answers int64 of its shape (the cast read
    # one element of an X of no element before); whole int32 ids widen; a column-major 2 x 2 float64 X is read in
    # row-major order; float32 ids too, a non-whole float32 refused; a non-finite id (NaN) refused
    var empty = List[Float64](length=1, fill=0.0)  # (one word so the address is a buffer's; the X has none)
    var c0 = MemberCall(DeviceRoute(0))
    c0.x = MemberMatrix(Int(empty.unsafe_ptr()), 1, 0, MEMBER_F64)
    var held = List[Int64]()
    member_call_ids_x(String("Tokenizer"), c0, held)
    _ = len(empty)
    require(c0.x.dtype == MEMBER_I64 and c0.x.rows == 1 and c0.x.cols == 0, "an empty id list is int64 of 1 x 0")
    var small: List[Int32] = [5, 0, 2147483647]
    var c1 = MemberCall(DeviceRoute(0))
    c1.x = MemberMatrix(Int(small.unsafe_ptr()), 1, 3, MEMBER_I32)
    member_call_ids_x(String("Tokenizer"), c1, held)
    _ = len(small)
    require(c1.x.dtype == MEMBER_I64 and held[0] == 5 and held[1] == 0 and held[2] == 2147483647,
            "int32 ids widen to int64, values kept")
    # column-major [[1, 2], [3, 4]] stored as 1, 3, 2, 4 (MOJOLEARN_LAYOUT_COLUMN_MAJOR, 256)
    var cm: List[Float64] = [1.0, 3.0, 2.0, 4.0]
    var c2 = MemberCall(DeviceRoute(0))
    c2.x = MemberMatrix(Int(cm.unsafe_ptr()), 2, 2, MEMBER_F64 | 256)
    member_call_ids_x(String("Tokenizer"), c2, held)
    _ = len(cm)
    require(held[0] == 1 and held[1] == 2 and held[2] == 3 and held[3] == 4 and c2.x.rows == 2 and c2.x.cols == 2,
            "a column-major X is cast in row-major order")
    # lane w712: int64 ids too, which are not cast; a row-major int64 X passes by its own address
    var cm64: List[Int64] = [1, 3, 2, 4]
    var c5 = MemberCall(DeviceRoute(0))
    c5.x = MemberMatrix(Int(cm64.unsafe_ptr()), 2, 2, MEMBER_I64 | 256)
    member_call_ids_x(String("Tokenizer"), c5, held)
    require(held[0] == 1 and held[1] == 2 and held[2] == 3 and held[3] == 4 and c5.x.dtype == MEMBER_I64,
            "column-major int64 ids are read in row-major order")
    c5.x = MemberMatrix(Int(cm64.unsafe_ptr()), 2, 2, MEMBER_I64)
    member_call_ids_x(String("Tokenizer"), c5, held)
    require(c5.x.data == Int(cm64.unsafe_ptr()), "row-major int64 ids are read where they are")
    _ = len(cm64)
    var f32: List[Float32] = [8.0, 0.5]
    var c3 = MemberCall(DeviceRoute(0))
    c3.x = MemberMatrix(Int(f32.unsafe_ptr()), 1, 2, MEMBER_F32)
    var refused = String("")
    try:
        member_call_ids_x(String("Tokenizer"), c3, held)
    except e:
        refused = String(e)
    _ = len(f32)
    require(refused == "ValueError: Tokenizer: X, element 1, is not a whole number; ids are whole numbers",
            "a non-whole float32 id refused: " + refused)
    var nan_ids: List[Float64] = [1.0, 0.0]
    nan_ids[1] = nan[DType.float64]()
    var c4 = MemberCall(DeviceRoute(0))
    c4.x = MemberMatrix(Int(nan_ids.unsafe_ptr()), 1, 2, MEMBER_F64)
    refused = String("")
    try:
        member_call_ids_x(String("Tokenizer"), c4, held)
    except e:
        refused = String(e)
    _ = len(nan_ids)
    require(refused.find("element 1, is not a whole number") > 0, "a NaN id refused: " + refused)
    _ = len(held)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
