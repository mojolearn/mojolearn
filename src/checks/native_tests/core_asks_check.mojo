# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE-ASKS NATIVE CHECK (lane core-asks, 2026-12-11; ~/mojolearn-evidence/briefs-20261210/
behind-c-CORE-ENTRIES.md "audit adopt-py" 1-3 and "audit adopt-jl-lean" B5 for function values): the readings the
adapters made by the parameter's value type, made once by the core (core/member_untyped.mojo `_untyped_python_forms`),
checked on the host column through the bodies the C library calls:

  a byte string           one BYTES item where the type takes "bytes", its byte values where it takes an array, else
                          the object "<bytes object>"
  a name                  a function's name a TEXT where the parameter is "callable_by_name" (a type's where it is
                          "type_as_name"), else the CALLABLE it is
  a listed container      its items as a list (NUMBERS) where the type takes an array, else the object it was
  a dict                  its keys where the type takes an array and no dict, else the dict
  a tuple holding None    NUMBERS with the NONE NaN where the type takes a tuple, else the TREE with a LIST root
  a function's values     resolved by the function's own params by key (`untyped_resolve_given`)
  the columns' names      "X.<k>" read as column k (member_call_forms `member_column_index`)
  a label key             THE KEY SEGMENTS (core/result_keys.mojo)

The C-boundary cases are capi/tests/smoke_core_asks.h (capi_smoke part core_asks). Cost: values built in memory, no
state, no fit. The tests are independent units, run by TestSuite (each its own case).
"""
from std.testing import TestSuite
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from core.member_schema_types import (
    SchemaValue, SchemaParam, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_DICT, SCHEMA_VALUE_BYTES, SCHEMA_VALUE_CALLABLE,
    SCHEMA_VALUE_OBJECT, SCHEMA_UNTYPED_ARRAY, SCHEMA_UNTYPED_TUPLE, SCHEMA_UNTYPED_LIST, SCHEMA_UNTYPED_BYTES,
    SCHEMA_UNTYPED_FUNCTION_NAME, SCHEMA_UNTYPED_TYPE_NAME, SCHEMA_UNTYPED_DICT,
)
from core.member_untyped import (
    untyped_resolve, untyped_resolve_given, untyped_marked, UNTYPED_MARK, UNTYPED_FUNCTION_MARK, UNTYPED_TYPE_MARK,
)
from core.member_call_forms import member_column_index
from core.result_keys import answer_text_key, answer_int_key

comptime _TREE = 16
comptime _LIST = 20
comptime _TUPLE = 21
comptime _DICT = 22
comptime _NONE_NAN_BITS = UInt64(0x7FF800004E4F4E45)


def _param(parts: Int) -> SchemaParam:
    var p = SchemaParam(String("p"), 0)
    p.untyped_parts = parts
    return p^


def _tree(var words: List[Int64], var doubles: List[Float64], var texts: List[String]) -> SchemaValue:
    """A marked TREE as the C decode keeps it (capi `_c_named_into`: `integer` the mark, `number` the node count)."""
    var n = len(doubles)
    var t = SchemaValue(_TREE, Float64(n), UNTYPED_MARK, String(""))
    t.exact = words^
    t.numbers = doubles^
    t.texts = texts^
    return t^


def _bytes(raw: String) -> SchemaValue:
    var b = SchemaValue(SCHEMA_VALUE_BYTES, 1.0, UNTYPED_MARK, String(""))
    b.texts = [raw.copy()]
    b.exact = [Int64(raw.byte_length())]
    return b^


def test_a_byte_string_by_the_type() raises:
    var raw = String("ab")
    require(untyped_marked(_bytes(raw)), "an untyped byte string is not marked")
    var as_bytes = untyped_resolve(_param(SCHEMA_UNTYPED_BYTES | SCHEMA_UNTYPED_ARRAY), _bytes(raw))
    require(as_bytes.kind == SCHEMA_VALUE_BYTES and as_bytes.integer == 1 and len(as_bytes.texts) == 1,
            "a byte string for a bytes parameter is not one BYTES item")
    var as_array = untyped_resolve(_param(SCHEMA_UNTYPED_ARRAY), _bytes(raw))
    require(as_array.kind == SCHEMA_VALUE_NUMBERS and len(as_array.numbers) == 2 and as_array.numbers[0] == 97.0
            and as_array.numbers[1] == 98.0, "a byte string for an array parameter is not its byte values")
    var other = untyped_resolve(_param(0), _bytes(raw))
    require(other.kind == SCHEMA_VALUE_OBJECT and other.text == "<bytes object>",
            "a byte string elsewhere is not the object <bytes object>: " + other.text)


def test_a_name_by_the_parameter() raises:
    var func_value = SchemaValue(SCHEMA_VALUE_CALLABLE, 0.0, UNTYPED_FUNCTION_MARK, String("<function f_classif>"))
    func_value.keys = [String("f_classif")]
    var named = untyped_resolve(_param(SCHEMA_UNTYPED_FUNCTION_NAME), func_value)
    require(named.kind == SCHEMA_VALUE_TEXT and named.text == "f_classif", "a function by name is not its TEXT")
    var kept = untyped_resolve(_param(SCHEMA_UNTYPED_TYPE_NAME), func_value)
    require(kept.kind == SCHEMA_VALUE_CALLABLE and kept.integer == 0 and len(kept.keys) == 0
            and kept.text == "<function f_classif>", "a function where a type's name is taken is not the CALLABLE")
    var ty = SchemaValue(SCHEMA_VALUE_OBJECT, 0.0, UNTYPED_TYPE_MARK, String("<dtype[float32] object>"))
    ty.keys = [String("float32")]
    var type_named = untyped_resolve(_param(SCHEMA_UNTYPED_TYPE_NAME), ty)
    require(type_named.kind == SCHEMA_VALUE_TEXT and type_named.text == "float32", "a type by name is not its TEXT")


def test_a_listed_container_by_the_type() raises:
    var words: List[Int64] = [Int64(_LIST | (2 << 8)), 0, Int64(SCHEMA_VALUE_INT), 1, Int64(SCHEMA_VALUE_FLOAT), 0]
    var doubles: List[Float64] = [0.0, 1.0, 2.5]
    var texts: List[String] = [String("<range object>"), String(""), String("")]
    var as_list = untyped_resolve(_param(SCHEMA_UNTYPED_ARRAY), _tree(words.copy(), doubles.copy(), texts.copy()))
    require(as_list.kind == SCHEMA_VALUE_NUMBERS and len(as_list.numbers) == 2 and as_list.numbers[0] == 1.0
            and as_list.numbers[1] == 2.5, "a listed container for an array parameter is not its items")
    var refused = untyped_resolve(_param(SCHEMA_UNTYPED_LIST), _tree(words^, doubles^, texts^))
    require(refused.kind == SCHEMA_VALUE_OBJECT and refused.text == "<range object>",
            "a listed container elsewhere is not the object it was: " + refused.text)
    var t_words: List[Int64] = [Int64(_LIST | (2 << 8)), 0, Int64(SCHEMA_VALUE_TEXT), 0, Int64(SCHEMA_VALUE_TEXT), 0]
    var t_doubles: List[Float64] = [0.0, 0.0, 0.0]
    var t_texts: List[String] = [String("<list_iterator object>"), String("a"), String("bc")]
    var as_texts = untyped_resolve(_param(SCHEMA_UNTYPED_ARRAY), _tree(t_words^, t_doubles^, t_texts^))
    require(as_texts.kind == SCHEMA_VALUE_TEXT and len(as_texts.texts) == 2 and as_texts.texts[1] == "bc",
            "a listed container of texts is not TEXTS")


def test_a_dict_by_the_type() raises:
    var numbers: List[Float64] = [1.0, 2.0, 0.5, 0.25]
    var d = SchemaValue(SCHEMA_VALUE_DICT, numbers^, 0, List[String]())
    d.integer = UNTYPED_MARK
    var keys = untyped_resolve(_param(SCHEMA_UNTYPED_ARRAY), d)
    require(keys.kind == SCHEMA_VALUE_NUMBERS and len(keys.numbers) == 2 and keys.numbers[1] == 2.0,
            "a dict for an array parameter is not its keys")
    var kept = untyped_resolve(_param(SCHEMA_UNTYPED_ARRAY | SCHEMA_UNTYPED_DICT), d)
    require(kept.kind == SCHEMA_VALUE_DICT and kept.integer == 0 and len(kept.numbers) == 4,
            "a dict for an array|dict parameter is not the dict")


def test_a_tuple_holding_none_by_the_type() raises:
    var words: List[Int64] = [Int64(_TUPLE | (2 << 8)), 0, Int64(SCHEMA_VALUE_NONE), 0, Int64(SCHEMA_VALUE_FLOAT), 0]
    var doubles: List[Float64] = [0.0, 0.0, 1e-3]
    var texts: List[String] = [String(""), String(""), String("")]
    var pair = untyped_resolve(_param(SCHEMA_UNTYPED_TUPLE), _tree(words.copy(), doubles.copy(), texts.copy()))
    require(pair.kind == SCHEMA_VALUE_NUMBERS and len(pair.numbers) == 2
            and bitcast[DType.uint64](pair.numbers[0]) == _NONE_NAN_BITS and pair.numbers[1] == 1e-3,
            "a tuple holding None for a tuple parameter is not NUMBERS with the NONE NaN")
    var listed = untyped_resolve(_param(SCHEMA_UNTYPED_LIST), _tree(words^, doubles^, texts^))
    require(listed.kind == _TREE and (Int(listed.exact[0]) & 255) == _LIST and listed.integer == 3,
            "a tuple holding None elsewhere is not the TREE with a LIST root")


def test_a_function_values_by_its_params() raises:
    var e = SchemaEstimator(String("contingency_matrix"), -1, 0, 1)
    var p = SchemaParam(String("dtype"), 0)
    p.untyped_parts = SCHEMA_UNTYPED_TYPE_NAME
    e.params.append(p^)
    var ty = SchemaValue(SCHEMA_VALUE_OBJECT, 0.0, UNTYPED_TYPE_MARK, String("<dtype[float32] object>"))
    ty.keys = [String("float32")]
    var keys: List[String] = [String("dtype"), String("__index_base__")]
    var values = List[SchemaValue]()
    values.append(ty^)
    values.append(SchemaValue(SCHEMA_VALUE_INT, 1.0, String("")))
    untyped_resolve_given(e, keys, values)
    require(values[0].kind == SCHEMA_VALUE_TEXT and values[0].text == "float32", "a function value is not resolved")
    require(values[1].kind == SCHEMA_VALUE_INT, "a value of no param changed")


def test_column_names_and_label_keys() raises:
    require(member_column_index(String("X.12"), String("X")) == 12, "X.12 is not column 12")
    require(member_column_index(String("y.0"), String("X")) == -1, "y.0 is a column of X")
    require(member_column_index(String("X.a"), String("X")) == -1, "X.a is a column")
    require(answer_int_key(Int64(-1)) == "%i-1", "a negative label key")
    require(answer_text_key(String("1")) == "%s1", "an all-digit text label key")
    require(answer_text_key(String("@form")) == "%s@form", "a label collides with RESULT metadata")
    require(answer_text_key(String("notices")) == "%snotices", "a label collides with RESULT notices")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
