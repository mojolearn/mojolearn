# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Native checks of lane misc-b2's bodies: `digest(value)` of any value (core/runtime_digest_value.mojo: Python's walk
of bindings/fitted_digest_door.mojo `digest_value_text`), the recipe's JSON layout (core/recipe_entry.mojo
`recipe_json_write`: Python's json.dump(indent=1, sort_keys=True)), set_numeric_mode('') (the door's words) and the
check's answer shape (core/check_entry.mojo `_shape`: Python's array shape of a one-column answer).

Every expectation is Python's own behaviour, stated by rule (no digest is regenerated from this code's output): an
array leaf hashes as the array path hashes the same array (`runtime_digest_array`, the path misc-b's checks pin); an
int key k and a text key '#k' give one leaf name, so one digest (Python's walk names both value_{#k}); an int list and
a float list of equal values differ (<i8 against <f8); the texts are Python's.

Light fixtures (a few values); the tests run in order, each a few single calls: nothing to split.
The fault arms: core/sabotage/misc_b2_digest_item_count.patch (an array leaf's element count summed, not multiplied:
test_digest_array_leaf fails) and core/sabotage/misc_b2_recipe_indent.patch (two spaces per level: test_recipe_layout
fails).
"""
from std.testing import TestSuite
from core.member_dtypes import MEMBER_F32
from core.runtime_fn_entry import runtime_digest_array, runtime_set_numeric_mode
from core.runtime_digest_value import runtime_digest_value
from recipe.recipe_entry import recipe_json_write
from recipe.check_entry import _shape
from core.native_json_value import (
    JsonDoc, json_add_object, json_add_array, json_add_number, json_add_string, json_add_null, json_push, json_put,
)
from core.native_string import unsafe_string_from_utf8_cstr
from checks.native_tests.testsuite_cases import require as _require


def _digest(text: String, items: Int) raises -> String:
    var bytes = text.as_bytes()
    var copy = List[UInt8](capacity=len(bytes))
    for i in range(len(bytes)):
        copy.append(bytes[i])
    var hex = runtime_digest_value(Int(copy.unsafe_ptr()), len(copy), items)
    _ = copy
    return hex^


def _refusal(text: String) -> String:
    try:
        _ = _digest(text, 0)
    except problem:
        return String(problem)
    return String("")


def test_digest_array_leaf() raises:
    # an array of four float32 values as the value itself (a<0>;) hashes as the array path hashes it; eight values held
    # so a wrong element count reads inside the buffer
    var values: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    var address = Int(values.unsafe_ptr())
    var block: List[Int64] = [1, 4]
    var table: List[Int64] = [1, Int64(address), 1, Int64(MEMBER_F32), Int64(Int(block.unsafe_ptr()))]
    var leaf = _digest(String("a0;"), Int(table.unsafe_ptr()))
    var direct = runtime_digest_array(address, 4, 1, MEMBER_F32, 1)
    _ = table
    _ = block
    _ = values
    _require(leaf.byte_length() == 64, "digest is 64 hex digits")
    _require(leaf == direct, "an array leaf hashes as the array path: " + leaf + " " + direct)


def test_digest_scalars() raises:
    var five = _digest(String("i5;"), 0)
    var five_again = _digest(String("i5;"), 0)
    var five_float = _digest(String("f4014000000000000"), 0)
    var true_ = _digest(String("T"), 0)
    var none = _digest(String("N"), 0)
    var text = _digest(String("s616263;"), 0)
    var raw = _digest(String("b616263;"), 0)
    _require(five == five_again, "one value, one digest")
    _require(five != five_float, "5 (<i8) and 5.0 (<f8) differ")
    _require(five != true_ and true_ != none and text != raw, "bool, None, str and bytes are told apart")


def test_digest_containers() raises:
    var ints = _digest(String("l2;i1;i2;"), 0)
    var floats = _digest(String("l2;f3ff0000000000000f4000000000000000"), 0)
    var nested = _digest(String("l2;l1;i1;l1;i2;"), 0)
    var int_key = _digest(String("d1;i3;i1;"), 0)
    var text_key = _digest(String("d1;s2333;i1;"), 0)  # '#3'
    var other_key = _digest(String("d1;s33;i1;"), 0)  # '3'
    _require(ints != floats, "[1, 2] and [1.0, 2.0] differ")
    _require(ints != nested, "a flat list and a nested one differ")
    _require(int_key == text_key, "an int key 3 and a text key '#3' name one leaf (Python's value_{#3})")
    _require(int_key != other_key, "an int key 3 and a text key '3' differ")


def test_digest_refusals() raises:
    var bool_key = _refusal(String("d1;Ti1;"))
    _require(bool_key == ("AttributeError: Result.digest_ is not available: field 'value_' is a dictionary with keys "
             + "that are not text or integers"), "a bool key: " + bool_key)
    var deep = _refusal(String("l1;l1;l1;l1;l1;l1;l1;l1;l1;l1;l1;i1;"))
    _require(deep.startswith("AttributeError: Result.digest_ is not available: field 'value_[0][0][0][0][0][0][0][0]' "
             + "nests containers deeper than 8 levels"), "nine levels: " + deep)
    var wide = _refusal(String("l2;i1;i9223372036854775808;"))
    _require(wide == "OverflowError: Python int too large to convert to C long", "a 64-bit int in an int list: " + wide)
    var other = _refusal(String("o636f6d706c6578;"))
    _require(other == ("AttributeError: Result.digest_ is not available yet: field 'value_' holds a complex, which has "
             + "no canonical bytes"), "a complex: " + other)


def test_set_numeric_mode_empty() raises:
    var refused = String("")
    try:
        _ = runtime_set_numeric_mode(True, String(""))
    except problem:
        refused = String(problem)
    _require(refused == "ValueError: mojolearn: numeric_mode=''; it must be 'fast', or 'identical' (the default)",
             "'' refused in the door's words: " + refused)


def test_recipe_layout() raises:
    # json.dumps({"b": [1, 2.5, None], "a": {}, "c": {"y": "t", "x": 1}}, indent=1, sort_keys=True)
    var doc = JsonDoc()
    var root = json_add_object(doc)
    var b = json_add_array(doc)
    json_push(doc, b, json_add_number(doc, String("1")))
    json_push(doc, b, json_add_number(doc, String("2.5")))
    json_push(doc, b, json_add_null(doc))
    var c = json_add_object(doc)
    json_put(doc, c, String("y"), json_add_string(doc, String("t")))
    json_put(doc, c, String("x"), json_add_number(doc, String("1")))
    json_put(doc, root, String("b"), b)
    json_put(doc, root, String("a"), json_add_object(doc))
    json_put(doc, root, String("c"), c)
    var text = List[UInt8]()
    recipe_json_write(doc, root, text, 0)
    text.append(0)
    var got = unsafe_string_from_utf8_cstr(text.unsafe_ptr())
    _ = text
    var want = String("{\n \"a\": {},\n \"b\": [\n  1,\n  2.5,\n  null\n ],\n \"c\": {\n  \"x\": 1,\n  \"y\": \"t\"\n }\n}")
    _require(got == want, "Python's indent=1, sort_keys=True layout: " + got)


def test_check_shape() raises:
    var vector = _shape(5, 1, 1)
    var column = _shape(5, 1, 2)
    var matrix = _shape(5, 3, 2)
    _require(len(vector) == 1 and vector[0] == 5, "a rank-1 one-column answer is (n,)")
    _require(len(column) == 2 and column[1] == 1, "a rank-2 one-column answer keeps its column, (n, 1)")
    _require(len(matrix) == 2 and matrix[1] == 3, "several columns are (n, k)")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
