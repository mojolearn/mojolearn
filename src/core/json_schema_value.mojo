# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A JSON VALUE AS A CALL'S NAMED VALUE (lane w877, 2026-12-25; moved unchanged out of formats/single_cell_exec.mojo,
lane w657's `_json_value`, `_is_integer_token` and `_number`, so that the two executors that hand JSON arguments to the
library's own C functions read them with ONE body: the single-cell workflow (formats/single_cell_exec.mojo) and a
Session's function node (autograd/function_node.mojo). AGENTS.md "No duplicates").

  json_schema_value(doc, node, who, name)   None, a bool, an int (exactly), a float, a str, a list of str, a list of
                                            numbers (bools and whole numbers keep their exact int64 words); a dict is
                                            refused in words that start with `who` (the caller's name: "run" for the
                                            workflow, so its refusals read as they did)
  json_numbers_value(doc, items, cols, ..)  number nodes as a NUMBERS value or an ARRAY of `cols` columns
  json_integer_token(token)                 whether a JSON number's token is a whole number
  json_number_value(token)                  the token as float64 (the core's writer spells infinity and NaN as Python)

Lane w884 (T8): the recipe runner's reader (recipe/recipe_run_entry.mojo `_value_of`) and the private copies of the two
token readers (x_prep/prep_schema_hooks.mojo, training/cross_vendor_member.mojo, tokenizer/tokenizer_member.mojo,
tokenizer/text_features_schema.mojo, transformer/causal_lm_core.mojo, transformer/hf_config_plan.mojo,
training/byte_lm_checkpoint_codec.mojo, recipe/recipe_entry.mojo) read through this module.

CARE: once per argument of a call; the loops run over one list argument's items. No state. Imports the JSON arena and
the schema value type only."""
from std.collections.string import atof
from std.math import inf, nan
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, json_kind, json_count, json_item,
    json_string, json_number_int,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)


def json_integer_token(token: String) -> Bool:
    var view = token.as_bytes()
    if len(view) == 0:
        return False
    for i in range(len(view)):  # small-loop(one number token's bytes)
        var c = Int(view[i])
        if not ((c >= 48 and c <= 57) or (c == 45 and i == 0)):
            return False
    return True


def json_number_value(token: String) raises -> Float64:
    """A JSON number token as float64 (the core's writer spells infinity and NaN as Python writes them)."""
    if token == "Infinity":
        return inf[DType.float64]()
    if token == "-Infinity":
        return -inf[DType.float64]()
    if token == "NaN":
        return nan[DType.float64]()
    return atof(token)


def json_schema_value(doc: JsonDoc, node: Int, who: String, name: String) raises -> SchemaValue:
    """A JSON value as the call's named value (None, bool, int exactly, float, str, a list of str, a list of
    numbers). `who`: the first word of a refusal (the caller's name)."""
    var kind = json_kind(doc, node) if node >= 0 else JSON_NULL
    if kind == JSON_NULL:
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    if kind == JSON_TRUE or kind == JSON_FALSE:
        return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if kind == JSON_TRUE else 0.0, String(""))
    if kind == JSON_NUMBER:
        var token = doc.text[node].copy()
        if json_integer_token(token):
            var i = json_number_int(doc, node)
            return SchemaValue(SCHEMA_VALUE_INT, Float64(i), Int64(i), String(""))
        return SchemaValue(SCHEMA_VALUE_FLOAT, json_number_value(token), String(""))
    if kind == JSON_STRING:
        return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, json_string(doc, node))
    if kind == JSON_ARRAY:
        var n = json_count(doc, node)
        var texts = 0
        for i in range(n):  # small-loop(a list argument's items)
            if json_kind(doc, json_item(doc, node, i)) == JSON_STRING:
                texts += 1
        if n > 0 and texts == n:
            var v = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String(""))
            var joined = String("")
            for i in range(n):  # small-loop(a list argument's items)
                var t = json_string(doc, json_item(doc, node, i))
                if i > 0:
                    joined += "\x1f"
                joined += t
                v.texts.append(t^)
            v.text = joined^
            return v^
        return json_numbers_value(doc, doc.kids[node], 0, who, name)
    raise Error("TypeError: " + who + ": " + name + " is a dict, which no step of the workflow takes as a value")


def json_numbers_value(doc: JsonDoc, items: List[Int], cols: Int, who: String, name: String) raises -> SchemaValue:
    """The number nodes `items` as a NUMBERS value (`cols` 0) or an ARRAY of `cols` columns, row-major; their exact
    int64 words too when every one is a whole number or a bool."""
    var n = len(items)
    var numbers = List[Float64](capacity=n)
    var exact = List[Int64](capacity=n)
    var whole = True
    for i in range(n):  # small-loop(a list argument's items)
        var item = items[i]
        var k = json_kind(doc, item)
        if k == JSON_TRUE or k == JSON_FALSE:
            numbers.append(1.0 if k == JSON_TRUE else 0.0)
            exact.append(Int64(1) if k == JSON_TRUE else Int64(0))
        elif k == JSON_NUMBER and json_integer_token(doc.text[item]):
            var w = json_number_int(doc, item)
            numbers.append(Float64(w))
            exact.append(Int64(w))
        elif k == JSON_NUMBER:
            numbers.append(json_number_value(doc.text[item].copy()))
            whole = False
        else:
            raise Error("TypeError: " + who + ": " + name + " must be a list of str or of numbers")
    var v = SchemaValue(SCHEMA_VALUE_ARRAY if cols > 0 else SCHEMA_VALUE_NUMBERS, numbers^, cols, List[String]())
    if whole and n > 0:
        v.exact = exact^
    return v^
