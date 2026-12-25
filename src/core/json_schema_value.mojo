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
  json_call_value(doc, node, who, name,     json_schema_value, and what a call takes beyond it (lane w885): a matrix (a
                  made_at, made)            list of rows of numbers), and any other nested list or mapping as a TREE, in
                                            which node made_at[k] is an object of the library, its handle made[k]
  json_tree_value(doc, node)                a JSON value as a TREE value (core/member_param_tree.mojo's nodes): THE one
                                            writer of a TREE from JSON (lane w888: lane w887's second writer folded)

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
    json_string, json_number_int, JSON_OBJECT,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_ESTIMATOR,
)

#: core/member_param_tree.mojo SCHEMA_VALUE_TREE, TREE_LIST, TREE_DICT (restated: that module imports the host door)
comptime _VALUE_TREE = 16
comptime _TREE_LIST = 20
comptime _TREE_DICT = 22
comptime _TREE_DEPTH = 128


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


def json_call_value(doc: JsonDoc, node: Int, who: String, name: String, made_at: List[Int],
                    made: List[Int64]) raises -> SchemaValue:
    """A JSON value as the named value a caller of the C function gives (lane w885): `json_schema_value`, a list of rows of
    numbers as an ARRAY of that many columns, and any other nested list or mapping (texts beside numbers too) as a TREE,
    which the parameter's own admission reads (minimize's options={"maxiter": 5}, ColumnTransformer's transformers).
    `made_at`, `made`: the nodes in it that are objects of the library, and their handles."""
    var kind = json_kind(doc, node) if node >= 0 else JSON_NULL
    if kind == JSON_OBJECT:
        return _tree_value(doc, node, made_at, made)
    var nested = False
    var texts = 0
    if kind == JSON_ARRAY:
        for i in range(json_count(doc, node)):  # small-loop(a list argument's items)
            var one = json_kind(doc, json_item(doc, node, i))
            nested = nested or one == JSON_ARRAY or one == JSON_OBJECT or one == JSON_NULL
            texts += 1 if one == JSON_STRING else 0
        nested = nested or (texts > 0 and texts < json_count(doc, node))
    if not nested:
        return json_schema_value(doc, node, who, name)
    var cols = json_count(doc, json_item(doc, node, 0)) if json_kind(doc, json_item(doc, node, 0)) == JSON_ARRAY else 0
    var cells = List[Int]()
    var matrix = cols > 0
    for i in range(json_count(doc, node)):  # small-loop(a setting's rows)
        var row = json_item(doc, node, i)
        matrix = matrix and json_kind(doc, row) == JSON_ARRAY and json_count(doc, row) == cols
        if not matrix:
            break
        for j in range(cols):  # small-loop(one row of a setting)
            var cell = json_item(doc, row, j)
            matrix = matrix and json_kind(doc, cell) == JSON_NUMBER
            cells.append(cell)
    if matrix:
        return json_numbers_value(doc, cells, cols, who, name)
    return _tree_value(doc, node, made_at, made)


def json_tree_value(doc: JsonDoc, node: Int) raises -> SchemaValue:
    """A JSON value as a TREE value: its nodes in the order they are written. Once per nested argument."""
    return _tree_value(doc, node, List[Int](), List[Int64]())


def _tree_value(doc: JsonDoc, node: Int, made_at: List[Int], made: List[Int64]) raises -> SchemaValue:
    var v = SchemaValue(_VALUE_TREE, 0.0, String(""))
    _tree_nodes(doc, node, v, 0, made_at, made)
    v.number = Float64(len(v.numbers))
    v.integer = Int64(len(v.numbers))
    return v^


def _tree_leaf(mut v: SchemaValue, kind: Int, count: Int, word: Int64, number: Float64, var text: String):
    v.exact.append(Int64(kind | (count << 8)))
    v.exact.append(word)
    v.numbers.append(number)
    v.texts.append(text^)


def _tree_nodes(doc: JsonDoc, node: Int, mut v: SchemaValue, depth: Int, made_at: List[Int],
                made: List[Int64]) raises:
    """Node `node` and what is in it. A mapping's keys are marked as names (word 2 = 1, core/member_param_tree.mojo): JSON
    has no other key than a text, so "0" names the class 0 of a class_weight."""
    if depth > _TREE_DEPTH:
        raise Error("ValueError: a JSON value nests deeper than " + String(_TREE_DEPTH))
    for k in range(len(made_at)):  # small-loop(the objects one argument holds: none for most)
        if made_at[k] == node:
            _tree_leaf(v, SCHEMA_VALUE_ESTIMATOR, 0, made[k], 0.0, String(""))
            return
    var kind = json_kind(doc, node)
    if kind == JSON_NULL:
        _tree_leaf(v, SCHEMA_VALUE_NONE, 0, Int64(0), 0.0, String(""))
    elif kind == JSON_TRUE or kind == JSON_FALSE:
        _tree_leaf(v, SCHEMA_VALUE_BOOL, 0, Int64(0), 1.0 if kind == JSON_TRUE else 0.0, String(""))
    elif kind == JSON_NUMBER and json_integer_token(doc.text[node]):
        var whole = json_number_int(doc, node)
        _tree_leaf(v, SCHEMA_VALUE_INT, 0, Int64(whole), Float64(whole), String(""))
    elif kind == JSON_NUMBER:
        _tree_leaf(v, SCHEMA_VALUE_FLOAT, 0, Int64(0), json_number_value(doc.text[node].copy()), String(""))
    elif kind == JSON_STRING:
        _tree_leaf(v, SCHEMA_VALUE_TEXT, 0, Int64(0), 0.0, json_string(doc, node))
    else:
        var count = json_count(doc, node)
        var names = kind == JSON_OBJECT
        _tree_leaf(v, _TREE_DICT if names else _TREE_LIST, count, Int64(1 if names else 0), 0.0, String(""))
        for i in range(count):  # small-loop(one container's members)
            if kind == JSON_OBJECT:
                _tree_leaf(v, SCHEMA_VALUE_TEXT, 0, Int64(0), 0.0, doc.names[node][i].copy())
            _tree_nodes(doc, doc.kids[node][i], v, depth + 1, made_at, made)
