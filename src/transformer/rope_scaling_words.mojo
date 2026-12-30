# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A `rope_scaling` DICT AS A CALLER GIVES IT (lane w1088): the one reading of TransformerBlock (its schema hook,
transformer/nn_blocks_schema.mojo) and of Session.attention_block (autograd/session_member.mojo).

  rope_scaling_dict(value)     the DICT value of the three forms one arrives in: a DICT; a TREE whose root is a dict (what
                               every language's adapter sends for a dict that holds a text or a list); the text of a JSON
                               object. A list under a key is the numbered entries "key.0", "key.1", ... (the form a dict of
                               lists takes elsewhere in the core), a None is left out, as Hugging Face reads it.
  rope_scaling_type(dict)      the text of 'type', else of 'rope_type'
  rope_scaling_stretched(...)  the record of a 'dynamic', 'yarn' or 'longrope' dict (transformer/rope_scaling.mojo)
  rope_scaling_node(doc, n)    a parsed configuration's object as that DICT (transformer/hf_config_plan.mojo)
  rope_scaling_block_words     a model plan's scaling as its blocks' words (transformer/causal_lm_core.mojo)

Once per construction, over a handful of keys (longrope: one number each rotated column more). Serial by nature. State: none.
Unsafe memory operations: none."""
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_DICT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_TEXT,
)
from core.member_schema_text import schema_parse_float, schema_repr_text
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_FALSE, JSON_NULL, JSON_NUMBER, JSON_OBJECT, JSON_STRING, JSON_TRUE, json_count, json_item,
    json_kind, json_parse, json_string,
)
from transformer.block_options import (
    ROPE_FACTORS_MAX, ROPE_SCALING_DYNAMIC, ROPE_SCALING_LONGROPE, ROPE_SCALING_YARN, ROPE_SCALING_YARN_EXACT,
)
from transformer.rope_scaling import rope_long_attention, rope_yarn_attention

#: core/member_param_tree.mojo SCHEMA_VALUE_TREE, TREE_LIST, TREE_TUPLE and TREE_DICT (restated: that module imports the
#: host door, which imports the schema table, which imports this one)
comptime _VALUE_TREE = 16
comptime _TREE_LIST = 20
comptime _TREE_TUPLE = 21
comptime _TREE_DICT = 22

#: the scalings served, in a refusal's words
comptime ROPE_SCALING_TYPES = "'linear', 'llama3', 'dynamic', 'yarn' and 'longrope'"


struct RopeScaling(Copyable, Movable):
    """What a stretched rotary's dict says: BlockOptions' rope fields, still float64."""
    var kind: Int
    var factor: Float64
    var low: Float64  # yarn's beta_slow
    var high: Float64  # yarn's beta_fast
    var original: Int
    var attention: Float64
    var factors: List[Float64]

    def __init__(out self, kind: Int):
        self.kind = kind
        self.factor = 1.0
        self.low = 1.0
        self.high = 32.0
        self.original = 0
        self.attention = 1.0
        self.factors = List[Float64]()


struct _Entries(Movable):
    var keys: List[String]
    var numbers: List[Float64]
    var texts: List[String]

    def __init__(out self):
        self.keys = List[String]()
        self.numbers = List[Float64]()
        self.texts = List[String]()

    def put(mut self, key: String, number: Float64, text: String):
        self.keys.append(key.copy())
        self.numbers.append(number)
        self.texts.append(text.copy())


def _no_dict() -> Error:
    return Error("TypeError: rope_scaling must be None or a dict")


def _tree_leaf(value: SchemaValue, j: Int, key: String, mut dst: _Entries) raises:
    """The TREE's node j as the entry `key`."""
    var kind = Int(value.exact[2 * j]) & 255
    if kind == SCHEMA_VALUE_INT:
        dst.put(key, Float64(value.exact[2 * j + 1]), String(""))
    elif kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL:
        dst.put(key, value.numbers[j], String(""))
    elif kind == SCHEMA_VALUE_TEXT:
        dst.put(key, 0.0, value.texts[j])
    elif kind != SCHEMA_VALUE_NONE:
        raise Error("TypeError: rope_scaling: " + schema_repr_text(key) + " must be a number, a text or a list of numbers")


def _tree_entries(value: SchemaValue, mut dst: _Entries) raises:
    var nodes = min(len(value.exact) // 2, min(len(value.numbers), len(value.texts)))
    if nodes < 1 or (Int(value.exact[0]) & 255) != _TREE_DICT:
        raise _no_dict()
    var j = 1
    for _ in range(Int(value.exact[0]) >> 8):  # small-loop(the dict's keys)
        if j + 1 >= nodes or (Int(value.exact[2 * j]) & 255) != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: rope_scaling: its keys must be texts")
        ref key = value.texts[j]
        var word = Int(value.exact[2 * (j + 1)])
        if (word & 255) != _TREE_LIST and (word & 255) != _TREE_TUPLE:
            _tree_leaf(value, j + 1, key, dst)
            j += 2
            continue
        var items = word >> 8
        if j + 1 + items >= nodes:
            raise Error("ValueError: rope_scaling: the dict ends inside " + schema_repr_text(key))
        for i in range(items):  # small-loop(a list's numbers: one each rotated column)
            _tree_leaf(value, j + 2 + i, key + "." + String(i), dst)
        j += 2 + items


def _json_leaf(doc: JsonDoc, node: Int, key: String, mut dst: _Entries) raises:
    var kind = json_kind(doc, node)
    if kind == JSON_NUMBER:
        dst.put(key, schema_parse_float(doc.text[node]).number, String(""))  # (a number node's text is its token)
    elif kind == JSON_TRUE or kind == JSON_FALSE:
        dst.put(key, 1.0 if kind == JSON_TRUE else 0.0, String(""))
    elif kind == JSON_STRING:
        dst.put(key, 0.0, json_string(doc, node))
    elif kind != JSON_NULL:
        raise Error("TypeError: rope_scaling: " + schema_repr_text(key) + " must be a number, a text or a list of numbers")


def _json_entries(text: String, mut dst: _Entries) raises:
    var raw = List[UInt8](capacity=text.byte_length())
    raw.extend(text.as_bytes())
    var doc = JsonDoc()
    var root = json_parse(doc, raw)
    _object_entries(doc, root, dst)


def _object_entries(doc: JsonDoc, root: Int, mut dst: _Entries) raises:
    if json_kind(doc, root) != JSON_OBJECT:
        raise _no_dict()
    for k in range(json_count(doc, root)):  # small-loop(the object's members)
        var key = doc.names[root][k].copy()
        var node = json_item(doc, root, k)
        if json_kind(doc, node) != JSON_ARRAY:
            _json_leaf(doc, node, key, dst)
            continue
        for i in range(json_count(doc, node)):  # small-loop(a list's numbers: one each rotated column)
            _json_leaf(doc, json_item(doc, node, i), key + "." + String(i), dst)


def rope_scaling_dict(value: SchemaValue) raises -> SchemaValue:
    """A given `rope_scaling` as a DICT value (module note)."""
    if value.kind == SCHEMA_VALUE_DICT:
        return value.copy()
    var entries = _Entries()
    if value.kind == _VALUE_TREE:
        _tree_entries(value, entries)
    elif value.kind == SCHEMA_VALUE_TEXT:
        _json_entries(value.text, entries)
    else:
        raise _no_dict()
    return _listed(entries)


def _listed(entries: _Entries) -> SchemaValue:
    var listed = SchemaValue(SCHEMA_VALUE_DICT, entries.numbers.copy(), 0, entries.keys.copy())
    listed.texts = entries.texts.copy()
    return listed^


def rope_scaling_node(doc: JsonDoc, node: Int) raises -> SchemaValue:
    """The JSON object `node` of a parsed document (a model's config.json, its plan) as a DICT value."""
    var entries = _Entries()
    _object_entries(doc, node, entries)
    return _listed(entries)


def rope_scaling_block_words(dict: SchemaValue) raises -> List[Float64]:
    """A model plan's scaling as a block's words: [kind, factor, low, high, original], and for a dynamic, yarn or longrope
    one [the attention factor, the count of longrope's factors, the factors ...] after them (the NEW words 22 .. 26 and
    29 on of mamba/nn_block_member.mojo)."""
    var type_name = rope_scaling_type(dict)
    var r = rope_scaling_stretched(type_name, dict)
    if r.kind == 0:
        var factor = rope_scaling_number(dict, "factor", "rope_scaling factor")
        if type_name == "linear":
            return [1.0, factor, 0.0, 0.0, 0.0]
        if type_name != "llama3":
            raise Error("ValueError: rope_scaling: the type " + schema_repr_text(type_name) + " is not served; the types are "
                        + ROPE_SCALING_TYPES)
        return [2.0, factor, rope_scaling_number(dict, "low_freq_factor", "low_freq_factor"),
                rope_scaling_number(dict, "high_freq_factor", "high_freq_factor"),
                Float64(rope_scaling_whole(dict, "original_max_position_embeddings"))]
    var words: List[Float64] = [Float64(r.kind), r.factor, r.low, r.high, Float64(r.original), r.attention,
                                Float64(len(r.factors))]
    words.extend(r.factors.copy())
    return words^


def rope_scaling_at(dict: SchemaValue, key: String) -> Int:
    """The entry `key` of the dict, -1 where it has none."""
    for k in range(len(dict.keys)):  # small-loop(the keys of one rope_scaling dict)
        if dict.keys[k] == key:
            return k
    return -1


def rope_scaling_is_text(dict: SchemaValue, k: Int) -> Bool:
    """Whether entry k is a text (one item of `texts` a key, "" for a number)."""
    return len(dict.texts) == len(dict.keys) and k < len(dict.texts) and dict.texts[k].byte_length() > 0


def rope_scaling_type(dict: SchemaValue) raises -> String:
    """The scaling's name: 'type', else 'rope_type'."""
    var k = rope_scaling_at(dict, "type")
    if k < 0:
        k = rope_scaling_at(dict, "rope_type")
    if k < 0:
        raise Error("KeyError: 'rope_type'")
    if not rope_scaling_is_text(dict, k):
        raise Error("TypeError: rope_scaling: " + schema_repr_text(dict.keys[k]) + " must be a text")
    return dict.texts[k].copy()


def rope_scaling_number(dict: SchemaValue, key: String, name: String) raises -> Float64:
    """The number under `key`; Python's KeyError where there is none, a refusal by `name` where it is a text."""
    var k = rope_scaling_at(dict, key)
    if k < 0:
        raise Error("KeyError: " + schema_repr_text(key))
    if rope_scaling_is_text(dict, k) or k >= len(dict.numbers) or dict.numbers[k] != dict.numbers[k]:
        raise Error("TypeError: " + name + " must be a native real scalar without conversion hooks")
    return dict.numbers[k]


def _given(dict: SchemaValue, key: String, otherwise: Float64) raises -> Float64:
    if rope_scaling_at(dict, key) < 0:
        return otherwise
    return rope_scaling_number(dict, key, key)


def rope_scaling_whole(dict: SchemaValue, key: String) raises -> Int:
    """The integer under `key`, at least 1."""
    var number = rope_scaling_number(dict, key, key)
    if not (number >= 1.0 and number <= 2147483647.0) or number != Float64(Int(number)):
        raise Error("ValueError: " + key + " must be an integer of at least 1")
    return Int(number)


def _column_factors(dict: SchemaValue, key: String, mut dst: List[Float64]) raises -> Int:
    """longrope's list `key` appended to `dst`; its length."""
    var stem = key + "."
    var count = 0
    for k in range(len(dict.keys)):  # small-loop(the dict's entries: one each rotated column)
        if not dict.keys[k].startswith(stem):
            continue
        if dict.keys[k] != stem + String(count) or rope_scaling_is_text(dict, k):
            raise Error("TypeError: " + key + " must be a list of numbers")
        dst.append(dict.numbers[k])
        count += 1
    if count == 0:
        raise Error("KeyError: " + schema_repr_text(key))
    return count


def _known(dict: SchemaValue, type_name: String, keys: List[String]) raises:
    """A key the scaling does not read is refused: it would change nothing."""
    for k in range(len(dict.keys)):  # small-loop(the dict's entries)
        var key = dict.keys[k].copy()
        var dot = key.find(".")
        if dot > 0 and (key.startswith("short_factor.") or key.startswith("long_factor.")):
            var stem = String(key[byte=:dot])
            key = stem^
        if key == "type" or key == "rope_type":
            continue
        var found = False
        for j in range(len(keys)):  # small-loop(the scaling's own keys)
            found = found or keys[j] == key
        if not found:
            raise Error("ValueError: rope_scaling: " + schema_repr_text(key) + " is no key of a " + type_name + " scaling")


def rope_scaling_stretched(type_name: String, dict: SchemaValue) raises -> RopeScaling:
    """The record of a dynamic, yarn or longrope dict: Hugging Face's keys and defaults. `original_max_position_embeddings`
    is required of dynamic too (there it is the model's max_position_embeddings, the length it was trained for: a block's
    max_positions is the longest sequence it takes). `kind` 0: `type_name` is none of the three."""
    if type_name == "dynamic":
        _known(dict, type_name, [String("factor"), String("original_max_position_embeddings")])
        var r = RopeScaling(ROPE_SCALING_DYNAMIC)
        r.factor = rope_scaling_number(dict, "factor", "rope_scaling factor")
        r.original = rope_scaling_whole(dict, "original_max_position_embeddings")
        return r^
    if type_name == "yarn":
        _known(dict, type_name, [String("factor"), String("original_max_position_embeddings"), String("attention_factor"),
                                 String("beta_fast"), String("beta_slow"), String("mscale"), String("mscale_all_dim"),
                                 String("truncate")])
        var r = RopeScaling(ROPE_SCALING_YARN if _given(dict, "truncate", 1.0) != 0.0 else ROPE_SCALING_YARN_EXACT)
        r.factor = rope_scaling_number(dict, "factor", "rope_scaling factor")
        r.original = rope_scaling_whole(dict, "original_max_position_embeddings")
        r.high = _given(dict, "beta_fast", 32.0)
        r.low = _given(dict, "beta_slow", 1.0)
        var scale = _given(dict, "mscale", 0.0)
        var all_dim = _given(dict, "mscale_all_dim", 0.0)
        if (scale == 0.0) != (all_dim == 0.0):
            raise Error("ValueError: rope_scaling: yarn's mscale and mscale_all_dim are given together (one alone changes "
                        + "nothing)")
        if scale != 0.0:
            r.attention = rope_yarn_attention(r.factor, scale) / rope_yarn_attention(r.factor, all_dim)
        else:
            r.attention = rope_yarn_attention(r.factor)
        r.attention = _given(dict, "attention_factor", r.attention)
        return r^
    if type_name != "longrope":
        return RopeScaling(0)
    _known(dict, type_name, [String("factor"), String("original_max_position_embeddings"), String("attention_factor"),
                             String("short_factor"), String("long_factor")])
    var r = RopeScaling(ROPE_SCALING_LONGROPE)
    r.original = rope_scaling_whole(dict, "original_max_position_embeddings")
    if rope_scaling_at(dict, "attention_factor") >= 0:
        r.attention = rope_scaling_number(dict, "attention_factor", "attention_factor")
    elif rope_scaling_at(dict, "factor") >= 0:
        r.attention = rope_long_attention(rope_scaling_number(dict, "factor", "rope_scaling factor"), r.original)
    else:
        raise Error("KeyError: 'factor' (a longrope scaling takes attention_factor, or factor, the model's "
                    + "max_position_embeddings / original_max_position_embeddings)")
    var short = _column_factors(dict, "short_factor", r.factors)
    var long = _column_factors(dict, "long_factor", r.factors)
    if short != long or short + long > ROPE_FACTORS_MAX:
        raise Error("ValueError: rope_scaling: short_factor and long_factor hold one number each rotated column pair, got "
                    + String(short) + " and " + String(long))
    return r^
