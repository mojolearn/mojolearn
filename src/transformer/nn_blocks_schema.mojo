# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NN_BLOCK SCHEMA'S PARAMETER HOOK (lane nn3b, 2026-12-07): TransformerBlock `rope_scaling`
(core/schema/nn_blocks.json), read as the Python door reads it (bindings/causal_lm_construct_door.mojo:607-616, the
request; bindings/causal_lm_construct_run.mojo:189-201, the tail words; :534 the refusal of an unknown type) and
written into the member's NEW words 22 .. 26 (mamba/nn_block_member.mojo module note):

  [22] kind (0 None, 1 'linear', 2 'llama3', 3 'dynamic', 4 and 5 'yarn', 6 'longrope'), [23] factor,
  [24] low_freq_factor, [25] high_freq_factor, [26] original_max_position_embeddings; 3 on: `_stretched_words`

The float32 range checks of the factors and llama3's ordering rule are the member's (`_transformer_config`, at the
weights' load, in the door's order after rope_theta); this hook refuses what the door refuses while reading the dict:
an unknown type (with its repr), a missing key (Python's KeyError), a value that is not a number.

THE C FORM OF THE DICT: a C DICT value (capi/mojolearn_core.h MOJOLEARN_VALUE_DICT) has text keys and one float64 per
key. `rope_scaling`'s 'type' is a TEXT: the DICT TEXT VALUES addition (this lane's RESULT, WIRING) gives each entry's
text, when it is one, in `SchemaValue.texts` (one item per key, in key order; an empty item for a numeric entry; the
list empty when the dict carries no text). The door reads the type as `str(value)` of 'type', else of 'rope_type',
else the text 'None'; the other keys through `float(value)` (a text is parsed as Python's float() parses it).

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Python-free; once per construction (and per set_params). Serial by nature: a handful of
keys.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_NONE
from core.member_schema_text import (
    schema_word_put, schema_hook_refuse, schema_float_repr, schema_repr_text, schema_parse_float,
)
from transformer.rope_scaling_words import (
    RopeScaling, rope_scaling_at as _key_at, rope_scaling_dict, rope_scaling_is_text as _is_text, rope_scaling_stretched,
)

#: the first of rope_scaling's NEW words (mamba/nn_block_member.mojo module note)
comptime _WORD = 22
#: the first of the words only a dynamic, yarn or longrope scaling has: the block's NNB_TRANSFORMER_WORDS
comptime _STRETCHED_WORD = 29


#: (leftovers2) NEW word 28: the order the caller's dict gave its keys in, so a refusal that shows the dict
#: (mamba/nn_block_member.mojo `_backward_refusal`, Python's repr of it) lists them as Python does: base-8 digits,
#: first key most significant, each key's id (ROPE_KEY_*); only the keys the words carry (the type under the name
#: given, factor, and for llama3 the other three). 0: the fixed order (an older pack).
comptime _ORDER_WORD = 28
comptime ROPE_KEY_TYPE = 1
comptime ROPE_KEY_ROPE_TYPE = 2
comptime ROPE_KEY_FACTOR = 3
comptime ROPE_KEY_LOW = 4
comptime ROPE_KEY_HIGH = 5
comptime ROPE_KEY_ORIGINAL = 6


def _key_order(value: SchemaValue, kind: Int) -> Int:
    """The order word (`_ORDER_WORD`): one id per carried key in the dict's order; the type key is the one the door
    read ('type' first, else 'rope_type'). Once per construction; a handful of keys."""
    var has_type = _key_at(value, "type") >= 0
    var code = 0
    for k in range(len(value.keys)):  # small-loop(the keys of one rope_scaling dict)
        ref key = value.keys[k]
        var id = 0
        if key == "type":
            id = ROPE_KEY_TYPE
        elif key == "rope_type" and not has_type:
            id = ROPE_KEY_ROPE_TYPE
        elif key == "factor":
            id = ROPE_KEY_FACTOR
        elif kind == 2 and key == "low_freq_factor":
            id = ROPE_KEY_LOW
        elif kind == 2 and key == "high_freq_factor":
            id = ROPE_KEY_HIGH
        elif kind == 2 and key == "original_max_position_embeddings":
            id = ROPE_KEY_ORIGINAL
        if id > 0:
            code = code * 8 + id
    return code


def _str_of(value: SchemaValue, k: Int) -> String:
    """Python's str() of entry k: the text itself, or a number's repr."""
    if _is_text(value, k):
        return value.texts[k].copy()
    return schema_float_repr(value.numbers[k]) if k < len(value.numbers) else String("None")


struct _Read(Copyable, Movable):
    var ok: Bool
    var number: Float64

    def __init__(out self, ok: Bool, number: Float64):
        self.ok = ok
        self.number = number


def _number(value: SchemaValue, key: String, name: String, validate: Bool) raises -> _Read:
    """`float(scaling[key])` as the door's `_model_number` reads it: a missing key is Python's KeyError, a text is
    parsed as float() parses it (the door admits a str), anything else a number."""
    var k = _key_at(value, key)
    if k < 0:
        _ = schema_hook_refuse(validate, "KeyError: " + schema_repr_text(key))
        return _Read(False, 0.0)
    if _is_text(value, k):
        var parsed = schema_parse_float(value.texts[k])
        if not parsed.ok:
            _ = schema_hook_refuse(validate, "ValueError: could not convert string to float: "
                + schema_repr_text(value.texts[k]))
            return _Read(False, 0.0)
        return _Read(True, parsed.number)
    if k >= len(value.numbers):
        _ = schema_hook_refuse(validate, "TypeError: CausalLM " + name + " requires an ordinary numeric scalar")
        return _Read(False, 0.0)
    return _Read(True, value.numbers[k])


def _stretched_words(kind_text: String, value: SchemaValue, mut words: List[Float64], validate: Bool) raises:
    """The words of a dynamic, yarn or longrope dict (lane w1088): 22 .. 26, then from `_STRETCHED_WORD` on the attention
    factor, the count of longrope's factors and the factors; any other type refused."""
    var r = RopeScaling(0)
    try:
        r = rope_scaling_stretched(kind_text, value)
    except error:
        _ = schema_hook_refuse(validate, String(error))
        return
    if r.kind == 0:
        _ = schema_hook_refuse(validate, "CausalLM: unsupported rope_scaling type " + schema_repr_text(kind_text)
            + "; the types are 'linear', 'llama3', 'dynamic', 'yarn' and 'longrope'")
        return
    schema_word_put(words, _WORD, Float64(r.kind))
    schema_word_put(words, _WORD + 1, r.factor)
    schema_word_put(words, _WORD + 2, r.low)
    schema_word_put(words, _WORD + 3, r.high)
    schema_word_put(words, _WORD + 4, Float64(r.original))
    schema_word_put(words, _STRETCHED_WORD, r.attention)
    schema_word_put(words, _STRETCHED_WORD + 1, Float64(len(r.factors)))
    for k in range(len(r.factors)):  # small-loop(longrope's factors, one each rotated column)
        schema_word_put(words, _STRETCHED_WORD + 2 + k, r.factors[k])


def nn_rope_scaling_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """rope_scaling (module note): NEW words 22 .. 26, all zero for None."""
    for i in range(5):  # small-loop(the five rope_scaling words)
        schema_word_put(words, _WORD + i, 0.0)
    schema_word_put(words, _ORDER_WORD, 0.0)
    var value = finals[at].copy()
    if value.kind == SCHEMA_VALUE_NONE:
        return
    try:
        # lane w1088: a dict of texts and lists comes as a TREE (Python's {'type': 'linear', 'factor': 2.0} too, which was
        # refused as no dict)
        value = rope_scaling_dict(value)
    except:
        _ = schema_hook_refuse(validate, "TypeError: mojolearn core C API: " + e.name + ": rope_scaling takes a dict "
            + "({'type': 'linear', 'factor': f}, {'type': 'llama3', ...}, 'dynamic', 'yarn' or 'longrope') of numbers, "
            + "texts and lists of numbers, or None")
        return
    var t = _key_at(value, "type")
    if t < 0:
        t = _key_at(value, "rope_type")
    var kind_text = _str_of(value, t) if t >= 0 else String("None")
    var kind = 0
    if kind_text == "linear":
        kind = 1
    elif kind_text == "llama3":
        kind = 2
    else:
        _stretched_words(kind_text, value, words, validate)
        return
    var factor = _number(value, "factor", "rope_scaling factor", validate)
    if not factor.ok:
        return
    schema_word_put(words, _WORD, Float64(kind))
    schema_word_put(words, _WORD + 1, factor.number)
    schema_word_put(words, _ORDER_WORD, Float64(_key_order(value, kind)))
    if kind != 2:
        return
    var low = _number(value, "low_freq_factor", "low_freq_factor", validate)
    if not low.ok:
        return
    var high = _number(value, "high_freq_factor", "high_freq_factor", validate)
    if not high.ok:
        return
    # `Int(py=scaling['original_max_position_embeddings'])`: an int (a C number with no fraction); a text or a
    # fraction refuses as Python's __index__ does
    var o = _key_at(value, "original_max_position_embeddings")
    if o < 0:
        _ = schema_hook_refuse(validate, "KeyError: 'original_max_position_embeddings'")
        return
    if _is_text(value, o):
        _ = schema_hook_refuse(validate, "TypeError: 'str' object cannot be interpreted as an integer")
        return
    var original = value.numbers[o] if o < len(value.numbers) else 0.0
    if original != Float64(Int(original)):
        _ = schema_hook_refuse(validate, "TypeError: 'float' object cannot be interpreted as an integer")
        return
    schema_word_put(words, _WORD + 2, low.number)
    schema_word_put(words, _WORD + 3, high.number)
    schema_word_put(words, _WORD + 4, original)
