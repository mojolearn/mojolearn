# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NUMERIC PROFILE SPEC READER (lane lm3c, 2026-12-07): `numeric_profile=` of CausalLM, CausalLM.load and
TransformerBlock as a preset name OR a per-part dict `{"preset": "fixed15_v1", "lm_head": "fp32_v1"}`, resolved ONCE
(at construction or load) into the canonical form a model reports and the parts mask its entries read
(core/numeric_profile_parts.mojo). ONE BODY: the Python door (bindings/numeric_profile_mask_unpack.mojo
`profile_parts_mask`) unpacks its dict into the typed keys and values below and calls `np_spec_resolve`; the C
library reads the C DICT value (its text items: the DICT TEXT VALUES addition, core/nn_blocks_schema.mojo module note)
through `np_spec_from_value`. The words are the profile door's (bindings/numeric_profile_native_door.mojo `_canonical`
:171-182, `_spec` :235-288) and the mask reader's (bindings/numeric_profile_mask_unpack.mojo).

FAMILIES (python `_numeric_profile.FAMILY_PARTS`): "transformer" every part; "transformer_block" every part but lm_head;
"mamba1" / "mamba2" none. The canonical form: overrides equal to the preset's own format dropped (attn_context's own
format is fp32_v1 under every preset), in the parts table's order; none left: the preset name.

THE BLOCK HOOK (`np_profile_block_hook`, TransformerBlock's `numeric_profile` in core/schema/nn_blocks.json): NEW word
21 the profile code as before (0 None, 1 fixed15_v1, 2 fp32_v1: 1 whenever the resolved mask sets a block part) and
NEW word 27 the block's parts mask + 1 when a dict was given (0: the preset's mask, the word mamba/nn_block_member.mojo
`_profile_parts` read before this lane).

CARE: once per construction or load; a handful of keys; nothing per call.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_DICT
from core.member_schema_text import schema_word_put, schema_hook_refuse, schema_repr_text
from transformer.numeric_profile_parts import (
    NP_PART_COUNT, NP_PART_HEAD, NP_PART_CONTEXT, NP_MASK_FIXED15_V1, NP_MASK_FP32_V1, np_part_name, np_part_index,
    np_mask_check,
)

comptime NP_FAMILY_TRANSFORMER = 0
comptime NP_FAMILY_BLOCK = 1
comptime NP_FAMILY_MAMBA = 2

#: TransformerBlock's NEW words (mamba/nn_block_member.mojo module note)
comptime _WORD_PROFILE = 21
comptime _WORD_MASK = 27
#: the profile codes of word 21
comptime _CODE_NONE = 0
comptime _CODE_FIXED15 = 1
comptime _CODE_FP32 = 2

comptime _REGISTERED = "fp32_v1, fixed15_v1"


struct NpSpec(Copyable, Movable):
    """A resolved profile: the canonical text (a preset name, or Python's repr of the canonical dict), whether it is a
    dict, the preset, and the parts mask."""
    var canonical: String
    var is_dict: Bool
    var preset: String
    var mask: Int
    var keys: List[String]        # the canonical dict's override parts (table order)
    var values: List[String]      # their formats

    def __init__(out self):
        self.canonical = String()
        self.is_dict = False
        self.preset = String()
        self.mask = 0
        self.keys = List[String]()
        self.values = List[String]()


def np_family_has(family: Int, part: Int) -> Bool:
    if family == NP_FAMILY_TRANSFORMER:
        return True
    if family == NP_FAMILY_BLOCK:
        return part != NP_PART_HEAD
    return False


def np_family_name(family: Int) -> String:
    if family == NP_FAMILY_TRANSFORMER:
        return String("transformer")
    if family == NP_FAMILY_BLOCK:
        return String("transformer_block")
    return String("mamba1")


def _family_parts_text(family: Int) -> String:
    var s = String()
    var first = True
    for i in range(NP_PART_COUNT):  # small-loop(10: the parts table)
        if np_family_has(family, i):
            if not first:
                s += ", "
            s += schema_repr_text(np_part_name(i))
            first = False
    return s^


def _parts_text() -> String:
    var s = String()
    for i in range(NP_PART_COUNT):  # small-loop(10: the parts table)
        if i > 0:
            s += ", "
        s += schema_repr_text(np_part_name(i))
    return s^


def np_canonical_name(name: String, what: String) raises -> String:
    """`_canonical` (:171-182): the stripped name when it is registered, else refused in the door's words."""
    var key = String(name.strip())
    if key == "fp32_v1" or key == "fixed15_v1":
        return key^
    raise Error("ValueError: mojolearn: " + what + "=" + schema_repr_text(name)
                + " is not a registered numeric profile; registered: " + _REGISTERED)


def _preset_format(preset: String, part: Int) -> String:
    """The format the preset itself gives `part` (attn_context stays fp32_v1)."""
    if part == NP_PART_CONTEXT:
        return String("fp32_v1")
    return preset.copy()


def _preset_mask(preset: String) -> Int:
    return NP_MASK_FIXED15_V1 if preset == "fixed15_v1" else NP_MASK_FP32_V1


def np_spec_name(name: String, what: String) raises -> NpSpec:
    """A preset name."""
    var s = NpSpec()
    s.preset = np_canonical_name(name, what)
    s.canonical = s.preset.copy()
    s.mask = _preset_mask(s.preset)
    return s^


def np_spec_resolve(keys: List[String], values: List[String], what: String, family: Int) raises -> NpSpec:
    """A per-part dict as typed keys and values (`_spec` :235-288 and the mask reader): 'preset' required, every other
    key a part of the family with a format it can use; the canonical form and the mask."""
    var at = -1
    for k in range(len(keys)):  # small-loop(the spec's few keys)
        if keys[k] == "preset":
            at = k
    if at < 0:
        raise Error("ValueError: mojolearn: a " + what + " dict needs 'preset', a profile name, for example "
                    + "{'preset': 'fixed15_v1', 'lm_head': 'fp32_v1'}")
    var s = NpSpec()
    s.is_dict = True
    s.preset = np_canonical_name(values[at], what + "['preset']")
    var formats = List[String](length=NP_PART_COUNT, fill=String())
    for k in range(len(keys)):  # small-loop(the spec's few keys)
        if k == at:
            continue
        var part = np_part_index(keys[k])
        if part < 0:
            raise Error("ValueError: mojolearn: " + what + " has no part " + schema_repr_text(keys[k]) + "; parts: "
                        + _parts_text())
        if not np_family_has(family, part):
            raise Error("ValueError: mojolearn: " + what + " part " + schema_repr_text(keys[k]) + " is not a part of "
                        + "the " + schema_repr_text(np_family_name(family)) + " family (its parts: "
                        + _family_parts_text(family) + ")")
        var fmt = np_canonical_name(values[k], what + "[" + schema_repr_text(keys[k]) + "]")
        if part == NP_PART_CONTEXT and fmt != "fp32_v1":
            raise Error("ValueError: mojolearn: " + what + " part 'attn_context' cannot use " + schema_repr_text(fmt)
                        + "; it takes 'fp32_v1'")
        formats[part] = fmt^
    var mask = _preset_mask(s.preset)
    var text = String("{'preset': ") + schema_repr_text(s.preset)
    for i in range(NP_PART_COUNT):  # small-loop(10: the parts, in table order)
        if formats[i].byte_length() == 0:
            continue
        if formats[i] == "fixed15_v1":
            mask = mask | (1 << i)
        else:
            mask = mask & ~(1 << i)
        if formats[i] == _preset_format(s.preset, i):
            continue
        s.keys.append(np_part_name(i))
        s.values.append(formats[i].copy())
        text += ", " + schema_repr_text(np_part_name(i)) + ": " + schema_repr_text(formats[i])
    np_mask_check(mask)
    s.mask = mask
    if len(s.keys) == 0:
        s.is_dict = False
        s.canonical = s.preset.copy()
    else:
        s.canonical = text + "}"
    return s^


#: core/member_param_tree.mojo SCHEMA_VALUE_TREE and TREE_DICT (restated: that module's closure is the member door's)
comptime _VALUE_TREE = 16
comptime _TREE_DICT = 22


def np_spec_is_dict(value: SchemaValue) -> Bool:
    """Whether the value is a per-part dict, in either form a dict of texts reaches the core: a DICT, or ONE TREE whose
    root is a dict node (what the adapters send for any dict; the C boundary makes only a dict of numbers a DICT)."""
    return value.kind == SCHEMA_VALUE_DICT or (value.kind == _VALUE_TREE and len(value.exact) >= 2
                                               and (Int(value.exact[0]) & 255) == _TREE_DICT)


def _dict_of_tree(value: SchemaValue, what: String) raises -> SchemaValue:
    """The dict TREE's entries (a key node, then a value node) as the DICT with text items. An entry whose value is no
    text ends the reading with an empty item, which `np_spec_from_value` refuses by its key."""
    var count = Int(value.exact[0]) >> 8
    var keys = List[String](capacity=count)
    var items = List[String](capacity=count)
    for k in range(count):  # small-loop(the spec's few keys)
        var at = 1 + 2 * k
        if 2 * at + 3 >= len(value.exact) or at + 1 >= len(value.texts) or (
                Int(value.exact[2 * at]) & 255) != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: mojolearn: " + what + " must be a profile name (an ordinary str)")
        keys.append(value.texts[at].copy())
        if (Int(value.exact[2 * at + 2]) & 255) != SCHEMA_VALUE_TEXT:
            items.append(String(""))
            break
        items.append(value.texts[at + 1].copy())
    var numbers = List[Float64](length=len(keys), fill=0.0)
    var made = SchemaValue(SCHEMA_VALUE_DICT, numbers^, 0, keys^)
    made.texts = items^
    return made^


def np_spec_from_value(value: SchemaValue, what: String, family: Int) raises -> NpSpec:
    """The C value: a TEXT (a preset name) or a dict whose items are texts, a DICT (the DICT TEXT VALUES addition: one
    text item per key) or a dict TREE (`np_spec_is_dict`). A key whose value is not a text is refused as the door
    refuses it."""
    if value.kind == SCHEMA_VALUE_TEXT:
        return np_spec_name(value.text, what)
    if value.kind != SCHEMA_VALUE_DICT and np_spec_is_dict(value):
        var made = _dict_of_tree(value, what)
        return _spec_of_dict(made, what, family)
    return _spec_of_dict(value, what, family)


def _spec_of_dict(value: SchemaValue, what: String, family: Int) raises -> NpSpec:
    if value.kind != SCHEMA_VALUE_DICT:
        raise Error("TypeError: mojolearn: " + what + " must be a profile name (an ordinary str)")
    var values = List[String](capacity=len(value.keys))
    for k in range(len(value.keys)):  # small-loop(the spec's few keys)
        if len(value.texts) != len(value.keys) or value.texts[k].byte_length() == 0:
            if value.keys[k] == "preset":
                raise Error("TypeError: mojolearn: " + what + "['preset'] must be a profile name (an ordinary str)")
            raise Error("TypeError: mojolearn: " + what + "[" + schema_repr_text(value.keys[k])
                        + "] must be a profile name (an ordinary str)")
        values.append(value.texts[k].copy())
    return np_spec_resolve(value.keys, values, what, family)


def np_profile_block_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """TransformerBlock numeric_profile (module note): words 21 and 27."""
    schema_word_put(words, _WORD_PROFILE, Float64(_CODE_NONE))
    schema_word_put(words, _WORD_MASK, 0.0)
    var value = finals[at].copy()
    if value.kind == SCHEMA_VALUE_NONE:
        return
    var spec = NpSpec()
    try:
        spec = np_spec_from_value(value, String("numeric_profile"), NP_FAMILY_BLOCK)
    except problem:
        _ = schema_hook_refuse(validate, String(problem))
        return
    if spec.is_dict:
        schema_word_put(words, _WORD_PROFILE, Float64(_CODE_FIXED15 if spec.mask != 0 else _CODE_FP32))
        schema_word_put(words, _WORD_MASK, Float64(spec.mask + 1))
    else:
        schema_word_put(words, _WORD_PROFILE, Float64(_CODE_FIXED15 if spec.preset == "fixed15_v1" else _CODE_FP32))
