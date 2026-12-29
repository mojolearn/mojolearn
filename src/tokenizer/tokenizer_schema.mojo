# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LM_TOKENIZER SCHEMA'S PARAMETER HOOK (lane LM1, pass 3, 2026-12-07; docs/plans/SCHEMA_READER_SPEC.md C16):
`TokenBatches.data_schedule(**extra)`'s keyword arguments, which Python adds to the returned record
(bindings/lm_corpus_public_native_door.mojo `_batch_schedule` :478-490: `result.update(extra)`). In C they travel as
ONE named value `extra`, a DICT with text keys (MOJOLEARN_VALUE_DICT: its values are doubles), read here into the
method's option words (core/schema/lm_tokenizer.json: the param's option word k):

  [k] the entry count n, then per entry: [the key's byte count] [its UTF-8 bytes, one a word] [the value]

`tokenizer/tokenizer_member.mojo` `_schedule` writes each value as a JSON number (a whole number below 2**53 as an
integer, any other as Python's float repr), the keys Python already has replaced in place, the others appended in
order: Python's dict.update. A dict with numeric keys, or any value that is not a dict, is refused in the door's
words (`corpus_dict`: "TypeError: corpus metadata requires an ordinary dictionary"). None is no extra entry.

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Light: it imports the schema types and text helpers only. Once per call. Serial by nature.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS,
    SCHEMA_VALUE_TEXT,
)
from core.member_schema_text import schema_word_put, schema_hook_refuse


def _policy_code(name: String) -> Int:
    """tokenizer/tokenizer_text.mojo `utf8_policy_code` (the same six names and codes; kept here so this light file
    imports no JSON module)."""
    var names: List[String] = ["strict", "replace", "ignore", "backslashreplace", "surrogateescape", "surrogatepass"]
    for k in range(len(names)):  # small-loop(six policy names)
        if name == names[k]:
            return k
    return -1

comptime _DICT_TEXT = "TypeError: corpus metadata requires an ordinary dictionary"
comptime _ERRORS_TEXT = "TypeError: tokenizer errors requires an exact str"


def tok_errors_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                    validate: Bool) raises:
    """decode / decode_batch's `errors` (the door's `TokenizerUtf8Policy`, bindings/tokenizer_public_native_door.mojo
    :535-543): a str is required (its TypeError words); its policy code (tokenizer/tokenizer_text.mojo UTF8_*) at the
    param's option word, -1 for a str that is not one of CPython's six builtin UTF-8 policies, which the member refuses
    in the door's words AFTER the first sequence's ids are checked and decoded (the door admits the policy lazily, at
    the first decoded row: an empty batch admits none)."""
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind != SCHEMA_VALUE_TEXT or len(value.texts) > 0:
        _ = schema_hook_refuse(validate, _ERRORS_TEXT)
        return
    schema_word_put(words, p.index, Float64(_policy_code(value.text)))


def tok_special_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                     validate: Bool) raises:
    """encode's `allowed_special` and `disallowed_special`, tiktoken's: 'all', or a list of special tokens (an empty one
    names none; None, taken for allowed_special only, too). The option word: 2 for 'all', 1 for a list that names
    <|endoftext|>, 0 for none. A text that is not the format's one special token is refused, never ignored."""
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_TEXT and len(value.texts) == 0 and value.text == "all":
        schema_word_put(words, p.index, 2.0)
        return
    if value.kind == SCHEMA_VALUE_NONE or (
            (value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY) and len(value.numbers) == 0):
        schema_word_put(words, p.index, 0.0)
        return
    if value.kind == SCHEMA_VALUE_TEXT and len(value.texts) == 0 and value.text == "<|endoftext|>":
        schema_word_put(words, p.index, 1.0)  # a list of one text, in a language whose texts are vectors
        return
    if value.kind != SCHEMA_VALUE_TEXT or len(value.texts) == 0:
        _ = schema_hook_refuse(validate, "TypeError: " + p.name + " must be 'all' or a list of special tokens")
        return
    for k in range(len(value.texts)):  # small-loop(the special tokens named, once per call)
        if value.texts[k] != "<|endoftext|>":
            _ = schema_hook_refuse(validate, "ValueError: " + p.name + ": '" + value.texts[k]
                + "' is not a special token of this tokenizer; its one special token is '<|endoftext|>'")
            return
    schema_word_put(words, p.index, 1.0)


def tok_extra_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                   validate: Bool) raises:
    """data_schedule's `extra` (module note)."""
    ref p = e.params[at]
    ref value = finals[at]
    var k = p.index
    if value.kind == SCHEMA_VALUE_NONE:
        schema_word_put(words, k, 0.0)
        return
    if value.kind != SCHEMA_VALUE_DICT or (len(value.keys) == 0 and len(value.numbers) > 0):
        _ = schema_hook_refuse(validate, _DICT_TEXT)
        return
    var n = len(value.keys)
    if len(value.numbers) < n:
        _ = schema_hook_refuse(validate, _DICT_TEXT)
        return
    schema_word_put(words, k, Float64(n))
    var w = k + 1
    for i in range(n):  # small-loop(the caller's extra entries, once per call)
        var raw = value.keys[i].as_bytes()
        schema_word_put(words, w, Float64(len(raw)))
        w += 1
        for b in range(len(raw)):  # small-loop(the bytes of one key)
            schema_word_put(words, w, Float64(Int(raw[b])))
            w += 1
        schema_word_put(words, w, value.numbers[i])
        w += 1
