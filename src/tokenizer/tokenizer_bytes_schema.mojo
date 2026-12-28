# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TOKEN-BYTES CONSTRUCTIONS' HOOKS (lane lm1b, 2026-12-07; docs/plans/WIRE_WAVE1_CONTRACT.md A3.3: the BYTES value
kind, MOJOLEARN_VALUE_BYTES 15, read by a param with `"bytes": true`): `BpeTokenizer.from_token_bytes(tokens)` and
`TrainedBpeVocabulary(tokens, merges, stats)` (bindings/tokenizer_public_native_door.mojo `_bpe_tokens` :841-851,
`_trained_init` :1065-1073, `_trained_value` :1050-1062, `_pack_tokens` :607-610, `_plain` :263-280), whose token lists
are byte strings that may hold the NUL byte. The C value is the list itself (each item's bytes and its length); these
hooks check it in the door's words and pack it into the member's NEW words in the core's convention
(core/cluster_member_words.mojo: bytes eight a Float64 word, as BYTES, one copy, no per-byte conversion):

  BpeTokenizer.from_token_bytes   tok_token_bytes_hook (param `tokens`): word 2 the item count n, word 3 their total
                                  byte count; from word 4 the n lengths (one word each), then the bytes back to back
  TrainedBpeVocabulary            tok_tokens_check_hook (param `tokens`: the check only, nothing packed) and
                                  tok_trained_hook (param `stats`, the last one: it packs all three, as the door reads
                                  them in that order): word 1 n, word 2 the tokens' byte count, word 3 the merge count m,
                                  word 4 the stats' byte count; from word 5 the n lengths, the token bytes, the m merges
                                  (three words each: left, right, new id), the stats' JSON bytes
tokenizer/tokenizer_member.mojo NEW reads these words (its module note, KINDS).

THE DOOR'S CHECKS, in its order: tokens a list of bytes-like items (a str list: "encode_bytes takes bytes"; anything
else: "tokens must be a sequence of bytes"); merges a list of (left, right, new) triples of exact ints, each left /
right id inside [0, n) (`trained_vocab_settle`); stats a dict with str keys and plain JSON values. Across the C ABI a
merge list is an ARRAY m x 3 (an INTEGERS value keeps its ints exact; an empty NUMBERS is the empty list) and `stats`
is a DICT (text keys; number or text values) or its JSON object TEXT (nested values included: HFConfig's rule,
core/schema/lm_causal.json), kept as that JSON text.

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Once per construction (and per set_params of these params). Serial by nature: one ordered
list of a vocabulary's entries, copied once.
"""
from std.memory import unsafe_memcpy
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_BYTES, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
    SCHEMA_VALUE_DICT,
)
from core.member_schema_text import schema_word_put, schema_hook_refuse, schema_param_index, schema_float_repr
from core.member_lent import lent_len, lent_f64_ptr
from core.cluster_member_words import member_words_byte_slots
from core.native_json_value import JSON_OBJECT, JsonDoc, json_escape_into, json_kind, json_parse

comptime TOK_TOKENS_TEXT = "TypeError: tokens must be a sequence of bytes; use native containers"
comptime TOK_TOKENS_STR_TEXT = "TypeError: encode_bytes takes bytes; use encode for str"
comptime TOK_META_TEXT = "TypeError: tokenizer metadata requires an exact dictionary"
comptime TOK_KEY_TEXT = "TypeError: tokenizer dictionary key requires an exact str"
comptime TOK_MERGES_TEXT = ("TypeError: tokenizer merges requires a list or tuple; materialize Python iterators before "
    + "the call")
comptime TOK_MERGE_IDS_TEXT = ("TypeError: tokenizer merge ids requires a list or tuple; materialize Python iterators "
    + "before the call")
comptime TOK_MERGE_ARITY_TEXT = "ValueError: trained merges require (left, right, new) ids"
#: the fixed words before the tails (core/schema/lm_tokenizer.json "words")
comptime TOK_TOKENS_FIRST = 4
comptime TOK_TRAINED_FIRST = 5
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _grow(mut words: List[Float64], count: Int):
    """`words` exactly `count` long (the fixed words a tail follows; whatever an earlier pack of the hook left after
    them dropped)."""
    if len(words) < count:
        schema_word_put(words, count - 1, 0.0)
    words.resize(count, 0.0)


def _tokens_ok(value: SchemaValue, validate: Bool) raises -> Bool:
    """The door's `_pack_tokens` admission of a token list: a list of byte strings (BYTES); a str list (a TEXTS value)
    in `_bytes_append`'s words for a str item, a single str or any other value in `_documents`' words."""
    if value.kind == SCHEMA_VALUE_BYTES and len(value.exact) == len(value.texts):
        return True
    if value.kind == SCHEMA_VALUE_TEXT and len(value.texts) > 0:
        return not schema_hook_refuse(validate, TOK_TOKENS_STR_TEXT)
    return not schema_hook_refuse(validate, TOK_TOKENS_TEXT)


def _tokens_total(value: SchemaValue) -> Int:
    var total = 0
    for k in range(len(value.exact)):  # small-loop(the vocabulary's entry lengths, once per pack)
        total += Int(value.exact[k])
    return total


def _append_tokens(mut words: List[Float64], value: SchemaValue, total: Int):
    """The items' lengths (one word each), then their bytes back to back, eight a word (one copy per item)."""
    var n = len(value.texts)
    for k in range(n):  # driver-loop: over vocabulary entries (their lengths, once per pack)
        words.append(Float64(Int(value.exact[k])))
    var start = len(words)
    words.resize(start + member_words_byte_slots(total), 0.0)
    var dst = Int(words.unsafe_ptr()) + 8 * start
    var at = 0
    for k in range(n):  # driver-loop: over vocabulary entries (their bytes, one copy each, once per pack)
        var size = Int(value.exact[k])
        if size > 0:
            unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + at),
                          src=_U8P(unsafe_from_address=Int(value.texts[k].unsafe_ptr())), count=size)
        at += size


def _append_bytes(mut words: List[Float64], bytes: List[UInt8]):
    """`bytes` eight a word (core/cluster_member_words.mojo's layout)."""
    var count = len(bytes)
    if count <= 0:
        return
    var start = len(words)
    words.resize(start + member_words_byte_slots(count), 0.0)
    unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(words.unsafe_ptr()) + 8 * start),
                  src=_U8P(unsafe_from_address=Int(bytes.unsafe_ptr())), count=count)
    _ = len(bytes)


def tok_token_bytes_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """BpeTokenizer.from_token_bytes's `tokens` (module note). The table's own refusals (an empty or repeated token, a
    missing single byte: `table_from_tokens`) are the member's, at NEW, as the door raises them after the packing."""
    ref value = finals[at]
    if not _tokens_ok(value, validate):
        return
    var total = _tokens_total(value)
    _grow(words, TOK_TOKENS_FIRST)
    words[2] = Float64(len(value.texts))
    words[3] = Float64(total)
    _append_tokens(words, value, total)


def tok_tokens_check_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """TrainedBpeVocabulary's `tokens`: the check only, in its place of the door's order (`stats`' hook packs it)."""
    _ = _tokens_ok(finals[at], validate)


def _merge_word(value: SchemaValue, source: MutPointer[Float64, MutUntrackedOrigin], k: Int, name: String,
                validate: Bool, mut ok: Bool) raises -> Int:
    """Element `k` of a merge ARRAY as the exact int the door's `_int` takes (its words otherwise)."""
    if len(value.exact) > k:
        return Int(value.exact[k])
    var x = source[unsafe_offset=k]
    if x != x or x - x != x - x or Float64(Int(x)) != x:
        ok = not schema_hook_refuse(validate, "TypeError: tokenizer " + name
            + " requires an exact int; Python scalar callbacks are unsupported")
        return 0
    return Int(x)


def _merges(value: SchemaValue, n: Int, validate: Bool, mut ok: Bool) raises -> List[Int]:
    """The merge list as (left, right, new) words, checked in the door's order (`_trained_value`: each a sequence of
    three exact ints; then `trained_vocab_settle`: left and right inside [0, n))."""
    ok = True
    var out = List[Int]()
    if value.kind == SCHEMA_VALUE_NUMBERS:
        if len(value.numbers) > 0 or len(value.exact) > 0:
            ok = not schema_hook_refuse(validate, TOK_MERGE_IDS_TEXT)  # a list of ints: an item is no sequence
        return out^
    if value.kind != SCHEMA_VALUE_ARRAY:
        ok = not schema_hook_refuse(validate, TOK_MERGES_TEXT)
        return out^
    var count = lent_len(value)
    if count == 0:
        return out^
    if value.cols != 3:
        ok = not schema_hook_refuse(validate, TOK_MERGE_ARITY_TEXT if value.cols > 0 else TOK_MERGE_IDS_TEXT)
        return out^
    var source = lent_f64_ptr(value)
    var m = count // 3
    out.reserve(3 * m)
    var names: List[String] = ["merge left id", "merge right id", "merge result id"]
    for k in range(m):  # driver-loop: over the merges (read once per construction)
        for c in range(3):  # small-loop(left, right, new)
            var word = _merge_word(value, source, 3 * k + c, names[c], validate, ok)
            if not ok:
                return out^
            out.append(word)
    for k in range(m):  # driver-loop: over the merges (`trained_vocab_settle`'s range check, in its order)
        var left = out[3 * k]
        var right = out[3 * k + 1]
        if left < 0 or left >= n or right < 0 or right >= n:
            ok = not schema_hook_refuse(validate, "ValueError: merge " + String(k) + " names an id outside [0, "
                + String(n) + ")")
            return out^
    return out^


def _json_number(mut dst: List[UInt8], x: Float64):
    """A DICT value's number as Python's json.dumps writes it (a whole number below 2**53 as an int: the C DICT keeps
    no int / float difference, lane LM1's doubt), NaN / Infinity as json does."""
    var text: String
    if x != x:
        text = String("NaN")
    elif x - x != x - x:
        text = String("Infinity") if x > 0 else String("-Infinity")
    elif x > -9007199254740992.0 and x < 9007199254740992.0 and Float64(Int(x)) == x:
        text = String(Int(x))
    else:
        text = schema_float_repr(x)
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(the characters of one number)
        dst.append(view[i])


def _stats_json(value: SchemaValue, validate: Bool, mut ok: Bool) raises -> List[UInt8]:
    """`stats` as the JSON text of its dict (module note): a TEXT is a JSON object, kept as given; a DICT is written
    (text keys in order, number or text values); anything else in the door's `_dictionary` words."""
    ok = True
    var out = List[UInt8]()
    if value.kind == SCHEMA_VALUE_TEXT and len(value.texts) == 0:
        var raw = value.text.as_bytes()
        for i in range(len(raw)):  # small-loop(the stats' JSON bytes, once per construction)
            out.append(raw[i])
        var doc = JsonDoc()
        var root = -1
        try:
            root = json_parse(doc, out)
        except:
            root = -1
        if root < 0 or json_kind(doc, root) != JSON_OBJECT:
            ok = not schema_hook_refuse(validate, TOK_META_TEXT)
        return out^
    if value.kind != SCHEMA_VALUE_DICT:
        ok = not schema_hook_refuse(validate, TOK_META_TEXT)
        return out^
    var n = len(value.keys)
    if n == 0 and len(value.numbers) > 0:
        ok = not schema_hook_refuse(validate, TOK_KEY_TEXT)  # numeric keys: Python's `_dictionary` key check
        return out^
    out.append(UInt8(123))
    for k in range(n):  # small-loop(the stats' entries, once per construction)
        if k > 0:
            out.append(UInt8(44))
            out.append(UInt8(32))
        json_escape_into(out, value.keys[k])
        out.append(UInt8(58))
        out.append(UInt8(32))
        var number = value.numbers[k] if k < len(value.numbers) else 0.0
        if len(value.texts) == n and number != number and value.texts[k].byte_length() > 0:
            json_escape_into(out, value.texts[k])
        else:
            _json_number(out, number)
    out.append(UInt8(125))
    return out^


def tok_trained_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                     validate: Bool) raises:
    """TrainedBpeVocabulary(tokens, merges, stats) (module note): tokens and merges read from their finals (their own
    kind checks ran in their places), stats from this param's."""
    var t = schema_param_index(e, "tokens")
    var m = schema_param_index(e, "merges")
    if t < 0 or m < 0 or t >= len(finals) or m >= len(finals):
        return
    ref tokens = finals[t]
    if not _tokens_ok(tokens, False):
        return  # refused in its own place (tok_tokens_check_hook)
    var n = len(tokens.texts)
    var ok = True
    var merges = _merges(finals[m], n, validate, ok)
    if not ok:
        return
    var stats = _stats_json(finals[at], validate, ok)
    if not ok:
        return
    var total = _tokens_total(tokens)
    _grow(words, TOK_TRAINED_FIRST)
    words[1] = Float64(n)
    words[2] = Float64(total)
    words[3] = Float64(len(merges) // 3)
    words[4] = Float64(len(stats))
    _append_tokens(words, tokens, total)
    for k in range(len(merges)):  # driver-loop: over the merges' words (once per pack)
        words.append(Float64(merges[k]))
    _append_bytes(words, stats)
