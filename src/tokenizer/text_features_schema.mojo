# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TEXT_FEATURES SCHEMA'S PARAMETER HOOKS (lane w550-a17, 2026-12-20; docs/plans/SCHEMA_READER_SPEC.md C16): the
vectorizers' parameters the schema's plain readings cannot carry, read once per construction (or set_params, or call)
into the member's words (core/schema/feature_extraction_text.json; tokenizer/text_features_member.mojo reads them):

  tf_texts_hook    encoding, token_pattern, stop_words and vocabulary (CountVectorizer, TfidfVectorizer,
                   HashingVectorizer): each call rewrites the whole tail after the TF_WORDS fixed words from the four
                   final values (so the last of the four packs them all):
                     [23] the encoding's byte count  [24] token_pattern's byte count (-1 None)
                     [25] stop_words: 0 None, 1 'english', 2 a list  [26] the list's count
                     [27] vocabulary: 0 None, 1 an iterable of terms, 2 a mapping term -> index  [28] its count
                     then the encoding's bytes, the pattern's bytes (eight a word), each stop word ([its byte count],
                     its bytes), each term ([its byte count], its bytes, and for a mapping [its index])
  tf_df_hook       max_df / min_df: [k] the value, [k + 1] 1 for an int (an absolute document count), 0 for a float (a
                   proportion), in scikit-learn's Interval words
  tf_ngram_hook    ngram_range: [k] min_n, [k + 1] max_n (a tuple of two ints)
  tf_records_hook  DictVectorizer's / FeatureHasher's X, the caller's nested value (a list of dicts, of (feature,
                   value) pairs, of lists of str: MOJOLEARN_VALUE_TREE, its nodes pre-order) packed at the method's
                   option word k: [k] the sample count; per sample [its kind] [its item count] [its type name's byte
                   count] and that name's bytes; per item TF_ITEM_WORDS words [tag] [value kind] [key bytes] [number]
                   [text bytes] [list count], the key's and the text's bytes, and for a list value each str's
                   [byte count] and bytes (tokenizer/text_features.mojo `text_records_read`; its TF_* codes)

Bytes are packed eight a Float64 word (core/cluster_member_words.mojo's layout, one copy per text). Called by
core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False: pack only,
never raise). Light: the schema types, text helpers and the record codes only. Serial by nature: one value's items in
order, once per construction or call.
"""
from std.memory import unsafe_memcpy
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_DICT,
)
from core.member_schema_text import schema_word_put, schema_hook_refuse, schema_param_index, schema_float_repr
from core.py_str_repr import py_str_repr
from core.cluster_member_words import member_words_byte_slots
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_TRUE, JSON_FALSE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT, json_parse, json_kind,
    json_count, json_item, json_string, json_number_int,
)

#: the vectorizers' fixed NEW words (tokenizer/text_features_member.mojo's table); the hook's tail starts here
comptime TF_WORDS = 23
comptime TF_TAIL_ENCODING = 23
comptime TF_TAIL_PATTERN = 24
comptime TF_TAIL_STOP_KIND = 25
comptime TF_TAIL_STOP_COUNT = 26
comptime TF_TAIL_VOCAB_KIND = 27
comptime TF_TAIL_VOCAB_COUNT = 28
comptime TF_TAIL_FIRST = 29
#: C MOJOLEARN_VALUE_TREE and its node kinds (core/member_param_tree.mojo SCHEMA_VALUE_TREE, TREE_*; spelled here so this
#: light file imports no state module)
comptime _TREE = 16
comptime _LIST = 20
comptime _TUPLE = 21
comptime _DICT = 22
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _grow(mut words: List[Float64], count: Int):
    """`words` exactly `count` long (the fixed words a tail follows)."""
    if len(words) < count:
        schema_word_put(words, count - 1, 0.0)
    words.resize(count, 0.0)


def _put_bytes(mut words: List[Float64], text: String):
    """`text`'s bytes eight a word, appended (one copy)."""
    var b = text.as_bytes()
    var count = len(b)
    if count <= 0:
        return
    var start = len(words)
    words.resize(start + member_words_byte_slots(count), 0.0)
    unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(words.unsafe_ptr()) + 8 * start),
                  src=_U8P(unsafe_from_address=Int(b.unsafe_ptr())), count=count)


def _texts_of(value: SchemaValue) -> List[String]:
    """A TEXTS value's items (a list of str), or the one text of a TEXT."""
    if len(value.texts) > 0:
        return value.texts.copy()
    var one = List[String]()
    one.append(value.text.copy())
    return one^


def _shown(v: SchemaValue) -> String:
    """Python's repr of a refused value as far as its kind tells it (a sequence of str shown as a list)."""
    if v.kind == SCHEMA_VALUE_TEXT:
        if len(v.texts) == 0:
            return py_str_repr(v.text)
        var s = String("[")
        for i in range(len(v.texts)):  # small-loop(the refused value's items, refusal path only)
            if i > 0:
                s += ", "
            s += py_str_repr(v.texts[i])
        return s + "]"
    if v.kind == SCHEMA_VALUE_INT:
        return String(v.integer)
    if v.kind == SCHEMA_VALUE_FLOAT:
        return schema_float_repr(v.number)
    if v.kind == SCHEMA_VALUE_BOOL:
        return String("True") if v.number != 0.0 else String("False")
    if v.kind == SCHEMA_VALUE_NONE:
        return String("None")
    if v.kind == SCHEMA_VALUE_NUMBERS:
        var s = String("[")
        for i in range(len(v.numbers)):  # small-loop(the refused value's numbers, refusal path only)
            if i > 0:
                s += ", "
            s += schema_float_repr(v.numbers[i])
        return s + "]"
    return String("{...}") if v.kind == SCHEMA_VALUE_DICT else String("<the given value>")


def tf_texts_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                  validate: Bool) raises:
    """encoding / token_pattern / stop_words / vocabulary (module note): this param checked in scikit-learn's words,
    then the whole tail rewritten from the four final values."""
    ref own = finals[at]
    var name = e.params[at].name
    # scikit-learn's parameter validation words (`_parameter_constraints`, InvalidParameterError, a ValueError):
    # "The '<name>' parameter of <Estimator> must be <constraints>. Got <repr> instead." (audit w550-a17a: the words
    # were this library's own)
    var head = "ValueError: The '" + name + "' parameter of " + e.name + " must be "
    var got = ". Got " + _shown(own) + " instead."
    if name == "encoding" and (own.kind != SCHEMA_VALUE_TEXT or len(own.texts) > 0):
        _ = schema_hook_refuse(validate, head + "an instance of 'str'" + got)
    if name == "separator" and (own.kind != SCHEMA_VALUE_TEXT or len(own.texts) > 0):
        _ = schema_hook_refuse(validate, head + "an instance of 'str'" + got)
    if name == "token_pattern" and own.kind != SCHEMA_VALUE_NONE and (own.kind != SCHEMA_VALUE_TEXT
                                                                      or len(own.texts) > 0):
        _ = schema_hook_refuse(validate, head + "an instance of 'str' or None" + got)
    if name == "stop_words":
        if (own.kind == SCHEMA_VALUE_TEXT and len(own.texts) == 0 and own.text != "english") or (
            own.kind != SCHEMA_VALUE_TEXT and own.kind != SCHEMA_VALUE_NONE
        ):
            _ = schema_hook_refuse(validate, head + "a str among {'english'}, an instance of 'list' or None" + got)
    if name == "vocabulary" and own.kind != SCHEMA_VALUE_NONE and own.kind != SCHEMA_VALUE_TEXT and (
        own.kind != SCHEMA_VALUE_DICT or len(own.keys) != len(own.numbers)
    ):
        _ = schema_hook_refuse(validate, head + "an instance of 'Mapping', an object implementing '__iter__' or None"
            + got)
    _grow(words, TF_TAIL_FIRST)
    var k_enc = schema_param_index(e, "encoding")
    if k_enc < 0:
        k_enc = schema_param_index(e, "separator")  # DictVectorizer: its separator takes the encoding's place
    var k_pat = schema_param_index(e, "token_pattern")
    var k_stop = schema_param_index(e, "stop_words")
    var k_voc = schema_param_index(e, "vocabulary")
    var encoding = finals[k_enc].text.copy() if k_enc >= 0 else String("utf-8")
    var has_pattern = k_pat >= 0 and finals[k_pat].kind == SCHEMA_VALUE_TEXT
    var pattern = finals[k_pat].text.copy() if has_pattern else String("")
    words[TF_TAIL_ENCODING] = Float64(encoding.byte_length())
    words[TF_TAIL_PATTERN] = Float64(pattern.byte_length()) if has_pattern else -1.0
    var stop = List[String]()
    if k_stop >= 0 and finals[k_stop].kind == SCHEMA_VALUE_TEXT:
        ref s = finals[k_stop]
        if len(s.texts) == 0 and s.text == "english":
            words[TF_TAIL_STOP_KIND] = 1.0
        else:
            words[TF_TAIL_STOP_KIND] = 2.0
            stop = _texts_of(s)
    words[TF_TAIL_STOP_COUNT] = Float64(len(stop))
    var terms = List[String]()
    var indices = List[Float64]()
    if k_voc >= 0 and finals[k_voc].kind == SCHEMA_VALUE_TEXT:
        words[TF_TAIL_VOCAB_KIND] = 1.0
        terms = _texts_of(finals[k_voc])
    elif k_voc >= 0 and finals[k_voc].kind == SCHEMA_VALUE_DICT:
        words[TF_TAIL_VOCAB_KIND] = 2.0
        terms = finals[k_voc].keys.copy()
        indices = finals[k_voc].numbers.copy()
    words[TF_TAIL_VOCAB_COUNT] = Float64(len(terms))
    _put_bytes(words, encoding)
    _put_bytes(words, pattern)
    for i in range(len(stop)):  # small-loop(the caller's stop words, once per construction)
        words.append(Float64(stop[i].byte_length()))
        _put_bytes(words, stop[i])
    for i in range(len(terms)):  # small-loop(the caller's vocabulary, once per construction)
        words.append(Float64(terms[i].byte_length()))
        _put_bytes(words, terms[i])
        if len(indices) > i:
            words.append(indices[i])


def tf_df_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
               validate: Bool) raises:
    """max_df / min_df: a float in [0.0, 1.0] (a proportion of documents) or an int of at least 1 (a count), in
    scikit-learn's `Interval` words; [k] the value, [k + 1] 1 for an int."""
    ref p = e.params[at]
    ref v = finals[at]
    var est = e.name
    var text = ("ValueError: The '" + p.name + "' parameter of " + est + " must be a float in the range [0.0, 1.0] "
        + "or an int in the range [1, inf). Got ")
    if v.kind == SCHEMA_VALUE_INT:
        if v.integer < 1:
            _ = schema_hook_refuse(validate, text + String(v.integer) + " instead.")
            return
        schema_word_put(words, p.index, Float64(v.integer))
        schema_word_put(words, p.index + 1, 1.0)
        return
    if v.kind == SCHEMA_VALUE_FLOAT:
        if not (v.number >= 0.0 and v.number <= 1.0):
            _ = schema_hook_refuse(validate, text + schema_float_repr(v.number) + " instead.")
            return
        schema_word_put(words, p.index, v.number)
        schema_word_put(words, p.index + 1, 0.0)
        return
    var shown = py_str_repr(v.text) if v.kind == SCHEMA_VALUE_TEXT else (
        String("None") if v.kind == SCHEMA_VALUE_NONE else (String("True") if v.number != 0.0 else String("False")))
    _ = schema_hook_refuse(validate, text + shown + " instead.")


def tf_ngram_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                  validate: Bool) raises:
    """ngram_range: a tuple (min_n, max_n) of two ints (scikit-learn's `[tuple]` constraint; the order of the two is
    `_validate_ngram_range`'s, at fit); [k] min_n, [k + 1] max_n."""
    ref p = e.params[at]
    ref v = finals[at]
    var text = String("ValueError: The 'ngram_range' parameter of ") + e.name + " must be an instance of 'tuple'."
    if v.kind != SCHEMA_VALUE_NUMBERS or len(v.numbers) != 2:
        _ = schema_hook_refuse(validate, text)
        return
    for i in range(2):  # small-loop(the two bounds)
        var x = v.numbers[i]
        if Float64(Int(x)) != x or x < 1.0:
            _ = schema_hook_refuse(validate, "ValueError: ngram_range holds two ints of at least 1, got "
                + schema_float_repr(x))
            return
    schema_word_put(words, p.index, v.numbers[0])
    schema_word_put(words, p.index + 1, v.numbers[1])


# ---------------------------------------------------------------- records

comptime _SAMPLE_DICT = 0
comptime _SAMPLE_LIST = 1
comptime _SAMPLE_TEXT = 2
comptime _SAMPLE_OTHER = 3
comptime _ITEM_ENTRY = 1
comptime _ITEM_ELEMENT = 2
comptime _V_NUMBER = 0
comptime _V_TEXT = 1
comptime _V_NONE = 2
comptime _V_TEXTS = 3
comptime _V_OTHER = 4


@always_inline
def _kind(v: SchemaValue, j: Int) -> Int:
    return Int(v.exact[2 * j]) & 255


@always_inline
def _kids(v: SchemaValue, j: Int) -> Int:
    return Int(v.exact[2 * j]) >> 8


def _end(v: SchemaValue, j: Int) -> Int:
    """The node after node j's subtree (a DICT's children are key, value pairs)."""
    var k = _kind(v, j)
    var n = _kids(v, j)
    if k != _LIST and k != _TUPLE and k != _DICT and k != 26:  # 26: a RECORD's entries, as a DICT's
        return j + 1
    if k == _DICT or k == 26:
        n = 2 * n
    var at = j + 1
    for _ in range(n):  # small-loop(one node's children)
        at = _end(v, at)
    return at


def _type_name(v: SchemaValue, j: Int) -> String:
    """Python's name of node j's type (an OTHER / RECORD leaf carries its own)."""
    var k = _kind(v, j)
    if k == SCHEMA_VALUE_INT:
        return String("int")
    if k == SCHEMA_VALUE_FLOAT:
        return String("float")
    if k == SCHEMA_VALUE_BOOL:
        return String("bool")
    if k == SCHEMA_VALUE_TEXT:
        return String("str")
    if k == SCHEMA_VALUE_NONE:
        return String("NoneType")
    if k == _LIST:
        return String("list")
    if k == _TUPLE:
        return String("tuple")
    if k == _DICT:
        return String("dict")
    if k == 24:
        return String("bytes")
    return v.texts[j].copy() if j < len(v.texts) else String("object")


def _key_text(v: SchemaValue, j: Int) -> String:
    """A key node as the text Python's "%s" writes (a str as it is, an int in decimal, a float by repr)."""
    var k = _kind(v, j)
    if k == SCHEMA_VALUE_INT:
        return String(v.exact[2 * j + 1])
    if k == SCHEMA_VALUE_FLOAT:
        return schema_float_repr(v.numbers[j])
    if k == SCHEMA_VALUE_BOOL:
        return String("True") if v.numbers[j] != 0.0 else String("False")
    if k == SCHEMA_VALUE_NONE:
        return String("None")
    return v.texts[j].copy()


def _put_item(mut words: List[Float64], tag: Int, v: SchemaValue, key: String, j: Int):
    """One item: its key `key` and its value node j."""
    var k = _kind(v, j)
    var vkind = _V_OTHER
    var number = 0.0
    var text = String("")
    var subs = List[String]()
    if k == SCHEMA_VALUE_INT:
        vkind = _V_NUMBER
        number = Float64(v.exact[2 * j + 1])
    elif k == SCHEMA_VALUE_FLOAT or k == SCHEMA_VALUE_BOOL:
        vkind = _V_NUMBER
        number = v.numbers[j]
    elif k == SCHEMA_VALUE_TEXT:
        vkind = _V_TEXT
        text = v.texts[j].copy()
    elif k == SCHEMA_VALUE_NONE:
        vkind = _V_NONE
    elif k == _LIST or k == _TUPLE:
        vkind = _V_TEXTS
        var at = j + 1
        for _ in range(_kids(v, j)):  # small-loop(the list value's items)
            if _kind(v, at) != SCHEMA_VALUE_TEXT:
                vkind = _V_OTHER
                text = _type_name(v, at)
                subs.clear()
                break
            subs.append(v.texts[at].copy())
            at = _end(v, at)
    else:
        text = _type_name(v, j)
    words.append(Float64(tag))
    words.append(Float64(vkind))
    words.append(Float64(key.byte_length()))
    words.append(number)
    words.append(Float64(text.byte_length()))
    words.append(Float64(len(subs)))
    _put_bytes(words, key)
    _put_bytes(words, text)
    for i in range(len(subs)):  # small-loop(the list value's strs)
        words.append(Float64(subs[i].byte_length()))
        _put_bytes(words, subs[i])


def _put_sample(mut words: List[Float64], v: SchemaValue, j: Int):
    """Sample node j: a dict (its entries), a list / tuple (its elements: a 2-item list / tuple an ENTRY, its first the
    feature), a str, or anything else (its type's name; the member refuses it in its estimator's words)."""
    var k = _kind(v, j)
    var name = _type_name(v, j)
    var kind = _SAMPLE_OTHER
    if k == _DICT:
        kind = _SAMPLE_DICT
    elif k == _LIST or k == _TUPLE:
        kind = _SAMPLE_LIST
    elif k == SCHEMA_VALUE_TEXT:
        kind = _SAMPLE_TEXT
    var items = _kids(v, j) if kind == _SAMPLE_DICT or kind == _SAMPLE_LIST else 0
    words.append(Float64(kind))
    words.append(Float64(items))
    words.append(Float64(name.byte_length()))
    _put_bytes(words, name)
    var at = j + 1
    for _ in range(items):  # the sample's items, in order
        if kind == _SAMPLE_DICT:
            var key = _key_text(v, at)
            var value = _end(v, at)
            _put_item(words, _ITEM_ENTRY, v, key, value)
            at = _end(v, value)
        else:
            var ek = _kind(v, at)
            if (ek == _LIST or ek == _TUPLE) and _kids(v, at) == 2:
                var first = at + 1
                var second = _end(v, first)
                _put_item(words, _ITEM_ENTRY, v, _key_text(v, first), second)
            else:
                _put_item(words, _ITEM_ELEMENT, v, String(""), at)
            at = _end(v, at)


def tf_records_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                    validate: Bool) raises:
    """DictVectorizer's / FeatureHasher's X (module note): a nested value whose top is a list / tuple of samples (or
    one dict, DictVectorizer.transform's single mapping), packed at the param's option word."""
    ref p = e.params[at]
    ref v = finals[at]
    if v.kind == SCHEMA_VALUE_TEXT and len(v.texts) == 0:
        # THE JSON FORM: the same samples written as one JSON text (a C caller's or a verify test's spelling)
        _records_json(p.index, v.text, words, validate)
        return
    if v.kind != _TREE or len(v.exact) < 2:
        _ = schema_hook_refuse(validate, "TypeError: X must be a list of samples (dicts, (feature, value) pairs or "
            + "lists of str); materialize iterators before the call")
        return
    _grow(words, p.index + 1)
    var root_kind = _kind(v, 0)
    if root_kind == _DICT:
        words[p.index] = 1.0
        _put_sample(words, v, 0)
        return
    if root_kind != _LIST and root_kind != _TUPLE:
        _ = schema_hook_refuse(validate, "TypeError: X must be a list of samples, got " + _type_name(v, 0))
        return
    var n = _kids(v, 0)
    words[p.index] = Float64(n)
    var j = 1
    for _ in range(n):  # the samples, in order
        _put_sample(words, v, j)
        j = _end(v, j)


# ---------------------------------------------------------------- records as one JSON text


def _j_name(doc: JsonDoc, node: Int) -> String:
    var k = json_kind(doc, node)
    if k == JSON_OBJECT:
        return String("dict")
    if k == JSON_ARRAY:
        return String("list")
    if k == JSON_STRING:
        return String("str")
    if k == JSON_NUMBER:
        return String("float") if _j_float_token(doc.text[node]) else String("int")
    if k == JSON_NULL:
        return String("NoneType")
    return String("bool")


def _j_float_token(token: String) -> Bool:
    var b = token.as_bytes()
    for i in range(len(b)):  # small-loop(one number token)
        if b[i] == 46 or b[i] == 101 or b[i] == 69:
            return True
    return False


def _j_number(doc: JsonDoc, node: Int) raises -> Float64:
    var k = json_kind(doc, node)
    if k == JSON_TRUE:
        return 1.0
    if k == JSON_FALSE:
        return 0.0
    if _j_float_token(doc.text[node]):
        return atof(doc.text[node])
    return Float64(json_number_int(doc, node))


def _j_key(doc: JsonDoc, node: Int) raises -> String:
    var k = json_kind(doc, node)
    if k == JSON_STRING:
        return json_string(doc, node)
    if k == JSON_NUMBER and not _j_float_token(doc.text[node]):
        return String(json_number_int(doc, node))
    return doc.text[node].copy()


def _j_item(mut words: List[Float64], tag: Int, doc: JsonDoc, key: String, node: Int) raises:
    var k = json_kind(doc, node)
    var vkind = _V_OTHER
    var number = 0.0
    var text = String("")
    var subs = List[String]()
    if k == JSON_NUMBER or k == JSON_TRUE or k == JSON_FALSE:
        vkind = _V_NUMBER
        number = _j_number(doc, node)
    elif k == JSON_STRING:
        vkind = _V_TEXT
        text = json_string(doc, node)
    elif k == JSON_NULL:
        vkind = _V_NONE
    elif k == JSON_ARRAY:
        vkind = _V_TEXTS
        for i in range(json_count(doc, node)):  # small-loop(the list value's items)
            var it = json_item(doc, node, i)
            if json_kind(doc, it) != JSON_STRING:
                vkind = _V_OTHER
                text = _j_name(doc, it)
                subs.clear()
                break
            subs.append(json_string(doc, it))
    else:
        text = _j_name(doc, node)
    words.append(Float64(tag))
    words.append(Float64(vkind))
    words.append(Float64(key.byte_length()))
    words.append(number)
    words.append(Float64(text.byte_length()))
    words.append(Float64(len(subs)))
    _put_bytes(words, key)
    _put_bytes(words, text)
    for i in range(len(subs)):  # small-loop(the list value's strs)
        words.append(Float64(subs[i].byte_length()))
        _put_bytes(words, subs[i])


def _j_sample(mut words: List[Float64], doc: JsonDoc, node: Int) raises:
    var k = json_kind(doc, node)
    var name = _j_name(doc, node)
    var kind = _SAMPLE_OTHER
    if k == JSON_OBJECT:
        kind = _SAMPLE_DICT
    elif k == JSON_ARRAY:
        kind = _SAMPLE_LIST
    elif k == JSON_STRING:
        kind = _SAMPLE_TEXT
    var items = json_count(doc, node) if kind == _SAMPLE_DICT or kind == _SAMPLE_LIST else 0
    words.append(Float64(kind))
    words.append(Float64(items))
    words.append(Float64(name.byte_length()))
    _put_bytes(words, name)
    for i in range(items):  # the sample's items, in order
        var it = json_item(doc, node, i)
        if kind == _SAMPLE_DICT:
            _j_item(words, _ITEM_ENTRY, doc, doc.names[node][i], it)
        elif json_kind(doc, it) == JSON_ARRAY and json_count(doc, it) == 2:
            _j_item(words, _ITEM_ENTRY, doc, _j_key(doc, json_item(doc, it, 0)), json_item(doc, it, 1))
        else:
            _j_item(words, _ITEM_ELEMENT, doc, String(""), it)


def _records_json(k: Int, text: String, mut words: List[Float64], validate: Bool) raises:
    """THE JSON FORM of the records (module note): a JSON array of samples (or one object), packed as the nested
    value is."""
    var raw = List[UInt8](capacity=text.byte_length())
    var b = text.as_bytes()
    for i in range(len(b)):  # small-loop(the JSON text's bytes, once per call)
        raw.append(b[i])
    var doc = JsonDoc()
    var root = -1
    try:
        root = json_parse(doc, raw)
    except:
        _ = schema_hook_refuse(validate, "TypeError: X must be a list of samples (dicts, (feature, value) pairs or "
            + "lists of str), or that list as one JSON text")
        return
    _grow(words, k + 1)
    if json_kind(doc, root) == JSON_OBJECT:
        words[k] = 1.0
        _j_sample(words, doc, root)
        return
    if json_kind(doc, root) != JSON_ARRAY:
        _ = schema_hook_refuse(validate, "TypeError: X must be a list of samples, got " + _j_name(doc, root))
        return
    var n = json_count(doc, root)
    words[k] = Float64(n)
    for i in range(n):  # the samples, in order
        _j_sample(words, doc, json_item(doc, root, i))
