# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Prep encoders' schema hooks (lane parity-main G06, 2026-12-08): the per-column forms origin/main's door took and
the C path refused ("categories other than 'auto' (one list per column) are not supported yet", "drop given as one
category per column is not supported yet"). Each hook writes the encoder member's own words (x_prep/prep_member.mojo
module note, "The encoders' shared words": [t + 4] c given category lists, -1 'auto'; [t + 5] e given drop entries;
then c lists `[k, k values]`, or for a list with a text in it `[-(k + 1), k entries]` (lane w938), then e drop entries;
an entry is `[how it was written (x_prep/encode_given.mojo), value, m, the m codepoints of str(value)]`), the words the
door's `encode_given_words` / `encode_drop_given` (origin/main bindings/prep_encode_native_door.mojo:1155, :1189)
handed the same member. The member checks them at FIT in the door's order and words (the list count against X's
features, each list sorted and unique, unknown training values): nothing of that is repeated here.

  prep_categories_hook   OrdinalEncoder / OneHotEncoder categories: 'auto' packs -1 (the layout's fixed word); a list
                         of per-column lists packs c, then each list. Python's reading is `list(categories)` then, per
                         column, `list(column)` and float() of each value (`_user_values`, `_f32`), so a value that is
                         not iterable is refused in Python's words ("TypeError: 'int' object is not iterable"), a str
                         is its characters, and float()'s own words refuse a value it cannot read. A list with a text in
                         it keeps its texts beside their numbers (lane w938): which of the two is read is X's column's,
                         at the fit.
  target_categories_hook TargetEncoder categories: the same, after the door's `_target_check` (origin/main
                         prep_encode_native_door.mojo:2333-2335): anything but 'auto' or a list / tuple is refused with
                         "mojolearn: TargetEncoder categories must be 'auto' or a list of lists".
  onehot_drop_hook       OneHotEncoder drop: None 0, 'first' 1, 'if_binary' 2 into the pack word; another str is the
                         door's refusal (prep_encode_native_door.mojo:1693-1694); a list packs 3, its entry count into
                         word 11 (t + 5, t = 6) and each entry (a text that is no number among them, lane w938).

THE VALUE FORMS (the schema marks these params "json_text": the adapter sends a nested list as ONE TREE value and the
core makes it its JSON text before the construct stage, core/member_param_tree.mojo `member_param_json_texts`): a
TEXT is 'auto' / a spelling, else that JSON text, else (it does not parse) the caller's own str, read as Python
iterates a str; a float ARRAY (a NumPy matrix, not made JSON) is its rows; a vector or NUMBERS list holds numbers,
each not iterable. Cost: once per construction or fit stage, over the given lists (feature metadata); nothing per row.
Serial by nature: one small value read in order.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_DICT,
    SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
    SCHEMA_INTEGERS_BOOLS, SCHEMA_ARRAY_FROM_F32, SCHEMA_ARRAY_FROM_F16,
)
from core.member_schema_text import (
    schema_word_put, schema_hook_refuse, schema_parse_float, schema_characters, schema_float_repr, schema_repr_text,
)
from core.member_lent import lent_len, lent_f64_ptr
from core.native_json_value import (
    JsonDoc, json_parse, json_add_string, json_kind, json_count, json_item, JSON_NULL, JSON_FALSE, JSON_TRUE,
    JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT,
)
from core.json_schema_value import json_integer_token
from x_prep.encode_given import ENC_GIVEN_NUMBER, ENC_GIVEN_MISSING, ENC_GIVEN_TEXT, ENC_GIVEN_TEXT_NUMBER

#: OneHotEncoder's drop entry count word (its shared words start at t = 6: [t + 5])
comptime _ONEHOT_DROP_COUNT_WORD = 11
#: the drop code of "one category per column" (x_prep/prep_member.mojo module note, OneHotEncoder [5])
comptime _DROP_PER_COLUMN = 3.0


def _type_name(doc: JsonDoc, node: Int) -> String:
    """Python's type(v).__name__ of a JSON node (node < 0: a str element of a str)."""
    if node < 0:
        return String("str")
    var kind = json_kind(doc, node)
    if kind == JSON_NUMBER:
        return String("int") if json_integer_token(doc.text[node]) else String("float")
    if kind == JSON_TRUE or kind == JSON_FALSE:
        return String("bool")
    if kind == JSON_NULL:
        return String("NoneType")
    if kind == JSON_STRING:
        return String("str")
    if kind == JSON_ARRAY:
        return String("list")
    return String("dict")


def _elements(doc: JsonDoc, node: Int, text: String, mut nodes: List[Int], mut texts: List[String]) -> String:
    """Python's list(v) of one value: a list's items, a str's characters (node < 0: the str `text`), a dict's keys;
    "" when it is iterable, else Python's TypeError words."""
    var kind = JSON_STRING if node < 0 else json_kind(doc, node)
    if kind == JSON_ARRAY:
        for i in range(json_count(doc, node)):  # small-loop(the items of one given list)
            nodes.append(json_item(doc, node, i))
            texts.append(String(""))
        return String("")
    if kind == JSON_STRING:
        var source = text.copy() if node < 0 else doc.text[node].copy()
        var chars = schema_characters(source)
        for i in range(len(chars)):  # small-loop(the characters of one str)
            nodes.append(-1)
            texts.append(chars[i].copy())
        return String("")
    if kind == JSON_OBJECT:
        for i in range(len(doc.names[node])):  # small-loop(the keys of one dict)
            nodes.append(-1)
            texts.append(doc.names[node][i].copy())
        return String("")
    return "TypeError: '" + _type_name(doc, node) + "' object is not iterable"


def _float_of(doc: JsonDoc, node: Int, text: String, mut out: Float64) -> String:
    """Python's float(v): "" and the value in `out`, or float()'s own refusal words."""
    var kind = JSON_STRING if node < 0 else json_kind(doc, node)
    if kind == JSON_STRING:
        var source = text.copy() if node < 0 else doc.text[node].copy()
        var parsed = schema_parse_float(source)
        if not parsed.ok:
            return "ValueError: could not convert string to float: " + schema_repr_text(source)
        out = parsed.number
        return String("")
    if kind == JSON_NUMBER:
        out = schema_parse_float(doc.text[node]).number  # json.dumps' token, NaN / Infinity included
        return String("")
    if kind == JSON_TRUE:
        out = 1.0
        return String("")
    if kind == JSON_FALSE:
        out = 0.0
        return String("")
    return "TypeError: float() argument must be a string or a real number, not '" + _type_name(doc, node) + "'"


def _str_of(doc: JsonDoc, node: Int, text: String, number: Float64) -> String:
    """Python's str(v) of a drop value (the member's refusal names it)."""
    var kind = JSON_STRING if node < 0 else json_kind(doc, node)
    if kind == JSON_STRING:
        return text.copy() if node < 0 else doc.text[node].copy()
    if kind == JSON_NUMBER and json_integer_token(doc.text[node]):
        return doc.text[node].copy()
    if kind == JSON_TRUE:
        return String("True")
    if kind == JSON_FALSE:
        return String("False")
    return schema_float_repr(number)


def _entry_words(doc: JsonDoc, node: Int, text: String, mut tail: List[Float64]) -> String:
    """One given category or drop value as its entry (module note) into `tail`, or float()'s refusal words of a value that
    is neither a number, a text nor missing (nothing is written then)."""
    var kind = JSON_STRING if node < 0 else json_kind(doc, node)
    if kind == JSON_NULL:
        tail.append(Float64(ENC_GIVEN_MISSING))
        tail.append(0.0)
        _append_codepoints(tail, String("None"))
        return String("")
    var x = 0.0
    var bad = _float_of(doc, node, text, x)
    var how = ENC_GIVEN_NUMBER
    if kind == JSON_STRING:
        how = ENC_GIVEN_TEXT_NUMBER if bad.byte_length() == 0 else ENC_GIVEN_TEXT
    elif bad.byte_length() > 0:
        return bad
    elif x != x:
        how = ENC_GIVEN_MISSING  # a float NaN (a JSON NaN token); a str 'nan' is no NaN value
    tail.append(Float64(how))
    tail.append(0.0 if how == ENC_GIVEN_MISSING else x)
    _append_codepoints(tail, _str_of(doc, node, text, x))
    return String("")


def _doc_of(value: SchemaValue, mut doc: JsonDoc) -> Int:
    """The JSON document of a TEXT value: its JSON text (a nested list the core made JSON), else the caller's str
    itself as one string node (Python iterates its characters)."""
    var raw = List[UInt8](capacity=value.text.byte_length())
    var view = value.text.as_bytes()
    for i in range(len(view)):  # small-loop(the bytes of one JSON text, once per stage)
        raw.append(view[i])
    try:
        return json_parse(doc, raw)
    except:
        doc = JsonDoc()
        return json_add_string(doc, value.text)


def _category_words(value: SchemaValue, mut tail: List[Float64], mut lists: Int, texts: Bool = False) -> String:
    """The given per-column lists as the member's words (`[k, k values]` each, into `tail`; their count in `lists`),
    or the refusal words of Python's reading. `value` is not None, not 'auto'. `texts` (the encoders'
    categories; False for SplineTransformer's knots): a list with a text in it is `[-(k + 1), k entries]` (`_entry_words`)."""
    if value.kind == SCHEMA_VALUE_ARRAY and value.cols > 0:
        # a float matrix: its rows are the lists
        var count = lent_len(value)
        var src = lent_f64_ptr(value)
        var rows = count // value.cols
        for r in range(rows):  # small-loop(the rows of one given matrix: its columns' lists)
            tail.append(Float64(value.cols))
            for c in range(value.cols):  # small-loop(one list's values)
                tail.append(src[unsafe_offset=r * value.cols + c])
        lists = rows
        return String("")
    if value.kind == SCHEMA_VALUE_ARRAY or value.kind == SCHEMA_VALUE_NUMBERS:
        if lent_len(value) == 0:
            lists = 0
            return String("")
        return String("TypeError: 'float' object is not iterable")  # list(categories)[0] is a number
    if value.kind == SCHEMA_VALUE_INT or value.kind == SCHEMA_VALUE_FLOAT or value.kind == SCHEMA_VALUE_BOOL:
        var name = String("int") if value.kind == SCHEMA_VALUE_INT else (
            String("float") if value.kind == SCHEMA_VALUE_FLOAT else String("bool"))
        return "TypeError: '" + name + "' object is not iterable"
    if value.kind == SCHEMA_VALUE_DICT:
        return String("TypeError: mojolearn core C API: a dict of numbers is not one list per column")
    if value.kind != SCHEMA_VALUE_TEXT:
        return String("TypeError: 'NoneType' object is not iterable")
    var doc = JsonDoc()
    var root = _doc_of(value, doc)
    var columns = List[Int]()
    var column_texts = List[String]()
    var bad = _elements(doc, root, value.text, columns, column_texts)
    if bad.byte_length() > 0:
        return bad
    for j in range(len(columns)):  # small-loop(the given per-column lists)
        var items = List[Int]()
        var item_texts = List[String]()
        bad = _elements(doc, columns[j], column_texts[j], items, item_texts)
        if bad.byte_length() > 0:
            return bad
        if texts and columns[j] >= 0 and json_kind(doc, columns[j]) == JSON_ARRAY:
            var named = False
            for i in range(len(items)):  # small-loop(one list's values)
                named = named or json_kind(doc, items[i]) == JSON_STRING
            if named:
                tail.append(Float64(-(len(items) + 1)))
                for i in range(len(items)):  # small-loop(one list's values)
                    bad = _entry_words(doc, items[i], item_texts[i], tail)
                    if bad.byte_length() > 0:
                        return bad
                continue
        tail.append(Float64(len(items)))
        for i in range(len(items)):  # small-loop(one list's values)
            var x = 0.0
            bad = _float_of(doc, items[i], item_texts[i], x)
            if bad.byte_length() > 0:
                return bad
            tail.append(x)
    lists = len(columns)
    return String("")


def _put_lists(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64], validate: Bool,
               target: Bool) raises:
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_TEXT and value.text == "auto":
        schema_word_put(words, p.index, -1.0)
        return
    if target and not (value.kind == SCHEMA_VALUE_TEXT or value.kind == SCHEMA_VALUE_ARRAY
                       or value.kind == SCHEMA_VALUE_NUMBERS):
        _ = schema_hook_refuse(validate, "mojolearn: TargetEncoder categories must be 'auto' or a list of lists")
        return
    var tail = List[Float64]()
    var lists = 0
    var bad = String("")
    if target and value.kind == SCHEMA_VALUE_TEXT:
        # `_target_check`: a str other than 'auto' is no list (the JSON text of a nested list is)
        var doc = JsonDoc()
        var root = _doc_of(value, doc)
        if json_kind(doc, root) != JSON_ARRAY:
            bad = String("mojolearn: TargetEncoder categories must be 'auto' or a list of lists")
    if bad.byte_length() == 0:
        bad = _category_words(value, tail, lists, True)
    if bad.byte_length() > 0:
        _ = schema_hook_refuse(validate, bad)
        return
    schema_word_put(words, p.index, Float64(lists))
    for k in range(len(tail)):  # small-loop(the given lists' words, once per stage)
        words.append(tail[k])


def prep_categories_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """OrdinalEncoder / OneHotEncoder `categories` (module note)."""
    _put_lists(e, at, finals, words, validate, False)


def target_categories_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                           validate: Bool) raises:
    """TargetEncoder `categories` (module note)."""
    _put_lists(e, at, finals, words, validate, True)


def onehot_drop_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                     validate: Bool) raises:
    """OneHotEncoder `drop` (module note). Its entries follow the category lists (the categories param is packed
    first: its place in the schema)."""
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_NONE:
        schema_word_put(words, p.index, 0.0)
        return
    var doc = JsonDoc()
    var root = -1
    var root_text = String("")
    if value.kind == SCHEMA_VALUE_TEXT:
        if value.text == "first":
            schema_word_put(words, p.index, 1.0)
            return
        if value.text == "if_binary":
            schema_word_put(words, p.index, 2.0)
            return
        root = _doc_of(value, doc)
        if json_kind(doc, root) != JSON_ARRAY:
            _ = schema_hook_refuse(validate, "mojolearn: OneHotEncoder drop must be None, 'first', 'if_binary' or "
                                   + "one category per feature")
            return
    var tail = List[Float64]()
    var entries = 0
    if value.kind == SCHEMA_VALUE_ARRAY or value.kind == SCHEMA_VALUE_NUMBERS:
        var count = lent_len(value)
        var src = lent_f64_ptr(value)
        for k in range(count):  # small-loop(the given drop entries)
            var x = src[unsafe_offset=k]
            var shown = schema_float_repr(x)
            tail.append(1.0 if x != x else 0.0)
            tail.append(0.0 if x != x else x)
            _append_codepoints(tail, shown)
        entries = count
    elif value.kind == SCHEMA_VALUE_TEXT:
        var items = List[Int]()
        var item_texts = List[String]()
        _ = _elements(doc, root, root_text, items, item_texts)
        for i in range(len(items)):  # small-loop(the given drop entries)
            var bad = _entry_words(doc, items[i], item_texts[i], tail)
            if bad.byte_length() > 0:
                _ = schema_hook_refuse(validate, bad)
                return
        entries = len(items)
    else:
        var name = String("int") if value.kind == SCHEMA_VALUE_INT else (
            String("float") if value.kind == SCHEMA_VALUE_FLOAT else (
                String("bool") if value.kind == SCHEMA_VALUE_BOOL else String("dict")))
        if value.kind == SCHEMA_VALUE_DICT:
            _ = schema_hook_refuse(validate, "TypeError: mojolearn core C API: drop takes None, 'first', "
                                   + "'if_binary' or one category per column, got a dict")
            return
        _ = schema_hook_refuse(validate, "TypeError: '" + name + "' object is not iterable")
        return
    schema_word_put(words, p.index, _DROP_PER_COLUMN)
    schema_word_put(words, _ONEHOT_DROP_COUNT_WORD, Float64(entries))
    for k in range(len(tail)):  # small-loop(the drop entries' words, once per stage)
        words.append(tail[k])


#: SplineTransformer's knot words (x_prep/prep_member.mojo module note: [2] knots 0 given / 1 'quantile' / 2 'uniform',
#: [12] the given rows, [13] their columns, -1 for rows of unequal lengths; then rows x columns values row-major)
comptime _SPLINE_GIVEN = 0.0
comptime _SPLINE_ROWS_WORD = 12
comptime _SPLINE_COLS_WORD = 13


def spline_knots_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                      validate: Bool) raises:
    """SplineTransformer `knots` (lane parity-main G06): 'uniform' 2 / 'quantile' 1 into the pack word; another str
    that is no JSON list is the door's "mojolearn: invalid knots {repr}" (origin/main
    bindings/prep_encode_native_door.mojo:2034-2037); an array or a list of rows (`_knot_rows` :1978-2003: list() of
    the value, list() of each row) packs 0 there, its row count at word 12, its column count at word 13 (-1 when the
    rows' lengths differ: the member refuses it with the door's "knots.shape[1] == n_features is violated") and its
    values row-major after the words, which x_prep/prep_member.mojo `_spline_fit_request` checks in the door's order
    (at least two rows, the columns against X's, sorted without duplicates)."""
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_TEXT:
        if value.text == "uniform":
            schema_word_put(words, p.index, 2.0)
            return
        if value.text == "quantile":
            schema_word_put(words, p.index, 1.0)
            return
        var doc = JsonDoc()
        var root = _doc_of(value, doc)
        if json_kind(doc, root) != JSON_ARRAY:
            _ = schema_hook_refuse(validate, "mojolearn: invalid knots " + schema_repr_text(value.text))
            return
    var tail = List[Float64]()
    var rows = 0
    var bad = _category_words(value, tail, rows)
    if bad.byte_length() > 0:
        _ = schema_hook_refuse(validate, bad)
        return
    # `tail` is `[k, k values]` per row: the common width, or -1
    var cols = -1
    var at_word = 0
    var equal = True
    for _ in range(rows):  # small-loop(the given knot rows)
        var k = Int(tail[at_word])
        if cols < 0:
            cols = k
        elif k != cols:
            equal = False
        at_word += 1 + k
    if rows == 0:
        cols = 0
    schema_word_put(words, p.index, _SPLINE_GIVEN)
    schema_word_put(words, _SPLINE_ROWS_WORD, Float64(rows))
    schema_word_put(words, _SPLINE_COLS_WORD, Float64(cols) if equal else -1.0)
    if not equal:
        return  # no knot words: the member refuses the width (MEMBER_OP_NEW counts rows * max(cols, 0) words)
    at_word = 0
    for _ in range(rows):  # small-loop(the given knot rows, row-major)
        var k = Int(tail[at_word])
        for i in range(k):  # small-loop(one knot row)
            words.append(tail[at_word + 1 + i])
        at_word += 1 + k


def _append_codepoints(mut tail: List[Float64], text: String):
    """`[m, the m codepoints]` of str(value) (the member's `_entry_text` reads them back one per word)."""
    var view = text.as_bytes()
    var points = List[Int]()
    var at = 0
    while at < len(view):  # small-loop(the characters of one drop value's str: UTF-8 decoded)
        var b = Int(view[at])
        var width = 1
        var point = b
        if b >= 0xF0:
            width = 4
            point = b & 0x07
        elif b >= 0xE0:
            width = 3
            point = b & 0x0F
        elif b >= 0xC0:
            width = 2
            point = b & 0x1F
        for k in range(at + 1, at + width):  # small-loop(the continuation bytes of one character)
            if k < len(view):
                point = (point << 6) | (Int(view[k]) & 0x3F)
        points.append(point)
        at += width
    tail.append(Float64(len(points)))
    for i in range(len(points)):  # small-loop(the code points of one drop value's str)
        tail.append(Float64(points[i]))


#: TotalCountNormalizer's columns word (x_prep/prep_member.mojo PREP_SC_COLUMNS_MASK; ALL -2 is the schema's fixed word)
comptime _COLUMNS_MASK = -1.0


def rowtotal_columns_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """Lane wiring-rows (parity-main G06 W-G06-1; modelled on `spline_knots_hook` above and mixedmodels `mm_groups_hook`):
    TotalCountNormalizer `columns`, the forms origin/main's door took (bindings/prep_scprep_native_door.mojo:283-318
    `_column_indices`): None every column (the fixed word -2 stays); a BOOLEAN mask (an INTEGERS value given with
    MOJOLEARN_VALUE_BOOLS: '|b1') -1 at the pack word; integer indices (an INTEGERS value: '<i8' / '<i4') their count
    there; then, after the eight words, the element count m and the m words. A 2-D value or one of no list kind is the
    door's "ValueError: columns must be a 1-D boolean mask or a 1-D list of column indices"; a list of floats (no exact
    integers) its "TypeError: ... got dtype <f8" (the float64 every such value is on the wire). The mask's length and
    each index's range need X's width: x_prep/prep_member.mojo `_fit_sc_rowtotal` checks them at FIT in the door's words.
    Once per construction or fit stage, over the given columns (feature metadata); nothing per row."""
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_NONE:
        return
    if (value.kind != SCHEMA_VALUE_NUMBERS and value.kind != SCHEMA_VALUE_ARRAY) or (
            value.kind == SCHEMA_VALUE_ARRAY and value.cols > 0):
        _ = schema_hook_refuse(validate, "ValueError: columns must be a 1-D boolean mask or a 1-D list of column "
                               + "indices")
        return
    var count = lent_len(value)
    var mask = value.integer == Int64(SCHEMA_INTEGERS_BOOLS)
    var ints = len(value.exact) == count and (count > 0 or mask)
    if not ints:
        # (lane leftovers-b: a described float32 / float16 array names its own dtype, as NumPy's typestr did on
        # origin/main; a list of floats or a float64 array is '<f8')
        var typestr = String("<f8")
        if value.integer == Int64(SCHEMA_ARRAY_FROM_F32):
            typestr = String("<f4")
        elif value.integer == Int64(SCHEMA_ARRAY_FROM_F16):
            typestr = String("<f2")
        _ = schema_hook_refuse(validate, "TypeError: columns must be a boolean mask or integer column indices, got "
                               + "dtype " + typestr)
        return
    schema_word_put(words, p.index, _COLUMNS_MASK if mask else Float64(count))
    while len(words) < e.words:  # small-loop(the head words before the tail, once)
        words.append(0.0)
    words.reserve(len(words) + 1 + count)  # the columns' room once
    words.append(Float64(count))
    for k in range(count):  # small-loop(the given columns, once per pack: feature metadata)
        words.append(Float64(Int(value.exact[k])))


def func_kw_args_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                      validate: Bool) raises:
    """FunctionTransformer `kw_args` / `inv_kw_args` (audit w550-a1a; scikit-learn passes them as func(X, **kw_args)):
    a dict of numbers keyed by the Session methods' float parameter names. Three words from the pack word w: [w] the
    key bits (x_prep/sc_prep.mojo FT_KEY_*: alpha 1, beta 2, min 4, max 8, exponent 16), [w + 1] alpha / min / exponent,
    [w + 2] beta / max. None and an empty dict (falsy, as scikit-learn reads them) pack nothing (bits 0). Whether the
    chosen function takes each key, and its defaults, are the member's (x_prep/prep_member.mojo, `ft_words`): this hook
    reads no function name. Once per construction, over a handful of keys."""
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_NONE:
        return
    var name = p.name.copy()
    if value.kind != SCHEMA_VALUE_DICT:
        _ = schema_hook_refuse(validate, "TypeError: The '" + name + "' parameter of FunctionTransformer must be an "
                               + "instance of 'dict' or None.")
        return
    var count = len(value.keys)
    if count == 0 and len(value.numbers) > 0:
        _ = schema_hook_refuse(validate, "TypeError: FunctionTransformer " + name + ": keywords must be strings")
        return
    if len(value.numbers) != count:
        _ = schema_hook_refuse(validate, "TypeError: FunctionTransformer " + name + " holds numbers only: the element "
                               + "functions' parameters alpha, beta, min, max and exponent are numbers")
        return
    var bits = 0
    var first = 0.0
    var second = 0.0
    for k in range(count):  # small-loop(the dict's keys: a handful)
        ref key = value.keys[k]
        var x = value.numbers[k]
        if key == "alpha":
            bits |= 1
            first = x
        elif key == "min":
            bits |= 4
            first = x
        elif key == "exponent":
            bits |= 16
            first = x
        elif key == "beta":
            bits |= 2
            second = x
        elif key == "max":
            bits |= 8
            second = x
        else:
            _ = schema_hook_refuse(validate, "TypeError: FunctionTransformer " + name + " got an unexpected keyword "
                                   + schema_repr_text(key) + ": the element functions take alpha, beta, min, max or "
                                   + "exponent")
            return
    schema_word_put(words, p.index, Float64(bits))
    schema_word_put(words, p.index + 1, first)
    schema_word_put(words, p.index + 2, second)
