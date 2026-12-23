# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""make_pipeline, make_union AND make_column_transformer (lane w28-compose, 2026-12-12): scikit-learn's maker functions
(sklearn/pipeline.py `make_pipeline`, `make_union`, `_name_estimators`; sklearn/compose/_column_transformer.py
`make_column_transformer`, `_get_transformer_list`) as NAMED CONSTRUCTORS of the core (the schema's C56 "constructs":
make_pipeline makes a Pipeline, make_union a FeatureUnion, make_column_transformer a ColumnTransformer). The maker's
list of estimators comes UNNAMED (Python's *steps); the core names each one as scikit-learn does and the state is made
as the class itself, by name, with those named values (core/member_host_params.mojo `member_host_meta_new_named`), so
its record, get_params, clone, save and load are the class's.

THE NAMES (`meta_name_estimators`, scikit-learn's `_name_estimators`): each estimator's class name in lower case (a
'passthrough' or 'drop' entry its own word); a name held by more than one entry takes "-1", "-2", ... in entry order.
A None entry is named "drop" here (scikit-learn names it "nonetype"; the C value of None and 'drop' is one word).

Pure: no state, no family import. Once per construction of a maker (a scan of a few entries).
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH,
)
from core.member_state_entry import member_state_find
from core.member_schema_types import (
    SchemaNested, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_ESTIMATOR,
)
from core.member_param_tree import (
    SCHEMA_VALUE_TREE, TREE_LIST, TREE_TUPLE, TREE_DICT, tree_kind, tree_count, tree_word, tree_end, tree_check,
    tree_nested_of,
)
from core.index_base import index_base_given_ok  # (2026-12-16) the one rule of a position a 1-based caller gives

#: ColumnTransformer's column selections in a transformers value's runs (ensemble/meta_union_run.mojo UNION_SEL_*,
#: restated: core imports no family module)
comptime _SEL_INDICES = 1
comptime _SEL_SLICE = 2
comptime _SEL_MASK = 3
comptime _SEL_NAMES = 5
#: a slice bound given as None (ensemble/meta_union_run.mojo UNION_NONE)
comptime _NONE_BOUND = -9.0e18


def meta_columns_tree(name: String, v: SchemaValue) -> Bool:
    """Whether `v` is ColumnTransformer's (or make_column_transformer's) `transformers` given as one TREE: its
    entries as the language holds them, (name, transformer, columns) / (transformer, columns). One compare."""
    return (name == "ColumnTransformer" or name == "make_column_transformer") and v.kind == SCHEMA_VALUE_TREE


def _whole(v: SchemaValue, j: Int) -> Bool:
    """Node j is an integer: an INT, or a whole FLOAT (a 1-based language's double)."""
    var kind = tree_kind(v, j)
    if kind == SCHEMA_VALUE_INT:
        return True
    return kind == SCHEMA_VALUE_FLOAT and v.numbers[j] == Float64(Int(v.numbers[j]))


def _int_of(v: SchemaValue, j: Int) -> Float64:
    return Float64(Int(tree_word(v, j))) if tree_kind(v, j) == SCHEMA_VALUE_INT else v.numbers[j]


def _columns_run(v: SchemaValue, j: Int, mut runs: List[Float64], mut texts: List[String]) raises:
    """Node j, an entry's columns, as its run [selection, count, payload...]: an int or a list of ints the indices; a
    str or a list of str the names (their place in `texts`, resolved at each fit); a list of bools the mask; a dict
    {start, stop, step} (a slice; None bounds) the slice. Anything else refused in words."""
    var kind = tree_kind(v, j)
    if _whole(v, j):
        runs.append(Float64(_SEL_INDICES))
        runs.append(1.0)
        runs.append(_int_of(v, j))
        return
    if kind == SCHEMA_VALUE_TEXT:
        runs.append(Float64(_SEL_NAMES))
        runs.append(3.0)
        runs.append(Float64(len(texts)))
        runs.append(1.0)
        runs.append(-1.0)
        texts.append(v.texts[j].copy())
        return
    if kind == TREE_DICT:
        var start = _NONE_BOUND
        var stop = _NONE_BOUND
        var step = _NONE_BOUND
        var c = j + 1
        for _ in range(tree_count(v, j)):  # small-loop(a slice's three entries)
            var key = v.texts[c].copy()
            var at = c + 1
            var bound = _NONE_BOUND
            if _whole(v, at):
                bound = _int_of(v, at)
            elif tree_kind(v, at) != SCHEMA_VALUE_NONE:
                raise Error("TypeError: mojolearn core C API: a column slice's " + key + " is an int or None")
            if key == "start":
                start = bound
            elif key == "stop":
                stop = bound
            elif key == "step":
                step = bound
            else:
                raise Error("TypeError: mojolearn core C API: a column slice is {start, stop, step}, got " + key)
            c = tree_end(v, at)
        runs.append(Float64(_SEL_SLICE))
        runs.append(3.0)
        runs.append(start)
        runs.append(stop)
        runs.append(step)
        return
    if kind != TREE_LIST and kind != TREE_TUPLE:
        raise Error("ValueError: No valid specification of the columns. Only a scalar, list or slice of all integers or "
            + "all strings, or boolean mask is allowed. A function that picks the columns, as scikit-learn's "
            + "make_column_selector gives, is not called: give the names it picks, or their mask")
    var n = tree_count(v, j)
    var items = List[Int](capacity=n)
    var c = j + 1
    var ints = True
    var strs = True
    var bools = True
    for _ in range(n):  # small-loop(the entry's columns)
        items.append(c)
        ints = ints and _whole(v, c)
        strs = strs and tree_kind(v, c) == SCHEMA_VALUE_TEXT
        bools = bools and tree_kind(v, c) == SCHEMA_VALUE_BOOL
        c = tree_end(v, c)
    if n == 0 or ints:
        runs.append(Float64(_SEL_INDICES))
        runs.append(Float64(n))
        for i in range(n):  # small-loop(the entry's columns)
            runs.append(_int_of(v, items[i]))
    elif strs:
        runs.append(Float64(_SEL_NAMES))
        runs.append(Float64(2 + n))
        runs.append(Float64(len(texts)))
        runs.append(Float64(n))
        for i in range(n):  # small-loop(the entry's named columns)
            runs.append(-1.0)
            texts.append(v.texts[items[i]].copy())
    elif bools:
        runs.append(Float64(_SEL_MASK))
        runs.append(Float64(n))
        for i in range(n):  # small-loop(the mask's columns)
            runs.append(v.numbers[items[i]])
    else:
        raise Error("ValueError: No valid specification of the columns. Only a scalar, list or slice of all integers or "
            + "all strings, or boolean mask is allowed")


def meta_columns_based(name: String, mut values: List[SchemaValue], keys: List[String], base: Int) raises:
    """A construction from a language whose positions start at `base` (the C entry's "__index_base__": R, Julia,
    MATLAB): ColumnTransformer's `transformers` TREE made the estimator list here (`meta_columns_value`) with its column
    indices taken from that base (one off each; names, masks and None bounds as given), as the C entry takes every
    position param. Once per such construction; one compare per value."""
    for k in range(len(values)):  # small-loop(the construction's named values)
        if keys[k] != "transformers" or not meta_columns_tree(name, values[k]):
            continue
        var listed = meta_columns_value(values[k])
        var at = 0
        while at + 2 <= len(listed.numbers):  # small-loop(the entries' runs)
            var sel = Int(listed.numbers[at])
            var count = Int(listed.numbers[at + 1])
            if sel == _SEL_INDICES or sel == _SEL_SLICE:
                for j in range(count):  # small-loop(one entry's indices or bounds)
                    var w = listed.numbers[at + 2 + j]
                    if w != _NONE_BOUND and not (sel == _SEL_SLICE and j == 2):  # (a slice's step is no position)
                        if not index_base_given_ok(Int64(w), base, False):
                            # (2026-12-16) a 1-based caller's 0 or negative column names no column (Python's
                            # negative columns count from the end): refused, never read as the last column
                            raise Error("ValueError: ColumnTransformer: a transformers entry's columns count from "
                                + String(base) + " in this language: got " + String(Int64(w)))
                        listed.numbers[at + 2 + j] = w - Float64(base)
            at += 2 + count
        values[k] = listed^


def meta_columns_value(v: SchemaValue) raises -> SchemaValue:
    """ColumnTransformer's `transformers` TREE (`meta_columns_tree`) as the estimator list its admission reads
    (ensemble/meta_admit_union.mojo): each entry's name (make_column_transformer's entries have none: "" until the
    maker names them), its handle ('drop' / 'passthrough' as their handle words) resolved, and its columns as one run in
    the value's `numbers` (`_columns_run`), the named columns' names in its `texts`. Once per construction."""
    tree_check(v)
    var root = tree_kind(v, 0)
    if root != TREE_LIST and root != TREE_TUPLE:
        raise Error("TypeError: mojolearn core C API: transformers is a list of (name, transformer, columns) tuples")
    var handles = List[Int64]()
    var names = List[String]()
    var nested = List[SchemaNested]()
    var runs = List[Float64]()
    var texts = List[String]()
    var any_named = False
    var j = 1
    for _ in range(tree_count(v, 0)):  # small-loop(the entries)
        var kind = tree_kind(v, j)
        var items = tree_count(v, j)
        if (kind != TREE_LIST and kind != TREE_TUPLE) or (items != 2 and items != 3):
            raise Error("ValueError: not enough values to unpack (expected 3, got " + String(items) + ")")
        var c = j + 1
        var entry_name = String("")
        if items == 3:
            if tree_kind(v, c) != SCHEMA_VALUE_TEXT:
                raise Error("TypeError: mojolearn core C API: a transformers entry's name is a str")
            entry_name = v.texts[c].copy()
            any_named = True
            c = tree_end(v, c)
        var tk = tree_kind(v, c)
        if tk == SCHEMA_VALUE_ESTIMATOR:
            var h = tree_word(v, c)
            handles.append(h)
            nested.append(tree_nested_of(h))
        elif tk == SCHEMA_VALUE_TEXT and (v.texts[c] == "drop" or v.texts[c] == "passthrough"):
            handles.append(Int64(SCHEMA_HANDLE_DROP) if v.texts[c] == "drop" else Int64(SCHEMA_HANDLE_PASSTHROUGH))
            nested.append(SchemaNested())
        else:
            raise Error("TypeError: All estimators should implement fit and transform, or can be 'drop' or "
                + "'passthrough' specifiers.")
        c = tree_end(v, c)
        _columns_run(v, c, runs, texts)
        names.append(entry_name^)
        j = tree_end(v, j)
    var listed_names = List[String]()
    if any_named:
        listed_names = names^
    var out = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, handles^, listed_names^)
    out.nested = nested^
    out.numbers = runs^
    out.texts = texts^
    return out^


def meta_make_serves(name: String) -> Bool:
    """The three maker functions. Three compares, once per construction of an ENSEMBLE named constructor."""
    return name == "make_pipeline" or name == "make_union" or name == "make_column_transformer"


def meta_name_estimators(classes: List[String]) -> List[String]:
    """scikit-learn's `_name_estimators` over the entries' words (each class name already in lower case, or the
    entry's own word): a word held once stays; a word held k > 1 times becomes word-1 .. word-k in entry order (the
    reversed loop's countdown)."""
    var names = classes.copy()
    var counts = List[Int](length=len(classes), fill=0)
    for i in range(len(classes)):  # small-loop(the maker's entries)
        for j in range(len(classes)):  # small-loop(the maker's entries)
            if classes[j] == classes[i]:
                counts[i] += 1
    var left = counts.copy()
    var i = len(classes) - 1
    while i >= 0:  # small-loop(the maker's entries, last first)
        if counts[i] > 1:
            names[i] = classes[i] + "-" + String(left[i])
            for j in range(len(classes)):  # small-loop(the entries of the same word: one fewer to number)
                if classes[j] == classes[i]:
                    left[j] -= 1
        i -= 1
    return names^


def _entry_word(v: SchemaValue, i: Int) raises -> String:
    """Entry `i` of an estimator list as `_name_estimators` names it: its class name in lower case, or 'passthrough' /
    'drop' (a string entry is its own name)."""
    var handle = Int(v.handles[i])
    if handle == SCHEMA_HANDLE_PASSTHROUGH:
        return String("passthrough")
    if handle == SCHEMA_HANDLE_DROP:
        return String("drop")
    if i < len(v.nested) and v.nested[i].name.byte_length() > 0:
        return v.nested[i].name.lower()
    return member_state_find(handle)[].record.name.lower()


def meta_make_values(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], mut made_keys: List[String],
                     mut made_values: List[SchemaValue]) raises:
    """The constructed class's named values of maker `e`'s values: its estimator list named (`meta_name_estimators`;
    make_union's `transformers` given as FeatureUnion's `transformer_list`), every other value as given (a
    make_column_transformer entry's columns stay in the list value's `numbers`, entry by entry). Once per maker
    construction."""
    made_keys = keys.copy()
    made_values = values.copy()
    for k in range(len(made_values)):  # small-loop(the maker's given values)
        if made_values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        var words = List[String](capacity=len(made_values[k].handles))
        for i in range(len(made_values[k].handles)):  # small-loop(the maker's entries)
            words.append(_entry_word(made_values[k], i))
        made_values[k].keys = meta_name_estimators(words)
        if e.name == "make_union" and made_keys[k] == "transformers":
            made_keys[k] = String("transformer_list")
