# SPDX-License-Identifier: Apache-2.0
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
from core.member_state_table import member_state_find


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
