# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""COLUMN NAMES TO COLUMN NUMBERS AT A FIT (lane w1056; audit w1056a moved it out of gbdt/, which the core never
imports): names in, positions out, with no estimator family in it. A constructor's dict keyed by column name names no
column until a fit gives X's own names; `member_fit_name_words` reads such a dict (scikit-learn's `monotonic_cst`,
sklearn/utils/validation.py `_check_monotonic_cst`; the booster's `monotone_constraints`) against THIS fit's names, and
the member receives positions.

How the names travel (the path a ColumnTransformer's columns by name take, capi/mojolearn_core_capi.mojo
`_feature_names_before_fit`): a caller's table gives its column names as the fit call's reserved keyword
"feature_names_in"; the C entry keeps them on the state's record BEFORE the fit (and forgets a last fit's when this one
has none, as scikit-learn's `_check_feature_names(reset=True)` does at the start of a fit); the core's fit
(core/member_host_door.mojo `_fit_steps`) calls `member_fit_name_words` with the estimator's final values and those
names, once per fit of a family that reads them; it appends

    option word MEMBER_FIT_NAMES_AT: n, the dict's entries; then n pairs (column index, value)

to the fit's option words (word 0 is the fit's own keyword's, 0 when not given). A list of column names
(scikit-learn's `categorical_features`; lane w1070) follows the dict's block when the estimator has one: m, then the m
names' column indices (`member_fit_category_columns`); the dict's count is then written even when it is 0. The booster's
`interaction_constraints` naming features (lane w1089) uses that same second block, which no estimator needs for both:
m, then the column of each named feature in the order the groups name them (`_group_columns`).

At construction a name has no column: a family's packer writes MEMBER_COLUMN_BY_NAME for it, an index no table has, so
a fit that the names did not reach (a nested estimator fitted by a meta-estimator on an array) can never read a named
column as another one: the member refuses it in words.

Cost: one parameter lookup per such fit; for a dict by name, one scan of the fit's names per entry. Nothing in any
loop of the fit. GPU-free; no state; no address."""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_DICT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT,
)
from core.member_schema_text import schema_param_index

#: The column index a packer writes for a feature given by name; no table has a column of this index.
comptime MEMBER_COLUMN_BY_NAME = 1073741823
#: The fit option word that holds the resolved entries' count; word 0 is the fit's own keyword's.
comptime MEMBER_FIT_NAMES_AT = 1
#: core/member_param_tree.mojo SCHEMA_VALUE_TREE, TREE_LIST and TREE_TUPLE (restated: that module imports the host door,
#: which imports this one)
comptime _VALUE_TREE = 16
comptime _TREE_LIST = 20
comptime _TREE_TUPLE = 21


def member_value_nested(value: SchemaValue) -> Bool:
    """Whether a parameter's value is a list of lists as a caller's language lays one out (a nested value): the form
    `member_listed_groups` reads. One compare."""
    return value.kind == _VALUE_TREE


def member_listed_groups(value: SchemaValue, name: String) raises -> List[List[SchemaValue]]:
    """(lane w1089) A nested value that is a list of groups, each a list of column indices or column names (XGBoost's
    interaction_constraints [["a", "b"], ["c"]] or [[0, 1], [2]], scikit-learn's interaction_cst): the groups in order,
    each item an INT or a TEXT value. The nodes stand pre-order (core/member_param_tree.mojo). Anything else in it is
    refused in words naming the parameter `name`. Once per construction and once per fit given such a value."""
    var refusal = "TypeError: " + name + " takes a list of groups, each a list of column indices or column names"
    var groups = List[List[SchemaValue]]()
    var n = len(value.numbers)
    if n < 1 or len(value.exact) != 2 * n or len(value.texts) != n:
        raise Error(refusal)
    var root = Int(value.exact[0]) & 255
    if root != _TREE_LIST and root != _TREE_TUPLE:
        raise Error(refusal)
    var j = 1
    for _ in range(Int(value.exact[0]) >> 8):  # small-loop(the groups of one parameter value)
        var kind = Int(value.exact[2 * j]) & 255 if j < n else -1
        if kind != _TREE_LIST and kind != _TREE_TUPLE:
            raise Error(refusal)
        var count = Int(value.exact[2 * j]) >> 8
        j += 1
        if count < 0 or count > n - j:
            raise Error(refusal)
        var group = List[SchemaValue](capacity=count)
        for _ in range(count):  # small-loop(one group's features)
            var leaf = Int(value.exact[2 * j]) & 255
            if leaf == SCHEMA_VALUE_TEXT:
                group.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value.texts[j].copy()))
            elif leaf == SCHEMA_VALUE_INT:
                var index = value.exact[2 * j + 1]
                group.append(SchemaValue(SCHEMA_VALUE_INT, Float64(index), index, String("")))
            else:
                # (a whole float is the int a caller of a language with one number type gives, as in an array)
                var x = value.numbers[j]
                if leaf != SCHEMA_VALUE_FLOAT or not (x > -9.0e15 and x < 9.0e15) or x != Float64(Int(x)):
                    raise Error(refusal)
                group.append(SchemaValue(SCHEMA_VALUE_INT, x, Int64(Int(x)), String("")))
            j += 1
        groups.append(group^)
    return groups^


def member_fit_name_positions(keys: List[String], names: List[String], mut unexpected: List[String]) -> List[Int]:
    """The position of each of `keys` among a fit's column `names`, -1 for a key that is none of them; those keys also
    in `unexpected`, each once, sorted, as scikit-learn sorts them for a message that does not depend on the dict's
    order. Once per fit given a dict by name."""
    var found = List[Int](capacity=len(keys))
    for i in range(len(keys)):  # small-loop(the dict's entries, once per fit)
        var at = -1
        for c in range(len(names)):  # small-loop(the fit's column names)
            if names[c] == keys[i]:
                at = c
                break
        found.append(at)
        if at >= 0:
            continue
        var pos = 0
        while pos < len(unexpected) and unexpected[pos] < keys[i]:  # small-loop(the unexpected names)
            pos += 1
        if pos < len(unexpected) and unexpected[pos] == keys[i]:
            continue
        unexpected.append(keys[i].copy())
        var k = len(unexpected) - 1
        while k > pos:  # small-loop(the unexpected names)
            var before = unexpected[k - 1].copy()
            unexpected[k] = before^
            k -= 1
        unexpected[pos] = keys[i].copy()
    return found^


def member_fit_name_words(e: SchemaEstimator, finals: List[SchemaValue], names: List[String],
                          mut options: List[Float64]) raises:
    """The module note's option words for estimator `e`'s parameter that is a dict keyed by column names (`finals`: the
    constructor's final values; `names`: THIS fit's column names, empty when X has none); nothing for any other value.
    Refused in scikit-learn's words for `monotonic_cst` (no names: "<Class> was not fitted on data with feature names.
    Pass monotonic_cst as an integer array instead."; names X does not hold: "monotonic_cst contains N unexpected
    feature names: [...]." with at most five shown), in this library's for `monotone_constraints`."""
    # (lane w1070) scikit-learn's categorical_features given as column names: their columns, the words after the
    # dict's (`member_fit_category_columns`); empty for every other value
    var category_columns = member_fit_category_columns(e, finals, names)
    if len(category_columns) == 0:
        category_columns = _group_columns(e, finals, names)
    var sk = True
    var j = schema_param_index(e, "monotonic_cst")
    if j < 0:
        sk = False
        j = schema_param_index(e, "monotone_constraints")
    var n = 0
    if j >= 0 and j < len(finals):
        if finals[j].kind == SCHEMA_VALUE_DICT and len(finals[j].numbers) >= len(finals[j].keys):
            n = len(finals[j].keys)
    if n == 0:
        if len(category_columns) > 0:
            _names_at(options)
            options.append(0.0)  # no entry of a dict by name
            _category_words(category_columns, options)
        return
    ref given = finals[j]
    if len(names) == 0:
        if sk:
            raise Error("ValueError: " + e.name + " was not fitted on data with feature names. Pass monotonic_cst as "
                + "an integer array instead.")
        raise Error("ValueError: mojolearn: monotone_constraints names feature '" + given.keys[0]
            + "', but X has no column names; fit a pandas DataFrame with string column names or give column indices")
    var unexpected = List[String]()
    var found = member_fit_name_positions(given.keys, names, unexpected)
    if len(unexpected) > 0:
        if not sk:
            raise Error("ValueError: mojolearn: monotone_constraints names feature '" + unexpected[0]
                + "', which is not a column of X")
        var listed = String("[")
        for k in range(min(len(unexpected), 5)):  # small-loop(at most five names, refusal words only)
            if k > 0:
                listed += ", "
            listed += "'" + unexpected[k] + "'"
        if len(unexpected) > 5:
            listed += ", '...'"
        raise Error("ValueError: monotonic_cst contains " + String(len(unexpected)) + " unexpected feature names: "
            + listed + "].")
    _names_at(options)
    options.append(Float64(n))
    for i in range(n):  # small-loop(the dict's entries, once per fit)
        options.append(Float64(found[i]))
        options.append(given.numbers[i])
    if len(category_columns) > 0:
        _category_words(category_columns, options)


def _names_at(mut options: List[Float64]) raises:
    """Pads a fit's option words up to MEMBER_FIT_NAMES_AT, where its named columns start."""
    while len(options) < MEMBER_FIT_NAMES_AT:  # small-loop(the option words before this one)
        options.append(0.0)
    if len(options) != MEMBER_FIT_NAMES_AT:
        raise Error("mojolearn: internal error (please report it): the fit's option words hold "
            + String(len(options)) + " words before its named columns, " + String(MEMBER_FIT_NAMES_AT) + " expected")


def _category_words(columns: List[Int], mut options: List[Float64]):
    """The categorical columns' (or the interaction groups' named columns') words behind the dict's block: their count,
    then each column."""
    options.append(Float64(len(columns)))
    for i in range(len(columns)):  # small-loop(the column names given, once per fit)
        options.append(Float64(columns[i]))


def _group_columns(e: SchemaEstimator, finals: List[SchemaValue], names: List[String]) raises -> List[Int]:
    """(lane w1089) The columns of the features the booster's `interaction_constraints` gives by column name, in the
    order its groups name them, among THIS fit's `names`; empty for any other value and for an estimator without the
    parameter. A name X does not hold, or any name when X has none, is refused in XGBoost's words (xgboost/core.py
    `_transform_interaction_constraints`), with the name. One parameter lookup a Gbdt fit; one scan of the fit's names
    per name given."""
    var j = schema_param_index(e, "interaction_constraints")
    if j < 0 or j >= len(finals) or not member_value_nested(finals[j]):
        return List[Int]()
    var groups = member_listed_groups(finals[j], "interaction_constraints")
    var keys = List[String]()
    for g in range(len(groups)):  # small-loop(the interaction groups)
        for m in range(len(groups[g])):  # small-loop(one group's features)
            if groups[g][m].kind == SCHEMA_VALUE_TEXT:
                keys.append(groups[g][m].text.copy())
    var unexpected = List[String]()
    var found = member_fit_name_positions(keys, names, unexpected)
    if len(unexpected) > 0:
        raise Error("ValueError: Constrained features are not a subset of training data feature names: "
            + "interaction_constraints names '" + unexpected[0] + "', " + ("and X has no column names" if len(names) == 0
            else "which is not a column of X"))
    return found^


def member_fit_category_columns(e: SchemaEstimator, finals: List[SchemaValue], names: List[String]) raises -> List[Int]:
    """(lane w1070) The columns of estimator `e`'s `categorical_features` given as a list of column names
    (scikit-learn's HistGradientBoosting), among THIS fit's column `names`; empty for any other value and for an
    estimator without the parameter. Refused in scikit-learn's words (sklearn/utils/validation.py
    `_check_categorical_features`): X without names, and a name X does not hold. They travel as option words behind
    the dict's block: m, then m column indices (the member reads them: gbdt/gbdt_member.mojo `_sk_set_columns`).
    One parameter lookup a Gbdt fit; one scan of the fit's names per name given."""
    var columns = List[Int]()
    var j = schema_param_index(e, "categorical_features")
    if j < 0 or j >= len(finals):
        return columns^
    ref given = finals[j]
    if given.kind != SCHEMA_VALUE_TEXT or len(given.texts) == 0:
        return columns^
    if len(names) == 0:
        raise Error("ValueError: categorical_features should be passed as an array of integers or as a boolean mask "
            + "when the model is fitted on data without feature names.")
    # (audit w1070a) the names' positions by the one lookup of this module (`member_fit_name_positions`, the
    # monotone dict's; lane w1070 restated its loop here)
    var unexpected = List[String]()
    var found = member_fit_name_positions(given.texts, names, unexpected)
    for i in range(len(found)):  # small-loop(the column names given, once per fit)
        if found[i] < 0:
            var listed = String("[")
            for c in range(len(names)):  # small-loop(the fit's column names, refusal words only)
                listed += (", " if c > 0 else "") + "'" + names[c] + "'"
            raise Error("ValueError: categorical_features has an item value '" + given.texts[i] + "' which is not a "
                + "valid feature name of the training data. Observed feature names: " + listed + "]")
        columns.append(found[i])
    return columns^
