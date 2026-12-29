# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DummyClassifier's `constant` AS THE CALLER GAVE IT (lane w1092c), for scikit-learn's refusal of one that is no class
(sklearn/dummy.py fit: "You provided constant={}" formatted with the parameter itself): 1 and 1.0 and True are told apart, a
label of text stands as its own characters, a list in brackets. Read by the estimator's own fit
(cluster/member_outlier_label.mojo) and by a nested one's (core/member_plan_cw.mojo). A leaf. Refusal words only; no state."""
from core.float_text import schema_float_repr
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_TEXT,
)
from core.py_str_repr import py_str_repr

#: the form of a constant: an integer (0), a float or a bool, each perhaps as the elements of a list
comptime DUMMY_FORM_FLOAT = 1
comptime DUMMY_FORM_BOOL = 2
comptime DUMMY_FORM_LISTED = 4
#: beside it: the label is a RadiusNeighborsClassifier's outlier_label, matched the same way inside another estimator
#: (core/member_plan_cw.mojo `member_nested_class_dict`); its printed form starts with OUTLIER_LABEL_MARK
comptime DUMMY_FORM_OUTLIER = 8
comptime OUTLIER_LABEL_MARK = "\x1f"


def dummy_constant_form(value: SchemaValue) -> Int:
    """The form of a constant's numbers, and whether it is a list (of labels of either kind)."""
    if value.kind == SCHEMA_VALUE_TEXT:
        return DUMMY_FORM_LISTED if len(value.texts) > 0 else 0
    if value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY:
        # (whole numbers come with their exact words)
        return DUMMY_FORM_LISTED if len(value.exact) > 0 else DUMMY_FORM_LISTED + DUMMY_FORM_FLOAT
    if value.kind == SCHEMA_VALUE_BOOL:
        return DUMMY_FORM_BOOL
    return DUMMY_FORM_FLOAT if value.kind == SCHEMA_VALUE_FLOAT else 0


def dummy_number_text(v: Float64, form: Int) -> String:
    """One number of a constant of form `form`, as Python prints it."""
    if (form & DUMMY_FORM_BOOL) != 0:
        return String("True") if v != 0.0 else String("False")
    if (form & DUMMY_FORM_FLOAT) != 0 or not (v > -9.2e18 and v < 9.2e18):
        return schema_float_repr(v)
    return String(Int(v))


def dummy_label_text(text: String, form: Int) -> String:
    """One label of text of a constant of form `form`: its own characters, or its repr in a list."""
    return py_str_repr(text) if (form & DUMMY_FORM_LISTED) != 0 else text.copy()


def dummy_constant_text(value: SchemaValue) -> String:
    """The whole constant, as Python formats it."""
    var form = dummy_constant_form(value)
    var texts = value.kind == SCHEMA_VALUE_TEXT
    if (form & DUMMY_FORM_LISTED) == 0:
        if texts:
            return dummy_label_text(value.text, form)
        if form == 0:
            return String(value.integer)
        return dummy_number_text(value.number if form == DUMMY_FORM_FLOAT else Float64(Int(value.integer)), form)
    var shown = String("[")
    for j in range(len(value.texts) if texts else len(value.numbers)):  # small-loop(the labels given: one an output)
        shown += (", " if j > 0 else "") + (dummy_label_text(value.texts[j], form) if texts else dummy_number_text(
            value.numbers[j], form))
    return shown + "]"
