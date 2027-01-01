# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RadiusNeighborsClassifier's GIVEN outlier_label MATCHED TO THE FIT'S CLASSES IN CORE (lane wire-core3, 2026-12-07:
lane lack-b3's WIRING W-OUTLIER). Python-free.

The Python door (bindings/radius_estimators_door.mojo `_outlier_tables`) takes outlier_label as None, 'most_frequent',
one label, or one label per output; a given label is checked against each output's classes (a list of the wrong
length: ValueError; a list item that is itself a list: TypeError; a number against str classes or the reverse:
TypeError) and becomes the output's outlier column (its class index, -1 when it is no class) and value. On the C path
the core encoded y into class indices, so the member never sees the labels: the schema packs NEW word [5] = 2 for a
given label (core/schema/neighbors.json) and the core matches the label here, at fit_data, once the fit's classes are
known, handing the member each output's (column, code) as int32 pairs (core/neighbors_member.mojo `_radius_tables`).
A C-path prediction is a class INDEX decoded through classes_; a label that is not one of the fit's classes (which
Python predicts as itself) is handed as column -1 and the code one past the classes, which the core decodes to the
label (lane doors-meta D4, core/outlier_label_decode.mojo); only a fit on class codes (no labels) still refuses it.

Cost: once per fit of a RadiusNeighborsClassifier given a label: a scan of its named values and of each output's
classes (metadata); nothing for any other state.
"""
from std.memory import bitcast
from core.dummy_constant_text import dummy_constant_text  # a leaf
from core.member_labels_types import MemberLabels, MEMBER_LABELS_TEXT
from core.member_dtypes import MEMBER_F64
from core.member_schema_state import MemberSchemaRecord
from core.native_string import unsafe_string_from_utf8_cstr
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)


def _number_text(v: Float64) -> String:
    """repr of a numeric label (an integral one as an int, as Python shows an int label)."""
    if v == v and v == Float64(Int(v)):
        return String(Int(v))
    return String(v)


def _repr(value: SchemaValue) -> String:
    """A short repr of the given outlier_label for a refusal."""
    if value.kind == SCHEMA_VALUE_TEXT and len(value.texts) == 0:
        return "'" + value.text + "'"
    if value.kind == SCHEMA_VALUE_TEXT:
        var out = String("[")
        for i in range(len(value.texts)):  # small-loop(the labels given: one per output)
            out += ("" if i == 0 else ", ") + "'" + value.texts[i] + "'"
        return out + "]"
    if value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY:
        var out = String("[")
        for i in range(len(value.numbers)):  # small-loop(the labels given: one per output)
            out += ("" if i == 0 else ", ") + _number_text(value.numbers[i])
        return out + "]"
    if value.kind == SCHEMA_VALUE_INT:
        return String(value.integer)
    return _number_text(value.number)


def _number_column(labels: MemberLabels, v: Float64) -> Int:
    """The class index of numeric label v among numeric classes (float64 bits or int64 words), -1 none."""
    for c in range(labels.count()):  # small-loop(one output's classes)
        var w = labels.words[c]
        if labels.dtype == MEMBER_F64:
            if bitcast[DType.float64](w) == v:
                return c
        elif Float64(bitcast[DType.int64](w)) == v:
            return c
    return -1


def _text_column(labels: MemberLabels, label: String) -> Int:
    """The class index of a str label among TEXT classes (byte equality: str equality for UTF-8), -1 none."""
    var want = label.as_bytes()
    for c in range(labels.count()):  # small-loop(one output's classes)
        var one = labels.text_item(c)  # its bytes and its NUL
        if len(one) != len(want) + 1:
            continue
        var same = True
        for b in range(len(want)):  # small-loop(the bytes of one class)
            if one[b] != want[b]:
                same = False
                break
        if same:
            return c
    return -1


def _classes_text(labels: MemberLabels) -> String:
    """One output's classes as Python lists them, for a refusal."""
    var out = String("[")
    for c in range(labels.count()):  # small-loop(one output's classes, on the refusal path)
        if c > 0:
            out += ", "
        if labels.dtype == MEMBER_LABELS_TEXT:
            var item = labels.text_item(c)  # its bytes and its NUL
            out += "'" + unsafe_string_from_utf8_cstr(item.unsafe_ptr()) + "'"
            _ = len(item)
        elif labels.dtype == MEMBER_F64:
            out += String(bitcast[DType.float64](labels.words[c]))
        else:
            out += String(bitcast[DType.int64](labels.words[c]))
    return out + "]"


def _dummy_constant_block(record: MemberSchemaRecord, classes: List[MemberLabels], codes_count: Int,
                          outputs: Int) raises -> List[Int32]:
    """DummyClassifier's given `constant` (lane w743; scikit-learn 1.9.1 sklearn/dummy.py fit), one label or one an
    output, as the same (class column, code) pairs: a list of another length, and a label that is not one of its
    output's classes, are refused in scikit-learn's words. Once per fit of a DummyClassifier(strategy='constant')."""
    var at = -1
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per fit)
        if record.keys[k] == "constant":
            at = k
    if at < 0:
        raise Error("RuntimeError: mojolearn core: DummyClassifier's constant is not in its record")
    ref value = record.values[at]
    var text = value.kind == SCHEMA_VALUE_TEXT
    var listed = (value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY
                  or (text and len(value.texts) > 0))
    var given = (len(value.texts) if text else len(value.numbers)) if listed else 1
    if given != outputs:
        raise Error("ValueError: Constant target value should have shape (" + String(outputs) + ", 1).")
    var out = List[Int32](capacity=2 * outputs)
    for j in range(outputs):  # driver-loop: over the outputs (a few)
        var column = -1
        var number = 0.0
        if not text:
            number = value.numbers[j] if listed else (
                Float64(value.integer) if value.kind == SCHEMA_VALUE_INT else value.number)
        if j < len(classes):
            var labels_text = classes[j].dtype == MEMBER_LABELS_TEXT
            if text and labels_text:
                column = _text_column(classes[j], value.texts[j] if listed else value.text)
            elif not text and not labels_text:
                column = _number_column(classes[j], number)
        elif not text and number == Float64(Int(number)) and number >= 0.0 and Int(number) < codes_count:
            column = Int(number)  # (a fit on class codes: the classes 0 .. count - 1)
        if column < 0:
            var held = _classes_text(classes[j]) if j < len(classes) else (
                "the class codes 0 .. " + String(codes_count - 1))
            raise Error("ValueError: The constant target value must be present in the training data. You provided "
                + "constant=" + dummy_constant_text(value) + ". Possible values are: " + held + ".")
        out.append(Int32(column))
        out.append(Int32(column))
    return out^


def outlier_label_block(record: MemberSchemaRecord, classes: List[MemberLabels], codes_count: Int,
                        outputs: Int) raises -> List[Int32]:
    """The member's (column, code) int32 pair per output for the given outlier_label of `record` (module note):
    `classes` the fit's classes per output (a fit on labels), else `codes_count` > 0 the class count of a fit on class
    codes (classes 0 .. count - 1). Python's refusals in its words; a label that is no class refused (module note).
    DummyClassifier's `constant` is `_dummy_constant_block`'s."""
    if record.name == "DummyClassifier":
        return _dummy_constant_block(record, classes, codes_count, outputs)
    var at = -1
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per fit)
        if record.keys[k] == "outlier_label":
            at = k
    if at < 0:
        raise Error("RuntimeError: mojolearn core: RadiusNeighborsClassifier's outlier_label is not in its record")
    ref value = record.values[at]
    var listed = (value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY
                  or (value.kind == SCHEMA_VALUE_TEXT and len(value.texts) > 0))
    var given = len(value.texts) if value.kind == SCHEMA_VALUE_TEXT else len(value.numbers)
    if listed and given != outputs:
        raise Error("ValueError: The length of outlier_label: " + _repr(value)
            + " is inconsistent with the output length: " + String(outputs))
    if value.kind == SCHEMA_VALUE_ARRAY and value.cols > 1 and len(value.numbers) > value.cols:
        raise Error("TypeError: The outlier_label of classes is supposed to be a scalar, got " + _repr(value) + ".")
    var out = List[Int32](length=2 * max(outputs, 1), fill=Int32(0))
    for j in range(outputs):  # driver-loop: over the outputs (a few)
        var text = value.kind == SCHEMA_VALUE_TEXT
        var label_text = value.texts[j].copy() if (text and listed) else value.text.copy()
        var number = value.numbers[j] if (listed and not text) else (
            Float64(value.integer) if value.kind == SCHEMA_VALUE_INT else value.number)
        var column = -1
        var outside = -1  # lane doors-meta D4: the code one past this output's classes, for a label that is none
        if j < len(classes):
            ref labels = classes[j]
            if labels.dtype == MEMBER_LABELS_TEXT and not text:
                raise Error("TypeError: The dtype of outlier_label " + _repr(value)
                    + " is inconsistent with classes in y.")
            if labels.dtype != MEMBER_LABELS_TEXT and text:
                raise Error("TypeError: The dtype of outlier_label " + _repr(value)
                    + " is inconsistent with classes in y.")
            column = _text_column(labels, label_text) if text else _number_column(labels, number)
            outside = labels.count()
        elif codes_count > 0:
            if text:
                raise Error("TypeError: The dtype of outlier_label " + _repr(value)
                    + " is inconsistent with classes in y.")
            if number == Float64(Int(number)) and Int(number) >= 0 and Int(number) < codes_count:
                column = Int(number)
        if column < 0 and outside >= 0:
            # lane doors-meta D4: a label that is no class (scikit-learn's and the deleted door's `_outlier_tables`:
            # column -1, the label itself): the column -1 (the outlier row's probabilities stay zero) and the code one
            # past the classes, which the core decodes to the label (core/outlier_label_decode.mojo)
            out[2 * j] = Int32(-1)
            out[2 * j + 1] = Int32(outside)
            continue
        if column < 0:
            # a fit on class CODES (no labels to decode through): the predict answers codes, which cannot show it
            raise Error("NotImplementedError: mojolearn core C API: outlier_label=" + _repr(value) + " is not one of "
                + "the fit's classes: a fit on class codes predicts class indices, which cannot show it; fit on the "
                + "labels, or give one of the classes, 'most_frequent' or None")
        out[2 * j] = Int32(column)
        out[2 * j + 1] = Int32(column)
    return out^
