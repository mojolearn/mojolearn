# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT partial_dependence IS ASKED ABOUT (lane w1001): its features, categorical_features, feature_names and custom_values
as scikit-learn 1.9.1's sklearn/inspection/_partial_dependence.py and _pd_utils.py read them. Each comes as the core's
JSON text of the value given (core/member_param_tree.mojo), the names as one text joined by the unit separator.

A column is named by its number or, where feature_names is given, by its name: scikit-learn takes a name for a feature from
a data frame, whose column names travel here as feature_names. A key of custom_values names a feature as `features`
does, so a feature given as a number is looked up by that number and one given as a name by that name; a key that names no
asked feature is not read, as there.

CARE: metadata alone, a handful of values once per call; no state."""
from core.json_schema_value import json_number_value
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_FALSE, JSON_NULL, JSON_NUMBER, JSON_OBJECT, JSON_STRING, JSON_TRUE, json_count, json_item,
    json_kind, json_member, json_number_int, json_parse, json_string,
)

comptime _FEATURES_WORDS = ("TypeError: partial_dependence: features are column numbers (ints), or column names when "
                            + "feature_names is given")


struct InspectionFeatures(Movable):
    """The features asked for, in order (`columns`), which of them are categorical, and the axis custom_values gives each
    (`custom`, read where `has_custom`)."""
    var columns: List[Int]
    var categorical: List[Bool]
    var custom: List[List[Float64]]
    var has_custom: List[Bool]

    def __init__(out self):
        self.columns = List[Int]()
        self.categorical = List[Bool]()
        self.custom = List[List[Float64]]()
        self.has_custom = List[Bool]()


def inspection_feature_names(text: String, count: Int) raises -> List[String]:
    """feature_names: `count` names joined in `text` (0: none given); a name given twice is refused, as there."""
    var names = List[String]()
    if count <= 0:
        return names^
    var parts = text.split(chr(31))
    for i in range(len(parts)):  # small-loop(the names of the columns)
        var name = String(parts[i])
        names.append(name^)
    for i in range(len(names)):  # small-loop(the names, once per call that gives them)
        for j in range(i):  # small-loop(the names before it)
            if names[i] == names[j]:
                raise Error("ValueError: feature_names should not contain duplicates.")
    return names^


def _parsed(mut doc: JsonDoc, text: String) raises -> Int:
    var bytes = text.as_bytes()
    var raw = List[UInt8](capacity=len(bytes))
    for i in range(len(bytes)):  # small-loop(one setting's text)
        raw.append(bytes[i])
    return json_parse(doc, raw)


def _named(name: String, names: List[String]) raises -> Int:
    """`_get_feature_index` of a name, in its words."""
    if len(names) == 0:
        raise Error("ValueError: Cannot plot partial dependence for feature '" + name + "' since the list of feature "
                    + "names was not provided, neither as column names of a pandas data-frame nor via the feature_names "
                    + "parameter.")
    for i in range(len(names)):  # small-loop(the names)
        if names[i] == name:
            return i
    raise Error("ValueError: Feature '" + name + "' not in feature_names")


def _whole(doc: JsonDoc, node: Int, words: String) raises -> Int:
    """A column number, or `words`."""
    if json_kind(doc, node) == JSON_NUMBER:
        try:
            return json_number_int(doc, node)
        except:
            pass
    raise Error(words)


def _axis_given(doc: JsonDoc, node: Int, place: Int) raises -> List[Float64]:
    """One feature's own grid: a list of numbers, refused in scikit-learn's words when it has another shape."""
    if json_kind(doc, node) != JSON_ARRAY:
        raise Error("ValueError: The custom grid for some features is not a one-dimensional array. Feature "
                    + String(place) + ": 0 dimensions")
    var axis = List[Float64](capacity=json_count(doc, node))
    for i in range(json_count(doc, node)):  # small-loop(the grid's points)
        var item = json_item(doc, node, i)
        var kind = json_kind(doc, item)
        if kind == JSON_ARRAY:
            raise Error("ValueError: The custom grid for some features is not a one-dimensional array. Feature "
                        + String(place) + ": 2 dimensions")
        if kind == JSON_TRUE or kind == JSON_FALSE:
            axis.append(1.0 if kind == JSON_TRUE else 0.0)
        elif kind == JSON_NUMBER:
            axis.append(json_number_value(doc.text[item].copy()))
        elif kind == JSON_STRING:
            raise Error("ValueError: could not convert string to float: '" + json_string(doc, item) + "'")
        else:
            raise Error("TypeError: partial_dependence: a grid of custom_values is a list of numbers")
    if len(axis) == 0:
        raise Error("ValueError: partial_dependence: the custom grid of feature " + String(place) + " holds no value")
    return axis^


def inspection_features(features: String, categorical: String, custom: String, names: List[String], d: Int) raises -> InspectionFeatures:
    """The request (module note): `categorical` and `custom` are empty when not given; `d` the columns of X."""
    var out = InspectionFeatures()
    var words = String(_FEATURES_WORDS)
    var labels = List[String]()  # each feature as it was given: what a key of custom_values is compared with
    if len(names) > 0 and features.byte_length() > 0:
        # one name given alone is a text of its own, not the JSON of one
        for i in range(len(names)):  # small-loop(the names)
            if names[i] == features:
                out.columns.append(i)
                labels.append(names[i].copy())
                break
    if len(out.columns) == 0:
        var doc = JsonDoc()
        var root: Int
        try:
            root = _parsed(doc, features)
        except:
            root = -1
        if root < 0:  # (a bare name that feature_names does not hold)
            _ = _named(features, names)
            raise Error(words)
        var listed = json_kind(doc, root) == JSON_ARRAY
        for i in range(json_count(doc, root) if listed else 1):  # small-loop(the features)
            var node = json_item(doc, root, i) if listed else root
            if json_kind(doc, node) == JSON_STRING:
                var name = json_string(doc, node)
                out.columns.append(_named(name, names))
                labels.append(name^)
                continue
            var column = _whole(doc, node, words)
            out.columns.append(column)
            labels.append(String(column))
    if len(out.columns) == 0:
        raise Error("ValueError: partial_dependence: features names no column")
    var nf = len(out.columns)
    for j in range(nf):  # small-loop(the features)
        if out.columns[j] < 0 or out.columns[j] >= d:
            raise Error("ValueError: all features must be in [0, " + String(d - 1) + "]")
    out.categorical = List[Bool](length=nf, fill=False)
    out.has_custom = List[Bool](length=nf, fill=False)
    out.custom = List[List[Float64]](length=nf, fill=List[Float64]())
    if categorical.byte_length() > 0:
        _categorical(categorical, names, d, out)
    if custom.byte_length() > 0:
        var doc = JsonDoc()
        var root = _parsed(doc, custom)
        if json_kind(doc, root) == JSON_NULL:
            return out^
        if json_kind(doc, root) != JSON_OBJECT:
            raise Error("TypeError: partial_dependence: custom_values is a dict of features and their grids")
        for j in range(nf):  # small-loop(the features)
            var node = json_member(doc, root, labels[j])
            if node < 0:
                continue
            out.custom[j] = _axis_given(doc, node, j)
            out.has_custom[j] = True
    return out^


def _categorical(text: String, names: List[String], d: Int, mut out_features: InspectionFeatures) raises:
    """categorical_features: a mask of d bools, or column numbers and names. A list of d zeros and ones is a mask too: a
    language whose bools travel as whole numbers sends one so."""
    var doc = JsonDoc()
    var root = _parsed(doc, text)
    if json_kind(doc, root) == JSON_NULL:
        return
    var refusal = String("ValueError: Expected `categorical_features` to be an array-like of boolean, integer, or string. "
                         + "Got float64 instead.")
    if json_kind(doc, root) != JSON_ARRAY:
        raise Error(refusal)
    var count = json_count(doc, root)
    if count == 0:
        raise Error("ValueError: Passing an empty list (`[]`) to `categorical_features` is not supported. Use `None` "
                    + "instead to indicate that there are no categorical features.")
    var bools = True
    var binary = count == d
    var columns = List[Int](capacity=count)
    for i in range(count):  # small-loop(the categorical values)
        var node = json_item(doc, root, i)
        var kind = json_kind(doc, node)
        if kind == JSON_TRUE or kind == JSON_FALSE:
            columns.append(1 if kind == JSON_TRUE else 0)
            continue
        bools = False
        if kind == JSON_STRING:
            binary = False
            columns.append(_named(json_string(doc, node), names))
            continue
        columns.append(_whole(doc, node, refusal))
        binary = binary and (columns[i] == 0 or columns[i] == 1)
    if bools and count != d:
        raise Error("ValueError: When `categorical_features` is a boolean array-like, the array should be of shape "
                    + "(n_features,). Got " + String(count) + " elements while `X` contains " + String(d) + " features.")
    for j in range(len(out_features.columns)):  # small-loop(the features)
        if bools or binary:
            out_features.categorical[j] = columns[out_features.columns[j]] != 0
            continue
        for i in range(count):  # small-loop(the categorical columns)
            if columns[i] == out_features.columns[j]:
                out_features.categorical[j] = True
