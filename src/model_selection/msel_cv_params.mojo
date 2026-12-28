# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CROSS-VALIDATION TOOLS' `params` (lane w1001): what each fold's fit is given beside X and y, as scikit-learn 1.9.1's
sklearn/model_selection/_validation.py hands `params` to the estimator's fit (metadata routing off, its default): an array
of one value a row of X is cut to the fold's train rows, anything else reaches the fit as it is, and no scorer is given
any of it. `params` comes as the core's JSON text of the dict.

A fit of Mojolearn's estimators takes `sample_weight`, and a search's takes `groups`; another name is refused as a fit
refuses a keyword it does not have.

CARE: once per call that gives `params`: one pass over its numbers; no state."""
from core.json_schema_value import json_number_value
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_FALSE, JSON_NULL, JSON_NUMBER, JSON_OBJECT, JSON_TRUE, json_count, json_item, json_kind,
)
from model_selection.inspection_features import _parsed


struct MselFitParams(Movable):
    """The fit keywords a call names: a float32 weight a row (empty: none), group ids (empty: none)."""
    var weights: List[Float32]
    var groups: List[Float64]

    def __init__(out self):
        self.weights = List[Float32]()
        self.groups = List[Float64]()


def _per_row(doc: JsonDoc, node: Int, key: String, n: Int) raises -> List[Float64]:
    """One number a row of X, a number alone standing for every row."""
    var kind = json_kind(doc, node)
    if kind != JSON_ARRAY:
        var value: Float64
        if kind == JSON_TRUE or kind == JSON_FALSE:
            value = 1.0 if kind == JSON_TRUE else 0.0
        elif kind == JSON_NUMBER:
            value = json_number_value(doc.text[node].copy())
        else:
            raise Error("TypeError: params: " + key + " is one number a row of X")
        return List[Float64](length=n, fill=value)
    var count = json_count(doc, node)
    if count != n:
        raise Error("ValueError: " + key + ".shape == (" + String(count) + ",), expected (" + String(n) + ",)!")
    var values = List[Float64](capacity=count)
    for i in range(count):  # driver-loop: over the numbers of one JSON array (its items are read in order, once)
        var item = json_item(doc, node, i)
        var of = json_kind(doc, item)
        if of == JSON_TRUE or of == JSON_FALSE:
            values.append(1.0 if of == JSON_TRUE else 0.0)
        elif of == JSON_NUMBER:
            values.append(json_number_value(doc.text[item].copy()))
        elif of == JSON_ARRAY:
            raise Error("ValueError: params: " + key + " must be 1D array or scalar")
        else:
            raise Error("TypeError: params: " + key + " is one number a row of X")
    return values^


def msel_fit_params(text: String, n: Int, owner: String, searches: Bool) raises -> MselFitParams:
    """`params` of a tool over n rows (module note); `owner` the estimator's class, `searches` whether it is a search."""
    var out = MselFitParams()
    if text.byte_length() == 0:
        return out^
    var doc = JsonDoc()
    var root = _parsed(doc, text)
    if json_kind(doc, root) == JSON_NULL:
        return out^
    if json_kind(doc, root) != JSON_OBJECT:
        raise Error("TypeError: params is a dict of fit keywords and their values")
    for i in range(json_count(doc, root)):  # small-loop(the keywords)
        ref key = doc.names[root][i]
        var node = json_item(doc, root, i)
        if key != "sample_weight" and not (key == "groups" and searches):
            raise Error("TypeError: " + owner + ".fit() got an unexpected keyword argument '" + key + "'")
        if json_kind(doc, node) == JSON_NULL:
            continue  # (the keyword's own default)
        var values = _per_row(doc, node, key, n)
        if key == "groups":
            out.groups = values^
            continue
        out.weights = List[Float32](capacity=n)
        for row in range(n):  # driver-loop: over the weights as float32, the element type every fit reads
            var value = Float32(values[row])
            if value - value != 0.0:
                raise Error("ValueError: Input sample_weight contains NaN or infinity.")
            out.weights.append(value)
    return out^
