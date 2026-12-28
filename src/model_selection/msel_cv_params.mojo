# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CROSS-VALIDATION TOOLS' `params` (lane w1001): what each fold's fit is given beside X and y, as scikit-learn 1.9.1's
sklearn/model_selection/_validation.py hands `params` to the estimator's fit (metadata routing off, its default): an array
of one value a row of X is cut to the fold's train rows, anything else reaches the fit as it is, and no scorer is given
any of it. `params` comes as the core's JSON text of the dict.

What a fit takes: core/member_fit_keyword.mojo.

CARE: once per call that gives `params`: one pass over its numbers; no state."""
from core.json_schema_value import json_number_value
from core.member_fit_keyword import (
    member_fit_keyword, member_groups_given, member_weights32, FIT_KEYWORD_TO_FIT, FIT_KEYWORD_TO_GROUPS,
    FIT_KEYWORD_TO_NOBODY,
)
from core.meta_words import MetaStepWeights
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_FALSE, JSON_NULL, JSON_NUMBER, JSON_OBJECT, JSON_TRUE, json_count, json_item, json_kind,
)
from model_selection.inspection_features import _parsed


struct MselFitParams(Movable):
    """The fit keywords a call names: a float32 weight a row (empty: none), what steps of a Pipeline take, and the
    group ids of the search that is the estimator itself (empty: none)."""
    var weights: List[Float32]
    var steps: MetaStepWeights
    var groups: List[Float64]

    def __init__(out self):
        self.weights = List[Float32]()
        self.steps = MetaStepWeights()
        self.groups = List[Float64]()

    def weighed(self) -> Bool:
        """Whether a fit is given row weights of any kind."""
        return len(self.weights) > 0 or self.steps.count() > 0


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


def msel_fit_params(text: String, n: Int, estimator: Int) raises -> MselFitParams:
    """`params` of a tool over n rows (module note) for the fits of the state `estimator`."""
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
        var key = doc.names[root][i].copy()
        var node = json_item(doc, root, i)
        var path = List[Int]()
        var goes = member_fit_keyword(estimator, key, path)
        if goes == FIT_KEYWORD_TO_NOBODY or json_kind(doc, node) == JSON_NULL:
            continue  # (nobody's, or the keyword's own default)
        var values = _per_row(doc, node, key, n)
        if goes == FIT_KEYWORD_TO_GROUPS:
            if len(path) == 0:
                out.groups = values.copy()
            member_groups_given(out.steps, path^, key, values^, n)  # (each fold's fit is given its rows')
        elif goes == FIT_KEYWORD_TO_FIT:
            out.weights = member_weights32(values)
        else:
            out.steps.weigh(path^, member_weights32(values))
    return out^
