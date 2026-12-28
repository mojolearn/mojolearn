# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CROSS-VALIDATION TOOLS' `params` (lane w1001): what each fold's fit is given beside X and y, as scikit-learn 1.9.1's
sklearn/model_selection/_validation.py hands `params` to the estimator's fit (metadata routing off, its default): an array
of one value a row of X is cut to the fold's train rows, anything else reaches the fit as it is, and no scorer is given
any of it. `params` comes as the core's JSON text of the dict.

What a fit takes, as theirs without metadata routing:
  an estimator                   sample_weight
  a Pipeline (pipeline.py        step__name: the keyword `name` of that step's fit, a step that is a Pipeline taking its own
  `_check_method_params`)        steps' (outer__inner__sample_weight); any other keyword is refused in its words
  a search (_search.py           groups, for its splitter, and every other keyword handed to each candidate's fit and to the
  `_get_routed_params_for_fit`)  refit, `sample_weight` to its own scorer too
Any other name is refused as a fit refuses a keyword it does not have.

CARE: once per call that gives `params`: one pass over its numbers; no state."""
from core.json_schema_value import json_number_value
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST
from core.member_state_entry import member_state_find_held
from core.meta_words import (
    META_PIPE_CLASSIFIER, META_PIPE_REGRESSOR, META_SEARCH_CLASSIFIER, META_SEARCH_REGRESSOR, MetaStepWeights,
    meta_pipe_keyword_words,
)
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_FALSE, JSON_NULL, JSON_NUMBER, JSON_OBJECT, JSON_TRUE, json_count, json_item, json_kind,
)
from model_selection.inspection_features import _parsed

#: Where a keyword goes (`_keyword`).
comptime _TO_FIT = 0      # the estimator's own sample_weight
comptime _TO_STEP = 1     # a step's sample_weight, at the path found
comptime _TO_GROUPS = 2   # a search's splitter
comptime _TO_NOBODY = 3   # a step that is 'passthrough', which is not fitted


struct MselFitParams(Movable):
    """The fit keywords a call names: a float32 weight a row (empty: none), the same for steps of a Pipeline, and group ids
    (empty: none)."""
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


def _keyword(estimator: Int, key: String, mut path: List[Int]) raises -> Int:
    """Which fit under the state `estimator` takes the keyword `key` (`_TO_*`), and the places of the steps on the way to it
    in `path`. A search is walked through to the estimator it was given, whose fit gets the keyword from it. A few named
    values an estimator, once per keyword of a call."""
    var at = estimator
    var rest = key.copy()
    var searched = False
    while True:  # small-loop(the estimators one inside another)
        var held = member_state_find_held(at)
        ref record = held[].record
        var kind = held[].plan.kind if held[].family == MEMBER_FAMILY_ENSEMBLE else -1
        if kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR:
            if rest == "groups":
                if searched or len(path) > 0:
                    raise Error("NotImplementedError: mojolearn: params: " + key + ": groups go to the search that is the "
                                + "estimator itself; a search inside it is not given any")
                return _TO_GROUPS
            var below = 0
            for i in range(len(record.keys)):  # small-loop(the search's named values)
                if record.keys[i] == "estimator" and record.values[i].kind == SCHEMA_VALUE_ESTIMATOR:
                    below = Int(record.values[i].integer)
            if below <= 0:
                raise Error("RuntimeError: mojolearn: params: the search's estimator is not known")
            searched = True
            at = below
            continue
        if kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR:
            var cut = rest.find("__")
            if cut < 0:
                raise Error(meta_pipe_keyword_words(rest))
            var step = String(rest[byte=0:cut])
            var place = -1
            var handle = 0
            for i in range(len(record.keys)):  # small-loop(the Pipeline's named values)
                if record.keys[i] != "steps" or record.values[i].kind != SCHEMA_VALUE_ESTIMATOR_LIST:
                    continue
                for s in range(min(len(record.values[i].keys), len(record.values[i].handles))):  # small-loop(the steps)
                    if record.values[i].keys[s] == step:
                        place = s
                        handle = Int(record.values[i].handles[s])
            if place < 0:
                raise Error("KeyError: '" + step + "'")
            if handle <= 0:
                return _TO_NOBODY  # ('passthrough' or None)
            path.append(place)
            var tail = String(rest[byte=cut + 2:])
            rest = tail^
            at = handle
            continue
        if rest != "sample_weight":
            raise Error("TypeError: " + record.name + ".fit() got an unexpected keyword argument '" + rest + "'")
        return _TO_FIT if len(path) == 0 else _TO_STEP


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


def _weights32(values: List[Float64]) raises -> List[Float32]:
    """Row weights as float32, the element type every fit reads."""
    var weights = List[Float32](capacity=len(values))
    for row in range(len(values)):  # driver-loop: over the weights of one keyword
        var value = Float32(values[row])
        if value - value != 0.0:
            raise Error("ValueError: Input sample_weight contains NaN or infinity.")
        weights.append(value)
    return weights^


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
        var goes = _keyword(estimator, key, path)
        if goes == _TO_NOBODY or json_kind(doc, node) == JSON_NULL:
            continue  # (nobody's, or the keyword's own default)
        var values = _per_row(doc, node, key, n)
        if goes == _TO_GROUPS:
            out.groups = values^
        elif goes == _TO_FIT:
            out.weights = _weights32(values)
        else:
            out.steps.paths.append(path^)
            out.steps.columns.append(_weights32(values))
    return out^
