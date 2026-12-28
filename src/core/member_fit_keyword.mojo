# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FIT KEYWORDS OF A PIPELINE'S STEPS (lanes w1001, w1034): which fit takes a keyword that a Pipeline's fit, or a
cross-validation tool's `params`, is given, and Pipeline.fit(X, y, stepname__sample_weight=...) as the words its member
reads. As scikit-learn 1.9.1 without metadata routing:

  an estimator                   sample_weight
  a Pipeline (pipeline.py        step__name: the keyword `name` of that step's fit, a step that is a Pipeline taking its own
  `_check_method_params`)        steps' (outer__inner__sample_weight); any other keyword is refused in its words
  a search (_search.py           groups, for its splitter, and every other keyword handed to each candidate's fit and to the
  `_get_routed_params_for_fit`)  refit, `sample_weight` to its own scorer too
Any other name is refused as a fit refuses a keyword it does not have.

COST: once per fit given such a keyword: a few named values a level, one pass over each keyword's weights. No state."""
from core.member_abi import MemberMatrix, MEMBER_F64
from core.member_convert import member_convert
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_lent import lent_owned
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
    SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS,
)
from core.member_state_entry import member_state_find_held
from core.meta_words import (
    META_PIPE_CLASSIFIER, META_PIPE_REGRESSOR, META_SEARCH_CLASSIFIER, META_SEARCH_REGRESSOR, MetaStepWeights,
    meta_pipe_keyword_words, meta_steps_words,
)

#: Where a keyword goes (`member_fit_keyword`).
comptime FIT_KEYWORD_TO_FIT = 0      # the estimator's own sample_weight
comptime FIT_KEYWORD_TO_STEP = 1     # a step's sample_weight, at the path found
comptime FIT_KEYWORD_TO_GROUPS = 2   # a search's splitter
comptime FIT_KEYWORD_TO_NOBODY = 3   # a step that is 'passthrough', which is not fitted


def member_is_pipeline(family: Int, kind: Int) -> Bool:
    """The family and META kind of a Pipeline."""
    return family == MEMBER_FAMILY_ENSEMBLE and (kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR)


def member_fit_keyword(estimator: Int, key: String, mut path: List[Int]) raises -> Int:
    """Which fit under the state `estimator` takes the keyword `key` (`FIT_KEYWORD_*`), and the places of the steps on the
    way to it in `path`. A search is walked through to the estimator it was given, whose fit gets the keyword from it. A few
    named values an estimator, once per keyword of a call."""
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
                return FIT_KEYWORD_TO_GROUPS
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
            var leaf = String("")
            at = _step_of(record, rest, path, leaf)
            if at <= 0:
                return FIT_KEYWORD_TO_NOBODY  # ('passthrough' or None)
            if leaf.byte_length() > 0:
                return _leaf_keyword(leaf, rest, path)
            continue
        return _leaf_keyword(record.name, rest, path)


def member_pipe_fit_keyword(record: MemberSchemaRecord, key: String, mut path: List[Int]) raises -> Int:
    """`member_fit_keyword` of the Pipeline whose record this is."""
    var rest = key.copy()
    var leaf = String("")
    var at = _step_of(record, rest, path, leaf)
    if at <= 0:
        return FIT_KEYWORD_TO_NOBODY
    if leaf.byte_length() > 0:
        return _leaf_keyword(leaf, rest, path)
    return member_fit_keyword(at, rest, path)


def _leaf_keyword(name: String, rest: String, path: List[Int]) raises -> Int:
    """The keyword `rest` of the fit of `name`, an estimator that holds no other whose fit reads keywords."""
    if rest != "sample_weight":
        raise Error("TypeError: " + name + ".fit() got an unexpected keyword argument '" + rest + "'")
    return FIT_KEYWORD_TO_FIT if len(path) == 0 else FIT_KEYWORD_TO_STEP


def _step_of(record: MemberSchemaRecord, mut rest: String, mut path: List[Int], mut leaf: String) raises -> Int:
    """The state of the step of the Pipeline `record` that the keyword `rest` names (0 or less: 'passthrough'), its place put
    at the end of `path` and its name taken off `rest`. `leaf`: the step's class, said where the construction noted that it is
    neither a Pipeline nor a search: its state, which the caller may have freed, is then not read."""
    var cut = rest.find("__")
    if cut < 0:
        raise Error(meta_pipe_keyword_words(rest))
    var step = String(rest[byte=0:cut])
    var place = -1
    var handle = 0
    for i in range(len(record.keys)):  # small-loop(the Pipeline's named values)
        ref listed = record.values[i]
        if record.keys[i] != "steps" or listed.kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        for s in range(min(len(listed.keys), len(listed.handles))):  # small-loop(the steps)
            if listed.keys[s] != step:
                continue
            place = s
            handle = Int(listed.handles[s])
            leaf = String("")
            if len(listed.nested) == len(listed.handles):
                ref noted = listed.nested[s]
                var walks = noted.family == MEMBER_FAMILY_ENSEMBLE and (
                    noted.kind == META_PIPE_CLASSIFIER or noted.kind == META_PIPE_REGRESSOR
                    or noted.kind == META_SEARCH_CLASSIFIER or noted.kind == META_SEARCH_REGRESSOR)
                if noted.family >= 0 and not walks:
                    leaf = noted.name.copy()
    if place < 0:
        raise Error("KeyError: '" + step + "'")
    if handle > 0:
        path.append(place)
    var tail = String(rest[byte=cut + 2:])
    rest = tail^
    return handle


def member_weights32(values: List[Float64]) raises -> List[Float32]:
    """Row weights as float32, the element type every fit reads."""
    var weights = List[Float32](capacity=len(values))
    for row in range(len(values)):  # driver-loop: over the weights of one keyword
        var value = Float32(values[row])
        if value - value != 0.0:
            raise Error("ValueError: Input sample_weight contains NaN or infinity.")
        weights.append(value)
    return weights^


def _told(mut given: MetaStepWeights, var path: List[Int], values: List[Float64], n: Int) raises:
    """One keyword's weights, one a row of the fit's `n`."""
    if len(values) != n:
        raise Error("ValueError: sample_weight.shape == (" + String(len(values)) + ",), expected (" + String(n) + ",)!")
    given.columns.append(member_weights32(values))
    given.paths.append(path^)


def member_pipe_value_words(record: MemberSchemaRecord, keys: List[String], values: List[SchemaValue],
                            n: Int) raises -> List[Float64]:
    """The keywords of a fit of the Pipeline `record` over `n` rows, given as values, as the option words its member reads
    first (core/meta_words.mojo `meta_steps_words`); empty where no step is told anything. Once per such fit."""
    var given = MetaStepWeights()
    for k in range(len(keys)):  # small-loop(the keywords)
        var path = List[Int]()
        if member_pipe_fit_keyword(record, keys[k], path) == FIT_KEYWORD_TO_NOBODY or values[k].kind == SCHEMA_VALUE_NONE:
            continue  # (nobody's, or the keyword's own default)
        var kind = values[k].kind
        if kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL:
            _told(given, path^, List[Float64](length=n, fill=values[k].number), n)
            continue
        if kind != SCHEMA_VALUE_ARRAY and kind != SCHEMA_VALUE_NUMBERS:
            raise Error("TypeError: Pipeline.fit: " + keys[k] + " is one number a row of X")
        var owned = lent_owned(values[k])
        if owned.cols > 1:
            raise Error("ValueError: Sample weights must be 1D array or scalar")
        _told(given, path^, owned.numbers, n)
    return meta_steps_words(given, List[Int32]()) if given.count() > 0 else List[Float64]()


def member_pipe_array_words(record: MemberSchemaRecord, keys: List[String], views: List[MemberMatrix],
                            n: Int) raises -> List[Float64]:
    """`member_pipe_value_words` of keywords given as arrays by name."""
    var given = MetaStepWeights()
    for k in range(len(keys)):  # small-loop(the keywords)
        var path = List[Int]()
        if member_pipe_fit_keyword(record, keys[k], path) == FIT_KEYWORD_TO_NOBODY:
            continue
        if views[k].cols > 1:
            raise Error("ValueError: Sample weights must be 1D array or scalar")
        var column = List[Float64](length=max(views[k].rows, 0), fill=0.0)
        if views[k].rows == n and n > 0:  # (another count is refused below, by its number alone)
            member_convert(views[k].data, views[k].dtype & 255, max(views[k].stride, 1), Int(column.unsafe_ptr()), MEMBER_F64,
                           n, 1, False)
        _told(given, path^, column, n)
    return meta_steps_words(given, List[Int32]()) if given.count() > 0 else List[Float64]()
