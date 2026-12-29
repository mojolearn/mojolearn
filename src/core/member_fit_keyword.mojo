# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FIT KEYWORDS OF A PIPELINE'S STEPS (lanes w1001, w1034): which fit takes a keyword that a Pipeline's fit, or a
cross-validation tool's `params`, is given, and Pipeline.fit(X, y, stepname__keyword=...) as the words its member reads:
a step's row weights, the values and arrays its fit declares, of any rank and element type its schema row takes, and the
held-out rows, group ids and pairs of a gradient boosting, or a recurrent network's validation_data. Any number of steps
are given theirs, as many as are named (lane w1087: the call's views hold one step's, a further step's are told in words).
As scikit-learn 1.9.1 without metadata routing:

  an estimator                   sample_weight; from Pipeline.fit, every keyword of its fit
                                 (a cross-validation tool's `params` are one number a row: sample_weight alone)
  a Pipeline (pipeline.py        step__name: the keyword `name` of that step's fit, a step that is a Pipeline taking its own
  `_check_method_params`)        steps' (outer__inner__sample_weight); any other keyword is refused in its words
  a search (_search.py           groups, for its splitter, each fit's own rows' where the search is itself fitted fold by fold,
  `_get_routed_params_for_fit`)  and every other keyword handed to each candidate's fit and to the refit, `sample_weight` to
                                 its own scorer too. Its own fit takes them as a Pipeline's does (lane w1069), through any
                                 depth of searches and Pipelines: an array of one value a row of X is cut to each fold's
                                 train rows, any other reaches the fit whole, and pairs keep the fold's own rows
                                 (core/member_fit_handed.mojo)
  a selector (_rfe.py `fit(X, y, **fit_params)`, _from_model.py: RFE, RFECV, SelectFromModel): the keywords of its
                                 estimator's fit, which every round's fit and the final one are handed
Any other name is refused as a fit refuses a keyword it does not have.

COST: once per fit given such a keyword: a few named values a level, one pass over each keyword's weights. No state."""
from core.host_finite_scan import host_all_finite_list
from core.host_parallel import host_parallelize  # lane w1086a2: `_first_not_whole`
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_F64
from core.member_convert import member_convert
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.member_fit_handed import address_words  # AN ADDRESS IN WORDS: a sparse matrix's descriptor
from core.member_families import MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_SEQUENCE
from core.member_lent import lent_owned
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
    SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_ARRAY_SPARSE_BIT,
)
from core.member_state_entry import member_state_find_held
from core.meta_words import (
    META_PIPE_CLASSIFIER, META_PIPE_REGRESSOR, META_SEARCH_CLASSIFIER, META_SEARCH_REGRESSOR, MetaStepWeights,
    STEP_TAKES_ARRAY, STEP_TAKES_GROUPS, STEP_TAKES_VIEWS, meta_pipe_keyword_words,
)

#: Where a keyword goes (`member_fit_keyword`).
comptime FIT_KEYWORD_TO_FIT = 0      # the estimator's own sample_weight
comptime FIT_KEYWORD_TO_STEP = 1     # a step's sample_weight, at the path found
comptime FIT_KEYWORD_TO_GROUPS = 2   # the splitter of the search at the path found (empty: the estimator is that search)
comptime FIT_KEYWORD_TO_NOBODY = 3   # a step that is 'passthrough', which is not fitted
comptime FIT_KEYWORD_OWN = 4         # another keyword of a step's fit (`StepKeyword`)

#: What the fit of a step's class makes of one of its own keywords (`step_keyword_form`).
comptime STEP_KEYWORD_VALUE = 0  # a value it packs into its option words
comptime STEP_KEYWORD_ARRAY = 1  # an array it declares
comptime STEP_KEYWORD_VIEW = 2   # a gradient boosting's held-out rows, group ids or pairs; a recurrent network's held-out rows


struct StepKeyword(Copyable, Movable):
    """A keyword other than sample_weight of the fit of a Pipeline's step: its name there, the step's class (its schema
    index) and named settings, where the step stands and, from a call that gives values, the value. A step whose own fit
    hands its keywords to the estimator it holds (an RFE, a SelectFromModel; lane w1087): the class and settings are that
    estimator's, and `selector` is how many option words the step's own fit reads before those it hands on (-1: any other
    step)."""
    var key: String
    var selector: Int
    var index: Int
    var keys: List[String]
    var values: List[SchemaValue]
    var path: List[Int]
    var value: SchemaValue

    def __init__(out self):
        self.key = String("")
        self.selector = -1
        self.index = -1
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.path = List[Int]()
        self.value = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def fit_array_key(key: String) -> Bool:
    """`key` names one of the array-block params of GradientBoosting.fit, or of the HistGradientBoosting pair's fit
    (X_val, y_val, sample_weight_val; lane w520-s4a) (core/schema/gbdt.json "array_block"), or the tuple of arrays of a
    recurrent network's (validation_data: core/schema/sequence.json "variadic")."""
    return (key == "eval_set" or key == "group_id" or key == "subgroup_id" or key == "pairs" or key == "X_val"
            or key == "y_val" or key == "sample_weight_val" or key == "pairs_weight" or key == "validation_data")


def _step_selects(mut own: StepKeyword) raises:
    """A step's keyword that its class's fit does not declare but hands to the fits of the estimator it holds
    (SchemaMethod.fit_keywords_of; scikit-learn's `RFE.fit(X, y, **fit_params)`), as that estimator's: its class and the
    settings of its state. Nothing for any other. One state read a keyword.
    WHOSE STATE THAT IS (audit w1087a): the copy of the selector's estimator that the Pipeline, or the search, made at its
    construction and owns (core/member_state_ops.mojo `_meta_nested_copies`, held by `_hold_exactly` and freed with it), whose
    handle `own.values` names; so the caller may have freed both the selector and its estimator. The settings are copied
    out here, before the statement ends; nothing reads the state after it."""
    ref e = schema_estimator_ref(own.index)[]
    if member_hands_keywords(e.family, e.kind):
        return
    for i in range(len(e.methods)):  # small-loop(the class's methods)
        ref m = e.methods[i]
        if m.name != "fit" or m.fit_keywords_of < 0:
            continue
        for j in range(len(m.params)):  # small-loop(the keywords its fit reads itself)
            if m.params[j].name == own.key:
                return
        var held = 0
        for k in range(len(own.keys)):  # small-loop(the step's named settings)
            if own.keys[k] == e.params[m.fit_keywords_of].name and own.values[k].kind == SCHEMA_VALUE_ESTIMATOR:
                held = Int(own.values[k].integer)
        if held <= 0:
            return
        own.selector = m.options
        var state = member_state_find_held(held)
        own.index = state[].record.index
        own.keys = state[].record.keys.copy()
        own.values = state[].record.values.copy()
        return


def step_keyword_form(mut own: StepKeyword, mut place: Int) raises -> Int:
    """What the fit of the step's class makes of its keyword `own.key` (STEP_KEYWORD_*), `place` the array's position among
    those it declares; a keyword it does not have is refused in scikit-learn's words. A selector's is its estimator's
    (`_step_selects`): `own` is then that one's. A few names, once per keyword."""
    _step_selects(own)
    ref key = own.key
    ref e = schema_estimator_ref(own.index)[]
    for i in range(len(e.methods)):  # small-loop(the class's methods)
        ref m = e.methods[i]
        if m.name != "fit":
            continue
        for j in range(len(m.arrays)):  # small-loop(the arrays its fit declares)
            if m.arrays[j].name != key:
                continue
            place = j
            # (a tuple of arrays, a recurrent network's validation_data, is held-out rows: they go as an eval_set's do)
            if own.selector >= 0:
                # (an array beside the columns of every round's X: a selector's own fit does not take it either)
                raise Error("TypeError: a feature selector's fit does not hand " + key + " to " + e.name + ".fit")
            return STEP_KEYWORD_VIEW if m.arrays[j].variadic else STEP_KEYWORD_ARRAY
        for j in range(len(m.params)):  # small-loop(the keywords its fit reads)
            if m.params[j].name == key:
                return STEP_KEYWORD_VIEW if fit_array_key(key) else STEP_KEYWORD_VALUE
    raise Error("TypeError: " + e.name + ".fit() got an unexpected keyword argument '" + key + "'")


def member_is_pipeline(family: Int, kind: Int) -> Bool:
    """The family and META kind of a Pipeline."""
    return family == MEMBER_FAMILY_ENSEMBLE and (kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR)


def member_is_search(family: Int, kind: Int) -> Bool:
    """The family and META kind of a search."""
    return family == MEMBER_FAMILY_ENSEMBLE and (kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR)


def member_hands_keywords(family: Int, kind: Int) -> Bool:
    """The family and META kind of an estimator whose fit hands its keywords to the fits below it by the module's rules: a
    Pipeline, or (lane w1069) a search."""
    return member_is_pipeline(family, kind) or member_is_search(family, kind)


def member_fit_keyword(estimator: Int, key: String, mut path: List[Int]) raises -> Int:
    """Which fit under the state `estimator` takes the keyword `key` (`FIT_KEYWORD_*`), and the places of the steps on the
    way to it in `path`. A search is walked through to the estimator it was given, whose fit gets the keyword from it. A few
    named values an estimator, once per keyword of a call."""
    var own = StepKeyword()
    var goes = _keyword_at(estimator, key, path, own)
    if goes == FIT_KEYWORD_OWN:
        raise Error("TypeError: " + schema_estimator_ref(own.index)[].name + ".fit() got an unexpected keyword argument '"
                    + own.key + "'")
    return goes


def _keyword_at(estimator: Int, key: String, mut path: List[Int], mut own: StepKeyword) raises -> Int:
    """`member_fit_keyword`, a step's own keyword other than sample_weight answered in `own` (FIT_KEYWORD_OWN)."""
    var at = estimator
    var rest = key.copy()
    while True:  # small-loop(the estimators one inside another)
        var held = member_state_find_held(at)
        ref record = held[].record
        var kind = held[].plan.kind if held[].family == MEMBER_FAMILY_ENSEMBLE else -1
        if kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR:
            if rest == "groups":
                return FIT_KEYWORD_TO_GROUPS  # (this search's splitter's, whatever it stands in)
            var below = 0
            for i in range(len(record.keys)):  # small-loop(the search's named values)
                if record.keys[i] == "estimator" and record.values[i].kind == SCHEMA_VALUE_ESTIMATOR:
                    below = Int(record.values[i].integer)
            if below <= 0:
                raise Error("RuntimeError: mojolearn: params: the search's estimator is not known")
            at = below
            continue
        if kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR:
            var leaf = String("")
            at = _step_of(record, rest, path, leaf)
            if at <= 0:
                return FIT_KEYWORD_TO_NOBODY  # ('passthrough' or None)
            if leaf.byte_length() > 0:
                if rest != "sample_weight":
                    _step_settings(record, path[len(path) - 1], leaf, own)
                return _leaf_keyword(leaf, rest, path, own)
            continue
        if rest != "sample_weight" and own.index < 0:  # (an estimator that is itself what a tool or a search fits)
            own.index = record.index
            own.keys = record.keys.copy()
            own.values = record.values.copy()
        return _leaf_keyword(record.name, rest, path, own)


def _kept_place(record: MemberSchemaRecord, place: Int) -> Int:
    """The place, among the nested estimators the Pipeline `record` keeps (every step but 'passthrough'), of its step at
    `place` (`_step_settings` counts them so); -1: it keeps none there. A scan of the steps before it."""
    for i in range(len(record.keys)):  # small-loop(the Pipeline's named values)
        ref listed = record.values[i]
        if record.keys[i] != "steps" or listed.kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        var u = 0
        for s in range(min(place, len(listed.handles))):  # small-loop(the steps before it)
            if Int(listed.handles[s]) > 0:
                u += 1
        return u
    return -1


def _keyword_below(record: MemberSchemaRecord, u: Int, at: Int, key: String, mut path: List[Int],
                   mut own: StepKeyword) raises -> Int:
    """`_keyword_at` of the Pipeline or the search that is nested estimator `u` of `record` (a Pipeline's step, a search's
    estimator), whose state the caller gave as `at`. scikit-learn's outer estimator holds its inner estimators; a C caller
    may free its handle of the inner one once the outer is made (capi/mojolearn_core.h THREADS), and the outer keeps what
    it fits: the inner one's class and named values (`record.nested_index`, `nested_keys`, `nested_values`), whose own
    estimators are copies this state owns (core/member_state_ops.mojo `_meta_nested_copies`). So where `at` is gone the
    keyword is walked through what was kept, one level, and from the owned copy on as from any live state: the same
    step, the same class and settings as the fit fits. (The walk read the caller's state alone and refused such a keyword
    "state <n> is not a live member state".) One lookup of a live `at`, and nothing more for it."""
    var live = True
    try:
        _ = member_state_find_held(at)
    except:
        live = False
    if live:
        return _keyword_at(at, key, path, own)
    if u < 0 or u >= len(record.nested_index) or u >= len(record.nested_values) or record.nested_index[u] < 0:
        raise Error("ValueError: mojolearn: " + record.name + ".fit: " + key + " names a step of an estimator that was "
                    + "freed after " + record.name + " was made, and whose settings it did not keep; make "
                    + record.name + " again from live estimators")
    ref e = schema_estimator_ref(record.nested_index[u])[]
    ref keys = record.nested_keys[u]
    ref values = record.nested_values[u]
    var below = 0  # the state the walk goes on from: this state's own copy
    var rest = key.copy()
    if member_is_search(e.family, e.kind):
        if rest == "groups":
            return FIT_KEYWORD_TO_GROUPS  # (that search's splitter's, as `_keyword_at` answers it)
        for i in range(len(keys)):  # small-loop(the kept search's named values)
            if keys[i] == "estimator" and values[i].kind == SCHEMA_VALUE_ESTIMATOR:
                below = Int(values[i].integer)
        if below <= 0:
            raise Error("RuntimeError: mojolearn: params: the search's estimator is not known")
    else:
        var cut = rest.find("__")
        if cut < 0:
            raise Error(meta_pipe_keyword_words(rest))
        var step = String(rest[byte=0:cut])
        var place = -1
        for i in range(len(keys)):  # small-loop(the kept Pipeline's named values)
            ref listed = values[i]
            if keys[i] != "steps" or listed.kind != SCHEMA_VALUE_ESTIMATOR_LIST:
                continue
            for s in range(min(len(listed.keys), len(listed.handles))):  # small-loop(its steps)
                if listed.keys[s] == step:
                    place = s
                    below = Int(listed.handles[s])
        if place < 0:
            raise Error("KeyError: '" + step + "'")
        if below <= 0:
            return FIT_KEYWORD_TO_NOBODY  # ('passthrough' or None)
        path.append(place)
        var tail = String(rest[byte=cut + 2:])
        rest = tail^
    var kept = 0
    try:
        kept = Int(member_state_find_held(below))
    except:
        kept = 0
    if kept == 0:
        raise Error("ValueError: mojolearn: " + record.name + ".fit: " + key + " names a step whose estimator was freed "
                    + "before " + record.name + " could keep a copy of it; make " + record.name
                    + " again from live estimators")
    return _keyword_at(below, rest, path, own)


def member_pipe_fit_keyword(record: MemberSchemaRecord, key: String, mut path: List[Int],
                            mut own: StepKeyword) raises -> Int:
    """The fit under the Pipeline, or the search, whose record this is that takes the keyword `key` (`FIT_KEYWORD_*`), the
    places of the steps on the way to it in `path`; `own` what a keyword other than sample_weight is."""
    if member_is_search(schema_estimator_ref(record.index)[].family, schema_estimator_ref(record.index)[].kind):
        return _search_fit_keyword(record, key, path, own)
    var rest = key.copy()
    var leaf = String("")
    var at = _step_of(record, rest, path, leaf)
    if at <= 0:
        return FIT_KEYWORD_TO_NOBODY
    if leaf.byte_length() > 0:
        if rest != "sample_weight":
            _step_settings(record, path[len(path) - 1], leaf, own)
        return _leaf_keyword(leaf, rest, path, own)
    return _keyword_below(record, _kept_place(record, path[len(path) - 1]), at, rest, path, own)


def _search_fit_keyword(record: MemberSchemaRecord, key: String, mut path: List[Int], mut own: StepKeyword) raises -> Int:
    """`member_pipe_fit_keyword` of a search's own fit (lane w1069; scikit-learn 1.9.1 _search.py `fit(X, y, **params)`):
    every keyword but the ones that fit declares is a keyword of its candidates' fits. The estimator's own settings are
    those its construction noted, where it is neither a Pipeline nor a search: its state, which the caller may have freed,
    is then not read."""
    for i in range(len(record.keys)):  # small-loop(the search's named values)
        ref listed = record.values[i]
        if record.keys[i] != "estimator" or listed.kind != SCHEMA_VALUE_ESTIMATOR:
            continue
        var goes: Int
        var leaf = len(listed.nested) > 0 and listed.nested[0].index >= 0 and not member_hands_keywords(
            listed.nested[0].family, listed.nested[0].kind)
        if leaf:
            ref noted = listed.nested[0]
            own.index = noted.index
            if len(record.nested_index) > 0 and record.nested_index[0] == noted.index:
                own.keys = record.nested_keys[0].copy()
                own.values = record.nested_values[0].copy()
            goes = _leaf_keyword(noted.name, key, path, own)
        else:
            # (a Pipeline or a search that this search searches: through its state, or what was kept of it: `_keyword_below`)
            goes = _keyword_below(record, 0, Int(listed.integer), key, path, own)
        if goes == FIT_KEYWORD_TO_FIT or (goes == FIT_KEYWORD_TO_GROUPS and len(path) == 0):
            # (the row weights and the group ids of a search's fit are arguments of their own)
            raise Error("TypeError: " + record.name + ".fit() got an unexpected keyword argument '" + key + "'")
        return goes
    raise Error("RuntimeError: mojolearn: " + record.name + ".fit: the search's estimator is not known")


def _step_settings(record: MemberSchemaRecord, place: Int, name: String, mut own: StepKeyword) raises:
    """The class and named settings of the step at `place` of the Pipeline `record`, of class `name`, as its construction
    kept them."""
    own.index = -1
    for i in range(len(record.keys)):  # small-loop(the Pipeline's named values)
        ref listed = record.values[i]
        if record.keys[i] != "steps" or listed.kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        var u = 0  # its place among the estimators the record keeps: every step but 'passthrough'
        for s in range(min(place, len(listed.handles))):  # small-loop(the steps before it)
            if Int(listed.handles[s]) > 0:
                u += 1
        if u < len(record.nested_index) and record.nested_index[u] >= 0:
            own.index = record.nested_index[u]
            own.keys = record.nested_keys[u].copy()
            own.values = record.nested_values[u].copy()
    if own.index < 0 or schema_estimator_ref(own.index)[].name != name:
        raise Error("RuntimeError: mojolearn: Pipeline.fit: the settings of its step " + name + " are not known")


def _leaf_keyword(name: String, rest: String, path: List[Int], mut own: StepKeyword) raises -> Int:
    """The keyword `rest` of the fit of `name`, an estimator that holds no other whose fit reads keywords."""
    if rest == "sample_weight":
        return FIT_KEYWORD_TO_FIT if len(path) == 0 else FIT_KEYWORD_TO_STEP
    own.key = rest.copy()
    if own.index < 0:
        raise Error("TypeError: " + name + ".fit() got an unexpected keyword argument '" + rest + "'")
    return FIT_KEYWORD_OWN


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
    """Row weights as float32, the element type every fit reads. Rounded and tested across the host's cores (the row tasks
    of `member_convert`, then `host_all_finite_list`), as the C door's own sample_weight is; the same words as one
    `Float32(value)` a row."""
    var count = len(values)
    var weights = List[Float32](length=count, fill=Float32(0.0))
    if count > 0:
        member_convert(Int(values.unsafe_ptr()), MEMBER_F64, 1, Int(weights.unsafe_ptr()), MEMBER_F32, count, 1, False)
        if not host_all_finite_list(weights):
            raise Error("ValueError: Input sample_weight contains NaN or infinity.")
    _ = len(values)  # read through its address above
    return weights^


def member_same_path(a: List[Int], b: List[Int]) -> Bool:
    """Whether two keywords go to one step. A few compares."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(one path)
        if a[i] != b[i]:
            return False
    return True


def _told(mut given: MetaStepWeights, var path: List[Int], values: List[Float64], n: Int) raises:
    """One keyword's weights, one a row of the fit's `n`."""
    if len(values) != n:
        raise Error("ValueError: sample_weight.shape == (" + String(len(values)) + ",), expected (" + String(n) + ",)!")
    given.weigh(path^, member_weights32(values))


def _told_view(mut given: MetaStepWeights, var path: List[Int], view: MemberMatrix, n: Int) raises:
    """One keyword's weights given as an array of any element type, one a row of the fit's `n`: rounded once to float32,
    the type every fit reads, across the host's cores (`member_convert`'s row tasks), and tested there
    (`host_all_finite_list`). Lane w1086a2: before, widened to a float64 column first and narrowed from it (the same
    float32 words for every real and every integer a float64 holds)."""
    if view.rows != n:
        raise Error("ValueError: sample_weight.shape == (" + String(max(view.rows, 0)) + ",), expected (" + String(n) + ",)!")
    var weights = List[Float32](length=max(n, 0), fill=Float32(0.0))
    if n > 0:
        member_convert(view.data, view.dtype & 255, max(view.stride, 1), Int(weights.unsafe_ptr()), MEMBER_F32, n, 1, False)
        if not host_all_finite_list(weights):
            raise Error("ValueError: Input sample_weight contains NaN or infinity.")
    given.weigh(path^, weights^)


def member_groups_given(mut given: MetaStepWeights, var path: List[Int], key: String, var ids: List[Float64],
                        n: Int) raises:
    """The group ids `ids` of the keyword `key`, one a row of the fit's `n`, for the splitter of the search at `path`: whole
    numbers, as the `groups` of a search's own fit are."""
    if len(ids) != n:
        raise Error("ValueError: " + key + ".shape == (" + String(len(ids)) + ",), expected (" + String(n) + ",)!")
    var bad = _first_not_whole(ids)
    if bad >= 0:
        raise Error("TypeError: mojolearn: " + key + " are integer group ids; group " + String(bad) + " is "
                    + String(ids[bad]))
    given.give(path^, STEP_TAKES_GROUPS, ids^)


def _first_not_whole(ids: List[Float64]) -> Int:
    """The first row whose group id is no whole number that a float64 holds exactly (-1: every one is). Lane w1086a2: the
    rows are split into contiguous tasks over the host's cores, each keeps the first such row of its own, and the first
    task that has one has the row a pass in row order stops at (it was that pass: three compares a row on one thread)."""
    var n = len(ids)
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var firsts = List[Int](length=max(tasks, 1), fill=-1)
    var firsts_at = Int(firsts.unsafe_ptr())
    var ids_at = Int(ids.unsafe_ptr())

    def _rows(t: Int) {imm ids_at, imm n, imm chunk, imm firsts_at}:
        var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ids_at)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # driver-loop: over this task's group ids (once per fit given them)
            var v = src[unsafe_offset=i]
            if not (v == v) or v > 9.0e15 or v < -9.0e15 or v != Float64(Int(v)):
                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=firsts_at)[unsafe_offset=t] = i
                return

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    var first = -1
    for t in range(len(firsts)):  # small-loop(one word a task, in row order)
        if firsts[t] >= 0:
            first = firsts[t]
            break
    _ = len(firsts)  # written through `firsts_at` above
    _ = len(ids)  # read through `ids_at` above
    return first


def _array_given(mut given: MetaStepWeights, own: StepKeyword, var path: List[Int], place: Int, view: MemberMatrix,
                 var values: List[Float64]) raises:
    """An array that a step's fit declares, of `view`'s rows, columns (1: a vector) and, of rank 3, steps, as its words
    (STEP_TAKES_ARRAY; core/member_fit_handed.mojo AN ARRAY'S WORDS), of a rank and a form the step's schema row takes. A
    sparse matrix: the address of its descriptor, in two words, which the caller keeps through the fit. The words are
    `given`'s own, which every fit below reads where it keeps them (THEY GO BY VIEW there): the caller keeps `given` until
    the fit has returned. Their values are never fewer than the extents say (`StepArrays` reads that many)."""
    ref e = schema_estimator_ref(own.index)[]
    var least = 1
    var most = 1
    var dtypes = 0
    for i in range(len(e.methods)):  # small-loop(the class's methods)
        if e.methods[i].name == "fit":
            least = e.methods[i].arrays[place].rank_lo
            most = e.methods[i].arrays[place].rank_hi
            dtypes = e.methods[i].arrays[place].dtypes
    var sparse = (view.dtype & MEMBER_LAYOUT_SPARSE) != 0
    if sparse != ((dtypes & SCHEMA_ARRAY_SPARSE_BIT) != 0):
        raise Error("TypeError: " + e.name + ".fit: " + own.key + (" is a sparse matrix, which this method does not take"
                    if sparse else " is a sparse matrix (a mojolearn_sparse descriptor), not a dense array"))
    var words: List[Float64]
    if sparse:
        words = [Float64(place), Float64(view.dtype), Float64(2.0), Float64(view.rows), Float64(view.cols)]
        address_words(words, view.data)  # (lane w1087 had it in one word, exact only below 2^53)
        given.give(path^, STEP_TAKES_ARRAY, words^)
        return
    # (the recurrent networks read float32 words, sequence/sequence_member.mojo `_fa_address`; the others either)
    var dtype = MEMBER_F32 if e.family == MEMBER_FAMILY_SEQUENCE else MEMBER_F64
    var rank = 3 if view.steps > 0 else (1 if view.cols == 1 and most < 2 else 2)
    if rank > most or (rank == 3 and rank < least):
        raise Error("ValueError: " + e.name + ".fit: " + own.key + " has rank " + String(rank) + "; it takes rank "
                    + String(least) + (" .. " + String(most) if most != least else String("")))
    words = [Float64(place), Float64(dtype), Float64(rank), Float64(view.rows)]
    if rank == 3:
        words.append(Float64(view.steps))
        words.append(Float64(view.cols // view.steps))
    elif rank == 2:
        words.append(Float64(view.cols))
    words.extend(values^)
    given.give(path^, STEP_TAKES_ARRAY, words^)


def member_pipe_value_words(record: MemberSchemaRecord, keys: List[String], values: List[SchemaValue], n: Int,
                            mut given: MetaStepWeights, mut others: List[StepKeyword]) raises:
    """The keywords of a fit of the Pipeline `record` over `n` rows, given as values: the row weights and the arrays its
    steps' fits declare into `given`, which its member reads first among its option words (core/meta_words.mojo
    `meta_steps_words`), and the values they pack into `others`, for the caller to pack. Once per such fit."""
    for k in range(len(keys)):  # small-loop(the keywords)
        var path = List[Int]()
        var own = StepKeyword()
        var goes = member_pipe_fit_keyword(record, keys[k], path, own)
        if goes == FIT_KEYWORD_OWN:
            var place = 0
            var form = step_keyword_form(own, place)
            if form == STEP_KEYWORD_VALUE:
                own.path = path^
                own.value = values[k].copy()
                others.append(own^)
                continue
            if values[k].kind == SCHEMA_VALUE_NONE:
                continue
            if form == STEP_KEYWORD_VIEW:  # (an array of it left the keywords: core/member_fit_arrays.mojo)
                raise Error("TypeError: " + record.name + ".fit: " + keys[k] + " is an array, not one value")
            if values[k].kind == SCHEMA_VALUE_FLOAT or values[k].kind == SCHEMA_VALUE_INT:
                _array_given(given, own, path^, place, MemberMatrix(0, 1, 1, MEMBER_F64),
                             List[Float64](length=1, fill=values[k].number))
                continue
            if values[k].kind != SCHEMA_VALUE_ARRAY and values[k].kind != SCHEMA_VALUE_NUMBERS:
                raise Error("TypeError: " + record.name + ".fit: " + keys[k] + " is an array of numbers")
            var block = lent_owned(values[k])
            var wide = max(block.cols, 1)
            _array_given(given, own, path^, place, MemberMatrix(0, len(block.numbers) // wide, wide, MEMBER_F64),
                         block.numbers.copy())
            continue
        if goes == FIT_KEYWORD_TO_NOBODY or values[k].kind == SCHEMA_VALUE_NONE:
            continue  # (nobody's, or the keyword's own default)
        var kind = values[k].kind
        if goes == FIT_KEYWORD_TO_GROUPS:
            if kind != SCHEMA_VALUE_ARRAY and kind != SCHEMA_VALUE_NUMBERS:
                raise Error("TypeError: " + record.name + ".fit: " + keys[k] + " is one group id a row of X")
            var ids = lent_owned(values[k])
            if ids.cols > 1:
                raise Error("ValueError: " + record.name + ".fit: " + keys[k] + " must be a 1D array")
            member_groups_given(given, path^, keys[k], ids.numbers.copy(), n)
            continue
        if kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL:
            _told(given, path^, List[Float64](length=n, fill=values[k].number), n)
            continue
        if kind != SCHEMA_VALUE_ARRAY and kind != SCHEMA_VALUE_NUMBERS:
            raise Error("TypeError: " + record.name + ".fit: " + keys[k] + " is one number a row of X")
        var owned = lent_owned(values[k])
        if owned.cols > 1:
            raise Error("ValueError: Sample weights must be 1D array or scalar")
        _told(given, path^, owned.numbers, n)


struct StepViews(Copyable, Movable):
    """The held-out set, group ids and pairs a fit gives one of its steps: the `step`, their names and arrays there, and
    which keyword of the fit's `MetaStepWeights` says so (`at`)."""
    var step: StepKeyword
    var keys: List[String]
    var views: List[MemberMatrix]
    var at: Int

    def __init__(out self, var step: StepKeyword, at: Int):
        self.step = step^
        self.keys = List[String]()
        self.views = List[MemberMatrix]()
        self.at = at

    def held_out(self) -> Bool:
        """Whether held-out rows are among them."""
        for k in range(len(self.keys)):  # small-loop(the step's arrays)
            if self.keys[k] == "eval_set" or self.keys[k] == "X_val" or self.keys[k] == "validation_data":
                return True
        return False


def _rows_given(name: String, key: String, view: MemberMatrix, sequences: Bool) raises:
    """Held-out rows, group ids, pairs and row weights are dense vectors or matrices: a sparse matrix, whose address is its
    descriptor's, and an array of rank 3 (but a recurrent network's held-out `sequences`) are refused, never read as rows
    of numbers (audit w1087a: the C entry lets both through for the arrays that a step's fit declares). Two tests a
    keyword array."""
    if (view.dtype & MEMBER_LAYOUT_SPARSE) != 0:
        raise Error("TypeError: " + name + ".fit: " + key + " is a sparse matrix, which this method does not take")
    if view.steps > 0 and not sequences:
        raise Error("ValueError: " + name + ".fit: Found array with dim 3, while dim <= 2 is required: " + key)


def member_pipe_array_words(record: MemberSchemaRecord, keys: List[String], views: List[MemberMatrix], n: Int,
                            mut stepped: List[StepViews]) raises -> MetaStepWeights:
    """The keywords of a fit of the Pipeline `record` over `n` rows, given as arrays by name, as its member reads them. The
    held-out set, group ids and pairs of a gradient boosting, or the held-out rows of a recurrent network, are those of
    their step in `stepped` (core/member_fit_arrays.mojo lays them out). The answer OWNS the row weights, the group ids
    and the arrays' words that the option words made of it name (core/meta_words.mojo `meta_steps_words`: THE WEIGHTS GO
    BY VIEW, and the arrays' words): the caller keeps it until the fit has returned (core/member_fit_arrays.mojo
    `FitArraysHeld.step_given`; their buffers do not move with it). Once per such fit."""
    var given = MetaStepWeights()
    for k in range(len(keys)):  # small-loop(the keywords)
        var path = List[Int]()
        var own = StepKeyword()
        var goes = member_pipe_fit_keyword(record, keys[k], path, own)
        if goes == FIT_KEYWORD_TO_NOBODY:
            continue
        if goes == FIT_KEYWORD_OWN:
            var place = 0
            var form = step_keyword_form(own, place)
            if form == STEP_KEYWORD_VALUE:
                raise Error("TypeError: " + record.name + ".fit: " + keys[k] + " is a keyword value, not a named array")
            if form == STEP_KEYWORD_ARRAY:
                var rows = views[k].rows
                var cols = max(views[k].cols, 1)
                if (views[k].dtype & MEMBER_LAYOUT_SPARSE) != 0:
                    _array_given(given, own, path^, place, views[k], List[Float64]())
                    continue
                var block = List[Float64](length=max(rows * cols, 0), fill=0.0)
                if len(block) > 0 and (views[k].dtype & 256) != 0 and cols > 1:
                    # (a column-major array: its columns are the rows of the converter's source, its rows' words side by
                    # side in the answer; audit w1069a: it was read as if its rows lay so, and came out transposed)
                    member_convert(views[k].data, views[k].dtype & 255, rows, Int(block.unsafe_ptr()), MEMBER_F64, cols, rows,
                                   True)
                elif len(block) > 0:
                    member_convert(views[k].data, views[k].dtype & 255, max(views[k].stride, 1), Int(block.unsafe_ptr()),
                                   MEMBER_F64, rows, cols, False)
                var shaped = MemberMatrix(views[k].data, rows, cols, MEMBER_F64)
                shaped.steps = views[k].steps
                _array_given(given, own, path^, place, shaped, block^)
                continue
            _rows_given(record.name, keys[k], views[k], own.key == "validation_data")
            var s = 0
            while s < len(stepped) and not member_same_path(stepped[s].step.path, path):  # small-loop(the steps given some)
                s += 1
            if s == len(stepped):
                own.path = path.copy()
                # (X_val and its companions are keywords of their own, which a search cuts; an eval_set is a tuple)
                var apart = List[Float64](length=1 if own.key.endswith("_val") else 0, fill=1.0)
                stepped.append(StepViews(own.copy(), given.count()))
                given.give(path^, STEP_TAKES_VIEWS, apart^)
            stepped[s].keys.append(own.key.copy())
            stepped[s].views.append(views[k])
            continue
        _rows_given(record.name, keys[k], views[k], False)
        if views[k].cols > 1:
            raise Error("ValueError: " + (record.name + ".fit: " + keys[k] + " must be a 1D array"
                        if goes == FIT_KEYWORD_TO_GROUPS else String("Sample weights must be 1D array or scalar")))
        if goes != FIT_KEYWORD_TO_GROUPS:
            _told_view(given, path^, views[k], n)
            continue
        var column = List[Float64](length=max(views[k].rows, 0), fill=0.0)
        if views[k].rows == n and n > 0:  # (another count is refused below, by its number alone)
            member_convert(views[k].data, views[k].dtype & 255, max(views[k].stride, 1), Int(column.unsafe_ptr()), MEMBER_F64,
                           n, 1, False)
        member_groups_given(given, path^, keys[k], column^, n)
    return given^
