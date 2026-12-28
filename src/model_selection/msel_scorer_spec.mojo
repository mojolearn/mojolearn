# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCORER SPECIFICATION (lane P3-F8 FN-MSEL, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 1.6 "make_scorer",
3.3 `"type": "scorer"`, Q12): `make_scorer` and `get_scorer` without a Python object.

Mojolearn's `make_scorer` takes only Mojolearn's own metric functions (bindings/mojolearn/model_selection.py:1245-1248;
a Python callable is refused, bindings/msel_scorer_native_door.mojo:29-45), so a scorer is DATA: the metric's public
name, the response method (a name, or a tuple of names tried in order), the sign (greater_is_better) and the metric's
keywords. In the C library it is a SPEC state of the SPLIT family (57), kind MSEL_SCORER_SPEC_KIND, made by name
("make_scorer", core/schema/scorer.json) whose record keeps the values as given; the readers below turn it into what a
search's admission reads (lane E1c, core/meta_admit_search.mojo: a scorer row name and its `MselScorerOptions`).

  msel_scorer_spec_of_handle(handle)   the spec of a `scoring` value given as a state handle (an ESTIMATOR value), with
                                       the Python door's refusal of anything that is no scorer
                                       (`msel_scorer_fields`, bindings/msel_scorer_native_door.mojo:103-109)
  msel_scorer_spec_resolve(spec)       the scorer ROW the search runs (core/msel_scorer_run.mojo's table) and the
                                       make_scorer's options (`MselScorerOptions`: the sign flip, top_k's k, fbeta's
                                       beta, zero_division, normalize): the C form of the Python search admission's
                                       `_scorer_name` (bindings/member_ensemble_boundary_door.mojo:3690-4008) for the
                                       options listed in its module note; every other keyword is refused in words
                                       naming the owed work (never silently different)
  msel_scorer_names()                  `get_scorer_names()`: the table's names, sorted (Python's `sorted`)
  msel_named_scorer(name)              the spec `get_scorer(name)` stands for (the table row of
                                       bindings/mojolearn/model_selection.py `_scorer_table` :1272-1325)

THE NAMED TABLE below is scikit-learn 1.9's scorer table as bindings/mojolearn/model_selection.py `_scorer_table`
builds it (one body: the Python pass deletes that copy and reads this one through the C library).

No state; no Python. Cost: once per search admission or get_scorer call (a table of 55 rows, a handful of keywords).
"""
from std.builtin.sort import sort
from core.member_families import MEMBER_FAMILY_SPLIT
from core.member_state_entry import member_state_find
from core.member_schema_cache import schema_estimator_ref  # lane wiring-rows (G14 W10): make_scorer's params
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_NUMBERS, schema_value_rank,
)
from std.memory import bitcast
from core.member_lent import lent_f64_ptr, lent_len
from core.member_schema_text import schema_text_type
from core.msel_scorer_words import SCORER_WEIGHTS_EMPTY, msel_scorer_weighted
from core.member_schema_text import schema_repr_text
from core.member_schema_text import schema_float_repr  # lane verify-in-core U3: an alpha / power's printed words
from core.msel_scorer_words import MselScorerOptions, msel_scorer_code, msel_scorer_row, msel_scorer_metric_name
# lane doors-meta P2: the row kinds a make_scorer's pos_label / response reads (core/msel_scorer_run.mojo)
from core.msel_scorer_words import (  # lane seams: the table moved unchanged to core
    msel_scorer_positive, msel_scorer_ap, msel_scorer_brier,
)
from core.scorer_ignored_words import scorer_ignored_words
from core.member_route_rule import member_route_mode_refusal # lane doors-meta P2: numeric_mode's other library

#: The SPLIT family kind of the make_scorer SPEC estimator (core/schema/scorer.json "fixed" word 0; the SPLIT member
#: keeps its record as it keeps PermutationMethod's, core/split_member.mojo: SHARED NEED N-SPLIT-1 of p3-f8-RESULT.md).
comptime MSEL_SCORER_SPEC_KIND = 24
#: A response tuple travels as one TEXT, its method names joined by chr(31) (the multi-name form of spec 9.1 D5).
comptime MSEL_SCORER_TUPLE = "\x1f"
#: The dual response of 'roc_auc', 'average_precision' and 'top_k_accuracy' (model_selection.py:1283-1289).
comptime _DUAL = "decision_function\x1fpredict_proba"

comptime _NOT_SCORER = ("TypeError: Python scorer callbacks are not accepted; use a scoring string (one of "
    + "get_scorer_names()) or make_scorer over a native mojolearn metric")


struct MselScorerSpec(Copyable, Movable):
    """A make_scorer specification as its state's record holds it: the metric's public name, the response method
    (one name, or a tuple joined by MSEL_SCORER_TUPLE), the sign (+1 greater_is_better, -1 a loss) and the metric's
    keywords as given (names and values, in the caller's order)."""
    var metric: String
    var response: String
    var sign: Int
    var keys: List[String]
    var values: List[SchemaValue]
    # lane wiring-rows (parity-main G14 W10): a keyword make_scorer has no param of was given (kept by its state,
    # core/schema/scorer.json "unknown_kept"): the search refuses it in the door's words before it reads anything
    var unknown: Bool

    def __init__(out self):
        self.metric = String("")
        self.response = String("predict")
        self.sign = 1
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.unknown = False


#: Lane verify-in-core U3 (2026-12-08): `MselScorerOptions.param_word` of a make_scorer's alpha / power as resolved
#: here. The value is the scorer's own; the WORDS a refusal of it prints (`MselScorerResolved.param_text`) are the
#: caller's to place among its label words (core/msel_scorer_call.mojo places them; a search that does not leaves
#: this index, past every label word, so its refusal prints no value: core/msel_scorer_run.mojo reads a param word
#: only below the label words' count).
comptime MSEL_SCORER_PARAM_UNSHOWN = 1 << 30


struct MselScorerResolved(Movable):
    """A spec resolved for a search: the row name `msel_scorer_code` finds and the options its word group carries.
    `decision` (audit p3-f8): for a DUAL row ('roc_auc', 'average_precision', 'top_k_accuracy' and roc_auc's
    multi_class rows) the response the make_scorer named: -1 the row's tuple (the class decides, decision_function
    first), 0 predict_proba, 1 decision_function. The Python admission reads a single response within the row's tuple
    over that response (`_response_within`, bindings/member_ensemble_boundary_door.mojo:3245-3256, :3773); the lane's
    resolution let the class pick, so make_scorer(roc_auc_score, response_method='predict_proba') on a class with
    decision_function scored decision values (a silent difference).
    `param_text` (lane verify-in-core U3): the repr of a given alpha / power ("" none), the words a refusal of that
    value prints (`opts.param_word` is MSEL_SCORER_PARAM_UNSHOWN until a caller places them)."""
    var name: String
    var opts: MselScorerOptions
    var decision: Int
    var param_text: String
    # lane doors-meta D9 (the deleted door judged a make_scorer's keywords PER SCORE: `_refuse`, `_kwarg_refusal`,
    # e8b04101e1^ bindings/member_ensemble_boundary_door.mojo:3328, :3610): the words every score raises (inside the
    # score's try, so a numeric error_score replaces them), "" none; `stand_in` when no row was resolved (a keyword the
    # metric does not take): a stand-in row scores, refused before any metric runs
    var refusal: String
    var stand_in: Bool
    # lane doors-meta P2: the make_scorer's response methods (its response_method, a tuple split on chr(31)) and
    # whether they differ from the row's (`resp_mode` 1: the admission resolves them against the class as
    # scikit-learn's _check_response_method does, then the row reads that response: a regression row any response
    # (`_non_predict_response` / `resp_any`), a label or hinge row of a classifier another answer (`opts.wrong`,
    # `resp_tuple`); door :3760-3775, :3986-3998, :4463-4524)
    var responses: List[String]
    var resp_mode: Int
    # lane doors-meta P2: a pos_label other than the row's (an exact int 1) on a row that reads one (the binary label
    # rows, average_precision, brier and d2_brier: `given_pos`, door :3861-3875), read by the admission against the
    # fit's labels (door :4709-4809)
    var pos_given: Bool
    var pos: SchemaValue
    # lane doors-meta P2: average=None (the per-label values: `avg_none`) and the scorer's words (`str(scorer)`, which
    # scikit-learn's refusal of a non-number score names: door :4538-4543)
    var avg_none: Bool
    var shown: String
    # lane w1033: the make_scorer's `labels`, for a caller that asked for it (`reads_labels`); None: not given
    var labels: SchemaValue
    # audit w1073a: the warning of a keyword the metric reads past ("" none), which each fit or call that scores raises
    var ignored: String
    # audit w1073a: the make_scorer's `sample_weight`, one weight a row of every side it scores; None: not given
    var weights: SchemaValue

    def __init__(out self):
        self.weights = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        self.ignored = String("")
        self.labels = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        self.name = String("")
        self.opts = MselScorerOptions()
        self.decision = -1
        self.param_text = String("")
        self.refusal = String("")
        self.stand_in = False
        self.responses = List[String]()
        self.resp_mode = 0
        self.pos_given = False
        self.pos = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        self.avg_none = False
        self.shown = String("")


# ---------------------------------------------------------------- the named table


struct _Named(Copyable, Movable):
    """One row of `_scorer_table`: name, metric, sign, response (a tuple joined by chr(31)), at most two keywords
    (their values are texts: 'average' / 'multi_class')."""
    var name: String
    var metric: String
    var sign: Int
    var response: String
    var key1: String
    var value1: String
    var key2: String
    var value2: String

    def __init__(out self, name: String, metric: String, sign: Int, response: String):
        self.name = name.copy()
        self.metric = metric.copy()
        self.sign = sign
        self.response = response.copy()
        self.key1 = String("")
        self.value1 = String("")
        self.key2 = String("")
        self.value2 = String("")

    def __init__(out self, name: String, metric: String, sign: Int, response: String, key1: String, value1: String,
                 key2: String, value2: String):
        self.name = name.copy()
        self.metric = metric.copy()
        self.sign = sign
        self.response = response.copy()
        self.key1 = key1.copy()
        self.value1 = value1.copy()
        self.key2 = key2.copy()
        self.value2 = value2.copy()


def _named_table() -> List[_Named]:
    """bindings/mojolearn/model_selection.py `_scorer_table` (:1281-1322), row for row."""
    var t = List[_Named]()
    var p = String("predict")
    var proba = String("predict_proba")
    var dual = String(_DUAL)
    t.append(_Named("accuracy", "accuracy_score", 1, p))
    t.append(_Named("balanced_accuracy", "balanced_accuracy_score", 1, p))
    t.append(_Named("top_k_accuracy", "top_k_accuracy_score", 1, dual))
    t.append(_Named("average_precision", "average_precision_score", 1, dual))
    t.append(_Named("neg_brier_score", "brier_score_loss", -1, proba))
    t.append(_Named("f1", "f1_score", 1, p))
    t.append(_Named("neg_log_loss", "log_loss", -1, proba))
    t.append(_Named("precision", "precision_score", 1, p))
    t.append(_Named("recall", "recall_score", 1, p))
    t.append(_Named("jaccard", "jaccard_score", 1, p))
    t.append(_Named("roc_auc", "roc_auc_score", 1, dual))
    t.append(_Named("roc_auc_ovr", "roc_auc_score", 1, proba, "multi_class", "ovr", "", ""))
    t.append(_Named("roc_auc_ovo", "roc_auc_score", 1, proba, "multi_class", "ovo", "", ""))
    t.append(_Named("roc_auc_ovr_weighted", "roc_auc_score", 1, proba, "multi_class", "ovr", "average", "weighted"))
    t.append(_Named("roc_auc_ovo_weighted", "roc_auc_score", 1, proba, "multi_class", "ovo", "average", "weighted"))
    t.append(_Named("matthews_corrcoef", "matthews_corrcoef", 1, p))
    t.append(_Named("explained_variance", "explained_variance_score", 1, p))
    t.append(_Named("r2", "r2_score", 1, p))
    t.append(_Named("neg_max_error", "max_error", -1, p))
    t.append(_Named("neg_median_absolute_error", "median_absolute_error", -1, p))
    t.append(_Named("d2_log_loss_score", "d2_log_loss_score", 1, proba))
    t.append(_Named("d2_brier_score", "d2_brier_score", 1, proba))
    t.append(_Named("positive_likelihood_ratio", "positive_likelihood_ratio", 1, p))
    t.append(_Named("neg_negative_likelihood_ratio", "negative_likelihood_ratio", -1, p))
    t.append(_Named("neg_mean_absolute_error", "mean_absolute_error", -1, p))
    t.append(_Named("neg_mean_absolute_percentage_error", "mean_absolute_percentage_error", -1, p))
    t.append(_Named("neg_mean_squared_error", "mean_squared_error", -1, p))
    t.append(_Named("neg_mean_squared_log_error", "mean_squared_log_error", -1, p))
    t.append(_Named("neg_root_mean_squared_error", "root_mean_squared_error", -1, p))
    t.append(_Named("neg_root_mean_squared_log_error", "root_mean_squared_log_error", -1, p))
    t.append(_Named("neg_mean_poisson_deviance", "mean_poisson_deviance", -1, p))
    t.append(_Named("neg_mean_gamma_deviance", "mean_gamma_deviance", -1, p))
    t.append(_Named("d2_absolute_error_score", "d2_absolute_error_score", 1, p))
    t.append(_Named("adjusted_rand_score", "adjusted_rand_score", 1, p))
    t.append(_Named("rand_score", "rand_score", 1, p))
    t.append(_Named("homogeneity_score", "homogeneity_score", 1, p))
    t.append(_Named("completeness_score", "completeness_score", 1, p))
    t.append(_Named("v_measure_score", "v_measure_score", 1, p))
    t.append(_Named("mutual_info_score", "mutual_info_score", 1, p))
    t.append(_Named("adjusted_mutual_info_score", "adjusted_mutual_info_score", 1, p))
    t.append(_Named("normalized_mutual_info_score", "normalized_mutual_info_score", 1, p))
    t.append(_Named("fowlkes_mallows_score", "fowlkes_mallows_score", 1, p))
    # the averaged label rows (:1319-1322: precision, recall, f1, jaccard x macro, micro, weighted)
    var bases: List[String] = ["precision", "recall", "f1", "jaccard"]
    var metrics: List[String] = ["precision_score", "recall_score", "f1_score", "jaccard_score"]
    var averages: List[String] = ["macro", "micro", "weighted"]
    for b in range(len(bases)):  # small-loop(four averaged metrics)
        for a in range(len(averages)):  # small-loop(three averages)
            t.append(_Named(bases[b] + "_" + averages[a], metrics[b], 1, p, "average", averages[a], "", ""))
    return t^


def msel_scorer_names() -> List[String]:
    """`get_scorer_names()` (bindings/model_selection_native_door.mojo:348-349: `sorted` of the table's names)."""
    var t = _named_table()
    var names = List[String](capacity=len(t))
    for i in range(len(t)):  # small-loop(the scorer table, once per call)
        names.append(t[i].name.copy())
    sort(names)
    return names^


def msel_scorer_known(name: String) -> Bool:
    """Whether `name` is one of `get_scorer_names()`."""
    var t = _named_table()
    for i in range(len(t)):  # small-loop(the scorer table)
        if t[i].name == name:
            return True
    return False


def msel_named_scorer(name: String) raises -> MselScorerSpec:
    """The spec of `get_scorer(name)` (the table's scorer object: its metric, sign, response and keywords), refused
    for an unknown name in the door's words (bindings/msel_common_door.mojo:896-900)."""
    var t = _named_table()
    for i in range(len(t)):  # small-loop(the scorer table)
        if t[i].name != name:
            continue
        var spec = MselScorerSpec()
        spec.metric = t[i].metric.copy()
        spec.sign = t[i].sign
        spec.response = t[i].response.copy()
        if t[i].key1.byte_length() > 0:
            spec.keys.append(t[i].key1.copy())
            spec.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, t[i].value1.copy()))
        if t[i].key2.byte_length() > 0:
            spec.keys.append(t[i].key2.copy())
            spec.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, t[i].value2.copy()))
        return spec^
    raise Error(schema_repr_text(name) + " is not a valid scoring value. Use sklearn.metrics.get_scorer_names() to "
        + "get valid options.")


def msel_scorer_spec_values(spec: MselScorerSpec, mut keys: List[String], mut values: List[SchemaValue]):
    """The named values that make `spec` a make_scorer state by name (core/schema/scorer.json): score_func,
    response_method, greater_is_better, then its keywords. Once per get_scorer call."""
    keys.append(String("score_func"))
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, spec.metric.copy()))
    keys.append(String("response_method"))
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, spec.response.copy()))
    keys.append(String("greater_is_better"))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if spec.sign > 0 else 0.0, String("")))
    for i in range(len(spec.keys)):  # small-loop(the spec's keywords)
        keys.append(spec.keys[i].copy())
        values.append(spec.values[i].copy())


# ---------------------------------------------------------------- the state's spec


def _truth(v: SchemaValue) -> Bool:
    """Python's bool() of a C value (`msel_flag_truth`: None, a number, a text: its truth)."""
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() > 0
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_BOOL:
        return v.integer != 0
    if v.kind == SCHEMA_VALUE_FLOAT:
        return v.number != 0.0
    return True


def _schema_param(index: Int, key: String) -> Bool:
    """Lane wiring-rows (G14 W10): whether `key` is a param of the schema estimator `index` (make_scorer's). Once per
    named value of a spec, once per admission."""
    try:  # (the reader raises for an index outside the table: such an estimator has no param; as core/recipe_run_entry `_takes`)
        ref e = schema_estimator_ref(index)[]
        for j in range(len(e.params)):  # small-loop(make_scorer's parameters)
            if e.params[j].name == key:
                return True
    except:
        pass
    return False


def msel_scorer_spec_of_handle(handle: Int) raises -> MselScorerSpec:
    """A `scoring` value given as a state handle: a make_scorer SPEC state of this library, read from its record (the
    values as given: score_func, response_method, greater_is_better, the keywords). Anything else is refused in the
    door's words. Once per admission."""
    var entry = member_state_find(handle)
    if entry[].family != MEMBER_FAMILY_SPLIT or len(entry[].record.words) == 0 or Int(
            entry[].record.words[0]) != MSEL_SCORER_SPEC_KIND:
        raise Error(String(_NOT_SCORER))
    var spec = MselScorerSpec()
    ref keys = entry[].record.keys
    ref values = entry[].record.values
    for i in range(len(keys)):  # small-loop(the spec's named values)
        if entry[].record.index >= 0 and not _schema_param(entry[].record.index, keys[i]):
            # lane wiring-rows (parity-main G14 W10): a keyword make_scorer kept without a param of its own
            spec.unknown = True
            continue
        if keys[i] == "score_func":
            spec.metric = values[i].text.copy()
        elif keys[i] == "response_method":
            spec.response = values[i].text.copy()
        elif keys[i] == "greater_is_better":
            # `sign = 1 if msel_flag_truth(greater_is_better) else -1` (model_selection_native_door.mojo:353)
            spec.sign = 1 if _truth(values[i]) else -1
        elif keys[i] != "device":
            spec.keys.append(keys[i].copy())
            spec.values.append(values[i].copy())
    if spec.metric.byte_length() == 0:
        raise Error(String(_NOT_SCORER))
    return spec^


# ---------------------------------------------------------------- the resolution


def _takes_multioutput(metric: String) -> Bool:
    """The regression metrics whose scikit-learn function takes `multioutput` (the old door's `reg_mo` list)."""
    return (metric == "r2_score" or metric == "explained_variance_score" or metric == "mean_squared_error"
            or metric == "mean_absolute_error" or metric == "root_mean_squared_error"
            or metric == "mean_squared_log_error" or metric == "root_mean_squared_log_error"
            or metric == "mean_absolute_percentage_error" or metric == "median_absolute_error"
            or metric == "d2_absolute_error_score" or metric == "mean_pinball_loss" or metric == "d2_pinball_score")


# (lane doors-meta P2: `_owed`, the "not served through the C library yet" refusal, is gone: every option the deleted
# door read is read above, and a keyword it did not read is refused in its own words, `_unserved`)


def _no_row(metric: String) -> Error:
    """The Python admission's words for a metric with no typed scorer row (member_ensemble_boundary_door.mojo:3977)."""
    return Error("NotImplementedError: mojolearn: make_scorer(" + metric + ") is not served natively by a search: no "
        + "native scorer row computes that metric; use one of get_scorer_names()")


def _unserved(metric: String, key: String) -> Error:
    """The deleted door's words for a keyword no typed word of the metric's row carries (door :3970-3972: a make_scorer
    no table row matched reached the metric rows, whose `_metric_row_kwarg` did not take the keyword)."""
    return Error("NotImplementedError: mojolearn: make_scorer(" + metric + ", " + key + "=...) is not served natively by "
        + "a search: no native scorer row reads that option; use a scoring name, or make_scorer(" + metric
        + ") without it")


def msel_scorer_unserved(metric: String, key: String) -> Error:
    """`_unserved` for a caller that judges a keyword itself (`msel_scorer_spec_resolve`'s `reads_labels`)."""
    return _unserved(metric, key)


def msel_scorer_weights_into(given: SchemaValue, mut sels: List[Int32], mut opts: MselScorerOptions):
    """A make_scorer's `sample_weight` as the words its row reads (core/msel_scorer_words.mojo: float32 bits behind the
    selections in `sels`, their place and number in `opts`). scikit-learn hands the metric the same weights for every
    side, so each side refuses any other number of rows than theirs, in its score. Once per scorer given one per fit."""
    opts.w_from = len(sels)
    opts.w_n = lent_len(given)
    if opts.w_n == 0:
        opts.w_word = SCORER_WEIGHTS_EMPTY
    var words = lent_f64_ptr(given)
    for i in range(opts.w_n):  # native input marshaling: the caller's weights
        sels.append(bitcast[DType.int32](Float32(words[unsafe_offset=i])))


def _dual_response(spec: MselScorerSpec) -> Int:
    """A dual row's response (MselScorerResolved.decision): the row's own tuple -1, one name within it 0 / 1; any
    other response -2 (resolved against the class: `resp_mode`)."""
    if spec.response == _DUAL:
        return -1
    if spec.response == "predict_proba":
        return 0
    if spec.response == "decision_function":
        return 1
    return -2


def _value_str(v: SchemaValue) -> String:
    """Python's str() of a keyword's value, as scikit-learn's scorer repr prints it (`f", {k}={v}"`)."""
    if v.kind == SCHEMA_VALUE_NONE:
        return String("None")
    if v.kind == SCHEMA_VALUE_BOOL:
        return String("True") if v.integer != 0 else String("False")
    if v.kind == SCHEMA_VALUE_INT:
        return String(v.integer)
    if v.kind == SCHEMA_VALUE_FLOAT:
        return schema_float_repr(v.number)
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.copy()
    return schema_repr_text(v.text)


def _shown(spec: MselScorerSpec) -> String:
    """`str(scorer)`: scikit-learn 1.9's _BaseScorer.__repr__ ("make_scorer(<metric>[, greater_is_better=False],
    response_method=<repr>[, <key>=<str(value)> ...])"), the words a refusal of a scorer's non-number names (door
    :4542-4543). Once per admission of a scorer that needs them."""
    var shown = "make_scorer(" + spec.metric
    if spec.sign < 0:
        shown += ", greater_is_better=False"
    var names = spec.response.split(MSEL_SCORER_TUPLE)
    if len(names) == 1:
        shown += ", response_method=" + schema_repr_text(spec.response)
    else:
        shown += ", response_method=("
        for i in range(len(names)):  # small-loop(the response names)
            shown += ("" if i == 0 else ", ") + schema_repr_text(String(names[i]))
        shown += ")"
    for i in range(len(spec.keys)):  # small-loop(the spec's keywords)
        shown += ", " + spec.keys[i] + "=" + _value_str(spec.values[i])
    return shown + ")"


def _responses(spec: MselScorerSpec) -> List[String]:
    """The make_scorer's response method names (a tuple travels joined by chr(31))."""
    var out = List[String]()
    var names = spec.response.split(MSEL_SCORER_TUPLE)
    for i in range(len(names)):  # small-loop(the response names)
        out.append(String(names[i]))
    return out^


def _refuse(mut dst: MselScorerResolved, words: String):
    """The first refused keyword's words, raised per score (D9; door `_refuse` :3328). (Audit doors-meta: the
    parameter was named `out`, a reserved word: AGENTS.md part 6.)"""
    if dst.refusal.byte_length() == 0:
        dst.refusal = words.copy()


def msel_scorer_spec_resolve(spec: MselScorerSpec, reads_labels: Bool = False) raises -> MselScorerResolved:
    """THE ROW a search scores `spec` with (module note), in the Python admission's terms: a spec whose metric,
    response and keywords are a table row's IS that row (its sign flipped when greater_is_better differs); a metric
    with a typed metric row (`msel_scorer_metric_name`) is that row. The keywords read into the options: average and
    multi_class (they pick the row), normalize, k, zero_division, beta (fbeta_score), pos_label None or 1 (the rows'
    own), numeric_mode None. Every other keyword or value is refused in words naming the owed work. Once per
    admission.
    Lane doors-meta (P2, D9): a value the deleted door refused PER SCORE (`_refuse`) is `out.refusal`, never raised
    here; a response other than the row's is resolved by the admission (`resp_mode`); a pos_label other than 1 on a
    row that reads one is `out.pos`; zero_division NaN on precision, recall and the F scores; average=None and 'samples'; a keyword no typed word
    carries is refused in the deleted door's own words (`_unserved`).
    `reads_labels`: the caller reads `labels` itself (`out.labels`); without it the keyword is refused as those are."""
    var out = MselScorerResolved()
    out.responses = _responses(spec)
    out.shown = _shown(spec)
    if spec.unknown:
        # lane wiring-rows (parity-main G14 W10): origin/main bindings/msel_scorer_native_door.mojo:306-310, the scorer's
        # prepare refused a keyword its metric does not read, before anything else. Lane doors-meta D9: on every
        # score, through a stand-in row (door `_kwarg_refusal` :3610-3630, `kw.stand_in` :3727-3732), so a numeric
        # error_score replaces it as scikit-learn's _score does; it was raised once at the search's fit
        out.refusal = String("TypeError: native metric received an unexpected keyword argument")
        out.stand_in = True
        out.name = String("accuracy")
        return out^
    var average = String("")
    var average_none = False  # lane doors-meta P2: average=None given
    var multi = String("")
    var normalize = -1
    var beta = -1.0
    var zd_nan = False  # lane doors-meta P2: zero_division=NaN (fbeta's door takes it, `zd` 2)
    var pos_at = -1  # lane doors-meta P2: the pos_label keyword's index
    var has_alpha = False  # lane verify-in-core U3: alpha / power given (checked against the metric below)
    var has_power = False
    var ff = -1  # force_finite: -1 the row's, 0, 1
    var adjusted = -1  # balanced_accuracy_score's adjusted: -1 the row's, 0, 1
    var kappa_weights = 0  # cohen_kappa_score's weights: 0 None, 1 linear, 2 quadratic
    for i in range(len(spec.keys)):  # small-loop(the spec's keywords, once per admission)
        ref key = spec.keys[i]
        ref v = spec.values[i]
        if key == "average":
            # lane doors-meta P2: None is the per-label values (`avg_none`); another non-text value is the rows'
            # refusal (door :3386-3390, :3427), judged below by the metric
            if v.kind == SCHEMA_VALUE_TEXT:
                average = v.text.copy()
            elif v.kind == SCHEMA_VALUE_NONE:
                average_none = True
            else:
                average = String("\x00")  # no average a row takes (its words below)
        elif key == "multi_class":
            # lane doors-meta P2: a non-text multi_class is roc_auc's own (its binary arm ignores it, door :3355-3359)
            if v.kind == SCHEMA_VALUE_TEXT:
                multi = v.text.copy()
            elif spec.metric != "roc_auc_score":
                raise _unserved(spec.metric, key)
        elif key == "normalize":
            if spec.metric == "top_k_accuracy_score":
                normalize = 1 if _truth(v) else 0  # top_k's door reads its truth (`mx_truthy`, door :3844)
            elif v.kind != SCHEMA_VALUE_BOOL:
                _refuse(out, "normalize must be a bool")  # per score (door :3557-3560, :3837-3840)
            else:
                normalize = 1 if v.integer != 0 else 0
        elif key == "k":
            if v.kind == SCHEMA_VALUE_NONE and (spec.metric == "ndcg_score" or spec.metric == "dcg_score"):
                continue  # (every output: their default)
            if v.kind != SCHEMA_VALUE_INT or v.integer < 1:
                _refuse(out, "k must be a positive integer")  # per score (door :3876-3884)
            else:
                out.opts.k = Int(v.integer)
        elif key == "zero_division":
            if v.kind == SCHEMA_VALUE_TEXT and v.text == "warn":
                continue
            var zv = v.number if (v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_INT) else -1.0
            if v.kind == SCHEMA_VALUE_FLOAT and zv != zv:
                zd_nan = True  # NaN: precision, recall and the F scores take it (lane w1073; it was fbeta's alone); judged below
                continue
            if zv != 0.0 and zv != 1.0:
                raise _unserved(spec.metric, key)  # the door's metric rows read no other value (door :3898, :3970)
            out.opts.zd = Int(zv)
        elif key == "beta":
            if spec.metric == "v_measure_score":
                # lane doors-meta P2: v_measure's beta, `float(beta)` as its door reads it (door :3455-3466)
                if v.kind != SCHEMA_VALUE_FLOAT and v.kind != SCHEMA_VALUE_INT and v.kind != SCHEMA_VALUE_BOOL:
                    _refuse(out, "TypeError: float() argument must be a string or a real number, not '"
                        + ("NoneType" if v.kind == SCHEMA_VALUE_NONE else "str") + "'")
                    continue
                out.opts.param = v.number if v.kind == SCHEMA_VALUE_FLOAT else Float64(v.integer)
                out.opts.param_word = MSEL_SCORER_PARAM_UNSHOWN
                out.param_text = _value_str(v)
                continue
            if v.kind != SCHEMA_VALUE_FLOAT and v.kind != SCHEMA_VALUE_INT:
                _refuse(out, "beta should be >=0 in the F-beta score")  # per score (door :3811-3818)
                beta = 1.0
                continue
            beta = v.number if v.kind == SCHEMA_VALUE_FLOAT else Float64(v.integer)
            if not (beta >= 0.0):
                _refuse(out, "beta should be >=0 in the F-beta score")
                beta = 1.0
        elif key == "pos_label":
            pos_at = i  # judged below, once the row is known (door :3861-3875)
        elif key == "numeric_mode":
            # lane doors-meta P2 (door `_mode_word` :3633-3650): None or this library's mode is the row's; the other
            # mode is answered by the library of that mode (one library per column and mode: its route's words); any
            # other value is the door's refusal, per score
            if v.kind == SCHEMA_VALUE_NONE:
                continue
            var clean = String(v.text.strip()).lower() if v.kind == SCHEMA_VALUE_TEXT else String("")
            if clean != "fast" and clean != "identical":
                _refuse(out, "ValueError: numeric_mode must be 'fast' or 'identical'")
                continue
            var elsewhere = member_route_mode_refusal(1 if clean == "identical" else 0)
            if elsewhere.byte_length() > 0:
                raise Error(elsewhere)
        elif key == "alpha" or key == "power":
            # lane verify-in-core U3 (2026-12-08): the regression metrics' alpha (mean_pinball_loss, d2_pinball_score)
            # and power (mean_tweedie_deviance, d2_tweedie_score), the rows' `param` (core/msel_scorer_run.mojo
            # `msel_scorer_row`: REG_PINBALL / REG_D2_PINBALL / REG_TWEEDIE / REG_D2_TWEEDIE take it; the metric's own
            # program checks its range in the metric's words). Was refused here as owed, so make_scorer(
            # mean_pinball_loss, alpha=0.3) reached neither a search nor a scorer call.
            if v.kind == SCHEMA_VALUE_NONE:
                continue  # None: the metric's default
            if v.kind != SCHEMA_VALUE_FLOAT and v.kind != SCHEMA_VALUE_INT:
                # lane doors-meta D9: the door's words per score (`_check_alpha` / `_tweedie_power`, door :3536-3550)
                _refuse(out, String("alpha must be a real number in [0, 1]") if key == "alpha" else String(
                    "power must be a real number"))
                continue
            if key == "alpha":
                has_alpha = True
            else:
                has_power = True
            out.opts.param = v.number
            out.opts.param_word = MSEL_SCORER_PARAM_UNSHOWN
            out.param_text = schema_float_repr(v.number) if v.kind == SCHEMA_VALUE_FLOAT else String(v.integer)
        elif key == "force_finite" or key == "adjusted":
            # audit fix-trees-meta F (smoke 2afcec3334 identity.public-scorer-factories.r2_raw / balanced_adjusted):
            # r2_score / explained_variance_score's force_finite and balanced_accuracy_score's adjusted, which the
            # search's scorer row already runs (model_selection/msel_scorer_run.mojo `msel_scorer_row`: `ff`, `flag`;
            # lane mf-score8) and only this admission refused as owed
            # lane doors-meta P2: the deleted door read both by their truth (`bool(force_finite)`, `mx_truthy(adjusted)`,
            # door :3532-3534, :3563-3565); the C reading refused any value that was no bool
            if key == "force_finite":
                ff = 1 if _truth(v) else 0
            else:
                adjusted = 1 if _truth(v) else 0
        elif key == "weights":
            # audit fix-trees-meta F (identity.public-scorer-factories.kappa): cohen_kappa_score's weights, the row's
            # `wmode` (0 None, 1 'linear', 2 'quadratic': metrics/metrics_cls_entry.mojo word 6)
            if v.kind == SCHEMA_VALUE_NONE:
                continue
            if v.kind == SCHEMA_VALUE_TEXT and v.text == "linear":
                kappa_weights = 1
            elif v.kind == SCHEMA_VALUE_TEXT and v.text == "quadratic":
                kappa_weights = 2
            else:
                # lane doors-meta D9: the door's words, per score (door :3588-3589)
                _refuse(out, "ValueError: weights must be None, 'linear' or 'quadratic'")
        elif key == "multioutput":
            # lane smoke-rest (smoke 17b5d89640 identity.public-scorer-factories.r2_raw): a regression metric's
            # multioutput, the search row's `mo` (model_selection/msel_scorer_run.mojo `msel_scorer_row`: lane
            # mf-score8 runs it; a single output's 'raw_values' is that output's number, several are refused there in
            # scikit-learn's words), read as the old door read it (838ad63a2e bindings/member_ensemble_boundary_door.mojo
            # `_metric_row_kwarg` :3504-3527): None the default, the allowed strings ('variance_weighted' only for r2 /
            # explained variance), custom weights refused. Was refused here as owed. Once per admission
            if not _takes_multioutput(spec.metric):
                raise _unserved(spec.metric, key)
            if v.kind == SCHEMA_VALUE_NONE:
                continue
            var variance = spec.metric == "r2_score" or spec.metric == "explained_variance_score"
            if v.kind == SCHEMA_VALUE_TEXT and v.text == "uniform_average":
                out.opts.mo = 0
            elif v.kind == SCHEMA_VALUE_TEXT and v.text == "raw_values":
                out.opts.mo = 1
            elif v.kind == SCHEMA_VALUE_TEXT and v.text == "variance_weighted" and variance:
                out.opts.mo = 2
            elif v.kind == SCHEMA_VALUE_TEXT:
                # lane doors-meta D9: per score, as the door's `kw.refuse_text` (door :3519-3523)
                var allowed = (String("('raw_values', 'uniform_average', 'variance_weighted')") if variance
                               else String("('raw_values', 'uniform_average')"))
                _refuse(out, "ValueError: Allowed 'multioutput' string values are " + allowed
                        + ". You provided multioutput=" + schema_repr_text(v.text))
            else:
                _refuse(out, "ValueError: Custom weights are useful only in multi-output cases.")  # door :3525-3530
        elif key == "scale_by_half" and spec.metric == "brier_score_loss":
            # lane w1073: the row's flag word (-1 'auto', 0, 1), which no admission wrote
            if v.kind == SCHEMA_VALUE_TEXT and v.text == "auto":
                continue
            if v.kind != SCHEMA_VALUE_BOOL:
                _refuse(out, "ValueError: The 'scale_by_half' parameter of brier_score_loss must be a bool or a str among "
                        + "{'auto'}. Got " + _value_str(v) + " instead.")
            else:
                out.opts.flag = 1 if v.integer != 0 else 0
        elif key == "replace_undefined_by" and spec.metric == "cohen_kappa_score":
            # lane w1073: the row's `param`, answered where kappa has no value
            var by = v.number if v.kind == SCHEMA_VALUE_FLOAT else Float64(v.integer)
            if (v.kind != SCHEMA_VALUE_FLOAT and v.kind != SCHEMA_VALUE_INT) or by < -1.0 or by > 1.0:
                _refuse(out, "ValueError: The 'replace_undefined_by' parameter of cohen_kappa_score must be nan or a float in "
                        + "the range [-1.0, 1.0]. Got " + _value_str(v) + " instead.")
            else:
                out.opts.param = by
                out.opts.param_word = MSEL_SCORER_PARAM_UNSHOWN
                out.param_text = _value_str(v)
        elif key == "labels" and reads_labels:
            # (lane w1033: a caller that places them among its targets' classes, model_selection/msel_scorer_call.mojo; every
            # other caller's refusal is below)
            out.labels = v.copy()
        elif key == "sample_weight":
            # (audit w1073a: it was refused, though every weighted row reads the words: `msel_scorer_weights_into`)
            if v.kind == SCHEMA_VALUE_NONE:
                continue
            if v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY:
                if schema_value_rank(v) > 1:
                    _refuse(out, "ValueError: Sample weights must be 1D array or scalar")
                else:
                    out.weights = v.copy()
            else:
                _refuse(out, "TypeError: Expected sequence or array-like, got <class '" + schema_text_type(v) + "'>")
        else:
            raise _unserved(spec.metric, key)
    # each option only on the metric that reads it (the row refuses any other in RuntimeError words)
    if ff >= 0:
        if spec.metric != "r2_score" and spec.metric != "explained_variance_score":
            raise Error("TypeError: " + spec.metric + "() got an unexpected keyword argument 'force_finite'")
        out.opts.ff = ff
    if adjusted >= 0:
        if spec.metric != "balanced_accuracy_score":
            raise Error("TypeError: " + spec.metric + "() got an unexpected keyword argument 'adjusted'")
        out.opts.flag = adjusted
    if kappa_weights != 0:
        if spec.metric != "cohen_kappa_score":
            raise Error("TypeError: " + spec.metric + "() got an unexpected keyword argument 'weights'")
        out.opts.wmode = kappa_weights
    var m = spec.metric.copy()
    var name = String("")
    var wanted = String("predict")  # lane doors-meta P2: the row's own response (the spec's is compared below)
    var dual_metric = False
    if m == "precision_score" or m == "recall_score" or m == "f1_score" or m == "jaccard_score" or m == "fbeta_score":
        var base = String("precision")
        if m == "recall_score":
            base = String("recall")
        elif m == "f1_score":
            base = String("f1")
        elif m == "jaccard_score":
            base = String("jaccard")
        if m == "fbeta_score":
            if beta < 0.0:
                # the call's TypeError, per score (door :3902-3906)
                _refuse(out, "TypeError: fbeta_score() missing 1 required keyword-only argument: 'beta'")
                beta = 1.0
            base = String("f1")
            out.opts.beta = beta
        elif beta >= 0.0:
            raise _unserved(m, "beta")
        if zd_nan:
            if m == "jaccard_score":
                # (scikit-learn's jaccard_score alone takes no NaN)
                _refuse(out, "ValueError: The 'zero_division' parameter of jaccard_score must be a float among {0, 1} or a str "
                        + "among {'warn'}. Got nan instead.")
            else:
                out.opts.zd = 2  # the rows' own word for it (metrics/mcls_classify_run.mojo McEpi)
        if average_none:
            # lane doors-meta P2: average=None on an averaged label row: the per-label values (`avg_none`, door
            # :3852-3857; the first averaged row of the table, the macro one, is the row it matched)
            name = base + "_macro"
            out.avg_none = True
        elif average.byte_length() == 0 or average == "binary":
            name = base
        elif average == "micro" or average == "macro" or average == "weighted":
            name = base + "_" + average
        elif average == "samples":
            name = base + "_macro"
            out.opts.samples = True  # refused per score in the door's words (door :3858-3860)
        else:
            raise _unserved(m, "average")
    elif m == "roc_auc_score":
        dual_metric = True
        var dual = _dual_response(spec)
        var proba = dual == 0
        if average == "\x00":
            _refuse(out, "average has to be one of (None, 'micro', 'macro', 'weighted', 'samples')")
            average = String("")
        var avg = String("macro") if average.byte_length() == 0 else average.copy()
        if multi.byte_length() == 0 or multi == "raise" or (multi != "ovr" and multi != "ovo"):
            # (any other multi_class is the binary row's own: its door ignores it there, door :3355-3359)
            # the binary arm validates the average and ignores it (door :3382-3391); the outputs of multilabel targets are
            # averaged by it (lane w1001: the flag word, average_precision's codes; it was dropped, and a search over a
            # classifier of several outputs scored every average as 'macro')
            if average_none:
                out.opts.flag = 3
            elif avg == "weighted":
                out.opts.flag = 1
            elif avg == "micro":
                out.opts.flag = 2
            elif avg == "samples":
                out.opts.flag = 4
            elif avg != "macro":
                _refuse(out, "average has to be one of (None, 'micro', 'macro', 'weighted', 'samples')")
            name = String("roc_auc")
            out.decision = dual
        elif average_none:
            # lane doors-meta P2 (door `_multi_class_row` :3304-3309): one-vs-rest's per-class values; one-vs-one has
            # none, refused per score in scikit-learn's words
            if multi == "ovr":
                name = String("roc_auc(multi_class='ovr', average=None)")
                out.avg_none = True
                out.decision = dual
            else:
                name = String("roc_auc(multi_class='ovo')")
                out.decision = dual
                _refuse(out, "NotImplementedError: average=None is not implemented for multi_class='ovo'.")
        else:
            if proba and avg == "macro":
                name = "roc_auc_" + multi  # a predict_proba row: nothing for the class to pick
            elif proba and avg == "weighted":
                name = "roc_auc_" + multi + "_weighted"
            elif avg == "macro":
                name = "roc_auc(multi_class='" + multi + "')"
                out.decision = dual
            elif avg == "weighted":
                name = "roc_auc(multi_class='" + multi + "', average='weighted')"
                out.decision = dual
            elif multi == "ovr" and avg == "micro":
                name = String("roc_auc(multi_class='ovr', average='micro')")
                out.decision = dual
            else:
                name = "roc_auc(multi_class='" + multi + "')"
                out.decision = dual
                if avg == "samples":
                    out.opts.flag = 4
                elif avg == "micro":
                    out.opts.flag = 2
                else:
                    _refuse(out, "average has to be one of (None, 'micro', 'macro', 'weighted', 'samples')")
                # (an average no multiclass problem takes: the targets of a side decide, as in scikit-learn: several classes
                # refuse it, metrics/msel_scorer_run.mojo; multilabel targets are averaged by it; two classes read none)
    elif m == "average_precision_score":
        dual_metric = True
        out.decision = _dual_response(spec)
        name = String("average_precision")
        # lane doors-meta P2: average_precision's average as its door reads it (door :3412-3428): macro the row's,
        # weighted / micro / samples a flag word, None the per-class values, anything else refused per score
        if average_none:
            out.opts.flag = 3
            out.avg_none = True
        elif average == "weighted":
            out.opts.flag = 1
        elif average == "micro":
            out.opts.flag = 2
        elif average == "samples":
            out.opts.flag = 4
        elif average.byte_length() > 0 and average != "macro":
            _refuse(out, "average has to be one of (None, 'micro', 'macro', 'weighted', 'samples')")
        average = String("")  # read here (the check below is for the metrics that take no average)
    elif m == "top_k_accuracy_score":
        dual_metric = True
        out.decision = _dual_response(spec)
        name = String("top_k_accuracy")
        if normalize == 0:
            out.opts.flag = 0
    elif m == "brier_score_loss" or m == "log_loss" or m == "d2_log_loss_score" or m == "d2_brier_score":
        wanted = String("predict_proba")
        if m == "brier_score_loss":
            name = String("neg_brier_score")
        elif m == "log_loss":
            name = String("neg_log_loss")
            if normalize == 0:
                out.opts.flag = 0
        else:
            name = m.copy()
    elif m == "hinge_loss":
        wanted = String("decision_function")
        name = m.copy()
    else:
        name = msel_scorer_metric_name(m, normalize != 0)
        if name.byte_length() == 0:
            name = m.copy()  # the clustering rows carry the metric's own name (model_selection.py:1312-1317)
    if dual_metric and out.decision == -2:
        # a response outside the dual row's tuple (make_scorer(roc_auc_score)'s own 'predict' among them): resolved
        # against the class as any other metric's is (metrics/msel_scorer_other.mojo scores it)
        out.decision = -1
        out.resp_mode = 1
    if average_none and not out.avg_none and m != "roc_auc_score":
        raise _unserved(m, "average")
    if average == "\x00":
        raise _unserved(m, "average")
    if (average.byte_length() > 0 and m != "precision_score" and m != "recall_score" and m != "f1_score"
            and m != "jaccard_score" and m != "fbeta_score" and m != "roc_auc_score"):
        raise _unserved(m, "average")
    if multi.byte_length() > 0 and m != "roc_auc_score":
        raise _unserved(m, "multi_class")
    if out.opts.k > 0 and m != "top_k_accuracy_score" and m != "ndcg_score" and m != "dcg_score":
        raise _unserved(m, "k")
    if normalize >= 0 and m != "accuracy_score" and m != "zero_one_loss" and m != "log_loss" and (
            m != "top_k_accuracy_score"):
        raise _unserved(m, "normalize")
    if (out.opts.zd >= 0 or zd_nan) and not (m == "precision_score" or m == "recall_score" or m == "f1_score"
                                             or m == "jaccard_score" or m == "fbeta_score"):
        raise _unserved(m, "zero_division")
    # lane verify-in-core U3: alpha and power belong to the metrics that take them (one of each at most)
    if has_alpha and (has_power or (m != "mean_pinball_loss" and m != "d2_pinball_score")):
        raise _unserved(m, "alpha")
    if has_power and m != "mean_tweedie_deviance" and m != "d2_tweedie_score":
        raise _unserved(m, "power")
    var code = msel_scorer_code(name, True)
    if code < 0:
        code = msel_scorer_code(name, False)
    if code < 0:
        raise _no_row(m)
    var row = msel_scorer_row(code)
    if out.weights.kind != SCHEMA_VALUE_NONE and not msel_scorer_weighted(row):
        _refuse(out, "TypeError: " + m + "() got an unexpected keyword argument 'sample_weight'")
        out.weights = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    # lane doors-meta P2: A RESPONSE OTHER THAN THE ROW'S (the door's `_response_within` / `_non_predict_response` /
    # `resp_tuple`, :3760-3775, :3986-3998): a dual row's own tuple or one name in it is the row's (`decision`); any
    # other response is resolved by the admission against the class
    if not dual_metric and spec.response != wanted:
        out.resp_mode = 1
    # lane doors-meta P2: A POS_LABEL (door :3861-3875): an exact int 1 is every row's own; on a row that reads one (a
    # binary label row, average_precision, brier, d2_brier) any other value (None included) is the given pos_label
    # the admission reads against the fit's labels; on an averaged row it is ignored, with scikit-learn's warning
    # (`out.ignored`, core/scorer_ignored_words.mojo), and any other metric has no such keyword
    if pos_at >= 0:
        ref pv = spec.values[pos_at]
        var own = pv.kind == SCHEMA_VALUE_INT and pv.integer == 1
        if not own:
            if (msel_scorer_positive(row) or msel_scorer_ap(row) or msel_scorer_brier(row)
                    or m == "d2_brier_score"):
                out.pos_given = True
                out.pos = pv.copy()
            elif (m == "precision_score" or m == "recall_score" or m == "f1_score" or m == "fbeta_score"
                  or m == "jaccard_score"):
                out.ignored = scorer_ignored_words(m, spec.keys, spec.values)  # (an averaged one: scikit-learn warns)
            elif pv.kind != SCHEMA_VALUE_NONE:
                raise _unserved(m, "pos_label")
    # the row's sign is its get_scorer sign (+1 for a metric row); a make_scorer whose sign differs flips it
    # (member_ensemble_boundary_door.mojo:3906-3907, :4000-4001)
    out.opts.flip = Int(row.sign) != spec.sign
    out.name = name^
    return out^
