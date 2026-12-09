# SPDX-License-Identifier: Apache-2.0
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
from core.member_state_table import member_state_find
from core.member_schema_cache import schema_estimator_ref  # lane wiring-rows (G14 W10): make_scorer's params
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
)
from core.member_schema_text import schema_repr_text
from core.member_schema_text import schema_float_repr  # lane verify-in-core U3: an alpha / power's printed words
from model_selection.msel_scorer_run import MselScorerOptions, msel_scorer_code, msel_scorer_row, msel_scorer_metric_name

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

    def __init__(out self):
        self.name = String("")
        self.opts = MselScorerOptions()
        self.decision = -1
        self.param_text = String("")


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


def _owed(spec: MselScorerSpec, what: String) -> Error:
    return Error("NotImplementedError: mojolearn core C API: make_scorer(" + spec.metric + ", " + what + ") is not "
        + "served through the C library yet (owed: the Python search admission's typed reading of that option, "
        + "bindings/member_ensemble_boundary_door.mojo `_scorer_name` :3690-4008, into core/msel_scorer_spec.mojo "
        + "`msel_scorer_spec_resolve`); use a scoring name, or make_scorer(" + spec.metric + ") without it")


def _no_row(metric: String) -> Error:
    """The Python admission's words for a metric with no typed scorer row (member_ensemble_boundary_door.mojo:3977)."""
    return Error("NotImplementedError: mojolearn: make_scorer(" + metric + ") is not served natively by a search: no "
        + "native scorer row computes that metric; use one of get_scorer_names()")


def _want_response(spec: MselScorerSpec, wanted: String) raises:
    """The spec's response is the row's (a make_scorer over another response is owed: `_non_predict_response`,
    `resp_tuple`, `_response_within` of the Python admission)."""
    if spec.response != wanted:
        raise _owed(spec, "response_method=" + schema_repr_text(spec.response.replace(MSEL_SCORER_TUPLE, ", ")))


def _dual_response(spec: MselScorerSpec) raises -> Int:
    """A dual row's response (MselScorerResolved.decision): the row's own tuple -1, one name within it 0 / 1; any
    other response is owed (the Python admission answers "" there: its door scores it)."""
    if spec.response == _DUAL:
        return -1
    if spec.response == "predict_proba":
        return 0
    if spec.response == "decision_function":
        return 1
    raise _owed(spec, "response_method=" + schema_repr_text(spec.response.replace(MSEL_SCORER_TUPLE, ", ")))


def _text_value(spec: MselScorerSpec, key: String, v: SchemaValue) raises -> String:
    if v.kind != SCHEMA_VALUE_TEXT:
        raise _owed(spec, key + "=<a " + ("None" if v.kind == SCHEMA_VALUE_NONE else "non-text") + " value>")
    return v.text.copy()


def msel_scorer_spec_resolve(spec: MselScorerSpec) raises -> MselScorerResolved:
    """THE ROW a search scores `spec` with (module note), in the Python admission's terms: a spec whose metric,
    response and keywords are a table row's IS that row (its sign flipped when greater_is_better differs); a metric
    with a typed metric row (`msel_scorer_metric_name`) is that row. The keywords read into the options: average and
    multi_class (they pick the row), normalize, k, zero_division, beta (fbeta_score), pos_label None or 1 (the rows'
    own), numeric_mode None. Every other keyword or value is refused in words naming the owed work. Once per
    admission."""
    if spec.unknown:
        # lane wiring-rows (parity-main G14 W10): origin/main bindings/msel_scorer_native_door.mojo:306-310, the scorer's
        # prepare refused a keyword its metric does not read, before anything else
        raise Error("TypeError: native metric received an unexpected keyword argument")
    var out = MselScorerResolved()
    var average = String("")
    var multi = String("")
    var normalize = -1
    var beta = -1.0
    var has_alpha = False  # lane verify-in-core U3: alpha / power given (checked against the metric below)
    var has_power = False
    var ff = -1  # force_finite: -1 the row's, 0, 1
    var adjusted = -1  # balanced_accuracy_score's adjusted: -1 the row's, 0, 1
    var kappa_weights = 0  # cohen_kappa_score's weights: 0 None, 1 linear, 2 quadratic
    for i in range(len(spec.keys)):  # small-loop(the spec's keywords, once per admission)
        ref key = spec.keys[i]
        ref v = spec.values[i]
        if key == "average":
            average = _text_value(spec, key, v)
        elif key == "multi_class":
            multi = _text_value(spec, key, v)
        elif key == "normalize":
            if v.kind != SCHEMA_VALUE_BOOL:
                raise Error("normalize must be a bool")
            normalize = 1 if v.integer != 0 else 0
        elif key == "k":
            if v.kind != SCHEMA_VALUE_INT or v.integer < 1:
                raise Error("k must be a positive integer")
            out.opts.k = Int(v.integer)
        elif key == "zero_division":
            if v.kind == SCHEMA_VALUE_TEXT and v.text == "warn":
                continue
            var zv = v.number if (v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_INT) else -1.0
            if zv != 0.0 and zv != 1.0:
                raise _owed(spec, "zero_division=<other than 'warn', 0 or 1>")
            out.opts.zd = Int(zv)
        elif key == "beta":
            if v.kind != SCHEMA_VALUE_FLOAT and v.kind != SCHEMA_VALUE_INT:
                raise Error("beta should be >=0 in the F-beta score")
            beta = v.number
            if not (beta >= 0.0):
                raise Error("beta should be >=0 in the F-beta score")
        elif key == "pos_label":
            if not (v.kind == SCHEMA_VALUE_NONE or (v.kind == SCHEMA_VALUE_INT and v.integer == 1)):
                raise _owed(spec, "pos_label=<a label other than None or 1>")
        elif key == "numeric_mode":
            if v.kind != SCHEMA_VALUE_NONE:
                raise _owed(spec, "numeric_mode=<a mode>")
        elif key == "alpha" or key == "power":
            # lane verify-in-core U3 (2026-12-08): the regression metrics' alpha (mean_pinball_loss, d2_pinball_score)
            # and power (mean_tweedie_deviance, d2_tweedie_score), the rows' `param` (core/msel_scorer_run.mojo
            # `msel_scorer_row`: REG_PINBALL / REG_D2_PINBALL / REG_TWEEDIE / REG_D2_TWEEDIE take it; the metric's own
            # program checks its range in the metric's words). Was refused here as owed, so make_scorer(
            # mean_pinball_loss, alpha=0.3) reached neither a search nor a scorer call.
            if v.kind == SCHEMA_VALUE_NONE:
                continue  # None: the metric's default
            if v.kind != SCHEMA_VALUE_FLOAT and v.kind != SCHEMA_VALUE_INT:
                raise _owed(spec, key + "=<a value that is no number>")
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
            if v.kind != SCHEMA_VALUE_BOOL:
                raise Error("TypeError: " + key + " must be a bool, got " + schema_repr_text(v.text))
            if key == "force_finite":
                ff = 1 if v.integer != 0 else 0
            else:
                adjusted = 1 if v.integer != 0 else 0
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
                raise Error("ValueError: Unknown kappa weighting type.")
        elif key == "multioutput":
            # lane smoke-rest (smoke 17b5d89640 identity.public-scorer-factories.r2_raw): a regression metric's
            # multioutput, the search row's `mo` (model_selection/msel_scorer_run.mojo `msel_scorer_row`: lane
            # mf-score8 runs it; a single output's 'raw_values' is that output's number, several are refused there in
            # scikit-learn's words), read as the old door read it (838ad63a2e bindings/member_ensemble_boundary_door.mojo
            # `_metric_row_kwarg` :3504-3527): None the default, the allowed strings ('variance_weighted' only for r2 /
            # explained variance), custom weights refused. Was refused here as owed. Once per admission
            if not _takes_multioutput(spec.metric):
                raise _owed(spec, key + "=...")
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
                var allowed = (String("('raw_values', 'uniform_average', 'variance_weighted')") if variance
                               else String("('raw_values', 'uniform_average')"))
                raise Error("ValueError: Allowed 'multioutput' string values are " + allowed
                            + ". You provided multioutput=" + schema_repr_text(v.text))
            else:
                raise Error("ValueError: Custom weights are useful only in multi-output cases.")
        else:
            raise _owed(spec, key + "=...")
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
    if m == "precision_score" or m == "recall_score" or m == "f1_score" or m == "jaccard_score" or m == "fbeta_score":
        _want_response(spec, "predict")
        var base = String("precision")
        if m == "recall_score":
            base = String("recall")
        elif m == "f1_score":
            base = String("f1")
        elif m == "jaccard_score":
            base = String("jaccard")
        if m == "fbeta_score":
            if beta < 0.0:
                raise Error("TypeError: fbeta_score() missing 1 required keyword-only argument: 'beta'")
            base = String("f1")
            out.opts.beta = beta
        elif beta >= 0.0:
            raise _owed(spec, "beta=...")
        if average.byte_length() == 0 or average == "binary":
            name = base
        elif average == "micro" or average == "macro" or average == "weighted":
            name = base + "_" + average
        else:
            raise _owed(spec, "average=" + schema_repr_text(average))
    elif m == "roc_auc_score":
        var dual = _dual_response(spec)
        var proba = dual == 0
        var avg = String("macro") if average.byte_length() == 0 else average.copy()
        if multi.byte_length() == 0 or multi == "raise":
            if avg != "macro":
                raise _owed(spec, "average=" + schema_repr_text(avg))
            name = String("roc_auc")
            out.decision = dual
        elif multi == "ovr" or multi == "ovo":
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
                raise _owed(spec, "average=" + schema_repr_text(avg))
        else:
            raise _owed(spec, "multi_class=" + schema_repr_text(multi))
    elif m == "average_precision_score":
        out.decision = _dual_response(spec)
        name = String("average_precision")
    elif m == "top_k_accuracy_score":
        out.decision = _dual_response(spec)
        name = String("top_k_accuracy")
        if normalize == 0:
            out.opts.flag = 0
    elif m == "brier_score_loss" or m == "log_loss" or m == "d2_log_loss_score" or m == "d2_brier_score":
        _want_response(spec, "predict_proba")
        if m == "brier_score_loss":
            name = String("neg_brier_score")
        elif m == "log_loss":
            name = String("neg_log_loss")
            if normalize == 0:
                out.opts.flag = 0
        else:
            name = m.copy()
    elif m == "hinge_loss":
        _want_response(spec, "decision_function")
        name = m.copy()
    else:
        _want_response(spec, "predict")
        name = msel_scorer_metric_name(m, normalize != 0)
        if name.byte_length() == 0:
            name = m.copy()  # the clustering rows carry the metric's own name (model_selection.py:1312-1317)
    if (average.byte_length() > 0 and m != "precision_score" and m != "recall_score" and m != "f1_score"
            and m != "jaccard_score" and m != "fbeta_score" and m != "roc_auc_score"):
        raise _owed(spec, "average=...")
    if multi.byte_length() > 0 and m != "roc_auc_score":
        raise _owed(spec, "multi_class=...")
    if out.opts.k > 0 and m != "top_k_accuracy_score":
        raise _owed(spec, "k=...")
    if normalize >= 0 and m != "accuracy_score" and m != "zero_one_loss" and m != "log_loss" and (
            m != "top_k_accuracy_score"):
        raise _owed(spec, "normalize=...")
    if out.opts.zd >= 0 and not (m == "precision_score" or m == "recall_score" or m == "f1_score"
                                 or m == "jaccard_score" or m == "fbeta_score"):
        raise _owed(spec, "zero_division=...")
    # lane verify-in-core U3: alpha and power belong to the metrics that take them (one of each at most)
    if has_alpha and (has_power or (m != "mean_pinball_loss" and m != "d2_pinball_score")):
        raise _owed(spec, "alpha=...")
    if has_power and m != "mean_tweedie_deviance" and m != "d2_tweedie_score":
        raise _owed(spec, "power=...")
    var code = msel_scorer_code(name, True)
    if code < 0:
        code = msel_scorer_code(name, False)
    if code < 0:
        raise _no_row(m)
    # the row's sign is its get_scorer sign (+1 for a metric row); a make_scorer whose sign differs flips it
    # (member_ensemble_boundary_door.mojo:3906-3907, :4000-4001)
    out.opts.flip = Int(msel_scorer_row(code).sign) != spec.sign
    out.name = name^
    return out^
