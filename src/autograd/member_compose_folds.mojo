# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS THAT FIT AND SCORE AN ESTIMATOR FOLD BY FOLD, AS NODES OF ITS FITS AND SCORES (lane w1249, 2026-12-31; docs/plans/
SCIENTIFIC_COMPOSITION.md part (f)). Such a function has no mathematics of its own: with the folds standing (which row is in which fold is
a choice) its answer is made of the estimator's fits, its predictions and a metric, each of which has its own rule. So in a recording
session a call of one whose tensors require a gradient is also run as those nodes, and the caller gets the function's own values with
their gradient (autograd/member_compose.mojo THE VALUE, whose helpers these are). With E the estimator, m the metric, T_f and H_f the rows
fold f trains on and holds out:

  cross_val_score       s_f = m(y[H_f], E.fit(X[T_f], y[T_f]).predict(X[H_f]))
  cross_validate        test_score the same, train_score the same over T_f
  cross_val_predict     each held-out row's answer (predict, predict_proba, predict_log_proba, decision_function), in the rows' order
  validation_curve      both scores at each value of the parameter
  learning_curve        both scores, fitted on the first rows of T_f, as many as each size says
  scorer_call           m(y, E's answer to X, sample_weight) of the fitted E it is given, in X, y and sample_weight, and through E's fit

THE METRIC is the function of metrics the scorer's name stands for (SCORERS), of the predicted values or labels, of the probabilities, or
of the decision function (and where a class has none its second class's probability). One that counts labels moves with sample_weight
alone; asked for X it is refused in words, never answered 0. Without a scorer: the estimator's own, R^2 of a regressor; without y its
`score` of the rows.

THE FOLDS: an int cv is KFold's blocks of consecutive rows (so is KFold without a shuffle), which is what the functions use for a
regressor; a classifier's int cv is stratified by its labels, so a score or an answer of probabilities or decisions asks for the folds
themselves, cv = [[train rows, test rows], ...], which every estimator may be given.

NOT DONE, the call's own tensor standing and its backward refused in words that say why: an estimator made of others, or with a setting
that is another estimator; `params`; a shuffled or an incremental learning curve; folds of another splitter; more than 256 fits.

CARE: a call whose tensors require no gradient pays one test a tensor. One that does fits the folds once more, as nodes, whose tape the
backward reads. The loops are over folds, sizes and values. State: none. Unsafe memory operations: the row numbers handed to
`upload_ids` by their address, alive past the copy."""
from core.cast_in import CAST_KIND_SIGNED, CastIn
from core.json_schema_value import json_number_value
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_NUMBER, json_count, json_float_text, json_item, json_kind, json_member, json_parse,
)
from core.verify_c import verify_c_param_names, verify_c_param_value, verify_c_state_class
from sequence.exec_trait import Exec
from autograd.function_node import OPS_FUNCTION, fn_node_words
from autograd.member_compose import (
    _asks, _explain, _laid_as, _line_of, _member_run, _node, _own_value, _session,
)
from autograd.ops_api import OPS_CONCAT, OPS_NARROW, OPS_RESHAPE_N, OPS_SCALE, OPS_TAKE, OpsSession
from autograd.rankn import ShapeN
from autograd.rule_text import rule_cut, rule_row, rule_value_text

comptime _MOST_FITS = 256
comptime _STATE_AND_X: StaticString = "{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}"
comptime _STATE_X_Y: StaticString = "{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}, \"y\": {\"@input\": 2}}"

comptime _SCORE = "model_selection.cross_val_score"
comptime _VALIDATE = "model_selection.cross_validate"
comptime _PREDICT = "model_selection.cross_val_predict"
comptime _BY_VALUE = "model_selection.validation_curve"
comptime _BY_SIZE = "model_selection.learning_curve"
comptime _SCORER = "model_selection.scorer_call"

#: SCORERS: the scorer's names | the function of metrics | its sign | what it reads: values (predict), labels (predict), chances
#: (predict_proba), second (the second class's of two), decisions
comptime SCORERS: StaticString = """
r2|r2_score|+|values
explained_variance|explained_variance_score|+|values
d2_absolute_error_score|d2_absolute_error_score|+|values
neg_max_error|max_error|-|values
neg_median_absolute_error|median_absolute_error|-|values
neg_mean_absolute_error|mean_absolute_error|-|values
neg_mean_absolute_percentage_error|mean_absolute_percentage_error|-|values
neg_mean_squared_error|mean_squared_error|-|values
neg_mean_squared_log_error|mean_squared_log_error|-|values
neg_root_mean_squared_error|root_mean_squared_error|-|values
neg_root_mean_squared_log_error|root_mean_squared_log_error|-|values
neg_mean_poisson_deviance|mean_poisson_deviance|-|values
neg_mean_gamma_deviance|mean_gamma_deviance|-|values
neg_log_loss|log_loss|-|chances
d2_log_loss_score|d2_log_loss_score|+|chances
neg_brier_score|brier_score_loss|-|second
d2_brier_score|d2_brier_score|+|second
accuracy|accuracy_score|+|labels
balanced_accuracy|balanced_accuracy_score|+|labels
matthews_corrcoef|matthews_corrcoef|+|labels
f1|f1_score|+|labels
precision|precision_score|+|labels
recall|recall_score|+|labels
jaccard|jaccard_score|+|labels
average_precision|average_precision_score|+|decisions
roc_auc|roc_auc_score|+|decisions
"""


struct FoldScore(Copyable, Movable):
    """What a scorer is (SCORERS). `metric` empty: the estimator's own `score` of the rows, without targets."""
    var metric: String
    var sign: Float32
    var reads: String
    #: the metric's own `average`, "" for its default
    var average: String

    def __init__(out self):
        self.metric = String("metrics.r2_score")
        self.sign = Float32(1)
        self.reads = String("values")
        self.average = String("")


struct FoldAsk(Movable):
    """One call: its tensors, the estimator's class and state, the scorer, and each fold's rows."""
    var x: Int
    var y: Int
    var w: Int
    #: the estimator: its tensor in the session (0: made by the call) and the library's state
    var lent: Int
    var state: Int
    var owner: String
    var score: FoldScore
    var trains: List[List[Int32]]
    var tests: List[List[Int32]]

    def __init__(out self):
        self.x = 0
        self.y = 0
        self.w = 0
        self.lent = 0
        self.state = 0
        self.owner = String("")
        self.score = FoldScore()
        self.trains = List[List[Int32]]()
        self.tests = List[List[Int32]]()


def folds_function(name: String) -> Bool:
    """Whether `name` is a function of this module; asked of a function whose path begins as theirs do."""
    return (name == _SCORE or name == _VALIDATE or name == _PREDICT or name == _BY_VALUE or name == _BY_SIZE or name == _SCORER)


# ================================================================================================ the call
def folds_composed[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], name: String, hs: List[Int], words: List[Int], names: List[String],
    mut outs: List[Int]
) raises:
    """The tensors `outs` of the call of `name` on `hs`, `names` theirs: each that has a derivative is replaced by one of the same
    values with the gradient of the nodes it is made of (module note)."""
    var asked = False
    for k in range(len(hs)):  # small-loop(the call's tensors)
        asked = asked or _asks(s, hs[k])
    var pi = s[].fnn.find(words) if asked else -1
    if pi < 0:
        return
    var why = String("")
    var ask = FoldAsk()
    var known = False
    try:
        known = _asked_of(s, name, hs, pi, ask, why)
    except e:
        why = String(e)
    for k in range(len(outs)):  # small-loop(the call's outputs)
        var on_train = names[k] == "train_score" or names[k] == "train_scores"
        if name != _SCORER and name != _PREDICT and name != _SCORE and not on_train and names[k] != "test_score" and names[k] != "test_scores":
            continue  # (seconds, sizes, places of rows)
        if s[].int_words[s[]._slot(outs[k])]:
            continue  # (predicted labels)
        var made = List[Int]()
        var laid = 0
        if known:
            try:
                laid = _made_of(s, name, pi, ask, on_train, made, why)
            except e:
                laid = 0
                why = String(e)
        if laid == 0:
            s[]._drop_temps(made)
            _explain(s, outs[k], why)
            continue
        var ints: List[Int] = [0]
        var shape = s[].shapes[s[]._slot(outs[k])]
        if shape.count() != s[].shapes[s[]._slot(laid)].count():
            s[]._drop_temps(made)
            _explain(s, outs[k], String("the nodes it is made of have other extents than its own answer"))
            continue
        for axis in range(shape.ndim):  # small-loop(none to two axes)
            ints.append(shape.d[axis])
        laid = _session(s, OPS_RESHAPE_N, [laid], ints, made)
        outs[k] = _own_value(s, outs[k], laid, made, name)


def _made_of[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], name: String, pi: Int, ask: FoldAsk, on_train: Bool, mut made: List[Int],
    mut why: String
) raises -> Int:
    """One output of the call as the nodes it is made of; 0 with `why`: not stated here."""
    if name == _SCORER:
        return _scored_by(s, ask, ask.lent, ask.x, ask.y, ask.w, made, why)
    var folds = len(ask.trains)
    var down: List[Int] = [0]
    if name == _PREDICT:
        return _held_out(s, pi, ask, made, why)
    if name == _BY_VALUE:
        return _by_value(s, pi, ask, on_train, made, why)
    if name == _BY_SIZE:
        return _by_size(s, pi, ask, on_train, made, why)
    if folds > _MOST_FITS:
        why = String("more than ") + String(_MOST_FITS) + " fits"
        return 0
    var unfitted = _made_new(s, ask, String(""), String(""), made, why)
    if unfitted == 0:
        return 0
    var scores = List[Int]()
    for f in range(folds):  # driver-loop: over the folds, whose fits are independent device calls
        var one = _fold_score(s, ask, unfitted, ask.trains[f], f, on_train, made, why)
        if one == 0:
            return 0
        scores.append(one)
    return _session(s, OPS_CONCAT, scores, down, made) if len(scores) > 1 else scores[0]


def _by_value[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], pi: Int, ask: FoldAsk, on_train: Bool, mut made: List[Int], mut why: String
) raises -> Int:
    """(values, folds), end to end: validation_curve's scores."""
    var param = String("")
    var values = List[String]()
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
        if s[].fnn.plans[pi].keys[k] == "param_name":
            param = s[].fnn.plans[pi].values[k].text.copy()
        elif s[].fnn.plans[pi].keys[k] == "param_range":
            var given = s[].fnn.plans[pi].values[k].copy()
            for j in range(len(given.numbers)):  # small-loop(the values tried)
                values.append(String(given.exact[j]) if len(given.exact) == len(given.numbers) else json_float_text(given.numbers[j]))
    if len(values) == 0 or len(values) * len(ask.trains) > _MOST_FITS:
        why = String("its param_range is not told, or asks for more than ") + String(_MOST_FITS) + " fits"
        return 0
    var scores = List[Int]()
    for j in range(len(values)):  # driver-loop: over the values
        var unfitted = _made_new(s, ask, param, values[j], made, why)
        if unfitted == 0:
            return 0
        for f in range(len(ask.trains)):  # driver-loop: over the folds
            var one = _fold_score(s, ask, unfitted, ask.trains[f], f, on_train, made, why)
            if one == 0:
                return 0
            scores.append(one)
    var down: List[Int] = [0]
    return _session(s, OPS_CONCAT, scores, down, made) if len(scores) > 1 else scores[0]


def _by_size[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], pi: Int, ask: FoldAsk, on_train: Bool, mut made: List[Int], mut why: String
) raises -> Int:
    """(sizes, folds), end to end: learning_curve's scores. The sizes as model_selection/msel_cv_entry.mojo reads them: whole numbers
    are rows, others shares of the first fold's training rows, rounded down, at least one; each once, ascending."""
    var most = len(ask.trains[0])
    var sizes = List[Int]()
    var given: List[Float64] = [0.1, 0.325, 0.55, 0.775, 1.0]
    var whole = False
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
        var key = s[].fnn.plans[pi].keys[k].copy()
        var value = s[].fnn.plans[pi].values[k].copy()
        if (key == "shuffle" or key == "exploit_incremental_learning") and value.kind == SCHEMA_VALUE_BOOL and value.integer != 0:
            why = "with " + key + " each size's fit starts from rows, or from a fit, that its derivative does not read"
            return 0
        if key == "train_sizes" and len(value.numbers) > 0:
            given = value.numbers.copy()
            whole = len(value.exact) == len(value.numbers)
    for j in range(len(given)):  # small-loop(the sizes asked for)
        var size = Int(given[j]) if whole else min(max(Int(given[j] * Float64(most)), 1), most)
        var at = 0
        while at < len(sizes) and sizes[at] < size:  # small-loop(as above)
            at += 1
        if at == len(sizes) or sizes[at] != size:
            sizes.insert(at, size)
    if len(sizes) * len(ask.trains) > _MOST_FITS:
        why = String("more than ") + String(_MOST_FITS) + " fits"
        return 0
    var unfitted = _made_new(s, ask, String(""), String(""), made, why)
    if unfitted == 0:
        return 0
    var scores = List[Int]()
    for j in range(len(sizes)):  # driver-loop: over the sizes
        for f in range(len(ask.trains)):  # driver-loop: over the folds
            var rows = List[Int32](capacity=sizes[j])
            for i in range(min(sizes[j], len(ask.trains[f]))):  # native data loop (one fit's rows)
                rows.append(ask.trains[f][i])
            var one = _fold_score(s, ask, unfitted, rows, f, on_train, made, why)
            if one == 0:
                return 0
            scores.append(one)
    var down: List[Int] = [0]
    return _session(s, OPS_CONCAT, scores, down, made) if len(scores) > 1 else scores[0]


def _held_out[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], pi: Int, ask: FoldAsk, mut made: List[Int], mut why: String
) raises -> Int:
    """cross_val_predict: each fold's answer to the rows it holds out, put back in the rows' order."""
    var method = String("predict")
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
        if s[].fnn.plans[pi].keys[k] == "method" and s[].fnn.plans[pi].values[k].kind == SCHEMA_VALUE_TEXT:
            method = s[].fnn.plans[pi].values[k].text.copy()
    var n = s[].shapes[s[]._slot(ask.x)].d[0]
    var places = List[Int32](length=n, fill=Int32(-1))
    var count = 0
    for f in range(len(ask.tests)):  # small-loop(the folds)
        for i in range(len(ask.tests[f])):  # native data loop (the held-out rows, once a recorded call)
            var row = Int(ask.tests[f][i])
            if row < 0 or row >= n or places[row] >= 0:
                why = String("its folds hold a row out twice")
                return 0
            places[row] = Int32(count)
            count += 1
    if count != n or len(ask.tests) > _MOST_FITS:
        why = String("its folds do not hold every row out once")
        return 0
    var unfitted = _made_new(s, ask, String(""), String(""), made, why)
    if unfitted == 0:
        return 0
    var down: List[Int] = [0]
    var parts = List[Int]()
    for f in range(len(ask.tests)):  # driver-loop: over the folds
        var fitted = _fold_fit(s, ask, unfitted, ask.trains[f], made)
        var held = _session(s, OPS_TAKE, [ask.x, _rows_of(s, ask.tests[f], made)], down, made)
        var one = _member_run(s, ask.owner, method, fitted, held, made, why)
        if one == 0:
            return 0
        if s[].int_words[s[]._slot(one)]:
            why = String("it answers labels, which are choices")
            return 0
        parts.append(one)
    var all = _session(s, OPS_CONCAT, parts, down, made) if len(parts) > 1 else parts[0]
    return _session(s, OPS_TAKE, [all, _rows_of(s, places, made)], down, made)


# ================================================================================================ one fit, one score
def _fold_fit[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], ask: FoldAsk, unfitted: Int, rows: List[Int32], mut made: List[Int]
) raises -> Int:
    var down: List[Int] = [0]
    var at = _rows_of(s, rows, made)
    var x = _session(s, OPS_TAKE, [ask.x, at], down, made)
    if ask.y == 0:
        return _node(s, ask.owner + ".fit", [unfitted, x], _STATE_AND_X, made)
    var y = _session(s, OPS_TAKE, [ask.y, at], down, made)
    return _node(s, ask.owner + ".fit", [unfitted, x, y], _STATE_X_Y, made)


def _fold_score[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], ask: FoldAsk, unfitted: Int, rows: List[Int32], f: Int, on_train: Bool,
    mut made: List[Int], mut why: String
) raises -> Int:
    """The score of the estimator fitted on `rows`, on those rows (`on_train`) or on the rows fold f holds out: one number of extent 1."""
    var fitted = _fold_fit(s, ask, unfitted, rows, made)
    var down: List[Int] = [0]
    var at = _rows_of(s, rows, made) if on_train else _rows_of(s, ask.tests[f], made)
    var x = _session(s, OPS_TAKE, [ask.x, at], down, made)
    var y = _session(s, OPS_TAKE, [ask.y, at], down, made) if ask.y != 0 else 0
    return _scored_by(s, ask, fitted, x, y, 0, made, why)


def _scored_by[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], ask: FoldAsk, state: Int, x: Int, y: Int, w: Int, mut made: List[Int],
    mut why: String
) raises -> Int:
    """The scorer's number of the fitted estimator `state` on the rows x and their targets, of extent 1."""
    var line: List[Int] = [0, 1]
    if ask.score.metric.byte_length() == 0:
        var own = _node(s, ask.owner + ".score", [state, x], _STATE_AND_X, made)
        return _session(s, OPS_RESHAPE_N, [own], line, made)
    var told = 0
    if ask.score.reads == "decisions":
        try:
            told = _member_run(s, ask.owner, String("decision_function"), state, x, made, why)
        except:
            told = 0  # (a class without one: its probabilities)
    var by_chance = ask.score.reads == "chances" or ask.score.reads == "second" or (ask.score.reads == "decisions" and told == 0)
    if told == 0:
        told = _member_run(s, ask.owner, String("predict_proba") if by_chance else String("predict"), state, x, made, why)
    if told == 0:
        return 0
    if by_chance and ask.score.reads != "chances":
        var shape = s[].shapes[s[]._slot(told)]
        if shape.ndim == 2 and shape.d[1] == 2:
            var second: List[Int] = [1, 1, 0, 1, 1]
            told = _session(s, OPS_NARROW, [told], second, made)
    if (s[].int_words[s[]._slot(told)] or ask.score.reads == "labels") and (w == 0 or _asks(s, x) or _moves(s, state)):
        # (their node hands no gradient on, and the backward would leave X without one in silence)
        why = "'" + ask.score.metric + "' counts the labels predicted, which stand between two rows' ties: it moves with sample_weight alone"
        return 0
    told = _laid_as(s, told, y, made)
    var given: List[Int] = [y, told]
    var name = String("y_pred")
    if by_chance and ask.score.reads != "decisions":
        name = String("y_proba")
    elif ask.score.reads == "decisions":
        name = String("y_score")
    var text = String("{\"y_true\": {\"@input\": 0}, \"") + name + "\": {\"@input\": 1}"
    if w != 0:
        given.append(w)
        text += ", \"sample_weight\": {\"@input\": 2}"
    if ask.score.average.byte_length() > 0:
        text += ", \"average\": \"" + ask.score.average + "\""
    var no_fs = List[Float32]()
    var h = s[].op(OPS_FUNCTION, given, fn_node_words(ask.score.metric, text + "}"), no_fs)
    made.append(h)
    h = _session(s, OPS_RESHAPE_N, [h], line, made)
    if ask.score.sign > Float32(0):
        return h
    var turned: List[Float32] = [ask.score.sign]
    var less = s[].op(OPS_SCALE, [h], List[Int](), turned)
    made.append(less)
    return less


def _made_new[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], ask: FoldAsk, param: String, value: String, mut made: List[Int], mut why: String
) raises -> Int:
    """An unfitted estimator of the call's class and settings, `param` set to `value` (JSON; "": as it is); 0 with `why`."""
    if len(_line_of(s, ask.owner)) > 0:
        why = "its estimator '" + ask.owner + "' is made of others: record the fits, the predictions and the scores"
        return 0
    var names = rule_cut(verify_c_param_names(ask.state), ord("\n"))
    var text = String("")
    var found = param.byte_length() == 0
    for k in range(1, len(names)):  # small-loop(a class's parameters; their count comes first)
        if names[k].byte_length() == 0:
            continue
        var fine = True
        var one = value.copy()
        if names[k] == param:
            found = True
        else:
            one = rule_value_text(verify_c_param_value(ask.state, names[k]), fine)
        if not fine:
            why = "its estimator's setting '" + names[k] + "' is no number, word or list of numbers"
            return 0
        text += (String(", \"") if text.byte_length() > 0 else String("\"")) + names[k] + "\": " + one
    if not found:
        why = "'" + param + "' is no setting of '" + ask.owner + "' itself"
        return 0
    var no_fs = List[Float32]()
    var h = s[].op(OPS_FUNCTION, List[Int](), fn_node_words(ask.owner, "{\"@new\": {" + text + "}}"), no_fs)
    made.append(h)
    return h


def _rows_of[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], rows: List[Int32], mut made: List[Int]
) raises -> Int:
    """Row numbers as a tensor of the session, for OPS_TAKE."""
    var m = len(rows)
    var h = s[].upload_ids(CastIn(Int(rows.unsafe_ptr()), CAST_KIND_SIGNED, 4, 1, m, m * 4, 4), ShapeN.of([m]))
    made.append(h)
    s[].ex.sync()  # (the rows are the caller's: read before it lets them go)
    return h


# ================================================================================================ what was asked
def _asked_of[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], name: String, hs: List[Int], pi: Int, mut ask: FoldAsk, mut why: String
) raises -> Bool:
    """The call's plan as `FoldAsk`; False with `why`: a form this module does not state."""
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays)
        var key = s[].fnn.plans[pi].array_keys[k].copy()
        # (an array written in the call has a number past the tensors')
        var i = s[].fnn.plans[pi].array_inputs[k]
        var h = hs[i] if i >= 0 and i < len(hs) else 0
        if h == 0 and key != "groups":
            why = "its " + key + " is no tensor of the session: give it as one"
            return False
        if key == "X":
            ask.x = h
        elif key == "y":
            ask.y = h
        elif key == "sample_weight":
            ask.w = h
        elif h != 0 and _asks(s, h):
            why = "its " + key + " are names of groups, no numbers"
            return False
    if ask.x == 0 or s[].int_words[s[]._slot(ask.x)] or s[].shapes[s[]._slot(ask.x)].ndim != 2:
        why = String("its X is no matrix of numbers in the session")
        return False
    if len(s[].fnn.plans[pi].member.lent) == 1:
        ask.lent = hs[s[].fnn.plans[pi].member.lent[0].input]
        ask.state = _state_behind(s, ask.lent)
    var scorer = String("")
    var said = False
    var folds = 5
    var splitter = 0
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
        var key = s[].fnn.plans[pi].keys[k].copy()
        var value = s[].fnn.plans[pi].values[k].copy()
        if value.kind == SCHEMA_VALUE_NONE:
            continue
        if key == "estimator" and len(value.handles) == 1 and ask.state == 0:
            ask.state = Int(value.handles[0])
        elif key == "scoring":
            said = True
            if len(value.handles) == 1:
                scorer = _made_scorer(Int(value.handles[0]), ask.score, why)
                if scorer.byte_length() == 0:
                    return False
            else:
                scorer = value.text.copy()
        elif key == "cv" and value.kind == SCHEMA_VALUE_INT:
            folds = Int(value.integer)
        elif key == "cv" and len(value.handles) == 1:
            splitter = Int(value.handles[0])
        elif key == "params":
            why = String("its params weigh the fits, by numbers that are no tensor of the session")
            return False
    if ask.state == 0:
        why = String("its estimator is not known here")
        return False
    ask.owner = verify_c_state_class(ask.state)
    if said and not _scorer_of(scorer, ask.score):
        why = "the score '" + scorer + "' is no smooth function of what an estimator answers, or not one this derivative knows"
        return False
    if not said and ask.y == 0:
        ask.score.metric = String("")
    if name == _SCORER:
        if ask.lent == 0 or ask.y == 0:
            why = String("its estimator is none of the session's, or it has no y")
            return False
        return True
    # the folds: the lists the call names, else blocks of consecutive rows
    if _folds_given(s[].fnn.plans[pi].arguments, ask):
        return True
    if splitter != 0:
        if verify_c_state_class(splitter) != "KFold" or verify_c_param_value(splitter, String("shuffle")).integer != 0:
            why = String("its cv is a splitter whose rows this derivative does not read: give the folds, [[train rows, test rows], ...]")
            return False
        folds = Int(verify_c_param_value(splitter, String("n_splits")).integer)
    else:
        var answers = String("predict")
        for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
            if s[].fnn.plans[pi].keys[k] == "method" and s[].fnn.plans[pi].values[k].kind == SCHEMA_VALUE_TEXT:
                answers = s[].fnn.plans[pi].values[k].text.copy()
        if answers != "predict" or (name != _PREDICT and ask.score.reads != "values"):
            why = String("an int cv is stratified by a classifier's labels: give the folds, [[train rows, test rows], ...]")
            return False
    var n = s[].shapes[s[]._slot(ask.x)].d[0]
    if folds < 2 or folds > n:
        why = String("its folds are fewer than two, or more than its rows")
        return False
    var at = 0
    for f in range(folds):  # small-loop(the folds)
        var held = n // folds + (1 if f < n % folds else 0)
        var train = List[Int32](capacity=n - held)
        var test = List[Int32](capacity=held)
        for i in range(n):  # native data loop (a fold's rows, once a recorded call)
            if i < at or i >= at + held:
                train.append(Int32(i))
            else:
                test.append(Int32(i))
        ask.trains.append(train^)
        ask.tests.append(test^)
        at += held
    return True


def _folds_given(arguments: String, mut ask: FoldAsk) raises -> Bool:
    """The folds the call's JSON lists under cv, [[train rows, test rows], ...]; False: it lists none."""
    if arguments.byte_length() == 0:
        return False
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=arguments.byte_length())
    raw.extend(arguments.as_bytes())
    var root = json_parse(doc, raw)
    var at = json_member(doc, root, String("cv"))
    if at < 0 or json_kind(doc, at) != JSON_ARRAY or json_count(doc, at) < 1:
        return False
    for f in range(json_count(doc, at)):  # small-loop(the folds)
        var pair = json_item(doc, at, f)
        if json_kind(doc, pair) != JSON_ARRAY or json_count(doc, pair) != 2:
            raise Error("its cv is no list of pairs of rows")
        for side in range(2):  # small-loop(the training rows, the held-out ones)
            var listed = json_item(doc, pair, side)
            if json_kind(doc, listed) != JSON_ARRAY:
                raise Error("its cv is no list of pairs of rows")
            var rows = List[Int32](capacity=json_count(doc, listed))
            for i in range(json_count(doc, listed)):  # native data loop (a fold's rows as the call wrote them)
                var one = json_item(doc, listed, i)
                if json_kind(doc, one) != JSON_NUMBER:
                    raise Error("its cv is no list of pairs of rows")
                rows.append(Int32(Int(json_number_value(doc.text[one].copy()))))
            if side == 0:
                ask.trains.append(rows^)
            else:
                ask.tests.append(rows^)
    return True


def _state_behind[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int
) raises -> Int:
    """The library's state behind tensor `h`, whatever it was fitted on; 0: it is none."""
    var slot = s[]._slot(h)
    var ri = s[].fnn.record_of(slot, s[].generation[slot])
    if ri < 0:
        return 0
    ref member = s[].fnn.records[ri].member
    var part = member.place(s[].fnn.output_of(slot))
    if part == -1:
        return member.state
    return member.answered[part].state if part >= 0 else 0


def _moves[E: Exec & Movable & Deinitable](s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int) raises -> Bool:
    """Whether the state behind tensor `h` depends on tensors that require a gradient."""
    var slot = s[]._slot(h)
    var ri = s[].fnn.record_of(slot, s[].generation[slot])
    return ri >= 0 and len(s[].fnn.records[ri].member.fitted_on) > 0


def _scorer_of(name: String, mut score: FoldScore) raises -> Bool:
    """The scorer `name` stands for (SCORERS; the counting ones of several classes by their average: "f1_macro"), into `score`."""
    var row = String("")
    var base = name.copy()
    if rule_row(SCORERS, base, row) < 0:
        var averages: List[String] = [String("macro"), String("micro"), String("weighted"), String("samples")]
        for k in range(len(averages)):  # small-loop(the averages)
            if base.endswith("_" + averages[k]):
                var short = String(base[byte=:base.byte_length() - averages[k].byte_length() - 1])
                if (short == "f1" or short == "precision" or short == "recall" or short == "jaccard") and rule_row(SCORERS, short, row) >= 0:
                    score.average = averages[k].copy()
                break
        if row.byte_length() == 0:
            return False
    var columns = rule_cut(row, ord("|"))
    score.metric = String("metrics.") + columns[1]
    score.sign = Float32(1) if columns[2] == "+" else Float32(-1)
    score.reads = columns[3].copy()
    return True


def _made_scorer(state: Int, mut score: FoldScore, mut why: String) raises -> String:
    """The name in SCORERS of a make_scorer specification: a metric of the table with the table's sign and no words of its own; ""
    with `why` otherwise."""
    var metric = verify_c_param_value(state, String("score_func")).text.copy()
    if metric.startswith("metrics."):
        metric = String(metric[byte=8:])
    var greater = verify_c_param_value(state, String("greater_is_better"))
    var sign = String("+") if greater.kind != SCHEMA_VALUE_BOOL or greater.integer != 0 else String("-")
    var rows = rule_cut(String(SCORERS), ord("\n"))
    for k in range(len(rows)):  # small-loop(the scorers)
        var columns = rule_cut(rows[k], ord("|"))
        if len(columns) == 4 and columns[1] == metric and columns[2] == sign:
            return columns[0].copy()
    why = "its scorer over '" + metric + "' is none of the scorers by name: give the scorer's name"
    return String("")
