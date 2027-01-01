# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PARSNIP'S ARGUMENTS AS AN ESTIMATOR'S PARAMETERS, IN THE CORE (lane core-params, 2026-12-07;
docs/plans/NOT_IN_CORE_2026-12-07.md row 33). The tidymodels engine "mojolearn" chose the estimator for a parsnip model
and mode and turned parsnip's main arguments into the estimator's parameters in R (r/mojolearn/R/tidymodels.R
`.ml_parsnip_translate`, `.ml_count`, `mojolearn_parsnip_fit`'s model check): renames, counts (`mtry`, `trees` as an
integer), the estimator chosen by a value (linear_reg with a penalty is the elastic net), and arithmetic (logistic_reg's
`C = 1 / penalty`). That is the core's: any adapter (R's parsnip, a later one) passes parsnip's model, mode and named
arguments, and the core answers the estimator and its named values, in R's words where it refuses.

  parsnip_translate(model, mode, keys, values) -> ParsnipCall
      the estimator's class name and named values: parsnip's main arguments (by parsnip's names) renamed or
      converted, the engine arguments of set_engine() (by the estimator's names) passed on unchanged

The construction from it is core/member_host_params.mojo `member_host_framework_state` (one call: translate, then the
construction by name). Cost: once per parsnip fit, over its handful of arguments; nothing per row.
Serial by nature: one model's arguments.
"""
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS,
)
from core.member_schema_text import schema_float_repr
from core.member_own_word import logistic_owl_qn_solver


struct ParsnipCall(Movable):
    """The estimator a parsnip fit makes: its Python class name and named values."""
    var name: String
    var keys: List[String]
    var values: List[SchemaValue]

    def __init__(out self, var name: String, var keys: List[String], var values: List[SchemaValue]):
        self.name = name^
        self.keys = keys^
        self.values = values^


def _at(keys: List[String], key: String) -> Int:
    for k in range(len(keys)):  # small-loop(the arguments of one parsnip fit)
        if keys[k] == key:
            return k
    return -1


def _take(mut keys: List[String], mut values: List[SchemaValue], key: String) -> SchemaValue:
    """R's `take`: the argument removed from the rest, NONE when it was not given (R's NULL)."""
    var at = _at(keys, key)
    if at < 0:
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var v = values[at].copy()
    _ = keys.pop(at)
    _ = values.pop(at)
    return v^


def _given(v: SchemaValue) -> Bool:
    return v.kind != SCHEMA_VALUE_NONE


def _has(keys: List[String], values: List[SchemaValue], key: String) -> Bool:
    var at = _at(keys, key)
    return at >= 0 and values[at].kind != SCHEMA_VALUE_NONE


def _put(mut keys: List[String], mut values: List[SchemaValue], model: String, ours: String, var value: SchemaValue,
         origin: String) raises:
    """R's `put`: a given value under the estimator's name; refused when the engine argument of that name was given
    too (R's words)."""
    if not _given(value):
        return
    if _has(keys, values, ours):
        raise Error("ValueError: " + model + "() with engine \"mojolearn\": give " + origin + " or the engine argument "
            + ours + ", not both")
    var at = _at(keys, ours)
    if at >= 0:
        values[at] = value^
    else:
        keys.append(ours.copy())
        values.append(value^)


def _rename(mut keys: List[String], mut values: List[SchemaValue], model: String, origin: String, ours: String,
            count: Bool) raises:
    """R's `put(ours, take(origin), origin)` (with `.ml_count` when `count`): one step, so the argument lists are never
    borrowed twice in one call."""
    var taken = _take(keys, values, origin)
    if count:
        taken = parsnip_count(taken)
    _put(keys, values, model, ours, taken^, origin)


def _rename_regression(mut keys: List[String], mut values: List[SchemaValue], model: String, mode: String,
                       origin: String, ours: String) raises:
    """R's `put(ours, only_regression(origin), origin)`."""
    var taken = _only_regression(keys, values, model, mode, origin)
    _put(keys, values, model, ours, taken^, origin)


def _set(mut keys: List[String], mut values: List[SchemaValue], ours: String, var value: SchemaValue):
    """R's `args[[ours]] <- value` (no both-given check)."""
    var at = _at(keys, ours)
    if at >= 0:
        values[at] = value^
    else:
        keys.append(ours.copy())
        values.append(value^)


def _text(word: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, word.copy())


def _scalar(v: SchemaValue) -> Bool:
    return v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL


def _number(v: SchemaValue) -> Float64:
    return Float64(Int(v.integer)) if v.kind == SCHEMA_VALUE_INT else v.number


def _is_zero(v: SchemaValue) -> Bool:
    """R's `is.numeric(v) && length(v) == 1L && !is.na(v) && v == 0`."""
    return (v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT) and _number(v) == 0.0


def _whole(x: Float64) -> Bool:
    return x == x and x - x == 0.0 and x > -9.0e15 and x < 9.0e15 and Float64(Int(x)) == x


def parsnip_count(v: SchemaValue) -> SchemaValue:
    """R's `.ml_count`: a count parsnip gives as a double (mtry = 2) an integer, so that the core reads a count (a whole
    double 1 would read as the fraction 1.0 of a parameter that takes both); a list of whole doubles exact integers
    (hidden_units); anything else as given (the estimator refuses it in its words)."""
    if v.kind == SCHEMA_VALUE_FLOAT and _whole(v.number):
        return SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(Int(v.number)), String(""))
    if v.kind == SCHEMA_VALUE_NUMBERS and len(v.exact) == 0 and len(v.numbers) > 0:
        var ints = List[Int64](capacity=len(v.numbers))
        for k in range(len(v.numbers)):  # small-loop(the items of one count list)
            if not _whole(v.numbers[k]):
                return v.copy()
            ints.append(Int64(Int(v.numbers[k])))
        var out = v.copy()
        out.exact = ints^
        return out^
    return v.copy()


def _shown(v: SchemaValue) -> String:
    """R's `format(v)` of a refused argument."""
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.copy()
    if v.kind == SCHEMA_VALUE_INT:
        return String(Int(v.integer))
    if v.kind == SCHEMA_VALUE_FLOAT:
        return schema_float_repr(v.number)
    if v.kind == SCHEMA_VALUE_BOOL:
        return String("TRUE") if v.number != 0.0 else String("FALSE")
    return String("NULL")


def _only_regression(mut keys: List[String], mut values: List[SchemaValue], model: String, mode: String,
                     name: String) raises -> SchemaValue:
    var v = _take(keys, values, name)
    if _given(v) and mode != "regression":
        raise Error("ValueError: " + model + "(" + name + " = ) is the regression tube's width (epsilon); a " + mode
            + " model takes none")
    return v^


def _class_of(model: String, mode: String) raises -> String:
    """The estimator parsnip's `model` in `mode` makes (the engine's model table, r/mojolearn/R/tidymodels.R
    `.ml_parsnip_models`), refused in `mojolearn_parsnip_fit`'s words for any other."""
    var classification = mode == "classification"
    var regression = mode == "regression"
    if model == "rand_forest" and (classification or regression):
        return String("RandomForestClassifier") if classification else String("RandomForestRegressor")
    if model == "decision_tree" and (classification or regression):
        return String("DecisionTreeClassifier") if classification else String("DecisionTreeRegressor")
    if model == "linear_reg" and regression:
        return String("LinearRegression")
    if model == "logistic_reg" and classification:
        return String("LogisticRegression")
    if model == "nearest_neighbor" and (classification or regression):
        return String("KNeighborsClassifier") if classification else String("KNeighborsRegressor")
    if (model == "svm_rbf" or model == "svm_poly") and (classification or regression):
        return String("SVC") if classification else String("SVR")
    if model == "svm_linear" and (classification or regression):
        return String("LinearSVC") if classification else String("LinearSVR")
    if model == "mlp" and (classification or regression):
        return String("MLPClassifier") if classification else String("MLPRegressor")
    raise Error("ValueError: mojolearn_parsnip_fit() serves parsnip's rand_forest, decision_tree, linear_reg, "
        + "logistic_reg, nearest_neighbor, svm_rbf, svm_poly, svm_linear, mlp; got the model '" + model + "' in mode '"
        + mode + "'")


def parsnip_translate(model: String, mode: String, keys: List[String], values: List[SchemaValue]) raises -> ParsnipCall:
    """The estimator and named values of one parsnip fit (r/mojolearn/R/tidymodels.R `.ml_parsnip_translate`, moved
    unchanged in meaning and words). Once per parsnip fit."""
    var name = _class_of(model, mode)
    var k = keys.copy()
    var v = values.copy()
    if model == "rand_forest":
        _rename(k, v, model, "mtry", "max_features", True)
        _rename(k, v, model, "trees", "n_estimators", True)
        _rename(k, v, model, "min_n", "min_samples_split", True)
    elif model == "decision_tree":
        _rename(k, v, model, "tree_depth", "max_depth", True)
        _rename(k, v, model, "min_n", "min_samples_split", True)
        # cost-complexity pruning (lane w643b): the estimator's ccp_alpha, scikit-learn's minimal cost-complexity
        # pruning (its alpha is on the scale of the weighted impurity, not rpart's cp relative to the root's error)
        _rename(k, v, model, "cost_complexity", "ccp_alpha", False)
    elif model == "linear_reg":
        # no penalty (unset or 0): ordinary least squares. A penalty above 0: the elastic net, scikit-learn's ElasticNet
        # objective (alpha = penalty, l1_ratio = mixture). A mixture with no penalty names no strength: refused
        var penalty = _take(k, v, "penalty")
        var mixture = _take(k, v, "mixture")
        if _given(penalty) and not _is_zero(penalty):
            name = String("ElasticNet")
            _put(k, v, model, "alpha", penalty^, "penalty")
            _put(k, v, model, "l1_ratio", mixture^, "mixture")
        elif not _given(penalty) and _has(k, v, "alpha"):
            name = String("ElasticNet")  # the strength given by the estimator's own name, through set_engine()
            _put(k, v, model, "l1_ratio", mixture^, "mixture")
        elif not _given(penalty) and _given(mixture):
            raise Error("ValueError: linear_reg(mixture = ) with engine \"mojolearn\" needs a penalty (the elastic net's "
                + "strength alpha); give linear_reg(penalty = , mixture = )")
    elif model == "logistic_reg":
        # penalty: the strength, as C = 1 / penalty (scikit-learn's C is the inverse strength of a penalty on a SUMMED
        # loss); 0 is no penalty. mixture: 0 the l2 penalty, 1 the l1, between them the elastic net with that l1 share
        var penalty = _take(k, v, "penalty")
        if penalty.kind == SCHEMA_VALUE_TEXT:
            _set(k, v, "penalty", penalty.copy())  # the estimator's own penalty (by name), through set_engine()
            penalty = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        var mixture = _take(k, v, "mixture")
        if _is_zero(penalty):
            _set(k, v, "penalty", SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
        else:
            if _given(penalty):
                if not _scalar(penalty):
                    raise Error("TypeError: logistic_reg(penalty = ) with engine \"mojolearn\" is a number; got "
                        + _shown(penalty))
                # THE ARITHMETIC (row 33): C = 1 / penalty, once per fit
                _put(k, v, model, "C", SchemaValue(SCHEMA_VALUE_FLOAT, 1.0 / _number(penalty), String("")), "penalty")
            if _given(mixture):
                if _has(k, v, "penalty"):
                    raise Error("ValueError: logistic_reg() with engine \"mojolearn\": give mixture or the engine "
                        + "argument penalty, not both")
                if _scalar(mixture) and _number(mixture) == 0.0:
                    _set(k, v, "penalty", _text("l2"))
                elif _scalar(mixture) and _number(mixture) == 1.0:
                    _set(k, v, "penalty", _text("l1"))
                else:
                    _set(k, v, "penalty", _text("elasticnet"))
                    _put(k, v, model, "l1_ratio", mixture.copy(), "mixture")
                if not (_scalar(mixture) and _number(mixture) == 0.0) and not _has(k, v, "solver"):
                    # parsnip names no solver: an l1 part is fitted by OWL-QN; a solver given by set_engine() stands
                    _set(k, v, "solver", logistic_owl_qn_solver())
    elif model == "nearest_neighbor":
        _rename(k, v, model, "neighbors", "n_neighbors", True)
        var wf = _take(k, v, "weight_func")
        if _given(wf):
            if wf.kind != SCHEMA_VALUE_TEXT or (wf.text != "rectangular" and wf.text != "inv"):
                raise Error("ValueError: nearest_neighbor(weight_func = ) with engine \"mojolearn\" is \"rectangular\" "
                    + "or \"inv\"; got " + _shown(wf))
            _put(k, v, model, "weights", _text("uniform" if wf.text == "rectangular" else "distance"), "weight_func")
        var dp = _take(k, v, "dist_power")
        if _given(dp):
            _put(k, v, model, "p", dp^, "dist_power")
            if not _has(k, v, "metric"):
                _set(k, v, "metric", _text("minkowski"))
    elif model == "svm_rbf" or model == "svm_poly":
        _rename(k, v, model, "cost", "C", False)
        if model == "svm_rbf":
            _rename(k, v, model, "rbf_sigma", "gamma", False)
        else:
            _rename(k, v, model, "degree", "degree", True)
            _rename(k, v, model, "scale_factor", "gamma", False)
        _rename_regression(k, v, model, mode, "margin", "epsilon")
        if not _has(k, v, "kernel"):
            _set(k, v, "kernel", _text("rbf" if model == "svm_rbf" else "poly"))
    elif model == "svm_linear":
        _rename(k, v, model, "cost", "C", False)
        _rename_regression(k, v, model, mode, "margin", "epsilon")
    elif model == "mlp":
        var dropout = _take(k, v, "dropout")
        if _given(dropout) and not _is_zero(dropout):
            raise Error("ValueError: mlp(dropout = ) with engine \"mojolearn\": the estimator has no dropout (as "
                + "scikit-learn's MLP); leave it unset or 0")
        # penalty -> alpha: the L2 strength, as parsnip's nnet engine passes penalty to nnet's decay
        _rename(k, v, model, "hidden_units", "hidden_layer_sizes", True)
        _rename(k, v, model, "penalty", "alpha", False)
        _rename(k, v, model, "epochs", "max_iter", True)
        _rename(k, v, model, "learn_rate", "learning_rate_init", False)
        var act = _take(k, v, "activation")
        if _given(act):
            var word = String("")
            if act.kind == SCHEMA_VALUE_TEXT:
                if act.text == "relu" or act.text == "tanh":
                    word = act.text.copy()
                elif act.text == "sigmoid":
                    word = String("logistic")
                elif act.text == "linear":
                    word = String("identity")
            if word.byte_length() == 0:
                raise Error("ValueError: mlp(activation = ) with engine \"mojolearn\" is one of \"relu\", \"tanh\", "
                    + "\"sigmoid\", \"linear\"; got " + _shown(act))
            _put(k, v, model, "activation", _text(word), "activation")
    return ParsnipCall(name^, k^, v^)
