# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A FITTED BOOSTER ANSWERS, THROUGH ITS FIT, IN THE FIT'S TARGETS AND SAMPLE WEIGHTS (lane w1249, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (f)), answered by gbdt/rule_rows_boosters.mojo. A split is a choice, constant between the
targets at which another one wins; with the splits of every stage standing, the leaf each row reaches is constant and the fit is this
recursion over the stages, which the statement writes again. With w the weights, F the raw scores of the fit's rows, P of the queries:

  F = P = the start: the weighted mean of y; the log-odds of the weighted share of the second class (half of it for the exponential
      loss); or 0
  a stage: g the residuals, h the curvatures of the loss at F
      squared error                 g = y - F                h = 1
      log loss, y the class 0, 1    g = y - p                h = p (1 - p), p = 1 / (1 + e^-F)
      exponential, s = 2 y - 1      g = s e^(-s F)           h = e^(-s F)
      a leaf's value: v = rate sum w g / (sum w h + L), over the fit's rows in the leaf, L the penalty times the mean weight
      F += v of its rows, P += v of the queries in it
  predict and decision_function answer P, predict_proba 1 / (1 + e^-P) (of 2 P for the exponential loss) beside its complement

In X the answer is constant between the thresholds, and a backward that asks for that gradient is refused by its name. REFUSED in words:
the losses whose leaves are medians or quantiles, more than two classes, rows drawn for a stage (subsample), a start from an estimator, an
early stop (its rows are a part of the fit's), told by their parameters or by the recursion not giving the answer again in float32.

CARE: once per node, output and set of shapes; the loop is over the stages, a dozen operations each, at most MOST_STAGES. A recorded call
through a fit asks the state for two tables of leaves. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _add_at, _index
from autograd.member_family import ANSWERS_OF_FIT, ANSWERS_OF_X, MEMBER_FIT_TARGET, MEMBER_FIT_WEIGHTS, member_fit_tensors

comptime MOST_STAGES = 512
comptime _MOST_VALUES = 67108864

comptime _SQUARED = 0
comptime _LOGISTIC = 1
comptime _EXPONENTIAL = 2


def _booster(call: RuleCall) -> Bool:
    """GradientBoosting and OrderedRMSE; else one of the two scikit-learn pairs."""
    return call.name.startswith("GradientBoosting.") or call.name.startswith("OrderedRMSE.")


def _histogram(call: RuleCall) -> Bool:
    """HistGradientBoosting's pair (lane w1250): the same stages from the loss' own start, with l2_regularization on a leaf."""
    return call.name.startswith("HistGradientBoosting")


def _loss_of(call: RuleCall) -> Int:
    """The loss whose stages the statement writes, -1 for another."""
    if _histogram(call):
        # ('auto' stops a fit of more than 10,000 rows early: the recursion then does not give its answer, which refuses it)
        var stops = not call.is_text("early_stopping") and call.truth("early_stopping", False)
        if stops or call.at("class_weight") >= 0:
            return -1
        if call.name.startswith("HistGradientBoostingClassifier."):
            return _LOGISTIC if call.text("loss", String("log_loss")) == "log_loss" else -1
        return _SQUARED if call.text("loss", String("squared_error")) == "squared_error" else -1
    if call.name.startswith("OrderedRMSE."):
        return _SQUARED
    if call.name.startswith("GradientBoostingRegressor."):
        return _SQUARED if call.text("loss", String("squared_error")) == "squared_error" else -1
    if call.name.startswith("GradientBoostingClassifier."):
        var word = call.text("loss", String("log_loss"))
        return _LOGISTIC if word == "log_loss" else (_EXPONENTIAL if word == "exponential" else -1)
    var word = call.text("loss_function", String("RMSE"))
    if word == "RMSE":
        return _SQUARED
    # (CatBoost's log loss takes several steps a leaf: one is what the statement writes)
    return _LOGISTIC if word == "Logloss" and call.whole("leaf_estimation_iterations", 0) == 1 else -1


def _stages_of(call: RuleCall) -> Int:
    """How many trees the model holds."""
    if call.name.startswith("OrderedRMSE."):
        return call.whole("iterations", 100)
    var held = call.whole_list(
        String("#whole n_trees") if _booster(call) else (String("#whole n_iter_") if _histogram(call) else String("#whole n_estimators_")))
    return held[0] if len(held) == 1 else 0


def stages_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The leaves of the queries and of the fit's rows, and the rate the fit used; False: no rule for these arguments."""
    var tensors = member_fit_tensors(call.whole("@fit", 0))
    var x = call.array("X")
    var stages = _stages_of(call)
    if x < 0 or tensors < 2 or _loss_of(call) < 0 or stages < 1 or stages > MOST_STAGES:
        return False
    var rows = call.in_shapes[len(call.in_shapes) - tensors]
    if rows.ndim != 2 or call.in_shapes[x].ndim != 2 or rows.d[0] * stages > _MOST_VALUES:
        return False
    if call.real("subsample", 1.0) < 1.0 and not _booster(call):
        return False
    var width = call.out_shape.d[1] if call.out_shape.ndim == 2 else 1
    if width != (2 if call.name.find(".predict_") > 0 else 1):
        return False  # (more classes: a tree a class a stage, or a value a class)
    var method = String("calc_leaf_indexes") if _booster(call) else (String("leaf_nodes") if _histogram(call) else String("apply"))
    names.append(String(ANSWERS_OF_X) + method)
    dims.append([call.in_shapes[x].d[0], stages])
    names.append(String(ANSWERS_OF_FIT) + method)
    dims.append([rows.d[0], stages])
    if call.name.startswith("GradientBoosting."):
        names.append(String("learning_rate_"))
        dims.append([1])
        names.append(String("bias_"))
        dims.append([1])
    return True


def _start(call: RuleCall, mut s: RuleStatement, loss: Int, y: Int, w: Int) raises -> Int:
    """Where every row's score starts (module note), one number; -1: from an estimator."""
    var none = s.constant(0.0)
    if call.name.startswith("OrderedRMSE."):
        return none
    var mean = s.p.div(s.total(s.p.mul(w, y)), s.total(w))
    if call.name.startswith("GradientBoosting."):
        # (whether the fit started at its average is the loss's own rule where the caller did not say: the model's start tells)
        if call.at("boost_from_average") >= 0 and not call.truth("boost_from_average", True):
            return none
        if call.at("boost_from_average") < 0:
            var from_none = s.hold(s.p.compare(RULE_EQ, s.others[3], none))
            s.refuse(s.formula(String("b*le(abs(m-c),0.0000001)"), [String("b"), String("m"), String("c")],
                               [from_none, mean, s.constant(0.5 if loss == _LOGISTIC else 0.0)]),
                     String("the fit starts at 0, which is its average too, and does not say which of the two it is"))
            var begun = mean if loss == _SQUARED else s.formula(String("log(m/(1-m))"), [String("m")], [mean])
            return s.p.pick(from_none, none, begun)
    elif call.is_text("init"):
        return none  # ('zero', the one word it takes)
    elif call.at("init") >= 0:
        return -1
    if loss == _SQUARED:
        return mean
    var odds = s.formula(String("log(m/(1-m))"), [String("m")], [mean])
    return odds if loss == _LOGISTIC else s.p.scale(odds, Float32(0.5))


def stages_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The answer as the recursion over the stages (module note), -1 where these arguments have none."""
    var given = s.arg(String(MEMBER_FIT_TARGET))
    if given < 0:
        return -1
    var loss = _loss_of(call)
    var n = s.p.dim(s.others[0], 0)
    var m = s.p.dim(s.others[1], 0)
    var stages = s.p.dim(s.others[1], 1)
    if s.p.shapes[given].count() != m:
        return -1
    var y = s.p.reshape(s.p.values(given, call.in_ids[call.array(MEMBER_FIT_TARGET)]), [m])
    if loss != _SQUARED:
        # a label is a name, whichever number stands for it: no gradient passes in it, and one asked for is refused by its name
        y = s.hold(s.p.compare(RULE_EQ, y, s.p.worst(y)) if call.name.find("GradientBoostingClassifier.") >= 0 else y)  # (the greater)
    var w = s.arg(String(MEMBER_FIT_WEIGHTS))
    if w < 0:
        w = s.p.full([m], Float32(1))
    else:
        w = s.p.reshape(w, [m])
    # the most nodes a tree has: twice its rows, or a symmetric tree's, whose leaves may be empty
    var bins = 2 * m
    var penalty = 0.0
    var rate: Int
    if _booster(call):
        var depth = min(max(call.whole("depth", 6), 0), 16)
        bins = max(bins, 2 << depth)
        penalty = call.real("l2_leaf_reg", 3.0)
    elif _histogram(call):
        penalty = call.real("l2_regularization", 0.0)
    if call.name.startswith("GradientBoosting."):
        rate = s.others[2]
    else:
        rate = s.constant(call.real("learning_rate", 0.03 if _booster(call) else 0.1))
    var ridge = s.p.scale(s.mean(w, [0]), Float32(penalty))
    var start = _start(call, s, loss, y, w)
    if start < 0:
        return -1
    var f = s.p.add(start, s.p.full([m], Float32(0)))
    var made = s.p.add(start, s.p.full([n], Float32(0)))
    var there = s.hold(s.others[1])
    var here = s.hold(s.others[0])
    for k in range(stages):  # driver-loop: over the stages, each of which starts from the scores of the one before it
        var at = s.p.line(s.p.narrow(there, 1, k, 1))
        var g: Int
        var h: Int
        if loss == _SQUARED:
            g = s.p.mul(w, s.p.sub(y, f))
            h = w
        elif loss == _LOGISTIC:
            var p = s.formula(String("sigmoid(f)"), [String("f")], [f])
            g = s.p.mul(w, s.p.sub(y, p))
            h = s.p.mul(w, s.p.mul(p, s.p.sub(s.constant(1.0), p)))
        else:
            var each = s.formula(String("exp((1-2*y)*f)"), [String("y"), String("f")], [y, f])
            h = s.p.mul(w, each)
            g = s.p.mul(h, s.p.sub(s.p.scale(y, Float32(2)), s.constant(1.0)))
        var above = _add_at(s.p, [bins], [at], [m], g)
        var below = s.p.add(_add_at(s.p, [bins], [at], [m], h), ridge)
        var values = s.formula(String("where(gt(h,0),r*g/where(gt(h,0),h,1),0)"), [String("g"), String("h"), String("r")],
                               [above, below, rate])
        made = s.p.add(made, _index(s.p, values, [s.p.line(s.p.narrow(here, 1, k, 1))], [n]))
        if k + 1 < stages:
            f = s.p.add(f, _index(s.p, values, [at], [m]))
    if call.name.find(".predict_") > 0:
        if call.out_shape.ndim != 2 or call.out_shape.d[1] != 2:
            return -1
        var twice = Float32(2) if loss == _EXPONENTIAL else Float32(1)
        var p = s.p.reshape(s.formula(String("sigmoid(f)"), [String("f")], [s.p.scale(made, twice)]), [n, 1])
        made = s.p.join([s.p.sub(s.p.full([1, 1], Float32(1)), p), p], 1)
        if call.name.endswith("_log_proba"):
            made = s.log(made)
    elif call.out_shape.count() != n:
        return -1
    stated_checked(s, made, s.answer)
    return made
