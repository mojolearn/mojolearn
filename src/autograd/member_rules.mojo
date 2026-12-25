# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF ESTIMATOR NODES (lane w887, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)): the
gradient of a FITTED map with respect to its input X, one line of text a method, written as a program of session operations
with autograd/function_rule_kit.mojo. The fitted numbers a rule needs are the state's own attributes, read by estimator
nodes of the rule's forward program (autograd/member_node.mojo), so there is no second reader of a state and no copy of an
estimator's mathematics: G is the gradient of the answer Y, and

  over      Y = (X - a) / s          dX = G / s
  times     Y = X s + a              dX = G s
  project   Y = (X - m) C^T          dX = G C            (C has one row an answer's column; whitened: G / sqrt(v) first)
  expand    Y = X C + m              dX = G C^T          (whitened: times sqrt(v))
  linear    Y = h(Z), Z = X W^T + b  dX = (G * h'(Z)) W, h by its link:
      identity       h' = 1
      exp            h' = Y
      tweedie        exp, or the identity where the class's own rule for `link` and `power` says so
      logistic       two classes: dZ = (G1 - G0) Y0 Y1; more: dZ = Y (G - sum(G Y)) (sigmoid, softmax)
      log_logistic   two classes: dZ = G1 P0 - G0 P1; more: dZ = G - P sum(G), P = exp(Y)

A LINE is: the methods | the form | the fitted attribute that is s, C or W | the construction parameters the rule reads |
the link. The parameters: with_std and with_scaling (False: the scaler does not divide, dX = G), whiten, clip with
feature_range or the bounds -1 and 1, max_value (a clipped value is constant: dX = 0 there and on the bound), link and
power.

NO RULE, so that a backward that needs one is refused by name before a gradient is written: every method that is not here
(a map that is piecewise constant or drawn at random has no derivative and never gets one: trees, forests, boosting,
neighbours' votes, cluster labels, predicted classes); a fit's own answer (fit_transform), and a call on a state that
was itself fitted on a tensor that requires a gradient, whose derivative has the fit's part too; an X that is no matrix.

CARE: `fn_member_find` is one pass over the table's text, once per node per session; the programs are built once per node,
set of shapes and set of parameters. A recorded call of a ruled method pays one attribute read per attribute its rule
names (one call of the library, of the attribute's size), and nothing when no gradient is asked. State: none. Unsafe
memory operations: none."""
from std.memory import bitcast
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_TEXT
from autograd.function_node import OPS_FUNCTION, fn_node_words
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, RULE_EQ, RULE_GT, RULE_LT
from autograd.function_rules_expr import rule_cut, rule_row
from autograd.nn_cbw import _fnv
from autograd.rankn import ShapeN

#: the rules' numbers in the table of autograd/function_rules.mojo: FN_RULE_MEMBER_FIRST + the line
comptime FN_RULE_MEMBER_FIRST = 9000
comptime FN_RULE_MEMBER_LAST = 9999

#: the session operations the kit has no method for (autograd/ops_api.mojo OPS_EXP, OPS_RESHAPE_N)
comptime _EXP = 9
comptime _RESHAPE = 33

comptime MEMBER_RULES: StaticString = """
StandardScaler.transform|over|scale_|with_std|
StandardScaler.inverse_transform|times|scale_|with_std|
MinMaxScaler.transform|times|scale_|clip,feature_range|
MinMaxScaler.inverse_transform|over|scale_||
MaxAbsScaler.transform|over|scale_|clip|
MaxAbsScaler.inverse_transform|times|scale_||
RobustScaler.transform|over|scale_|with_scaling|
RobustScaler.inverse_transform|times|scale_|with_scaling|
ClippedStandardScaler.transform|over|scale_|max_value|
PCA.transform,IncrementalPCA.transform|project|components_|whiten|
PCA.inverse_transform,IncrementalPCA.inverse_transform|expand|components_|whiten|
TruncatedSVD.transform,FastICA.transform,GaussianRandomProjection.transform,SparseRandomProjection.transform,NeighborhoodComponentsAnalysis.transform|project|components_||
TruncatedSVD.inverse_transform,NMF.inverse_transform,MiniBatchNMF.inverse_transform|expand|components_||
FastICA.inverse_transform|project|mixing_||
LinearRegression.predict,Ridge.predict,RidgeCV.predict,Lasso.predict,LassoCV.predict,ElasticNet.predict,ElasticNetCV.predict|linear|coef_||identity
MultiTaskLasso.predict,MultiTaskLassoCV.predict,MultiTaskElasticNet.predict,MultiTaskElasticNetCV.predict|linear|coef_||identity
Lars.predict,LarsCV.predict,LassoLars.predict,LassoLarsCV.predict,LassoLarsIC.predict,OrthogonalMatchingPursuit.predict,OrthogonalMatchingPursuitCV.predict|linear|coef_||identity
BayesianRidge.predict,ARDRegression.predict,HuberRegressor.predict,TheilSenRegressor.predict,QuantileRegressor.predict,QNRegressor.predict|linear|coef_||identity
SGDRegressor.predict,PassiveAggressiveRegressor.predict,LinearSVR.predict,PLSRegression.predict,PLSCanonical.predict,CCA.predict|linear|coef_||identity
LogisticRegression.decision_function,LogisticRegressionCV.decision_function,RidgeClassifier.decision_function,RidgeClassifierCV.decision_function|linear|coef_||identity
LinearSVC.decision_function,SGDClassifier.decision_function,Perceptron.decision_function,PassiveAggressiveClassifier.decision_function|linear|coef_||identity
LinearDiscriminantAnalysis.decision_function,SGDOneClassSVM.decision_function|linear|coef_||identity
LogisticRegression.predict_proba,LogisticRegressionCV.predict_proba,LinearDiscriminantAnalysis.predict_proba|linear|coef_||logistic
LogisticRegression.predict_log_proba,LogisticRegressionCV.predict_log_proba,LinearDiscriminantAnalysis.predict_log_proba|linear|coef_||log_logistic
PoissonRegressor.predict,GammaRegressor.predict|linear|coef_||exp
TweedieRegressor.predict|linear|coef_|link,power|tweedie
"""


def fn_member_find(name: String) raises -> Int:
    """The rule of the estimator's method `name`, -1 when the table has none. Once per node per session."""
    var row = String("")
    var line = rule_row(MEMBER_RULES, name, row)
    return -1 if line < 0 else FN_RULE_MEMBER_FIRST + line


def _line(name: String) raises -> List[String]:
    """The five columns of a method's line."""
    var row = String("")
    _ = rule_row(MEMBER_RULES, name, row)
    return rule_cut(row, ord("|"))


def fn_member_params(rule: Int) raises -> List[String]:
    """The construction parameters rule `rule` reads (none for a node without one). Once per node per session."""
    var none = List[String]()
    if rule < FN_RULE_MEMBER_FIRST or rule > FN_RULE_MEMBER_LAST:
        return none^
    var rows = rule_cut(String(MEMBER_RULES), ord("\n"))
    var columns = rule_cut(rows[rule - FN_RULE_MEMBER_FIRST], ord("|"))
    if columns[3].byte_length() == 0:
        return none^
    return rule_cut(columns[3], ord(","))


def member_rule_word(values: List[SchemaValue]) -> Int:
    """One word that tells two sets of a rule's parameters apart, above the bits an output and its dtype take in a
    binding's signature (autograd/ops_api.mojo `_function_graph`)."""
    var h = UInt64(0xCBF29CE484222325)
    for k in range(len(values)):  # small-loop(a rule's parameters: one or two)
        h = _fnv(h, UInt64(values[k].kind + 1))
        h = _fnv(h, bitcast[DType.uint64](values[k].number))
        var view = values[k].text.as_bytes()
        for i in range(len(view)):  # small-loop(a parameter's word)
            h = _fnv(h, UInt64(view[i]))
        for i in range(len(values[k].numbers)):  # small-loop(a pair of bounds)
            h = _fnv(h, bitcast[DType.uint64](values[k].numbers[i]))
    return Int(h & UInt64(0xFFFFFFFF)) << 20


def member_rule_words(name: String) raises -> String:
    """What the refusal of a backward through an estimator's method adds, nothing for a function (error path only). A
    class's name starts with a capital letter, a function's path does not."""
    var view = name.as_bytes()
    if len(view) == 0 or Int(view[0]) < ord("A") or Int(view[0]) > ord("Z"):
        return String("")
    if fn_member_find(name) >= 0:
        return String(". Its rule serves the gradient with respect to X of a state fitted on tensors that require none: "
                      + "fit on detached tensors")
    return String(". An estimator's method has a rule where its fitted map has a derivative in closed form (the scalers, "
                  + "the linear projections, the linear and logistic models, on a fitted state); trees, forests, "
                  + "boosting, neighbours' votes and cluster labels run forward only")


def _state_text() -> String:
    return String("{\"@state\": {\"@input\": 0}}")


def _read(mut p: RuleProgram, call: RuleCall, state: Int, name: String, dims: List[Int]) raises -> Int:
    """Fitted attribute `name` of the call's state (value `state` of program `p`), laid out as `dims`: a class presents
    a vector where there is one target, a matrix where there are more."""
    var dot = call.name.rfind(".")
    var path = String(call.name[byte=:dot]) + "." + name
    var shape = ShapeN.of(dims)
    var held = p.node(OPS_FUNCTION, [state], fn_node_words(path, _state_text()), List[Float32](), shape)
    var ints: List[Int] = [0]
    for k in range(len(dims)):  # small-loop(one or two axes)
        ints.append(dims[k])
    return p.node(_RESHAPE, [held], ints, List[Float32](), shape)


def _keep(mut r: RuleBuild, call: RuleCall, state: Int, name: String, dims: List[Int]) raises -> Int:
    """`_read` of the forward program, kept for the backward."""
    var v = _read(r.forward, call, state, name, dims)
    r.forward.answer(v)
    r.saved.append(len(r.forward.p.outs) - 1)
    return r.backward.input(r.forward.shapes[v], False)


def fn_member_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of an estimator's method into `r`; False: no rule for this call (module note). The call's named
    values are the state's construction parameters (autograd/ops_api.mojo `_member_graph`)."""
    var x = call.array("X")
    var state = call.array("@state")
    # (an input more: the state was fitted on a tensor that requires a gradient)
    if x < 0 or state < 0 or len(call.in_shapes) != 2 or call.output != 0 or call.in_ids[x]:
        return False
    if call.in_shapes[x].ndim != 2 or call.out_shape.ndim < 1 or call.out_shape.ndim > 2 or call.complex:
        return False
    var columns = _line(call.name)
    var n = call.in_shapes[x].d[0]
    var d = call.in_shapes[x].d[1]
    if columns[1] == "linear":
        return _linear(call, r, x, state, columns[2], columns[4], n, d)
    if call.out_shape.ndim != 2:
        return False
    var c = call.out_shape.d[1]
    if columns[1] == "over" or columns[1] == "times":
        return _scale(call, r, x, state, columns[1] == "over", columns[2], d)
    var project = columns[1] == "project"
    var whiten = call.truth("whiten", False)
    var rows = c if project else d
    var kept = _keep(r, call, state, columns[2], [rows, d if project else c])
    var spread = -1
    if whiten:
        var variance = _read(r.forward, call, state, "explained_variance_", [rows])
        var root = r.forward.sqrt(variance)
        r.forward.answer(root)
        r.saved.append(len(r.forward.p.outs) - 1)
        spread = r.backward.input(r.forward.shapes[root], False)
        if project:
            var seen = _read(r.guard, call, state, "explained_variance_", [rows])
            var none = r.guard.number(seen, Float32(0))
            var flag = r.guard.compare(RULE_EQ, seen, none)
            r.refuse_if(flag, "a component whose variance is 0 is not divided by it")
    var g = r.gradient()
    if project:
        if spread >= 0:
            g = r.backward.div(g, spread)
        var pulled = r.backward.matmul(g, kept)
        r.give(x, pulled)
        return True
    var turned = r.backward.transpose(kept)
    var back = r.backward.matmul(g, turned)
    if spread >= 0:
        back = r.backward.mul(back, spread)
    r.give(x, back)
    return True


def _scale(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, over: Bool, attribute: String, d: Int) raises -> Bool:
    """A scaler, one factor a column, and its clip: a clipped answer lies on a bound, where the answer is constant."""
    var divides = call.truth("with_std", True) and call.truth("with_scaling", True)
    var low = Float32(-1)
    var high = Float32(1)
    var clips = call.truth("clip", False)
    var bounds = call.at("feature_range")
    if bounds >= 0:
        if len(call.values[bounds].numbers) != 2:
            return False
        low = Float32(call.values[bounds].numbers[0])
        high = Float32(call.values[bounds].numbers[1])
    if call.at("max_value") >= 0:
        clips = True
        high = Float32(call.real("max_value", 0.0))
        low = -high
    var factor = -1
    if divides:
        factor = _keep(r, call, state, attribute, [d])
    var y = -1
    if clips:
        y = r.keep_answer()
    var g = r.gradient()
    if factor >= 0:
        g = r.backward.div(g, factor) if over else r.backward.mul(g, factor)
    if clips:
        var least = r.backward.number(y, low)
        var most = r.backward.number(y, high)
        var above = r.backward.compare(RULE_GT, y, least)
        var below = r.backward.compare(RULE_LT, y, most)
        var free = r.backward.mul(above, below)
        g = r.backward.mul(g, free)
    r.give(x, g)
    return True


def _linear(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, attribute: String, link: String, n: Int,
            d: Int) raises -> Bool:
    """A linear model's answer through its link."""
    var k = call.out_shape.d[1] if call.out_shape.ndim == 2 else 1
    var classes = link == "logistic" or link == "log_logistic"
    if classes and k < 2:
        return False
    var targets = 1 if classes and k == 2 else k
    var mean = link == "exp"
    if link == "tweedie":
        var word = call.text("link", String("auto"))
        mean = word == "log" or (word == "auto" and call.real("power", 0.0) > 0.0)
    var weights = _keep(r, call, state, attribute, [targets, d])
    var y = -1
    if classes or mean:
        y = r.keep_answer()
    var g = r.gradient()
    var dz = g
    if mean:
        dz = r.backward.mul(g, y)
    elif classes:
        dz = _class_scores(r.backward, g, y, k, link == "log_logistic")
    var rows = r.backward.reshape(dz, [n, targets])
    var pulled = r.backward.matmul(rows, weights)
    r.give(x, pulled)
    return True


def _class_scores(mut p: RuleProgram, g: Int, y: Int, k: Int, logs: Bool) raises -> Int:
    """The gradient of the scores Z under the probabilities Y (n, k), or their logarithms (module note)."""
    if k == 2:
        var g0 = p.narrow(g, 1, 0, 1)
        var g1 = p.narrow(g, 1, 1, 1)
        var y0 = p.narrow(y, 1, 0, 1)
        var y1 = p.narrow(y, 1, 1, 1)
        if logs:
            var p0 = p._unary(_EXP, y0)
            var p1 = p._unary(_EXP, y1)
            var one = p.mul(g1, p0)
            var zero = p.mul(g0, p1)
            return p.sub(one, zero)
        var both = p.mul(y0, y1)
        var pull = p.sub(g1, g0)
        return p.mul(pull, both)
    if logs:
        var shares = p._unary(_EXP, y)
        var total = p.sum(g, [1])
        var part = p.mul(shares, total)
        return p.sub(g, part)
    var weighted = p.mul(g, y)
    var total = p.sum(weighted, [1])
    var centred = p.sub(g, total)
    return p.mul(y, centred)
