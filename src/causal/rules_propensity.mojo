# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""causal.compute_propensity_score THROUGH ITS LOGISTIC FIT (lane w1268), over autograd/function_rule_state.mojo; answered by
causal/rule_rows_causal.mojo. The model it fits itself has one strength, C = 1, an L2 penalty and an unpenalized intercept, so its
coefficients w and intercept b are where

  F(w, b) = (w + sum_i (p_i - t_i) x_i,  sum_i (p_i - t_i)) = 0,    p_i = 1 / (1 + exp(-x_i w - b))

and move with X by the implicit function theorem: d(w, b) = -H^-1 dF, H the derivative of F in (w, b), a symmetric matrix. The scores
are the model's chances of X_pred (of X where it is None), constant where clip_bounds holds them.

A MODEL THE CALL WRITES (p_model, audit w1268a): its w stands where w is over its C; without a penalty, not at all; with 'l1' the sign of
w over C, a constant, and a coefficient that is 0 stays 0 while its slope is below 1 / C. Without an intercept b is 0.

SERVED: p, coef_ and intercept_, in X and X_pred. REFUSED in words: a p_model made by another node; the scores of calibrate_p, the shares
of treated units in pools of scores: they move by jumps alone, where two scores change places; treatment, which is 0 or 1.

CARE: once per node, output and set of shapes; one solve of the features and one. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_NULL, JSON_STRING, JsonDoc, json_kind, json_member
from optimize.rule_arguments import rule_absent, rule_numbers, rule_opened, rule_text_is, rule_truth
from autograd.function_rule_kit import RuleCall, RULE_EQ, rule_mark
from autograd.function_rule_rows import _column, _row
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked
from autograd.function_rule_steps import _counting, _formula

comptime PROPENSITY_RULE = 22320


def propensity_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "causal.compute_propensity_score":
        return String("")
    return String(". Its rule serves X and X_pred, with the model it fits itself (p_model=None) or a LogisticRegressionPropensityModel ") + (
        "written in the call by its settings; the scores of calibrate_p=True are shares of treated units, constant until two scores change "
        "places, and have none")


struct _Model(Movable):
    """What the rule reads of the logistic model: the second derivative of its penalty, whether that is l1, whether there is an
    intercept, and the bounds of a score."""
    var ridge: Float64
    var lasso: Bool
    var intercept: Bool
    var low: Float64
    var high: Float64

    def __init__(out self):
        self.ridge = 1.0
        self.lasso = False
        self.intercept = True
        self.low = 0.001
        self.high = 0.999


def _bounds(values: List[Float64], mut model: _Model) -> Bool:
    if len(values) != 2:
        return False
    model.low = values[0]
    model.high = values[1]
    return True


def _settings(call: RuleCall, mut model: _Model) raises -> Bool:
    """The model of the call: the function's own with its clip_bounds, or p_model's settings as the call wrote them. False: p_model is an
    object made elsewhere, whose settings a binding cannot hold."""
    if call.at("p_model") < 0:
        var at = call.at("clip_bounds")
        return at < 0 or _bounds(call.values[at].numbers, model)
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    var made = json_member(doc, root, "p_model")
    if json_kind(doc, json_member(doc, made, "@make")) != JSON_STRING:
        return False
    var strength: List[Float64] = [1.0]
    if not rule_absent(doc, made, String("C")):
        strength.clear()
        if not rule_numbers(doc, made, String("C"), strength) or len(strength) != 1 or not (strength[0] > 0.0):
            return False
    model.ridge = 1.0 / strength[0]
    var penalty = json_member(doc, made, "penalty")
    if penalty >= 0 and not rule_text_is(doc, made, String("penalty"), String("l2")):
        model.ridge = 0.0  # (l1 bends nowhere, and no penalty is none)
        model.lasso = rule_text_is(doc, made, String("penalty"), String("l1"))
        if not model.lasso and json_kind(doc, penalty) != JSON_NULL:
            return False
    if json_member(doc, made, "fit_intercept") >= 0:
        model.intercept = rule_truth(doc, made, String("fit_intercept"))
    if rule_absent(doc, made, String("clip_bounds")):
        return True
    var bounds = List[Float64]()
    return rule_numbers(doc, made, String("clip_bounds"), bounds) and _bounds(bounds, model)


def propensity_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]):
    """The fitted coefficients and intercept, which every one of its answers is made of."""
    var x = call.array("X")
    outputs.append(1)
    dims.append([call.in_shapes[x].d[1] if x >= 0 and call.in_shapes[x].ndim == 2 else 1])
    outputs.append(2)
    dims.append(List[Int]())


def propensity_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The scores, the coefficients or the intercept as they move with X and X_pred (module note); -1: no rule for these arguments."""
    var x = s.arg(String("X"))
    var t = s.arg(String("treatment"))
    var model = _Model()
    if (call.complex or x < 0 or t < 0 or s.p.rank(x) != 2 or call.output > 2 or s.wants(String("treatment")) or not _settings(call, model)
            or (call.output == 0 and call.truth("calibrate_p", False))):
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    if s.p.shapes[t].count() != n:
        return -1
    var rows = s.p.join([x, s.p.full([n, 1], Float32(1))], 1)
    var theta = _column(s, s.hold(s.p.join([s.p.line(s.others[0]), s.p.line(s.others[1])], 0)))  # (d + 1, 1)
    var chance = _chances(s, rows, theta)
    var apart = s.p.sub(chance, _column(s, s.hold(t)))
    # the penalty's second derivative, of the coefficients alone; and 1 for a number that moves
    var counted = _counting(s.p, d + 1)
    var none = List[String]()
    var ridge = s.hold(_formula(s.p, String("r*lt(k,d)"), [String("r"), String("k"), String("d")],
                                [s.constant(model.ridge), counted, s.constant(Float64(d))], none)[0])
    var moves = s.hold(_formula(s.p, String("where(lt(k,d),where(l,1-eq(w,0),1),i)"), [String("k"), String("d"), String("l"), String("w"),
                                String("i")], [counted, s.constant(Float64(d)), s.constant(1.0 if model.lasso else 0.0), s.p.line(theta),
                                s.constant(1.0 if model.intercept else 0.0)], none)[0])
    var pulled = s.p.add(s.p.matmul(s.p.transpose(rows), apart), s.p.mul(theta, _column(s, ridge)))
    var force = s.p.mul(pulled, _column(s, moves))
    var held = s.hold(rows)
    var bend = s.hold(s.formula(String("p*(1-p)"), [String("p")], [chance]))
    var same = s.p.compare(RULE_EQ, _column(s, counted), _row(s, counted))
    var both = s.p.mul(_column(s, moves), _row(s, moves))
    var data_curve = s.p.mul(both, s.p.matmul(s.p.transpose(held), s.p.mul(held, bend)))
    # (a number that stands has the equation 0 = 0: 1 on the diagonal)
    var stands = s.p.sub(s.p.full([1], Float32(1)), moves)
    var curve = s.hold(s.p.add(data_curve, s.p.mul(same, _row(s, s.p.add(ridge, stands)))))
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var step = s.linear(String("linalg.solve"), [curve, force], members, members, [d + 1, 1])
    var moved = s.p.add(theta, s.p.sub(s.hold(step), step))
    if call.output == 1:
        return stated_beside(s, s.p.line(s.p.narrow(moved, 0, 0, d)))
    if call.output == 2:
        return stated_beside(s, s.p.line(s.p.narrow(moved, 0, d, 1)))
    var asked = s.arg(String("X_pred"))
    var scored = rows
    if asked >= 0:
        if s.p.rank(asked) != 2 or s.p.dim(asked, 1) != d:
            return -1
        scored = s.p.join([asked, s.p.full([s.p.dim(asked, 0), 1], Float32(1))], 1)
    var score = s.p.line(_chances(s, scored, moved))
    var low = model.low
    var high = model.high
    var known = s.hold(s.p.line(s.answer))
    var inside = s.hold(s.formula(String("gt(p,a)*lt(p,b)"), [String("p"), String("a"), String("b")],
                                  [known, s.constant(low), s.constant(high)]))
    var made = s.p.pick(inside, score, known)
    stated_checked(s, made, known, "0.0001")
    return stated_beside(s, made)


def _chances(mut s: RuleStatement, rows: Int, theta: Int) raises -> Int:
    """(n, 1): the logistic function of rows (n, k) theta (k, 1)."""
    return s.formula(String("1/(1+exp(0-z))"), [String("z")], [s.p.matmul(rows, theta)])
