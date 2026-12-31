# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""causal.compute_propensity_score THROUGH ITS LOGISTIC FIT (lane w1268), over autograd/function_rule_state.mojo; answered by
causal/rule_rows_causal.mojo. The model it fits itself has one strength, C = 1, an L2 penalty and an unpenalized intercept, so its
coefficients w and intercept b are where

  F(w, b) = (w + sum_i (p_i - t_i) x_i,  sum_i (p_i - t_i)) = 0,    p_i = 1 / (1 + exp(-x_i w - b))

and move with X by the implicit function theorem: d(w, b) = -H^-1 dF, H the derivative of F in (w, b), a symmetric matrix. The scores
are the model's chances of X_pred (of X where it is None), constant where clip_bounds holds them.

SERVED: p, coef_ and intercept_, in X and X_pred. REFUSED in words: a model that is given (p_model), whose strength is its own;
calibrate_p, a step function of the scores; treatment, which is 0 or 1.

CARE: once per node, output and set of shapes; one solve of the features and one. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, rule_mark
from autograd.function_rule_rows import _column, _row
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked
from autograd.function_rule_steps import _counting, _formula

comptime PROPENSITY_RULE = 22320


def propensity_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "causal.compute_propensity_score":
        return String("")
    return String(". Its rule serves X and X_pred, with the model it fits itself (p_model=None) and calibrate_p=False")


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
    if (call.complex or x < 0 or t < 0 or s.p.rank(x) != 2 or call.output > 2 or s.wants(String("treatment")) or call.at("p_model") >= 0
            or call.truth("calibrate_p", False)):
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    if s.p.shapes[t].count() != n:
        return -1
    var rows = s.p.join([x, s.p.full([n, 1], Float32(1))], 1)
    var theta = _column(s, s.hold(s.p.join([s.p.line(s.others[0]), s.p.line(s.others[1])], 0)))  # (d + 1, 1)
    var chance = _chances(s, rows, theta)
    var apart = s.p.sub(chance, _column(s, s.hold(t)))
    # 1 for a coefficient, 0 for the intercept
    var counted = _counting(s.p, d + 1)
    var free = s.hold(_formula(s.p, String("lt(k,d)"), [String("k"), String("d")], [counted, s.constant(Float64(d))], List[String]())[0])
    var force = s.p.add(s.p.matmul(s.p.transpose(rows), apart), s.p.mul(theta, _column(s, free)))
    var held = s.hold(rows)
    var bend = s.hold(s.formula(String("p*(1-p)"), [String("p")], [chance]))
    var same = s.p.compare(RULE_EQ, _column(s, counted), _row(s, counted))
    var curve = s.hold(s.p.add(s.p.matmul(s.p.transpose(held), s.p.mul(held, bend)), s.p.mul(same, _row(s, free))))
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
    var low = 0.001
    var high = 0.999
    var at = call.at("clip_bounds")
    if at >= 0:
        if len(call.values[at].numbers) != 2:
            return -1
        low = call.values[at].numbers[0]
        high = call.values[at].numbers[1]
    var known = s.hold(s.p.line(s.answer))
    var inside = s.hold(s.formula(String("gt(p,a)*lt(p,b)"), [String("p"), String("a"), String("b")],
                                  [known, s.constant(low), s.constant(high)]))
    var made = s.p.pick(inside, score, known)
    stated_checked(s, made, known, "0.0001")
    return stated_beside(s, made)


def _chances(mut s: RuleStatement, rows: Int, theta: Int) raises -> Int:
    """(n, 1): the logistic function of rows (n, k) theta (k, 1)."""
    return s.formula(String("1/(1+exp(0-z))"), [String("z")], [s.p.matmul(rows, theta)])
