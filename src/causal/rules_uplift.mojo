# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE UPLIFT AND QINI CURVES AND THE TRIMMING BAND AS THEIR OWN FORMULAS (causal/uplift.mojo, causal/propensity.mojo), over
autograd/function_rule_state.mojo; answered by causal/rule_rows_causal.mojo.

  uplift_curve, qini_curve   with the rows in the order of their scores and P1(k), P0(k) the sums of the treated and the control
                             outcomes of the first k: k (P1 / n1 - P0 / n0), P1 - P0 n1 / n0
  trim_propensity            the band of the Crump rule, a = 1/2 - sqrt(1/4 - 1 / g), g = 2 (g_1 + .. + g_k) / k over the k smallest
                             1 / (p (1 - p)) it keeps

WHICH ARGUMENTS MOVE THEM: the outcomes y_true (sums, at an order that stands) and the propensities. The scores and the treatment
decide the order and the arms alone: a curve is a step function of them, and a gradient in them is refused; so is one of the points'
places, which are whole numbers of rows.
NO RULE: perfect_uplift_curve, perfect_qini_curve, uplift_auc_score and qini_auc_score take outcomes of 0 and 1 alone (causal/
fn_entry.mojo `_binary_y`): no outcome beside one of theirs has an answer, so there is nothing to differentiate.

THE CHECK: where a formula does not give the function's own answer to 0.002 of its size, the backward is refused in words.

CARE: once per node, output and set of shapes; a statement is one sort, running sums and gathers of the rows, no pair table. State:
none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_LE
from autograd.function_rule_rows import _row, _running, wants_only
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked
from autograd.function_rule_steps import _counting, _index


def uplift_has(name: String) -> Bool:
    """Whether function `name` has its rule here."""
    return name == "causal.uplift_curve" or name == "causal.qini_curve" or name == "causal.trim_propensity"


def uplift_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "causal.trim_propensity":
        return String(". Its rule serves propensity; which rows are kept is a decision")
    if uplift_has(name):
        return String(". Its rule serves y_true; the scores and the treatment decide the order and the arms, and a curve is a step ") + (
            "function of them")
    if name.startswith("causal.perfect_") or name.endswith("lift_auc_score") or name == "causal.qini_auc_score":
        return String(". Its outcomes are 0 or 1 and nothing between, and its scores count by their order: uplift_curve and ") + (
            "qini_curve have a rule in the outcomes")
    return String("")


def uplift_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents: a curve's points, how many rows are before each."""
    if call.output == 1 and call.name != "causal.trim_propensity":
        outputs = [0]
        dims = [[call.out_shape.count()]]


def uplift_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The formula of the output asked for, -1 where these arguments have none here."""
    if call.complex or call.output != 1:
        return -1
    if call.name == "causal.trim_propensity":
        return _band(call, s) if wants_only(s, [String("propensity")]) else -1
    var y = s.arg(String("y_true"))
    var t = s.arg(String("treatment"))
    var score = s.arg(String("uplift"))
    if y < 0 or t < 0 or score < 0 or not wants_only(s, [String("y_true")]):
        return -1
    var n = s.p.shapes[y].count()
    if n < 2 or n >= 16777216 or s.p.shapes[t].count() != n or s.p.shapes[score].count() != n:
        return -1
    var arm = s.hold(s.p.compare(RULE_EQ, _row(s, t), s.p.full([1, 1], Float32(1))))
    var made = s.p.line(_curve(s, _row(s, y), arm, _row(s, score), s.p.line(s.others[0]), call.name == "causal.qini_curve"))
    stated_checked(s, made, s.answer)
    return made


def _curve(mut s: RuleStatement, y: Int, arm: Int, score: Int, points: Int, qini: Bool) raises -> Int:
    """The curve after the first `points` (m) rows of the descending order of `score` (1, n)."""
    var order = s.places(s.hold(score), True)
    var m = s.p.dim(points, 0)
    var other = s.p.sub(s.p.full([1, 1], Float32(1)), arm)
    var treated = _sums_at(s, s.p.mul(y, arm), order, points)
    var control = _sums_at(s, s.p.mul(y, other), order, points)
    var count = s.hold(_sums_at(s, arm, order, points))
    var names: List[String] = [String("p"), String("q"), String("a"), String("k")]
    var given: List[Int] = [treated, control, count, s.p.reshape(points, [m])]
    if qini:
        return s.formula(String("C=k-a; p-where(gt(C,0),q*a/where(gt(C,0),C,1),0)"), names, given)
    return s.formula(String("C=k-a; k*(where(gt(a,0),p/where(gt(a,0),a,1),0)-where(gt(C,0),q/where(gt(C,0),C,1),0))"), names, given)


def _sums_at(mut s: RuleStatement, values: Int, order: Int, points: Int) raises -> Int:
    """(m): the sums of the first `points` of `values` (1, n) in the order `order`."""
    var sums = s.p.line(s.p.pad(_running(s, s.picked(values, order), 1, False), 1, 1, 0))
    return _index(s.p, sums, [points], [s.p.dim(points, 0)])


def _band(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var given = s.arg(String("propensity"))
    if given < 0 or s.arg(String("bounds")) >= 0:
        return -1
    if call.text("method", String("crump")) == "bounds" and call.text("bounds", String("")) != "crump":
        return stated_beside(s, s.answer)  # (the band that was given, or none: a constant of the propensities everywhere)
    var n = s.p.shapes[given].count()
    if n >= 16777216:
        return -1
    var g = s.formula(String("1/(p*(1-p))"), [String("p")], [_row(s, given)])
    var ordered = s.sorted(g)
    var sums = _running(s, ordered, 1, False)
    var place = s.p.reshape(s.p.add(_counting(s.p, n), s.p.full([1], Float32(1))), [1, n])
    # the largest k whose k-th value is at most twice the mean of the first k; no trimming where the largest value is at most
    # twice the mean of all
    var inside = s.formula(String("le(g,2*t/k)*k"), [String("g"), String("t"), String("k")], [ordered, sums, place])
    var kept = s.hold(s.p.largest(inside, [1]))
    var trims = s.hold(s.formula(String("gt(m,2*t/n)"), [String("m"), String("t"), String("n")],
                                 [s.p.narrow(ordered, 1, n - 1, 1), s.p.narrow(sums, 1, n - 1, 1), s.constant(Float64(n))]))
    var total = s.p.sum(s.p.mul(ordered, s.p.compare(RULE_LE, place, kept)), [1])
    var low = s.p.line(s.formula(String("where(f,0.5-sqrt(0.25-k/(2*t)),0)"), [String("f"), String("k"), String("t")],
                                 [trims, kept, total]))
    var made = s.p.join([low, s.p.sub(s.constant(1.0), low)], 0)
    stated_checked(s, made, s.answer)
    return made
