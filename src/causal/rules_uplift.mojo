# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE UPLIFT AND QINI CURVES, THEIR AREAS AND THE TRIMMING BAND AS THEIR OWN FORMULAS (causal/uplift.mojo, causal/propensity.mojo),
over autograd/function_rule_state.mojo; answered by causal/rule_rows_causal.mojo.

  uplift_curve, qini_curve               with the rows in the order of their scores and P1(k), P0(k) the sums of the treated and the
                                         control outcomes of the first k: k (P1 / n1 - P0 / n0), P1 - P0 n1 / n0
  perfect_uplift_curve, perfect_qini_curve   the same in the order of the best ranking; the three points of the perfect Qini curve
  uplift_auc_score, qini_auc_score       (A - B) / (A* - B): trapezoids, B the triangle under the perfect curve's last point
  trim_propensity                        the band of the Crump rule, a = 1/2 - sqrt(1/4 - 1 / g), g = 2 (g_1 + .. + g_k) / k over the
                                         k smallest 1 / (p (1 - p)) it keeps

WHICH ARGUMENTS MOVE THEM: the outcomes y_true (sums, at an order that stands) and the propensities. The scores and the treatment
decide the order and the arms alone: between two orders they move nothing, and their gradient is said to be 0. A perfect ranking is
read from outcomes of 0 and 1; it stands while they move.

THE CHECK: where a formula does not give the function's own answer to 0.002 of its size, the backward is refused in words.

CARE: once per node, output and set of shapes; a statement is one sort, running sums and gathers of the rows, no pair table. State:
none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_LE, RULE_NE
from autograd.function_rule_rows import _row, _running
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked
from autograd.function_rule_steps import _add_at, _counting, _index


def uplift_has(name: String) -> Bool:
    """Whether function `name` has its rule here."""
    return (name == "causal.uplift_curve" or name == "causal.qini_curve" or name == "causal.perfect_uplift_curve"
            or name == "causal.perfect_qini_curve" or name == "causal.uplift_auc_score" or name == "causal.qini_auc_score"
            or name == "causal.trim_propensity")


def uplift_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if not uplift_has(name):
        return String("")
    if name == "causal.trim_propensity":
        return String(". Its rule serves propensity; which rows are kept is a decision")
    return String(". Its rule serves y_true; the scores and the treatment decide the order and the arms, and between two orders they "
                  + "move nothing")


def uplift_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents: a curve's points, how many rows are before each."""
    if call.output == 1 and call.name.endswith("lift_curve") or call.output == 1 and call.name == "causal.qini_curve":
        outputs = [0]
        dims = [[call.out_shape.count()]]


def uplift_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The formula of the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name == "causal.trim_propensity":
        return _band(call, s)
    var y = s.arg(String("y_true"))
    var t = s.arg(String("treatment"))
    if y < 0 or t < 0:
        return -1
    var n = s.p.shapes[y].count()
    if n < 2 or n >= 16777216 or s.p.shapes[t].count() != n:
        return -1
    var arm = s.hold(s.p.compare(RULE_EQ, _row(s, t), s.p.full([1, 1], Float32(1))))
    var made: Int
    if call.name.endswith("_auc_score"):
        var score = s.arg(String("uplift"))
        if score < 0 or s.p.shapes[score].count() != n:
            return -1
        made = _score(call, s, _row(s, y), arm, _row(s, score))
    elif call.name == "causal.perfect_qini_curve":
        var points = _perfect_qini(call, s, _row(s, y), arm)
        made = s.p.narrow(points, 0, call.output, 1)
        if call.out_shape.count() != 3:
            return -1
    elif call.output == 0:
        made = s.answer  # (how many rows each point stands after: whole numbers)
    else:
        var score = _best_order(s, _row(s, y), arm) if call.name == "causal.perfect_uplift_curve" else s.arg(String("uplift"))
        if score < 0 or s.p.shapes[score].count() != n:
            return -1
        made = _curve(s, _row(s, y), arm, _row(s, score), s.p.line(s.others[0]), call.name == "causal.qini_curve")
    made = s.p.line(made)
    stated_checked(s, made, s.answer)
    return stated_beside(s, made)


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


def _best_order(mut s: RuleStatement, y: Int, arm: Int) raises -> Int:
    """The scores of the best ranking (causal/bodies.mojo `perfect_uplift_value`), which stand while the outcomes move."""
    var still = s.hold(y)
    var names: List[String] = [String("y"), String("t")]
    var responders = s.p.sum(s.formula(String("eq(y,1)*(1-t)"), names, [still, arm]), [1])
    var silent = s.p.sum(s.formula(String("eq(y,0)*t"), names, [still, arm]), [1])
    return s.hold(s.formula(String("2*eq(y,t)+where(gt(c,d),y,t)"), [String("y"), String("t"), String("c"), String("d")],
                            [still, arm, responders, silent]))


def _area(mut s: RuleStatement, y: Int, arm: Int, score: Int, qini: Bool, mut last: Int) raises -> Int:
    """The area under the curve in the order of `score`, whose points are the ends of the runs of equal scores; `last`: the curve's
    value after every row. The runs are numbered, their lengths added up, and past the last run the end repeats: a step of width 0."""
    var n = s.p.dim(y, 1)
    var ordered = s.p.line(s.picked(s.hold(score), s.places(s.hold(score), True)))
    var changes = s.p.compare(RULE_NE, s.p.narrow(ordered, 0, 1, n - 1), s.p.narrow(ordered, 0, 0, n - 1))
    var run = _running(s, s.p.pad(changes, 0, 1, 0), 0, False)
    var lengths = _add_at(s.p, [n], [run], [n], s.p.full([n], Float32(1)))
    var ends = s.hold(s.p.pad(_running(s, lengths, 0, False), 0, 1, 0))  # (n + 1): 0, then where each run ends
    var curve = _curve(s, y, arm, score, ends, qini)
    last = s.p.narrow(curve, 0, n, 1)
    var steps = s.p.sub(s.p.narrow(ends, 0, 1, n), s.p.narrow(ends, 0, 0, n))
    var both = s.p.add(s.p.narrow(curve, 0, 1, n), s.p.narrow(curve, 0, 0, n))
    return s.p.scale(s.total(s.p.mul(steps, both)), Float32(0.5))


def _perfect_qini(call: RuleCall, mut s: RuleStatement, y: Int, arm: Int) raises -> Int:
    """(2, 3): the places and the values of the three points: (0, 0); the treated outcomes' sum twice, or r twice without negative
    effects; (n, r), r = the treated sum less n1 / n0 times the control one."""
    var n = s.p.dim(y, 1)
    var other = s.p.sub(s.p.full([1, 1], Float32(1)), arm)
    var treated = s.total(s.p.mul(y, arm))
    var control = s.total(s.p.mul(y, other))
    var level = s.formula(String("p-a*q/(n-a)"), [String("p"), String("q"), String("a"), String("n")],
                          [treated, control, s.total(arm), s.constant(Float64(n))])
    var middle = treated if call.truth("negative_effect", True) else level
    var none = s.constant(0.0)
    var places = s.p.join([none, middle, s.constant(Float64(n))], 0)
    var heights = s.p.join([none, middle, level], 0)
    return s.p.join([s.p.reshape(places, [1, 3]), s.p.reshape(heights, [1, 3])], 0)


def _score(call: RuleCall, mut s: RuleStatement, y: Int, arm: Int, score: Int) raises -> Int:
    var n = s.p.dim(y, 1)
    var qini = call.name == "causal.qini_auc_score"
    var last = -1
    var area = _area(s, y, arm, score, qini, last)
    var perfect: Int
    if qini:
        var points = _perfect_qini(call, s, y, arm)
        var places = s.p.narrow(points, 0, 0, 1)
        var heights = s.p.narrow(points, 0, 1, 1)
        var steps = s.p.sub(s.p.narrow(places, 1, 1, 2), s.p.narrow(places, 1, 0, 2))
        var both = s.p.add(s.p.narrow(heights, 1, 1, 2), s.p.narrow(heights, 1, 0, 2))
        perfect = s.p.scale(s.total(s.p.mul(steps, both)), Float32(0.5))
        last = s.p.line(s.p.narrow(heights, 1, 2, 1))
    else:
        perfect = _area(s, y, arm, _best_order(s, y, arm), False, last)
    return s.formula(String("B=0.5*n*l; (a-B)/(p-B)"), [String("a"), String("p"), String("l"), String("n")],
                     [area, perfect, last, s.constant(Float64(n))])


def _band(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var given = s.arg(String("propensity"))
    if given < 0 or call.output != 1:
        return -1
    if s.arg(String("bounds")) >= 0:
        return -1
    if call.text("method", String("crump")) == "bounds" and call.text("bounds", String("")) != "crump":
        return stated_beside(s, s.answer)  # (the band that was given, or none: no propensity moves it)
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
