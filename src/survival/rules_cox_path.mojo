# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PENALIZED COX PATH BY ITS OPTIMALITY CONDITIONS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the
function since lane w1110d, answered by survival/rule_rows_survival.mojo), over autograd/function_rule_state.mojo:
survival.cox_elastic_net_path, with the gradient and the Hessian of the partial likelihood on the coefficients that are not 0 (the
solver writes exact zeros).

CARE: once per node, output and set of shapes; the loop is over the penalties. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LT
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_support import _in, _moving, _solve

comptime _MOST_VALUES = 67108864


def cox_path_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "survival.cox_elastic_net_path":
        return String("")
    return String(". Its rule serves the coefficients (and the grid's alphas) in X, with normalize=False and without weights of the "
                  + "subjects or of the penalty")


def cox_path_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other output the statement reads: the alphas for the coefficients."""
    if call.output == 1 and call.out_shape.ndim == 2:
        outputs = [0]
        dims = [[call.out_shape.d[0]]]


def cox_path_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """On the coefficients that are in: (gradient of the partial log likelihood) / n = a (r sign(b) + (1 - r) b). For each event the
    weights q_j of the subjects at risk (Efron: less a part of the tie's own) give the mean and the covariance of the covariates."""
    var x = s.arg(String("X"))
    var time = s.arg(String("durations"))
    if x < 0 or time < 0 or s.p.rank(x) != 2 or call.output > 1 or call.truth("normalize", False):
        return -1
    if s.arg(String("weights")) >= 0 or s.arg(String("penalty_factor")) >= 0 or s.arg(String("alphas")) >= 0 and s.wants(String("alphas")):
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    if n * n > _MOST_VALUES or n * d > _MOST_VALUES:
        return -1
    var share = call.real("l1_ratio", 0.5)
    var row = s.p.reshape(time, [1, n])
    var column = s.p.reshape(time, [n, 1])
    var event = s.p.full([n, 1], Float32(1))
    if s.arg(String("event_observed")) >= 0:
        event = s.formula(String("where(eq(e,0),0,1)"), [String("e")], [s.p.reshape(s.arg(String("event_observed")), [n, 1])])
    var risk = s.p.compare(RULE_GE, row, column)
    var ties = s.p.mul(s.p.compare(RULE_EQ, row, column), s.p.mul(event, s.p.transpose(event)))
    if s.arg(String("entry")) >= 0:
        risk = s.p.mul(risk, s.p.compare(RULE_LT, s.p.reshape(s.arg(String("entry")), [1, n]), column))
    if s.arg(String("strata")) >= 0:
        var of = s.arg(String("strata"))
        var same = s.p.compare(RULE_EQ, s.p.reshape(of, [1, n]), s.p.reshape(of, [n, 1]))
        risk = s.p.mul(risk, same)
        ties = s.p.mul(ties, same)
    if call.text("ties", String("breslow")) == "efron":
        var before = s.p.sum(s.p.mul(ties, s.p.pattern(n, RULE_GT)), [1])
        var many = s.p.sum(ties, [1])
        var part = s.formula(String("where(gt(m,0),b/where(gt(m,0),m,1),0)"), [String("b"), String("m")], [before, many])
        risk = s.p.sub(risk, s.p.mul(part, ties))
    var centred = s.p.sub(x, s.hold(s.mean(x, [0])))
    if call.output == 0:
        # the grid's first alpha, the greatest |gradient at 0| / (n r); the others are fixed parts of it
        if s.arg(String("alphas")) >= 0 or share <= 0.0:
            return -1
        var known = s.p.line(s.answer)
        var none = s.p.full([d, 1], Float32(0))
        var most = s.p.worst(s.p.abs(_score(s, centred, none, risk, event)))
        return s.p.mul(known, s.p.div(most, s.hold(most)))
    if len(s.others) != 1:
        return -1
    var count = call.out_shape.d[0]
    if count > 256:
        return -1
    var levels = s.p.line(s.others[0])
    if s.arg(String("alphas")) < 0:
        if share <= 0.0:
            return -1
        var none = s.p.full([d, 1], Float32(0))
        var most = s.p.worst(s.p.abs(_score(s, centred, none, risk, event)))
        levels = s.p.mul(levels, s.p.div(most, s.hold(most)))
    var unit = s.p.pattern(d, RULE_EQ)
    var rows = List[Int]()
    for k in range(count):  # driver-loop: over the path's penalties, each of which has a system of its own
        var b = s.p.transpose(s.p.narrow(s.p.reshape(s.answer, [count, d]), 0, k, 1))  # (d, 1)
        var inside = _in(s, b)
        var level = s.p.reshape(s.p.narrow(levels, 0, k, 1), [1, 1])
        var slope = s.p.scale(_score(s, centred, b, risk, event), Float32(1.0 / Float64(n)))
        var penalty = s.p.add(s.p.scale(s.p.sign(b), Float32(share)), s.p.scale(b, Float32(1.0 - share)))
        var apart = s.p.sub(slope, s.p.mul(level, penalty))
        s.refuse(s.formula(String("i*(1-le(abs(r),0.02*l+0.001*m))"), [String("i"), String("r"), String("l"), String("m")],
                           [inside, s.hold(apart), s.hold(level), s.hold(s.p.reshape(s.p.worst(levels), [1, 1]))]),
                 String("the solver stopped before a solution"))
        var short = s.p.mul(inside, _moving(s, apart))
        # the curvature: over the events, the covariance of the covariates under q
        var held = s.hold(centred)
        var q = _parts(s, held, b, risk, event)
        var mean = s.p.matmul(q, held)
        var second = s.p.matmul(s.p.transpose(s.p.mul(held, s.p.transpose(s.p.sum(q, [0])))), held)
        var bend = s.p.scale(s.p.sub(second, s.p.matmul(s.p.transpose(mean), mean)), Float32(1.0 / Float64(n)))
        var both = s.p.mul(inside, s.p.transpose(inside))
        var rest = s.p.sub(s.p.number(inside, Float32(1)), inside)
        var ridge = s.p.add(s.p.scale(s.p.mul(level, inside), Float32(1.0 - share)), rest)
        var system = s.hold(s.p.add(s.p.mul(bend, both), s.p.mul(unit, ridge)))
        rows.append(s.p.transpose(s.p.add(b, _solve(s, system, short))))
    return s.p.join(rows, 0)


def _parts(mut s: RuleStatement, x: Int, b: Int, risk: Int, event: Int) raises -> Int:
    """(n, n): the share of subject j in the risk set of event i, 0 in the rows without an event."""
    var score = s.exp(s.p.matmul(x, b))
    var each = s.p.mul(s.p.mul(risk, event), s.p.transpose(score))
    var total = s.p.sum(each, [1])
    var safe = s.p.sub(s.p.number(event, Float32(1)), event)
    return s.p.div(each, s.p.add(total, safe))


def _score(mut s: RuleStatement, x: Int, b: Int, risk: Int, event: Int) raises -> Int:
    """(d, 1): the gradient of the partial log likelihood: over the events, x_i less the mean of its risk set."""
    var rest = s.p.sub(s.p.mul(x, event), s.p.matmul(_parts(s, x, b, risk, event), x))
    return s.p.transpose(s.p.sum(rest, [0]))
