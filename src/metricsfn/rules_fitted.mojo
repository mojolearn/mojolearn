# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FITTED PARAMETERS OF A CONTINUOUS LAW AS THEY MOVE WITH THE SAMPLE, by the implicit function theorem. With l the log density of one
value, an estimate by maximum likelihood solves F = sum_i dl(x_i) / dtheta = 0 in its free parameters, so
  dtheta = -H^-1 sum_i d2l / dtheta dx_i dx_i,  H = sum_i d2l / dtheta dtheta,
both second derivatives those of the law's own row (metricsfn/rules_laws_table.mojo) differentiated again.

THREE FITS READ IT, in two units: stats.<law>.fit (metricsfn/rules_likelihood.mojo, unit statfit), stats.fit and stats.goodness_of_fit
(metricsfn/rules_samples_last.mojo, unit statfn). A leaf, so that the statistics' unit compiles no rule of the laws: an edit of
rules_likelihood.mojo, rules_laws.mojo or rules_series.mojo rebuilds statfit alone.

CARE: once per node, output and set of shapes; the loops are over a law's parameters. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RULE_LE
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import rule_lowered
from autograd.function_rules_expr import RuleGraph, rule_build, rule_cut, rule_diff


def fitted_parameters(mut s: RuleStatement, columns: List[String], shapes: List[String], x: Int, theta: List[Int], free: List[Int],
                      stands: Int) raises -> List[Int]:
    """The parameters `theta` (the shapes, loc, scale: numbers no gradient passes) of the largest likelihood of the sample x (n), each of
    `free` as it moves with x (module note), in `free`'s order; empty where the law's row has no second derivatives. `columns`: the
    law's row (`law_named`). `stands` (-1: none does): by free parameter, 1 where it stands still for a reason the shapes do not
    show (a search's bound)."""
    var nothing_found = List[Int]()
    var count = len(shapes) + 2
    var marks = rule_cut(columns[1], ord(","))
    if columns[2] == "none":
        return nothing_found^
    for k in range(len(free)):  # small-loop(the free parameters)
        if free[k] < len(shapes) and marks[free[k]].endswith("--"):
            return nothing_found^
    var n = s.p.dim(x, 0)
    # the log density of one value as a graph of x and the parameters, differentiated twice
    var values: List[Int] = [x]
    for j in range(count):  # small-loop(the law's parameters)
        values.append(theta[j])
    var g = RuleGraph()
    var ids = List[Int]()
    for k in range(len(values)):  # small-loop(as above)
        ids.append(g.input(k))
    var made = List[Int]()
    try:
        made = _second_derivatives(g, columns, shapes, ids, free)
    except:
        return nothing_found^  # (a function of the density with no derivative of its own in the library)
    var lowered = rule_lowered(s.p, g, made, values)
    # (first, by free parameter; then the matrix, row by row; then the mixed ones with x)
    var m = len(free)
    var ones = s.p.full([n], Float32(1))
    var sums = List[Int]()
    for k in range(m + m * m):  # small-loop(at most 42 sums)
        var each = s.p.mul(ones, lowered[k])
        sums.append(s.p.sum(each, [0]))
    var slope = s.p.reshape(s.p.join(_some(sums, 0, m), 0), [m, 1])
    var curve = s.p.reshape(s.p.join(_some(sums, m, m * m), 0), [m, m])
    var mixed = List[Int]()
    for k in range(m):  # small-loop(the free parameters)
        mixed.append(s.p.reshape(s.p.mul(ones, lowered[m + m * m + k]), [1, n]))
    return fitted_steps(s, slope, curve, s.p.join(mixed, 0), x, theta, free, stands)


def fitted_steps(mut s: RuleStatement, first: Int, second: Int, across: Int, x: Int, theta: List[Int], free: List[Int],
                 stands: Int) raises -> List[Int]:
    """The parameters `theta` (their last one the scale), each of `free` as it moves with the sample x (n) by the implicit function
    theorem: `first` (m, 1) the slopes of the log likelihood in them, `second` (m, m) its second derivatives, `across` (m, n) those in
    a parameter and a value. `stands`: `fitted_parameters`'. The guard asks that the estimate is a stationary point."""
    var n = s.p.dim(x, 0)
    var m = len(free)
    var slope = first
    var curve = second
    var by_x = across
    var unit = s.p.pattern(m, RULE_EQ)
    if stands >= 0:
        # a parameter that stands still: its row and column those of the identity, its equation 0 = 0
        var goes = s.p.reshape(s.p.sub(s.p.number(stands, Float32(1)), stands), [m, 1])
        slope = s.p.mul(slope, goes)
        by_x = s.p.mul(by_x, goes)
        curve = s.p.add(s.p.mul(curve, s.p.mul(goes, s.p.transpose(goes))),
                        s.p.mul(unit, s.p.sub(s.p.number(goes, Float32(1)), goes)))
    # (the pseudo-inverse, which a singular matrix does not stop: the guard reads what it is worth in words)
    var itself = s.p.sub(curve, curve)
    var nothing = s.p.number(curve, Float32(0))
    var finite = s.p.compare(RULE_EQ, itself, nothing)
    var clean = s.p.pick(finite, curve, nothing)
    var inverse = s.p.call(String("linalg.pinv"), [clean], String("\"a\": {\"@input\": 0}"), [m, m])
    by_x = s.p.matmul(inverse, by_x)
    by_x = s.p.scale(by_x, Float32(-1))
    if s.side == 1:
        # the Newton step from the estimate: 0 at a stationary point
        var step = s.p.matmul(inverse, slope)
        var again = s.p.matmul(curve, inverse)
        var off = s.p.abs(s.p.sub(again, unit))
        var solved = s.p.compare(RULE_LE, off, s.p.number(off, Float32(0.01)))
        var unsolved = s.p.sub(s.p.number(solved, Float32(1)), solved)
        s.refuse(unsolved, String("the likelihood is flat in a direction of its free parameters there"))
        var size = s.p.abs(step)
        var scale_size = s.p.abs(theta[len(theta) - 1])
        var limits = List[Int]()
        for k in range(m):  # small-loop(the free parameters)
            var own = s.p.abs(theta[free[k]])
            limits.append(s.p.scale(s.p.add(own, scale_size), Float32(0.001)))
        var limit = s.p.reshape(s.p.join(limits, 0), [m, 1])
        var near = s.p.compare(RULE_LE, size, limit)
        var away = s.p.sub(s.p.number(near, Float32(1)), near)  # (1 for a step that is no number too)
        s.refuse(away, String("the estimate is not a stationary point of the likelihood in its free parameters (a location at the ")
                 + "edge of the data, or a search that ended elsewhere), so the data do not move it by the implicit function theorem")
    var steps = s.p.matmul(s.hold(by_x), s.p.reshape(s.p.sub(x, s.hold(x)), [n, 1]))
    var moved = List[Int]()
    for k in range(m):  # small-loop(the free parameters)
        moved.append(s.p.add(theta[free[k]], s.p.reshape(s.p.narrow(steps, 0, k, 1), [1])))
    return moved^


def _some(values: List[Int], start: Int, count: Int) -> List[Int]:
    var found = List[Int]()
    for k in range(count):  # small-loop(at most 36 sums)
        found.append(values[start + k])
    return found^


def _second_derivatives(mut g: RuleGraph, columns: List[String], shapes: List[String], ids: List[Int],
                        free: List[Int]) raises -> List[Int]:
    """Of l = log f((x - loc) / scale, shapes) - log(scale), over the free parameters a, b: dl/da; d2l/da db, row by row; d2l/da dx.
    `ids`: x, the shapes, loc, scale. LAW_RULES' third column gives log f or, after a colon, its first derivatives in X and in
    each shape it serves."""
    var count = len(shapes)
    var loc = ids[1 + count]
    var scale = ids[2 + count]
    var moved = g.sub(ids[0], loc)
    var standard = g.div(moved, scale)
    var names: List[String] = [String("X")]
    var values: List[Int] = [standard]
    for j in range(count):  # small-loop(the law's shapes)
        names.append(shapes[j].copy())
        values.append(ids[1 + j])
    var explicit = columns[2].startswith(":")
    var made = rule_build(g, String(columns[2][byte=1:]) if explicit else columns[2].copy(), names, values)
    var slope = made[0] if explicit else rule_diff(g, made[0], standard)
    var marks = rule_cut(columns[1], ord(","))
    var firsts = List[Int]()
    for k in range(len(free)):  # small-loop(the free parameters)
        var d: Int
        if free[k] < count:
            var here = 1
            for j in range(free[k]):  # small-loop(the shapes the row serves before it)
                if not marks[j].endswith("--"):
                    here += 1
            d = made[here] if explicit else rule_diff(g, made[0], ids[1 + free[k]])
        elif free[k] == count:
            var over = g.div(slope, scale)
            var minus = g.number(-1.0)
            d = g.mul(minus, over)
        else:
            var one = g.number(1.0)
            var turned = g.mul(standard, slope)
            var both = g.add(one, turned)
            var over = g.div(both, scale)
            var minus = g.number(-1.0)
            d = g.mul(minus, over)
        firsts.append(d)
    var answers = firsts.copy()
    for a in range(len(free)):  # small-loop(the free parameters)
        for b in range(len(free)):  # small-loop(as above)
            answers.append(rule_diff(g, firsts[a], ids[1 + free[b]]))
    for a in range(len(free)):  # small-loop(as above)
        answers.append(rule_diff(g, firsts[a], ids[0]))
    return answers^
