# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DOSE-RESPONSE CURVES AND PREDICTIVE CHECKS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the functions
since lane w1110d, answered by pharmadev/rule_rows_pharma.mojo), over autograd/function_rule_state.mojo.

  pharmadev.drm                      a dose-response curve's J'(y - f) = 0, differentiated twice by the deriver
  pharmacometrics.vpc                quantiles of the values a bin holds

REFUSED in words: a fit that did not converge; censored values of a predictive check.

CARE: once per node, output and set of shapes; the loops are over a curve's parameters and a call's levels. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT
from autograd.function_rule_parts import FITS_FIRST
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, rule_pull, stated_beside, stated_checked
from autograd.function_rule_steps import _formula, _spread
from autograd.function_rule_support import _moving, _solve

comptime DOSES_FIRST = FITS_FIRST + 3

comptime _MOST_VALUES = 67108864
comptime _FAR = 1e30


def doses_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    return DOSES_FIRST if name == "pharmadev.drm" or name == "pharmacometrics.vpc" else -1


def doses_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "pharmadev.drm":
        return String(". Its rule serves the coefficients, their errors, rss and sigma in the doses, the responses and the weights")
    if name == "pharmacometrics.vpc":
        return String(". Its rule serves the quantiles, of one stratum and without limits of quantification")
    return String("")


def doses_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents."""
    if call.name == "pharmadev.drm" and call.output < 4:
        var curves = call.out_shape.d[0]
        if call.output > 0:
            outputs.append(0)
            dims.append([curves, _parameters(call)])
        outputs.append(STATED_WHOLE + 4)  # (status)
        dims.append([curves])
        if call.array("curveid") >= 0:
            outputs.append(STATED_WHOLE + 8)
            dims.append([curves])
    elif call.name == "pharmacometrics.vpc" and (call.output >= 3 and call.output <= 5):
        outputs = [0]  # (the bins' edges)
        dims = [[call.out_shape.d[1 if call.output != 4 else 2] + 1]]


def doses_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    var made = _doses(call, s) if call.name == "pharmadev.drm" else _checks(call, s)
    # (the times decide which bin holds a value, and move no quantile: the gradient 0)
    return stated_beside(s, made) if made >= 0 else -1


# ================================================================================================ dose-response curves
def _parameters(call: RuleCall) -> Int:
    var model = call.text("fct", String("LL.4"))
    if model == "LL.5":
        return 5
    return 3 if model == "emax" else 4


def _doses(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The parameters t of each curve where R_k = sum of w (y - f) df/dt_k is 0, its derivative in t by the deriver from the curve's own
    expression; then the errors, the residual sum and sigma at the parameters, which move."""
    var x = s.arg(String("dose"))
    var y = s.arg(String("response"))
    if x < 0 or y < 0 or call.output > 3:
        return -1
    var n = s.p.shapes[x].count()
    var p = _parameters(call)
    var curves = call.out_shape.d[0]
    var next = 0
    var known = s.answer
    if call.output > 0:
        known = s.others[0]
        next = 1
    if s.p.shapes[y].count() != n or curves * n > _MOST_VALUES or len(s.others) <= next or s.p.shapes[known].count() != curves * p:
        return -1
    var status = s.p.line(s.others[next])
    s.refuse(s.p.compare(RULE_GT, status, s.p.number(status, Float32(1))), String("a curve's fit did not converge"))
    var member = s.p.full([1, n], Float32(1))
    if s.arg(String("curveid")) >= 0:
        member = s.p.compare(RULE_EQ, s.p.reshape(s.others[next + 1], [curves, 1]), s.p.reshape(s.arg(String("curveid")), [1, n]))
    elif curves != 1:
        return -1
    var weight = member
    if s.arg(String("weights")) >= 0:
        weight = s.p.mul(member, s.p.reshape(s.arg(String("weights")), [1, n]))
    var model = call.text("fct", String("LL.4"))
    var names: List[String] = [String("x"), String("b"), String("c"), String("d"), String("e")]
    var text = String("X=where(gt(x,0),x,1); P=where(gt(x,0),exp(b*(log(X)-log(e))),where(gt(b,0),0,where(lt(b,0),1e30,1))); ")
    if model == "LL.4":
        text += "c+(d-c)/(1+P)"
    elif model == "LL.5":
        names.append(String("f"))
        text += "c+(d-c)*exp(-f*log(1+P))"
    elif model == "emax":
        names = [String("x"), String("a"), String("m"), String("q")]
        text = String("a+m*x/(q+x)")
    elif model == "sigEmax":
        names = [String("x"), String("a"), String("m"), String("q"), String("h")]
        text = String("X=where(gt(x,0),x,1); Z=where(gt(x,0),exp(h*(log(X)-log(q))),where(gt(h,0),0,1e30)); a+m*Z/(1+Z)")
    else:
        return -1
    var by = List[String]()
    for k in range(p):  # small-loop(the curve's parameters: at most five)
        by.append(names[k + 1].copy())
    var table = s.p.reshape(known, [curves, p])
    var at = List[Int]()
    for k in range(p):  # small-loop(as above)
        at.append(s.hold(s.p.narrow(table, 1, k, 1)))
    var short = _slopes_of(s, text, names, by, s.p.reshape(x, [1, n]), s.p.reshape(y, [1, n]), at, weight)
    var bends = List[Int]()
    var steps = List[Int]()
    for k in range(p):  # small-loop(as above)
        var one = s.p.full([curves, 1], Float32(1))
        var row = rule_pull(s, short[k], one, at)
        for j in range(p):  # small-loop(as above)
            bends.append(row[j] if row[j] >= 0 else s.p.full([curves, 1], Float32(0)))
        steps.append(_moving(s, short[k]))
    var system = s.hold(s.p.reshape(s.p.join(bends, 1), [curves, p, p]))
    if s.side == 1:
        # (what a Newton step from the parameters answered would take off the residual sum: more than a hundredth of it, and more
        # than float32 sees of the responses, says that they solve no such equations. By the sum and not by the parameters: two of
        # a curve's may trade places along a line that the responses hardly see)
        var pulls = s.hold(s.p.join(short, 1))  # (curves, p)
        var left = _solve(s, system, s.p.reshape(pulls, [curves, p, 1]))
        var gain = s.p.sum(s.p.mul(pulls, s.p.reshape(left, [curves, p])), [1])
        var parts: List[Int] = [s.p.reshape(x, [1, n])]
        for k in range(p):  # small-loop(as above)
            parts.append(at[k])
        var gaps = s.p.sub(s.p.reshape(y, [1, n]), _formula(s.p, text, names, parts, List[String]())[0])
        var lost = s.p.sum(s.p.mul(weight, s.p.mul(gaps, gaps)), [1])
        var seen = s.p.sum(s.p.mul(weight, s.p.reshape(s.p.mul(y, y), [1, n])), [1])
        s.refuse(s.formula(String("1-le(abs(g),0.01*r+0.000001*q)"), [String("g"), String("r"), String("q")],
                           [gain, s.hold(lost), s.hold(seen)]), String("a curve's fit stopped before a solution"))
        if s.wants(String("dose")) and model != "emax":
            var zero = s.p.compare(RULE_EQ, s.hold(x), s.p.number(x, Float32(0)))
            s.refuse(zero, String("a dose is 0, where the curve's power of the dose has a slope of its own"))
    var moved = _solve(s, system, s.p.reshape(s.p.join(steps, 1), [curves, p, 1]))
    var fitted = s.p.sub(table, s.p.reshape(moved, [curves, p]))
    if call.output == 0:
        return fitted
    var now = List[Int]()
    for k in range(p):  # small-loop(as above)
        now.append(s.p.narrow(fitted, 1, k, 1))
    var values: List[Int] = [s.p.reshape(x, [1, n])]
    for k in range(p):  # small-loop(as above)
        values.append(now[k])
    var curve = _formula(s.p, text, names, values, List[String]())[0]
    var rest = s.p.sub(s.p.reshape(y, [1, n]), curve)
    var rss = s.p.sum(s.p.mul(weight, s.p.mul(rest, rest)), [1])
    if call.output == 2:
        stated_checked(s, rss, s.answer, "0.0001")
        return rss
    var free = s.p.sub(s.p.sum(member, [1]), s.p.full([1, 1], Float32(p)))
    var square = s.p.div(rss, free)
    if call.output == 3:
        var sigma = s.p.sqrt(square)
        stated_checked(s, sigma, s.answer, "0.0001")
        return sigma
    var slopes = _formula(s.p, text, names, values, by)
    var columns = List[Int]()
    for k in range(p):  # small-loop(as above)
        columns.append(s.p.reshape(_spread(s.p, slopes[k], [curves, n]), [curves, n, 1]))
    var j = s.p.join(columns, 2)
    var weighed = s.p.mul(j, s.p.reshape(weight, [s.p.dim(weight, 0), n, 1]))
    var inverse = s.call(String("linalg.inv"), [String("a")], [s.p.matmul(s.p.transpose(j), weighed)], [curves, p, p])
    var diagonal = s.p.reshape(s.p.sum(s.p.mul(inverse, s.p.reshape(s.p.pattern(p, RULE_EQ), [1, p, p])), [2]), [curves, p])
    var errors = s.p.sqrt(s.p.mul(diagonal, square))
    stated_checked(s, errors, s.answer, "0.0001")
    return errors


def _slopes_of(mut s: RuleStatement, text: String, names: List[String], by: List[String], x: Int, y: Int, at: List[Int],
               weight: Int) raises -> List[Int]:
    """(curves, 1) by parameter k: the sum over the curve's rows of w (y - f) df/dt_k."""
    var values: List[Int] = [x]
    for k in range(len(at)):  # small-loop(as above)
        values.append(at[k])
    var curve = _formula(s.p, text, names, values, List[String]())[0]
    var slopes = _formula(s.p, text, names, values, by)
    var rest = s.p.mul(weight, s.p.sub(y, curve))
    var made = List[Int]()
    for k in range(len(by)):  # small-loop(the curve's parameters: at most five)
        made.append(s.p.sum(s.p.mul(rest, slopes[k]), [1]))
    return made^


# ================================================================================================ predictive checks
def _levels(call: RuleCall, name: String) -> List[Float64]:
    var at = call.at(name)
    if at >= 0 and len(call.values[at].numbers) > 0:
        return call.values[at].numbers.copy()
    return [0.05, 0.5, 0.95]


def _in_bins(mut s: RuleStatement, rows: Int, member: Int, levels: List[Float64]) raises -> Int:
    """(rows, bins, levels): the quantiles, linear between two values, of the values of each row (rows, n) that each bin holds,
    `member` (bins, n)."""
    var k = s.p.dim(rows, 0)
    var n = s.p.dim(rows, 1)
    var bins = s.p.dim(member, 0)
    var wide = s.p.pick(s.p.reshape(member, [1, bins, n]), s.p.reshape(rows, [k, 1, n]), s.p.full([1, 1, 1], Float32(_FAR)))
    var ordered = s.sorted(s.p.reshape(wide, [k * bins, n]))
    var count = s.p.transpose(s.p.sum(member, [1]))  # (1, bins)
    var parts = List[Int]()
    for l in range(len(levels)):  # small-loop(the levels asked for)
        var place = s.formula(String("where(gt(c,0),(c-1)*q,0)"), [String("c"), String("q")], [count, s.constant(levels[l])])
        var below = s.formula(String("floor(p+0.000001)"), [String("p")], [place])
        var above = s.formula(String("where(lt(b+1,c),b+1,b)"), [String("b"), String("c")], [below, count])
        var rest = s.p.sub(place, below)
        var ends = List[Int]()
        for side in range(2):  # small-loop(the value at or below the place, then the one above)
            var where_ = _spread(s.p, below if side == 0 else above, [k, bins])
            ends.append(s.p.reshape(s.picked(ordered, s.p.reshape(where_, [k * bins, 1])), [k, bins]))
        var one = s.p.add(ends[0], s.p.mul(s.p.sub(ends[1], ends[0]), rest))
        parts.append(s.p.reshape(one, [k, bins, 1]))
    return s.p.join(parts, 2)


def _checks(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var time = s.arg(String("time"))
    var observed = s.arg(String("observed"))
    var simulated = s.arg(String("simulated"))
    if (time < 0 or observed < 0 or simulated < 0 or s.arg(String("stratify")) >= 0 or call.at("lloq") >= 0 or call.at("uloq") >= 0
            or len(s.others) != 1 or call.output < 3 or call.output > 5 or s.p.rank(simulated) != 2):
        return -1
    var n = s.p.shapes[time].count()
    var k = s.p.dim(simulated, 0)
    var bins = s.p.shapes[s.others[0]].count() - 1
    if k * bins * n > _MOST_VALUES or bins < 1:
        return -1
    var edges = s.p.reshape(s.others[0], [bins + 1, 1])
    var line = s.p.reshape(s.hold(time), [1, n])
    var last = s.p.pad(s.p.full([1, 1], Float32(1)), 0, bins - 1, 0)
    var names: List[String] = [String("t"), String("a"), String("b"), String("l")]
    var member = s.hold(s.formula(String("ge(t,a)*where(l,le(t,b),lt(t,b))"), names,
                                  [line, s.p.narrow(edges, 0, 0, bins), s.p.narrow(edges, 0, 1, bins), last]))
    var own = s.p.reshape(observed, [1, n])
    var others = simulated
    if call.truth("pred_corr", False):
        var pred = s.arg(String("pred"))
        if pred < 0:
            return -1
        var row = s.p.reshape(pred, [1, n])
        var middle = s.p.reshape(_in_bins(s, row, member, [0.5]), [1, bins])
        var each = s.p.matmul(s.p.pick(s.p.transpose(s.p.sum(member, [1])), middle, s.p.full([1, 1], Float32(0))), member)
        var bound = s.constant(call.real("pred_corr_lower_bnd", 0.0))
        var words: List[String] = [String("y"), String("m"), String("p"), String("l")]
        own = s.formula(String("l+(y-l)*(m-l)/(p-l)"), words, [own, each, row, bound])
        others = s.formula(String("l+(y-l)*(m-l)/(p-l)"), words, [simulated, each, row, bound])
    var levels = _levels(call, String("pi"))
    var made: Int
    var some = s.p.compare(RULE_GT, s.p.sum(member, [1]), s.p.full([1, 1], Float32(0)))  # (bins, 1)
    if call.output == 3:
        made = s.p.pick(s.p.reshape(some, [1, bins, 1]), _in_bins(s, own, member, levels), s.p.reshape(s.answer, [1, bins, len(levels)]))
    else:
        made = _in_bins(s, others, member, levels)  # (replicates, bins, levels)
        if call.output == 4:
            made = s.p.pick(s.p.reshape(some, [1, bins, 1]), made, s.p.reshape(s.answer, [k, bins, len(levels)]))
        else:
            var asked = _levels(call, String("ci"))
            var flat = s.p.transpose(s.p.reshape(made, [k, bins * len(levels)]))  # (bins levels, replicates)
            var all = s.p.full([1, k], Float32(1))
            var over = s.p.reshape(_in_bins(s, flat, all, asked), [1, bins, len(levels) * len(asked)])
            made = s.p.pick(s.p.reshape(some, [1, bins, 1]), over, s.p.reshape(s.answer, [1, bins, len(levels) * len(asked)]))
    s.loose = True  # (a bin that holds no value has quantiles that are no numbers)
    var known = s.p.line(s.answer)
    var off = s.formula(String("where(lt(abs(b),1e30),1-le(abs(a-b),0.002*abs(b)+0.0001),0)"), [String("a"), String("b")],
                        [s.hold(s.p.line(made)), known])
    s.refuse(off, String("the quantiles written again are not the function's own"))
    return made
