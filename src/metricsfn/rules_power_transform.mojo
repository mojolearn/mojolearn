# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE POWER TRANSFORMS IN A RULE'S STATEMENT (lane w1106, 2026-12-29; a leaf since lane w1110b): the transform of Box and Cox
and Yeo and Johnson's, its derivative in lambda, and the lambda of the greatest likelihood as a function of the sample. Two
rule modules write them: the statistics' (metricsfn/rules_samples.mojo: stats.boxcox and its kin) and the fits'
(preprocessing.power_transform). Moved here unchanged from the first, with the four sums over a last axis they are made of.

CARE: once per binding. State: none. Unsafe memory operations: none."""
from autograd.function_rule_state import RuleStatement, rule_pull


def lines_end(s: RuleStatement, v: Int) -> List[Int]:
    """v's last axis, as the list a sum takes."""
    var one: List[Int] = [s.p.rank(v) - 1]
    return one^


def lines_total(mut s: RuleStatement, v: Int) raises -> Int:
    var last = lines_end(s, v)
    return s.p.sum(v, last)


def lines_centred(mut s: RuleStatement, v: Int) raises -> Int:
    var last = lines_end(s, v)
    var middle = s.mean(v, last)
    return s.p.sub(v, middle)


def lines_extent(s: RuleStatement, v: Int) -> Int:
    return s.p.dim(v, -1)


def power_transformed(mut s: RuleStatement, x: Int, lam: Int, johnson: Bool) raises -> Int:
    if not johnson:
        return s.special(String("boxcox"), [x, lam])
    return s.formula(String("where(ge(x,0),boxcox1p(where(ge(x,0),x,0),l),-boxcox1p(where(ge(x,0),0,-x),2-l))"),
                     [String("x"), String("l")], [x, lam])


def _transform_slope(mut s: RuleStatement, x: Int, lam: Int, johnson: Bool) raises -> Int:
    """The transform's derivative in lambda, L^2 / 2 1F1(2; 3; lambda L) with L = log x (autograd/function_rules_special.mojo)."""
    if not johnson:
        return s.formula(String("L=log(x);0.5*L*L*hyp1f1(2,3,l*L)"), [String("x"), String("l")], [x, lam])
    return s.formula(String("L=log1p(abs(x));P=where(ge(x,0),l,2-l);0.5*L*L*hyp1f1(2,3,P*L)"), [String("x"), String("l")], [x, lam])


def power_jacobian(mut s: RuleStatement, x: Int, johnson: Bool) raises -> Int:
    """The sum of log dy/dx over lambda - 1."""
    var logs = (s.formula(String("where(ge(x,0),log1p(where(ge(x,0),x,0)),-log1p(where(ge(x,0),0,-x)))"), [String("x")], [x])
                if johnson else s.log(x))
    return lines_total(s, logs)


def power_best_lambda(mut s: RuleStatement, x: Int, answer: Int, johnson: Bool) raises -> Int:
    """The lambda of the largest log likelihood as a function of the sample: F = sum log dy/dx' - n sum c t / sum c^2 = 0, c the
    centred transform, t its derivative in lambda (centred with it); dlambda = -F_x dx / F_lambda."""
    var lam = s.hold(s.p.reshape(answer, [1]))
    var n = Float64(lines_extent(s, x))
    var from_x = s.hold(x)
    var c = lines_centred(s, power_transformed(s, from_x, lam, johnson))
    var t = _transform_slope(s, from_x, lam, johnson)
    var ratio = s.p.div(lines_total(s, s.p.mul(c, t)), lines_total(s, s.p.mul(c, c)))
    var f = s.p.sub(power_jacobian(s, from_x, johnson), s.p.scale(ratio, Float32(n)))
    var one = s.p.full(s.p.dims(f), Float32(1))
    var slopes = rule_pull(s, f, one, [from_x, lam])
    var by_x = s.p.scale(s.p.div(slopes[0], slopes[1]), Float32(-1))
    var steps = s.p.mul(s.p.sub(x, from_x), s.hold(by_x))
    return s.p.add(lam, lines_total(s, steps))
