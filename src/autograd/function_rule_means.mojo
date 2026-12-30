# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""STEPS OF A RULE OVER ROWS THAT ARE WEIGHED, AND ITS GUARD BY LINES (lane w1110c; AGENTS.md "Where a body lives"): sums and
means of rows counted by weights, and a refusal where any of several lines of the guard is not 0. Moved here unchanged from the
rules of the metrics (metricsfn/rules_metrics.mojo) and of the distances (spatial/rules_distances.mojo), which were one module
and are two families'.

CARE: each runs when a rule is bound, once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleProgram


def _refuse_lines(mut r: RuleBuild, var lines: List[Int], words: String) raises:
    """No derivative where the answer is not a finite number, or a value of `lines` (of the guard) is not 0."""
    var bad = r.bad_answer(False)
    lines.append(bad)
    var flag = r.guard.join(lines, 0)
    r.refuse_if(flag, words)


def _line_where(mut p: RuleProgram, kind: Int, v: Int, value: Float32) raises -> Int:
    """A line of 1.0 where v RULE_* value."""
    var flat = p.line(v)
    var number = p.number(flat, value)
    return p.compare(kind, flat, number)


def _one_less(mut p: RuleProgram, v: Int) raises -> Int:
    """1 - v."""
    var one = p.number(v, Float32(1))
    return p.sub(one, v)


def _total(mut p: RuleProgram, v: Int, w: Int, axes: List[Int]) raises -> Int:
    """The sum of w v (w -1: of v) over `axes`."""
    var weighed = v if w < 0 else p.mul(v, w)
    return p.sum(weighed, axes)


def _average(mut p: RuleProgram, v: Int, w: Int, n: Int) raises -> Int:
    """The mean of v over its n rows, each counted w times."""
    var sums = _total(p, v, w, [0])
    if w < 0:
        return p.scale(sums, Float32(1.0 / Float64(n)))
    var count = p.sum(w, [0])
    return p.div(sums, count)
