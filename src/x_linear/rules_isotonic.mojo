# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ISOTONIC FIT AS ITS OWN FORMULA (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4), over
autograd/function_rule_state.mojo; beside the linear models' functions since lane w1110b, answered by
x_linear/rule_rows_linear.mojo (out of optimize's constrained problems, unchanged).

  isotonic.isotonic_regression, optimize.isotonic_regression   each value is the weighted mean of the targets of its pool

THE POOLS ARE THE SOLVER'S OWN RECORD, NEVER A TOLERANCE (audit w1106a): two values of the fit that are equal bit for bit are
one pool (the algorithm writes one mean to all of a pool, and a monotone fit's equal values are neighbours), so in
`identical` they are the same on every column and on the host.

THE COST. An (n, n) matrix of pools, for at most 4096 values. CARE: once per node, output and set of shapes. State: none.
Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement

comptime ISOTONIC_FIRST = 20901
comptime _MOST_POOLED = 4096


def isotonic_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    return ISOTONIC_FIRST if name == "isotonic.isotonic_regression" or name == "optimize.isotonic_regression" else -1


def isotonic_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if isotonic_find(name) < 0:
        return String("")
    return String(". Its rule serves the fit of at most 4096 targets, without y_min or y_max, with respect to whichever of y, weights and "
                  + "sample_weight it takes")


def isotonic_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The fit as it moves with its targets and their weights (module note); -1: no rule for these arguments."""
    if call.complex:
        return -1
    var y = s.arg(String("y"))
    var w = s.arg(String("weights"))
    if w < 0:
        w = s.arg(String("sample_weight"))
    if y < 0 or s.p.rank(y) != 1 or call.output != 0 or call.at("y_min") >= 0 or call.at("y_max") >= 0:
        return -1
    var n = s.p.dim(y, 0)
    if n > _MOST_POOLED:
        return -1
    var fit = s.hold(s.p.line(s.answer))
    var same = s.p.compare(RULE_EQ, s.p.reshape(fit, [n, 1]), s.p.reshape(fit, [1, n]))
    var targets = s.p.reshape(y, [n, 1])
    if w < 0:
        var each = s.p.sum(same, [1])
        return s.p.line(s.p.div(s.p.matmul(same, targets), each))
    var weights = s.p.reshape(w, [s.p.shapes[w].count(), 1])
    var above = s.p.matmul(same, s.p.mul(weights, targets))
    return s.p.line(s.p.div(above, s.p.matmul(same, weights)))
