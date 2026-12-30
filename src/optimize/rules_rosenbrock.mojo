# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ROSENBROCK'S FUNCTION (audit w1097a, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the functions since lane
w1110e, answered by optimize/rule_rows_optimize.mojo): d rosen = G rosen_der(x); d rosen_der = H G = rosen_hess_prod(x, G), H
symmetric; and so is rosen_hess_prod's in p (in x it has a third derivative, which no function answers: refused).

CARE: the programs are built once per binding. State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import _settings, rule_reads_all
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark

comptime ROSENBROCK_RULE = 8962


def rosenbrock_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if name == "optimize.rosen" or name == "optimize.rosen_der" or name == "optimize.rosen_hess_prod":
        return ROSENBROCK_RULE
    return -1


def rosenbrock_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "optimize.rosen_hess_prod":
        return String(". Its rule serves p")
    if name == "optimize.rosen_der":
        return String(". Its rule serves one point")
    return String("")


def rosenbrock_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of one of the three into `r`; False: no rule for these arguments."""
    if call.output != 0 or call.complex or not rule_reads_all(call):
        return False
    var x = call.array("x")
    if x < 0 or call.in_ids[x]:
        return False
    var dims = call.in_shapes[x].dims()
    var held = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var none: List[String] = [String("out")]
    var mode = _settings(call, none)
    if call.name == "optimize.rosen":
        var slope = p.call(String("optimize.rosen_der"), [held], rule_mark(String("x"), 0) + mode, dims)
        var wide = List[Int](length=1, fill=1)
        for k in range(1, len(dims)):  # small-loop(the points' axes)
            wide.append(dims[k])
        var weights = p.reshape(g, wide)
        var back = p.mul(slope, weights)
        r.give(x, back)
        return True
    if len(dims) != 1:
        return False
    var turned = p.call(String("optimize.rosen_hess_prod"), [held, g],
                        rule_mark(String("x"), 0) + ", " + rule_mark(String("p"), 1) + mode, dims)
    r.give(x if call.name == "optimize.rosen_der" else call.array("p"), turned)
    return True
