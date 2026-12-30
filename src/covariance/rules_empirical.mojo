# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TWO COVARIANCES (audit w1097a, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the functions since lane w1110e,
answered by covariance/rule_rows_covariance.mojo): empirical_covariance S = Xc^T Xc / n: dX = Xc (G + G^T) / n (the columns of Xc
add up to 0, so the mean adds nothing); shrunk_covariance (1 - a) S + a tr(S) / d I: dS = (1 - a) G + a tr(G) / d I.

CARE: the programs are built once per binding. State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import rule_reads_all
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_EQ

comptime EMPIRICAL_RULE = 8965


def empirical_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    return EMPIRICAL_RULE if name == "covariance.empirical_covariance" or name == "covariance.shrunk_covariance" else -1


def empirical_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of one of the two into `r`; False: no rule for these arguments."""
    if call.output != 0 or call.complex or not rule_reads_all(call):
        return False
    if call.name == "covariance.shrunk_covariance":
        var s = call.array("emp_cov")
        if s < 0 or call.in_shapes[s].ndim != 2 or call.in_ids[s]:
            return False
        var d = call.in_shapes[s].d[0]
        var share = call.real("shrinkage", 0.1)
        var g = r.gradient()
        ref p = r.backward
        var one = p.pattern(d, RULE_EQ)
        var kept = p.mul(g, one)
        var trace = p.sum(kept, [0, 1])
        var level = p.scale(trace, Float32(share / Float64(d)))
        var diagonal = p.mul(one, level)
        var rest = p.scale(g, Float32(1.0 - share))
        var back = p.add(rest, diagonal)
        r.give(s, back)
        return True
    var x = call.array("X")
    if x < 0 or call.in_shapes[x].ndim != 2 or call.in_ids[x]:
        return False
    var n = call.in_shapes[x].d[0]
    var held = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    if not call.truth("assume_centered", False):
        var total = p.sum(held, [0])
        var middle = p.scale(total, Float32(1) / Float32(n))
        held = p.sub(held, middle)
    var turned = p.transpose(g)
    var both = p.add(g, turned)
    var pulled = p.matmul(held, both)
    var back = p.scale(pulled, Float32(1) / Float32(n))
    r.give(x, back)
    return True
