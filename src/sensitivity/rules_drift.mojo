# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULE OF integrate.invariant_drift (sensitivity/rules_sensitivity.mojo `SensitivityRules` is its one door), in y, args and weights:
one call of integrate.invariant_drift_vjp with the node's own arguments. With g the gradient of the answer:

  values  g itself
  drift   values less the first time's: g, and off the first time's row the sum of g over the times

relative, max_drift and scale hold a largest number over the times, whose derivative jumps where another time is the largest: refused in words; what is
asked of them is drift over a scale of the caller's. The times have none: a quantity's own derivative in t is not followed.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from core.native_json_value import JsonDoc
from optimize.rule_arguments import rule_handed, rule_named_only, rule_opened

#: the rule's number, in the sensitivity family's second block (23340 .. 23359)
comptime DRIFT_RULE = 23350


def drift_rule_find(name: String) -> Int:
    return DRIFT_RULE if name == "integrate.invariant_drift" else -1


def drift_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "integrate.invariant_drift":
        return String(". Its rule serves values and drift in y, args and weights; relative, max_drift and scale hold a largest number over the times and have "
                      + "none: divide drift by a scale of your own. The times have none")
    if name == "integrate.invariant_drift_vjp":
        return String(". It is itself the gradient of integrate.invariant_drift; a second derivative of the program is differentiate.hessian's")
    return String("")


def rule_drift(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """Of values (output 0) or drift (1)."""
    var y = call.array("y")
    var other = call.array("args")
    if other < 0:
        other = call.array("weights")
    if call.output > 1 or y < 0 or not rule_named_only(call, [String("y"), String("t"), String("args"), String("weights")]):
        return False
    if not r.wants(y) and not r.wants(other):
        return True  # (the times alone ask for a gradient: refused by their name)
    var kept = List[Int]()
    var members = String("")
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0 or not rule_handed(call, r, doc, root, [String("names"), String("tol")], List[String](), False, kept, members):
        return False
    var g = r.gradient()
    ref p = r.backward
    if call.output == 1:
        var axis = p.rank(g) - 2  # the times of (.., times, quantities)
        var total = p.sum(g, [axis])
        g = p.sub(g, p.pad(total, axis, 0, p.dim(g, axis) - 1))
    members += rule_mark(String("grad_values"), len(kept))
    kept.append(g)
    var called = p.call(String("integrate.invariant_drift_vjp"), kept, members, call.in_shapes[y].dims())
    var to_other = -1
    if r.wants(other):
        to_other = p.output(called, 1, call.in_shapes[other].dims())
    if r.wants(y):
        r.give(y, called)
    if to_other >= 0:
        r.give(other, to_other)
    r.refuse_answer(False, String("a quantity is not finite at a time of the solution, and has no derivative"))
    return True
